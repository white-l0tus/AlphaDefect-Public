"""공포 모드(game_mode="dread") 배선과 초기 체크포인트 준비(tools/prep_dread_init.py).

표준 모드는 reset 요청·명세 지문·커리큘럼이 예전과 같아야 한다(game_mode 키가 아예 나가지 않는다).
"""
from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2env.protocol import TokenKind, Zone
from sts2eval.__main__ import Unit, resolve_expect
from sts2eval.contract import (CAPS_CSHARP, CAPS_RUST_ENVD, Cap, CapabilityError, ContractError, EpisodeKind, EvalContract,
                               ResetSpec)
from sts2eval.spec import SpecError, load_spec, parse_spec
from sts2rl import actor as A
from sts2rl import evaluator as E
from sts2rl.catalog import Catalog
from sts2rl.ckpt_io import load_resume
from sts2rl.config import TrainConfig
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig
from sts2rl.model import ModelConfig, PolicyValueNet
from test_cand_attn import randomize_zero
from test_v4_a1_arch import batch, rich_combat_frame, v4_obs

REPO = Path(__file__).resolve().parents[2]
SPECS = REPO / "python" / "sts2eval" / "specs"


def _tool():
    s = importlib.util.spec_from_file_location("prep_dread_init", REPO / "tools" / "prep_dread_init.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


PREP = _tool()


# ---------------------------------------------------------------- 설정

@pytest.mark.unit
def test_config_game_mode_default_and_dread(tmp_path):
    d = TrainConfig.from_args([])
    assert d.game_mode == "standard" and d.mode_flags() == {}
    c = TrainConfig.from_args(["--game-mode", "dread"])
    assert c.mode_flags() == {"game_mode": "dread"} and c.to_dict()["game_mode"] == "dread"
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"game_mode": "dread", "env_backend": "csharp"}))
    assert TrainConfig.from_args(["--config", str(p)]).game_mode == "dread"


@pytest.mark.unit
@pytest.mark.parametrize("argv", [["--game-mode", "Dread"], ["--game-mode", "hard"]])
def test_config_game_mode_rejected(argv):
    with pytest.raises(SystemExit):
        TrainConfig.from_args(argv)


# ---------------------------------------------------------------- 커리큘럼

def _banes(spec: dict) -> int:
    return sum(d["id"] == "ASCENDERS_BANE" for d in spec["deck"])


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["standard", "dread"])
def test_curriculum_ascenders_bane_count(mode):
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character("FOOL", game_mode=mode), seed=5)
    seen = {"progress": set(), "boss": set(), "mix": set()}
    for _ in range(200):
        for name, spec in (("progress", cur.sample(1.0)), ("boss", cur.sample(1.0, boss_fraction=1.0)), ("mix", cur._mix(0.5))):
            assert _banes(spec) == (1 + spec["act"] if mode == "dread" else 1), (name, spec["act"])
            seen[name].add(spec["act"])
    assert all(acts == {0, 1, 2} for acts in seen.values())


@pytest.mark.unit
def test_curriculum_below_asc5_has_no_bane():
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character("FOOL", ascension=0), seed=5)
    assert all(_banes(cur.sample(1.0)) == 0 for _ in range(20))


# ---------------------------------------------------------------- 학습 수집·평가의 reset 요청

class _FakeEnv:
    def __init__(self, stop):
        self.sent, self.pending, self.stop = [], {}, stop

    def send(self, i, req):
        self.sent.append(req)

    def recv_ready(self, timeout):
        self.stop.set()
        return []

    def close(self):
        pass


def _actor_requests(tmp_path, monkeypatch, mode: str, chain: bool) -> list[dict]:
    cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", envs_per_actor=4, run_fraction=0.5,
                      model=ModelConfig(d=32, layers=1, heads=2), game_mode=mode)
    if chain:
        (tmp_path / "chain.jsonl").write_text(json.dumps({"snap": "{}", "encounter": "A", "next": "B"}) + "\n")
        cfg.chain_problems = "chain.jsonl"
    monkeypatch.setattr(A, "load_weights", lambda *a, **k: (1, -1.0, 0.0))
    stop = threading.Event()
    env = _FakeEnv(stop)
    A._actor_loop(0, cfg, str(tmp_path / "w.pt"), None, stop, env)
    return env.sent


@pytest.mark.integration
@pytest.mark.parametrize("chain", [False, True])
def test_actor_reset_requests_carry_game_mode(tmp_path, monkeypatch, chain):
    dread = _actor_requests(tmp_path, monkeypatch, "dread", chain)
    assert sorted(r["mode"] for r in dread) == ["combat", "combat", "run", "run"]
    assert all(r["game_mode"] == "dread" for r in dread)
    std = _actor_requests(tmp_path, monkeypatch, "standard", chain)
    assert len(std) == 4 and not any("game_mode" in r for r in std)


def _eval_requests(tmp_path, monkeypatch, mode: str) -> list[tuple]:
    cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", game_mode=mode, eval_every_s=0, eval_runs=2, eval_combats=2,
                      exam_every=1, eval_workers=1)
    (tmp_path / "exam.json").write_text(json.dumps({"items": [{"spec": {"encounter": "boss"}}]}))
    monkeypatch.setattr(E, "load_weights", lambda *a, **k: (1, 0.0, 0.0))
    alive, put = threading.Event(), []

    def submit(*a):
        alive.set()
        f = Future()
        f.set_result([])
        return f
    E._eval_loop(cfg, "w.pt", tmp_path, alive, torch.nn.Linear(1, 1), str(tmp_path / "snap.pt"), SimpleNamespace(submit=submit),
                 SimpleNamespace(put=put.append), {"run": mp.Value("i", 0), "combat": mp.Value("i", 0)})
    return put


@pytest.mark.integration
def test_evaluator_reset_requests_carry_game_mode(tmp_path, monkeypatch):
    dread = _eval_requests(tmp_path, monkeypatch, "dread")
    assert [t[2] for t in dread] == ["run", "run", "combat", "combat", "exam"]
    assert all(t[0]["game_mode"] == "dread" for t in dread)
    assert all(_banes(t[0]["spec"]) == 1 + t[0]["spec"]["act"] for t in dread if t[2] == "combat")
    std = _eval_requests(tmp_path, monkeypatch, "standard")
    assert len(std) == 5 and not any("game_mode" in t[0] for t in std)


# ---------------------------------------------------------------- sts2eval 명세·계약

RAW = {"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "state"}


@pytest.mark.unit
def test_spec_game_mode():
    std = parse_spec(RAW)
    assert std.game_mode == "standard" and "game_mode" not in std.as_dict()
    assert parse_spec({**RAW, "game_mode": "standard"}).fingerprint() == std.fingerprint()
    dread = parse_spec({**RAW, "game_mode": "dread"})
    assert dread.as_dict()["game_mode"] == "dread" and dread.fingerprint() != std.fingerprint()
    assert parse_spec({k: v for k, v in dread.as_dict().items() if v is not None}).fingerprint() == dread.fingerprint()


@pytest.mark.unit
@pytest.mark.parametrize("extra", [{"game_mode": "hard"}, {"game_mode": "dread", "ascension": 9}])
def test_spec_game_mode_rejected(extra):
    with pytest.raises(SpecError):
        parse_spec({**RAW, **extra})


@pytest.mark.integration
def test_val1000_dread_spec_matches_standard_conditions():
    std, dread = load_spec(SPECS / "val1000_csharp.toml"), load_spec(SPECS / "val1000_dread_csharp.toml")
    assert std.game_mode == "standard" and dread.game_mode == "dread"
    for f in ("backend", "seeds", "ascension", "arms", "weights", "precision", "device", "envs", "workers", "hooks"):
        assert getattr(std, f) == getattr(dread, f), f
    drop = lambda d: {k: v for k, v in d.items() if k != "reason"}
    assert drop(std.limits) == drop(dread.limits) and drop(std.override) == drop(dread.override)


@pytest.mark.unit
def test_reset_request_game_mode():
    c = EvalContract.from_checkpoint({"config": {"model": {}, "character": "FOOL"}, "obs_format": 27})
    std = c.reset_request(ResetSpec(EpisodeKind.RUN, "S"), CAPS_CSHARP)
    dread = c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_CSHARP)
    assert dread == {**std, "game_mode": "dread"} and "game_mode" not in std
    combat = c.reset_request(ResetSpec(EpisodeKind.COMBAT, combat_spec={"act": 1}, game_mode="dread"), CAPS_CSHARP)
    assert combat["game_mode"] == "dread"
    assert c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_RUST_ENVD) == dread       # rust-envd도 공포 모드를 지원한다
    with pytest.raises(CapabilityError):
        c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_CSHARP - {Cap.DREAD})
    with pytest.raises(ContractError):
        ResetSpec(EpisodeKind.RUN, "S", game_mode="hard")
    with pytest.raises(ContractError):
        ResetSpec(EpisodeKind.RUN, "S", ascension=0, game_mode="dread")


@pytest.mark.integration
def test_unit_passes_game_mode_to_driver():
    got = []
    u = object.__new__(Unit)
    u.rust, u.spec = None, parse_spec({**RAW, "game_mode": "dread"})
    u.drivers = {"greedy": SimpleNamespace(run=lambda tasks, stop: got.extend(tasks))}
    u.run_chunk(u.spec.tasks(), threading.Event())
    assert [(t.seed, t.game_mode) for t in got] == [("A", "dread")]


@pytest.mark.integration
def test_tripwire_ignores_standard_sidecar_for_dread(tmp_path):
    ckpt = tmp_path / "c.pt"
    Path(str(ckpt) + ".val1000.json").write_text(json.dumps({"win_rate": 0.8}))
    assert resolve_expect(parse_spec(RAW), str(ckpt))[0] == 0.8
    assert resolve_expect(parse_spec({**RAW, "game_mode": "dread"}), str(ckpt))[0] is None
    assert resolve_expect(parse_spec({**RAW, "game_mode": "dread", "tripwire": {"expect": 0.3}}), str(ckpt))[0] == 0.3


# ---------------------------------------------------------------- prep_dread_init

SHARED = dict(shared_id_emb=True, shared_id_rows=2816, future_content=True)
V4 = dict(d=32, layers=2, heads=2, cand_attn=True, unified_cand=True, xmem_attn=True, xmem_layers=(1,), typed_stem=True, value_hl=True)


def _ids() -> dict:
    return PREP.vocab_ids(REPO / "engine" / "catalog" / "vocab.txt")


def _net(kw: dict, seed: int) -> PolicyValueNet:
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(**V4, **kw)).eval()
    randomize_zero(net, seed)
    return net


def _blob(kw: dict, tmp_path: Path, keys=("sf_x", "ema")) -> tuple[Path, dict]:
    sets = {name: {k: v.clone() for k, v in _net(kw, seed).state_dict().items()} for seed, name in enumerate(("state", "sf_x", "ema"))}
    ema = {k: v for k, v in sets["ema"].items() if k != "hl_beta"}
    cfg = TrainConfig(character="FOOL", model=ModelConfig(**V4, **kw))
    blob = {"version": 5200, "progress": 0.0, "total_steps": 123, "vocab_n": Catalog().vocab_size, "obs_format": 27,
            "state": sets["state"], "config": cfg.to_dict(), "opt": {"x": 1}, "opt_sf": {"x": 1}, "muon": {"x": 1}, "sf_restart": "tag",
            **({"sf_x": sets["sf_x"]} if "sf_x" in keys else {}), **({"ema": ema} if "ema" in keys else {})}
    p = tmp_path / "full.pt"
    torch.save(blob, p)
    return p, blob


@pytest.mark.integration
def test_vocab_ids_are_line_numbers():
    ids = _ids()
    vocab = Catalog().vocab
    assert len(ids) == 8 and all(vocab[i] == k for k, i in ids.items())


@pytest.mark.integration
@pytest.mark.parametrize("kw,tables", [(SHARED, ("sid_emb.weight", "fut_emb.weight")),
                                       ({}, ("id_emb.weight", "aux_emb.weight", "cand_id_emb.weight"))])
def test_prep_zeroes_rows_and_drops_optimizer_state(tmp_path, kw, tables):
    src, blob = _blob(kw, tmp_path)
    before = src.read_bytes()
    out = tmp_path / "run" / "latest.pt"
    assert PREP.main([str(src), str(out)]) == 0
    assert src.read_bytes() == before
    new = torch.load(out, weights_only=False)
    assert not any(k in new for k in PREP.DROP_KEYS)
    assert set(new) == set(blob) - set(PREP.DROP_KEYS) and new["sf_restart"] == "tag" and new["version"] == 5200
    assert list(new["state"]) == list(blob["state"])
    ids = list(_ids().values())
    for sd, ref in ((new["state"], blob["sf_x"]), (new["ema"], blob["ema"])):
        for k, v in sd.items():
            expect = ref[k].clone()
            if k in tables:
                assert not v[ids].any() and ref[k][ids].abs().sum() > 0
                expect[ids] = 0
            assert torch.equal(v, expect), k
    with pytest.raises(SystemExit):         # 있는 파일(원본 포함)은 덮어쓰지 않는다
        PREP.main([str(src), str(out)])
    with pytest.raises(SystemExit):
        PREP.main([str(src), str(src)])
    assert src.read_bytes() == before


@pytest.mark.integration
@pytest.mark.parametrize("keys,used", [(("ema",), "ema"), ((), "state")])
def test_prep_weight_fallback(tmp_path, keys, used):
    _, blob = _blob(SHARED, tmp_path, keys)
    new, src = PREP.prepare(blob, list(_ids().values()))
    assert src == used and set(new["state"]) == set(blob["state"])      # ema에 없는 hl_beta는 state 값
    k = "kind_emb.weight"
    assert torch.equal(new["state"][k], blob[used][k])


@pytest.mark.integration
def test_prep_refuses_dread_checkpoint(tmp_path):
    _, blob = _blob(SHARED, tmp_path)
    blob["config"]["game_mode"] = "dread"
    with pytest.raises(SystemExit):
        PREP.prepare(blob, list(_ids().values()))


def _outputs(state: dict, obs, modes):
    net = PolicyValueNet(ModelConfig(**V4, **SHARED)).eval()
    net.load_state_dict(state)
    with torch.inference_mode():
        return [t.clone() for t in net.forward_phi(batch(obs, modes))]


@pytest.mark.integration
def test_prep_keeps_standard_outputs_and_changes_dread_inputs(tmp_path):
    _, blob = _blob(SHARED, tmp_path)
    new, _ = PREP.prepare(blob, list(_ids().values()))
    obs, modes = v4_obs()
    for a, b in zip(_outputs(blob["sf_x"], obs, modes), _outputs(new["state"], obs, modes)):
        assert torch.equal(a, b)
    # 대조: 공포 모드 어휘가 든 프레임은 달라져야 위 비교가 의미 있다
    dread = rich_combat_frame(0)
    row = np.flatnonzero(dread.tok_ints[:, 0] == TokenKind.POWER)[0]
    dread.tok_ints[row, 1] = _ids()["POWER.AMNESIA_POWER"]
    assert dread.tok_ints[row, 2] == Zone.NONE
    a, b = _outputs(blob["sf_x"], [dread], [0]), _outputs(new["state"], [dread], [0])
    assert not torch.equal(a[0], b[0])


@pytest.mark.integration
def test_prepared_checkpoint_resumes_with_optimizer_warmup(tmp_path):
    src, blob = _blob(SHARED, tmp_path)
    out = tmp_path / "latest.pt"
    PREP.main([str(src), str(out)])
    cfg = TrainConfig(character="FOOL", model=ModelConfig(**V4, **SHARED), game_mode="dread", opt_warmup=150)
    net = PolicyValueNet(cfg.model)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    rs = load_resume(net, opt, [], cfg, out, "cpu", Catalog().vocab_size)
    assert (rs.warmup_left, rs.version, rs.total_steps) == (150, 5200, 123)
    assert not opt.state and rs.blob.get("opt_sf") is None and rs.blob.get("muon") is None
    assert not rs.ema_loaded["sid_emb.weight"][list(_ids().values())].any()


@pytest.mark.unit
def test_dread_rust_backend_accepted():
    cfg = TrainConfig.from_args(["--game-mode", "dread", "--env-backend", "rust"])
    assert cfg.game_mode == "dread" and cfg.env_backend == "rust"
    sp = parse_spec({**RAW, "game_mode": "dread", "backend": "rust-envd", "ascension": 10})
    assert sp.game_mode == "dread" and sp.backend == "rust-envd"
