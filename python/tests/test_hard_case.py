"""어려운 사례 재시작: 설정, 은행(sts2rl/hard_case.py), 수집 프로세스 배선, scout(tools/hard_case_scout.py).

hard_case_frac = 0이면 reset 요청·큐 항목·학습 기록에 새 키가 하나도 없어야 한다(비트 동일성은 Fast Gate F6이 본다).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))        # spawn 워커가 scout 모듈을 이름으로 가져온다

import hard_case_scout as SCOUT  # noqa: E402
from sts2env import EngineError  # noqa: E402
from sts2env.protocol import DecisionKind, Zone  # noqa: E402
from sts2rl import actor as A  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2rl import train_stats as TS  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig  # noqa: E402
from sts2rl.prep import cur_key  # noqa: E402
from sts2rl.prep_worker import slim_summary  # noqa: E402
from test_action_dedup import DEFEND, STRIKE, card, make_obs  # noqa: E402


HELLO = {"engine_commit": "e" * 40, "adapter_source_sha256": "a" * 64}
META = H.run_meta(HELLO, game_mode="standard", character="FOOL", route_summary=True)


def header(**kw) -> dict:
    return {"type": "header", "version": 1, **META, "cut_flags": {"loop_cut": True, "stall_turns": 8}, **kw}


def entry(seed="HC0000001", act=0, floor=9, actions=(0, 1, 0), death=15) -> dict:
    return {"seed": seed, "actions": list(actions), "floor": floor, "act": act, "death_floor": death}


# ---------------------------------------------------------------- 설정

@pytest.mark.unit
def test_config_default_is_off():
    c = TrainConfig.from_args([])
    assert c.hard_case_frac == 0.0 and c.hard_case_bank == ""


@pytest.mark.unit
@pytest.mark.parametrize("frac", ["0.01", "0.5"])
def test_config_accepts_bounds_with_rust(frac, tmp_path):
    c = TrainConfig.from_args(["--env-backend", "rust", "--hard-case-frac", frac, "--hard-case-bank", "b.jsonl"])
    assert c.hard_case_frac == float(frac) and c.to_dict()["hard_case_bank"] == "b.jsonl"
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"engine": "rust", "hard_case_frac": float(frac), "hard_case_bank": "b.jsonl"}))
    assert TrainConfig.from_args(["--config", str(p)]).hard_case_frac == float(frac)


@pytest.mark.unit
@pytest.mark.parametrize("argv", [
    ["--env-backend", "rust", "--hard-case-frac", "-0.1", "--hard-case-bank", "b"],
    ["--env-backend", "rust", "--hard-case-frac", "0.51", "--hard-case-bank", "b"],
    ["--env-backend", "rust", "--hard-case-frac", "nan", "--hard-case-bank", "b"],
    ["--env-backend", "rust", "--hard-case-frac", "0.2"],
    ["--env-backend", "csharp", "--hard-case-frac", "0.2", "--hard-case-bank", "b"],
    ["--hard-case-frac", "0.2", "--hard-case-bank", "b"],
])
def test_config_rejected(argv):
    with pytest.raises(SystemExit):
        TrainConfig.from_args(argv)


@pytest.mark.unit
def test_config_rejects_run_start_probs_with_hard_case(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"env_backend": "rust", "hard_case_frac": 0.2, "hard_case_bank": "b.jsonl", "run_start_probs": [0.5, 0.5, 0.0]}))
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--config", str(p)])


# ---------------------------------------------------------------- 은행

@pytest.mark.integration
def test_bank_matching_header_loads_and_samples(tmp_path):
    p = tmp_path / "b.jsonl"
    H.write_bank(p, header(), [entry("HC0000001"), entry("HC0000002", act=1, floor=22)])
    bank = H.HardCaseBank(p, META)
    rng = np.random.default_rng(0)
    seen, seeds = set(), set()
    for _ in range(50):
        e, reseed = bank.sample(rng)
        assert 1 <= reseed < 2**31 - 1 and type(reseed) is int
        seen.add(e["seed"]); seeds.add(reseed)
    assert seen == {"HC0000001", "HC0000002"} and len(seeds) == 50
    assert not list(tmp_path.glob(".*tmp"))


@pytest.mark.integration
@pytest.mark.parametrize("key,value", [("engine_commit", "f" * 40), ("adapter_source_sha256", "b" * 64), ("game_mode", "dread"),
                                       ("ascension", 9), ("character", "DEFECT"), ("route_summary", False)])
def test_bank_mismatch_refused(tmp_path, key, value):
    p = tmp_path / "b.jsonl"
    H.write_bank(p, header(**{key: value}), [entry()])
    with pytest.raises(H.HardCaseError, match=key):
        H.HardCaseBank(p, META)


@pytest.mark.integration
def test_bank_requires_header(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_text(json.dumps(entry()) + "\n")
    with pytest.raises(H.HardCaseError):
        H.HardCaseBank(p, META)
    p.write_text(json.dumps(header()))           # 개행 없는 헤더 = 쓰는 중
    with pytest.raises(H.HardCaseError):
        H.HardCaseBank(p, META)
    with pytest.raises(FileNotFoundError):
        H.HardCaseBank(tmp_path / "none.jsonl", META)


def _touch(p: Path, text: str, ns: int) -> None:
    p.write_text(text)
    os.utime(p, ns=(ns, ns))


@pytest.mark.integration
def test_bank_hot_reload_partial_lines_and_bad_replacement(tmp_path):
    p = tmp_path / "b.jsonl"
    lines = lambda *es, **h: "".join(json.dumps(x) + "\n" for x in (header(**h), *es))
    log: list[str] = []
    _touch(p, lines(entry("HC0000001")) + '{"seed": "HC00000', 10**18)       # 끝의 미완성 행은 버린다
    bank = H.HardCaseBank(p, META, log=log.append)
    assert len(bank) == 1 and not bank.reload()
    _touch(p, lines(entry("HC0000001"), entry("HC0000002")), 10**18 + 1)
    assert bank.reload() and len(bank) == 2 and not bank.reload()
    _touch(p, lines(), 10**18 + 2)                                          # 제자리에서 다시 쓰는 중(헤더만): 유지
    assert not bank.reload() and len(bank) == 2
    _touch(p, lines(entry("HC0000003"), engine_commit="0" * 40), 10**18 + 3)   # 맞지 않는 은행은 받지 않는다
    assert not bank.reload() and [e["seed"] for e in bank.entries] == ["HC0000001", "HC0000002"]
    assert any("engine_commit" in m for m in log)
    _touch(p, lines(entry("HC0000004")), 10**18 + 4)
    assert bank.reload() and [e["seed"] for e in bank.entries] == ["HC0000004"]
    p.unlink()
    assert not bank.reload() and len(bank) == 1


@pytest.mark.integration
def test_bank_empty_and_cut_flag_warning(tmp_path):
    p = tmp_path / "b.jsonl"
    H.write_bank(p, header(), [])
    log: list[str] = []
    bank = H.HardCaseBank(p, META, cut_flags={"loop_cut": True, "stall_turns": 3}, log=log.append)
    assert bank.sample(np.random.default_rng(0)) is None
    assert any("cut_flags" in m for m in log)


@pytest.mark.integration
@pytest.mark.parametrize("seed", ["W1_0001", "w1abc", "RV1_3", "VAL0000", "CANARY7", "EVAL000"])
def test_bank_refuses_eval_prefix_seeds(tmp_path, seed):
    with pytest.raises(H.HardCaseError):
        H.write_bank(tmp_path / "b.jsonl", header(), [entry(seed)])
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(header()) + "\n" + json.dumps(entry(seed)) + "\n")
    with pytest.raises(H.HardCaseError):
        H.HardCaseBank(p, META)


@pytest.mark.integration
@pytest.mark.parametrize("pool", ["W1", "RV1"])
def test_bank_refuses_fixed_eval_pool_seeds(tmp_path, pool):
    """W1·RV1 풀의 실제 시드는 접두사가 없는 임의 문자열이다."""
    seed = json.loads((REPO / "seeds" / f"{pool}.json").read_text())["seeds"][0]
    with pytest.raises(H.HardCaseError, match="seeds"):
        H.write_bank(tmp_path / "b.jsonl", header(), [entry(seed)])


# ---------------------------------------------------------------- 수집 프로세스 배선

def _frame(decision, *, floor, act=0, extra=None, in_combat=False, done=False, victory=False):
    o = make_obs([card(STRIKE, Zone.DECK), card(DEFEND, Zone.DECK)],
                 [(15, None, None, 0, None), (15, None, None, 1, None)], decision=decision, in_combat=in_combat,
                 n_enemies=1 if in_combat else 0)
    h = o.header.copy()
    h[4], h[5], h[6], h[7], h[8], h[9] = done, victory, act, floor, 50, 70
    if done:
        h[3] = 0
    o.header, o.extra = h, extra
    return o


class _RunEnv:
    """런 하나 = 지도(스냅숏) → 전투 → 지도(스냅숏) → 패배. `runs`번 끝나면 멈춘다. hc_ok: None이면 hard_case 표지를 보내지 않는다."""

    def __init__(self, stop, runs: int, hc_ok=True, hc_mismatch: bool = False):
        self.stop, self.runs, self.hc_ok, self.hc_mismatch = stop, runs, hc_ok, hc_mismatch
        self.resets, self.stage, self.waiting = [], {}, {}
        self.by_seed = {"HC0000001": (0, 9), "HC0000002": (1, 22)}

    @property
    def pending(self):
        return set(self.waiting)

    def send(self, i, req):
        if len(self.resets) == self.runs:
            self.stop.set()
            return
        self.resets.append(req)
        self.stage[i] = 0
        extra = {"snapshot": "{}"}
        act, floor = 0, 10
        if "replay" in req:
            if self.hc_ok is not None:
                extra["hard_case"] = {"ok": self.hc_ok, **({} if self.hc_ok else {"reason": "not_map_choice"})}
            if self.hc_ok and req["seed"] in self.by_seed:
                act, floor = self.by_seed[req["seed"]]
                if self.hc_mismatch:
                    floor += 1
        self.waiting[i] = _frame(DecisionKind.MAP, act=act, floor=floor, extra=extra)

    def send_step(self, i, a):
        self.stage[i] += 1
        k = self.stage[i]
        self.waiting[i] = (_frame(DecisionKind.COMBAT, floor=11, in_combat=True,
                                  extra={"combat": {"room": "Monster", "encounter": "X", "act": 0}}) if k == 1 else
                           _frame(DecisionKind.MAP, floor=11, extra={"snapshot": "{}"}) if k == 2 else
                           _frame(DecisionKind.GAME_OVER, floor=12, done=True))

    def recv_ready(self, timeout=None):
        out, self.waiting = sorted(self.waiting.items()), {}
        return out

    def close(self):
        pass


class _Queue:
    def __init__(self):
        self.items = []

    def put(self, item, timeout=None):
        self.items.append(item)


def _run_actor(tmp_path, monkeypatch, frac: float, *, runs=16, hc_ok=True, hc_mismatch: bool = False):
    cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", envs_per_actor=1, run_fraction=1.0, env_backend="rust",
                      route_summary=True, solver_share=0.0, probe_prob=1.0, run_segment_steps=2, survival_coef=0.1,
                      hard_case_frac=frac, hard_case_bank="bank.jsonl" if frac else "",
                      model=ModelConfig(d=32, layers=1, heads=2, survival_head=True))
    if frac:
        H.write_bank(tmp_path / "bank.jsonl", header(), [entry("HC0000001", act=0), entry("HC0000002", act=1, floor=22)])
    monkeypatch.setattr(H, "engine_hello", lambda rust_bin="": HELLO)
    monkeypatch.setattr(A, "load_weights", lambda *a, **k: (1, -1.0, 0.0))
    added, probed = [], []

    class Pools(A.SnapshotPools):
        def add(self, *a, **k):
            added.append(a)
            return super().add(*a, **k)

        def add_probe(self, *a, **k):
            probed.append(a)
            return super().add_probe(*a, **k)

    monkeypatch.setattr(A, "SnapshotPools", Pools)
    stop = threading.Event()
    env, q = _RunEnv(stop, runs, hc_ok, hc_mismatch=hc_mismatch), _Queue()
    torch.manual_seed(0)
    A._actor_loop(0, cfg, str(tmp_path / "w.pt"), q, stop, env)
    assert all(it[0] == "traj" for it in q.items)
    items = [it[2] for it in q.items]
    return SimpleNamespace(cfg=cfg, reqs=env.resets, items=items, ended=[t for t in items if not t.get("segment")],
                           segments=[t for t in items if t.get("segment")], added=added, probed=probed)


HC_REQ_KEYS = {"replay", "reseed_ooc", "fallback_seed"}
HC_ITEM_KEYS = {"hard_case", "hc_fallback", "hc_mismatch"}


@pytest.mark.integration
def test_actor_frac_zero_adds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(H.HardCaseBank, "for_config", classmethod(lambda *a: pytest.fail("bank opened with frac=0")))
    r = _run_actor(tmp_path, monkeypatch, 0.0, runs=6)
    assert len(r.reqs) == 6 and not any(HC_REQ_KEYS & set(q) for q in r.reqs)
    assert all(q["seed"].startswith("R0_") for q in r.reqs)
    assert r.items and not any((HC_ITEM_KEYS | {"start_act"}) & set(t) for t in r.segments)
    assert not any(HC_ITEM_KEYS & set(t) for t in r.items)
    assert len(r.ended) == 6 and all(t["start_act"] == 0 and t["surv_ragged"] is not None for t in r.ended)
    assert len(r.added) == 6 and len(r.probed) == 12


@pytest.mark.integration
def test_actor_hard_case_runs_are_separated(tmp_path, monkeypatch):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=24)
    hc = [q for q in r.reqs if "replay" in q]
    normal = [q for q in r.reqs if "replay" not in q]
    assert 4 <= len(hc) <= 20 and len(hc) + len(normal) == 24
    by_seed = {"HC0000001": 0, "HC0000002": 1}
    for q in hc:
        assert q["seed"] in by_seed and q["replay"] == [0, 1, 0] and q["fallback_seed"].startswith("R0_")
        assert 1 <= q["reseed_ooc"] < 2**31 - 1 and q["mode"] == "run" and q["snapshots"] is True
    assert not any(HC_REQ_KEYS & set(q) for q in normal)

    done_hc = [t for t in r.ended if t.get("hard_case")]
    done = [t for t in r.ended if not t.get("hard_case")]
    assert len(done_hc) == len(hc) and len(done) == len(normal)
    assert sorted({t["start_act"] for t in done_hc}) == [1, 2] and all(t["start_act"] == 0 for t in done)
    assert all(t["surv_ragged"] is None for t in done_hc) and all(t["surv_ragged"] is not None for t in done)
    assert not any("hc_fallback" in t for t in r.items)
    # 전투 연습 풀에는 정규 런만
    assert len(r.added) == len(normal) and len(r.probed) == 2 * len(normal)
    # 중간 분할 항목도 정규 런(cur "run")과 섞이지 않는다
    seg_keys = [cur_key(t) for t in r.segments]
    assert seg_keys.count("mid") == len(hc) and seg_keys.count("run") == len(normal)
    assert {cur_key(t) for t in done_hc} == {"mid"} and {cur_key(t) for t in done} == {"run"}


@pytest.mark.integration
def test_actor_fallback_counts_as_normal_run(tmp_path, monkeypatch, capsys):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=16, hc_ok=False)
    n_hc = sum("replay" in q for q in r.reqs)
    assert n_hc > 0
    assert not any("hard_case" in t for t in r.items) and sum(bool(t.get("hc_fallback")) for t in r.ended) == n_hc
    assert all(t["start_act"] == 0 and t["surv_ragged"] is not None for t in r.ended)
    assert len(r.added) == 16 and all(cur_key(t) == "run" for t in r.ended)
    assert "hard-case 재생 실패" in capsys.readouterr().out


@pytest.mark.integration
def test_actor_mismatch_counts_as_normal_run(tmp_path, monkeypatch, capsys):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=16, hc_ok=True, hc_mismatch=True)
    n_hc = sum("replay" in q for q in r.reqs)
    assert n_hc > 0
    assert not any("hard_case" in t for t in r.items)
    assert sum(bool(t.get("hc_mismatch")) for t in r.ended) == n_hc
    assert all(t["start_act"] == 0 and t["surv_ragged"] is not None for t in r.ended)
    assert "hard-case 첫 프레임 불일치" in capsys.readouterr().out
    ended = [slim_summary(t) for t in r.ended]
    rec = _record(r.cfg, ended)
    assert rec["hc_mismatch"] == n_hc and rec["hc_n"] == 0


@pytest.mark.integration
def test_actor_reply_without_marker_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(H.HardCaseError, match="hard_case.ok"):
        _run_actor(tmp_path, monkeypatch, 0.5, hc_ok=None)


@pytest.mark.integration
def test_actor_requires_rust_backend(tmp_path, monkeypatch):
    cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", hard_case_frac=0.2, hard_case_bank="b",
                      model=ModelConfig(d=32, layers=1, heads=2))
    monkeypatch.setattr(A, "load_weights", lambda *a, **k: (1, -1.0, 0.0))
    with pytest.raises(ValueError, match="rust"):
        A._actor_loop(0, cfg, "w.pt", _Queue(), threading.Event(), object())


# ---------------------------------------------------------------- 학습 기록

def _record(cfg, ended):
    runs = [t for t in ended if t["mode"] == A.MODE_RUN and not t.get("start_act")]       # train.py와 같은 나눔
    mids = [t for t in ended if t["mode"] == A.MODE_RUN and t.get("start_act")]
    B = SimpleNamespace(intake={}, remote_used=0, n_macro_pending=0, n_group_pending=0, group_c=0.0)
    empty = np.zeros(0, bool)
    zeros = dict.fromkeys(("now", "total_steps", "sps", "dropped", "stale", "long_kept", "n_deferred", "N", "phi_steps", "wp_steps",
                           "wp_rounds", "progress", "t_collect", "t_learn", "t_prep", "t_ppo", "sync_seconds", "publish_seconds",
                           "epochs_done"), 0)
    rec, _ = TS.build_record(
        cfg, **zeros, version=1, ended=ended, B=B, grp_acc={}, combat=[], win_rate=0.5, boss=[], fights={}, runs=runs, mids=mids,
        fresh=empty, macro=empty, forced=empty, card_acc={"cards": [], "ancient": []}, run_items=[], lag_split={}, rank_lag={},
        shaping=lambda: 0.0, phi_buf=[], wp_coef=lambda: 0.0, wp_loss=None, wp_buf=[], label_stats=None, phi_stats={},
        distill_stats={}, ppg_stats={}, cur={}, macro_eff=None, mdiag=None, health=None, fight_end=None, luck=[0, 0, 0, 0, 0],
        trajs=[], bridge=None, timing={}, prep_pipe=None, t_prep_wait=None, stats={})
    return rec


@pytest.mark.unit
def test_record_separates_hard_case_win_rate(tmp_path, monkeypatch):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=24)
    ended = [slim_summary(t) for t in r.ended]          # 비동기 조립 경로에서도 표지가 남는다
    for k, t in enumerate(t for t in ended if t.get("hard_case")):
        t["win"] = k % 2 == 0
    n_hc = sum(bool(t.get("hard_case")) for t in ended)
    rec = _record(r.cfg, ended)
    assert (rec["hc_n"], rec["hc_win"], rec["hc_fallback"], rec["hc_mismatch"]) == (n_hc, (n_hc + 1) // 2, 0, 0)
    assert rec["run_episodes"] == 24 - n_hc and rec["run_win_rate"] == 0.0 and "mid_runs" not in rec
    ended[0] = {**ended[0], "hc_fallback": True}
    assert _record(r.cfg, ended)["hc_fallback"] == 1


@pytest.mark.unit
def test_record_has_no_hard_case_keys_when_off(tmp_path, monkeypatch):
    r = _run_actor(tmp_path, monkeypatch, 0.0, runs=4)
    rec = _record(r.cfg, r.ended)
    assert not [k for k in rec if k.startswith("hc_")] and rec["run_episodes"] == 4


# ---------------------------------------------------------------- scout

@pytest.mark.unit
@pytest.mark.parametrize("prefix,start", [("W1", 0), ("RV1_", 0), ("val", 0), ("CANARY", 0), ("EVAL", 0), ("W", 1_000_000),
                                          ("RV", 1_000_000)])
def test_scout_forbids_eval_seed_prefixes(prefix, start):
    with pytest.raises(H.HardCaseError):
        SCOUT.scout_seeds(prefix, start, 3)


@pytest.mark.integration
def test_scout_cli_rejects_eval_prefix_before_loading(tmp_path):
    with pytest.raises(SystemExit, match="평가 시드"):
        SCOUT.main(["--ckpt", str(tmp_path / "missing.pt"), "--out", str(tmp_path / "b.jsonl"), "--seeds-prefix", "W1"])
    assert not (tmp_path / "b.jsonl").exists()
    assert SCOUT.scout_seeds("HC", 5, 2) == ["HC0000005", "HC0000006"]


@pytest.mark.unit
def test_scout_defaults():
    a = SCOUT.parse_args(["--ckpt", "c", "--out", "o"])
    assert (a.seeds_prefix, a.start_seed, a.num_runs, a.workers, a.envs_per_worker) == ("HC", 0, 5000, 8, 16)
    assert (a.floor_min, a.floor_max, a.max_per_run, a.route_summary, a.game_mode, a.device) == (12, 46, 3, True, "standard", "cpu")


@pytest.mark.unit
def test_scout_select_snapshots():
    c = list(range(25))
    assert SCOUT.select_snapshots(c, 3) == [0, 12, 24] and SCOUT.select_snapshots(c[:2], 3) == [0, 1]
    assert SCOUT.select_snapshots(c, 1) == [12] and SCOUT.select_snapshots([], 3) == []


class _FloorEnv:
    """시드 끝 글자가 W면 승리, S면 막힘, 그 밖에는 패배. 걸음 k의 층은 k, 짝수 걸음은 지도 결정, 40걸음에 끝난다."""

    def __init__(self, fail_at: int | None = None):
        self.k, self.seed, self.waiting, self.polls, self.fail_at = {}, {}, set(), 0, fail_at

    def send(self, i, req):
        self.seed[i], self.k[i] = req["seed"], 0
        self.waiting.add(i)

    def send_step(self, i, a):
        self.k[i] += 1
        self.waiting.add(i)

    def recv_ready(self, timeout):
        self.polls += 1
        if self.polls == self.fail_at:
            raise EngineError("boom")
        out = []
        for i in sorted(self.waiting):
            k, kind = self.k[i], self.seed[i][-1]
            end = k == 40
            out.append((i, SimpleNamespace(
                decision=DecisionKind.MAP if k % 2 == 0 else DecisionKind.COMBAT, floor=k, act=int(k > 17), done=end and kind != "S",
                stuck=end and kind == "S", victory=end and kind == "W", num_actions=0 if end else 2)))
        self.waiting.clear()
        return out

    def close(self):
        pass


def _scout_run(seeds, envs=2, **kw):
    got, made = [], []

    def make_env():
        made.append(_FloorEnv(kw.pop("fail_at", None)))
        return made[-1]
    SCOUT.scout_loop(make_env, lambda obs: [1] * len(obs), seeds, envs, lambda s: {"seed": s}, got.append,
                     floor_min=6, floor_max=30, max_per_run=kw.get("max_per_run", 3), max_steps=1000)
    return got, made


@pytest.mark.integration
def test_scout_saves_only_lost_runs_within_floor_range():
    got, _ = _scout_run(["HC1L", "HC2W", "HC3S", "HC4L", "HC5W"])
    by = {r["seed"]: r for r in got}
    assert len(got) == 5 and by["HC2W"]["win"] and by["HC3S"]["stuck"]
    assert [by[s]["entries"] for s in ("HC2W", "HC3S", "HC5W")] == [[], [], []]
    for s in ("HC1L", "HC4L"):
        es = by[s]["entries"]
        assert [e["floor"] for e in es] == [6, 18, 30] and [e["act"] for e in es] == [0, 1, 1]
        assert all(e["death_floor"] == 40 and e["actions"] == [1] * e["floor"] and e["seed"] == s for e in es)
    assert len(_scout_run(["HC1L"], max_per_run=2)[0][0]["entries"]) == 2


@pytest.mark.integration
def test_scout_restarts_after_engine_failure():
    got, made = _scout_run(["HC1L", "HC2L", "HC3L", "HC4L"], fail_at=3)
    assert len(made) == 2
    assert sorted(r["seed"] for r in got if "error" in r) == ["HC1L", "HC2L"]
    assert sorted(r["seed"] for r in got if "entries" in r) == ["HC3L", "HC4L"]


@pytest.mark.integration
def test_scout_picks_weights():
    full = {"opt": 1, "state": {"w": 1}, "ema": {"w": 2}, "sf_x": {"w": 3}}
    assert SCOUT.pick_weights(full, "auto") == "sf_x"
    assert SCOUT.pick_weights({**full, "sf_x": None}, "auto") == "ema"
    assert SCOUT.pick_weights({"state": {"w": 1}}, "auto") == "auto"
    assert SCOUT.pick_weights({"state": {}, "ema_state": {"w": 1}}, "auto") == "ema_state"
    assert SCOUT.pick_weights(full, "ema") == "ema"
    with pytest.raises(SystemExit):
        SCOUT.pick_weights({"opt": 1, "state": {"w": 1}}, "auto")


# ---------------------------------------------------------------- 실제 fool-envd(있을 때만)

def _envd() -> Path:
    p = os.environ.get("STS2_RUST_BIN")
    if not p or not Path(p).is_file():
        pytest.skip("STS2_RUST_BIN=<fool-envd> 필요")
    return Path(p)


@pytest.mark.e2e
def test_scout_real_engine_bank_replays_and_loads(tmp_path):
    """작은 무작위 망으로 scout를 돌린다. 은행의 행동을 그대로 걸어가면 기록한 층의 지도 결정에 닿고, 학습 설정으로 열린다."""
    from sts2env.rust_collector import RustCollector
    from sts2rl.catalog import Catalog
    from sts2rl.model import PolicyValueNet
    envd = _envd()
    mc = ModelConfig(d=32, layers=1, heads=2, n_zones=19)
    cfg = TrainConfig(character="FOOL", env_backend="rust", route_summary=True, action_dedup=True, loop_cut=True, stall_turns=8,
                      solver_share=0.0, rust_bin=str(envd), run_dir=str(tmp_path), model=mc)
    torch.manual_seed(0)
    torch.save({"config": cfg.to_dict(), "state": PolicyValueNet(mc).state_dict(), "obs_format": 27, "version": 1,
                "vocab_n": Catalog().vocab_size}, tmp_path / "tiny_ema.pt")
    out = tmp_path / "bank.jsonl"
    assert SCOUT.main(["--ckpt", str(tmp_path / "tiny_ema.pt"), "--rust-bin", str(envd), "--out", str(out), "--num-runs", "6",
                       "--workers", "2", "--envs-per-worker", "2", "--floor-min", "1", "--max-per-run", "2"]) == 0
    head, entries = H.read_bank(out)
    assert head["scout"]["runs"] == 6 and head["cut_flags"] == {"loop_cut": True, "stall_turns": 8}
    assert entries and not out.with_name("bank.jsonl.partial").exists()
    cfg.hard_case_frac, cfg.hard_case_bank = 0.5, "bank.jsonl"
    assert len(H.HardCaseBank.for_config(cfg)) == len(entries)
    cfg.envs_per_actor = 1
    env = RustCollector(cfg, subprocess.DEVNULL)
    try:
        for e in entries[:3]:
            env.send(0, {"op": "reset", "mode": "run", "character": "FOOL", "ascension": 10, "seed": e["seed"],
                         "route_summary": True, **head["cut_flags"]})
            (_, o), = env.recv_ready(1)
            for a in e["actions"]:
                env.send_step(0, a)
                (_, o), = env.recv_ready(1)
            assert (o.decision, o.floor, o.act, o.done) == (DecisionKind.MAP, e["floor"], e["act"], False)
        if H.engine_hello(str(envd))["features"].get("hard_case"):       # 재생을 지원하는 빌드: reset 한 번의 계약
            reset = {"op": "reset", "mode": "run", "character": "FOOL", "ascension": 10, "route_summary": True,
                     "snapshots": True, "fallback_seed": "R0_1", "reseed_ooc": 7, **head["cut_flags"]}
            e = entries[-1]
            env.send(0, {**reset, "seed": e["seed"], "replay": e["actions"]})
            (_, o), = env.recv_ready(1)
            assert H.replay_ok(o.extra) and (o.decision, o.floor, o.act) == (DecisionKind.MAP, e["floor"], e["act"])
            env.send(0, {**reset, "seed": e["seed"], "replay": e["actions"] + [10_000]})
            (_, o), = env.recv_ready(1)
            assert not H.replay_ok(o.extra) and o.floor <= 1 and not o.done
    finally:
        env.close()
