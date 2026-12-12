"""sts2eval 절편 3A의 Fast Gate: val1000 명세(W3-1 준비), 이중 평가 대조기(G3-a), run_search 로더 위임(W3-4).

  PYTHONPATH=python pytest -q python/tests/test_sts2eval_w3_3a.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "python" / "tests"), str(ROOT / "tools"), str(ROOT / "tools" / "future")]

import run_search as RS  # noqa: E402
import sts2env.env  # noqa: E402
from sts2eval import CAPS_CSHARP, EpisodeKind, EvalContract, Limits, LoadError, ResetSpec, load_policy  # noqa: E402
from sts2eval import dual_eval as D  # noqa: E402
from sts2eval.driver_rust import adapt_ability_test  # noqa: E402
from sts2eval.spec import SpecError, load_spec, parse_spec  # noqa: E402
from sts2rl import features  # noqa: E402
from test_sts2eval_policy import combat_frame, small_net, write_ckpt  # noqa: E402

# ---------------------------------------------------------------- val1000 명세


@pytest.mark.integration
def test_val1000_spec_parses():
    s = load_spec(D.VAL1000_SPEC)
    pool = json.loads((ROOT / "seeds" / "RV1.json").read_text(encoding="utf-8"))["seeds"]
    assert s.seeds == tuple(pool[700:1700]) and len(set(s.seeds)) == 1000
    assert (s.name, s.backend, s.ascension, s.arms) == ("val1000", "csharp", 10, ("greedy",))
    assert (s.weights, s.precision, s.profile, s.device) == ("state", "fp32_strict", "quiet-cpu", "cpu")
    assert s.hooks == ("card_stats", "ancient_stats", "route")
    again = parse_spec({k: v for k, v in s.as_dict().items() if v is not None})     # run.json에서 다시 읽는 경로
    assert again.seeds == s.seeds and again.fingerprint() == s.fingerprint()


@pytest.mark.integration
def test_val1000_contract_matches_ability_test_reset(tmp_path):
    """계약이 만드는 reset 요청이 ability_test의 next_task와 같아야 한다(체크포인트 config가 절단을 켜 놓아도)."""
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), route_summary=False)
    base = EvalContract.from_checkpoint(torch.load(p, weights_only=False))
    assert base.loop_cut and base.stall_turns == 20
    c = load_spec(D.VAL1000_SPEC).apply(base)
    req = c.reset_request(ResetSpec(EpisodeKind.RUN, seed="S", ascension=10), CAPS_CSHARP)
    assert req == {"mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": "S", "snapshots": True, "route_summary": True}
    assert c.limits == Limits.ability_test_compat()
    assert {k for k, _, _ in c.overrides} == {"route_summary", "loop_cut", "stall_turns", "auto_gold", "limits"}


@pytest.mark.integration
@pytest.mark.parametrize("seeds", [{"file": "pool.json", "count": 4}, {"file": "pool.json", "count": 2, "start": 2},
                                   {"file": "none.json", "count": 1}, {"file": "pool.json", "count": 0},
                                   {"file": "pool.json"}, {"file": "pool.json", "count": 1, "prefix": "X"}])
def test_seed_file_rejects(tmp_path, seeds):
    (tmp_path / "pool.json").write_text(json.dumps({"seeds": ["A", "B", "C"]}))
    raw = {"name": "x", "backend": "csharp", "weights": "state", "seeds": seeds}
    with pytest.raises(SpecError):
        parse_spec(raw, source=str(tmp_path / "s.toml"))


@pytest.mark.unit
def test_seed_file_relative_needs_source(tmp_path):
    (tmp_path / "pool.json").write_text(json.dumps(["A", "B", "C"]))
    raw = {"name": "x", "backend": "csharp", "weights": "state", "seeds": {"file": "pool.json", "count": 2, "start": 1}}
    assert parse_spec(raw, source=str(tmp_path / "s.toml")).seeds == ("B", "C")
    with pytest.raises(SpecError):
        parse_spec(raw)


# ---------------------------------------------------------------- 이중 평가(G3-a)

SEEDS = ("S0", "S1", "S2")


def _ability_row(seed, **kw):
    row = {"asc": 10, "seed": seed, "character": "FOOL", "version": 3400, "win": True, "floor": 49, "act": 2, "stuck": False,
           "pos": [2, 17, 2], "hp_delta": -0.25, "combats": [], "cards": {"_SCREEN": [1, 0, 0, 0, 0, 0]}, "ancient": {}, "route": []}
    return {**row, **kw}


def _new_rec(seed, arm="greedy", **kw):
    row = _ability_row(seed, **kw)
    rec = adapt_ability_test(row, arm=arm)
    rec["hooks"] = {"card_stats": row["cards"], "ancient_stats": row["ancient"], "route": row["route"]}
    return rec


def _ref(rows):
    return [adapt_ability_test(r, arm="greedy") for r in rows]


@pytest.mark.unit
def test_dual_eval_match():
    new = [_new_rec(s) for s in reversed(SEEDS)] + [_new_rec("S0", arm="merged", win=False)]
    r = D.compare(_ref([_ability_row(s) for s in SEEDS]), new, seeds=SEEDS)
    assert r["pass"] and r["n_match"] == r["n_paired"] == 3 and r["match_rate"] == 1.0
    assert r["first_divergence"] is None and r["hook_diff_seeds"] == {"card_stats": 0, "ancient_stats": 0, "route": 0}


@pytest.mark.unit
@pytest.mark.parametrize("field,value", [("win", False), ("floor", 33), ("act", 1), ("stuck", True)])
def test_dual_eval_mismatch_reports_first_seed_in_spec_order(field, value):
    ref = _ref([_ability_row(s) for s in reversed(SEEDS)])
    r = D.compare(ref, [_new_rec("S2", **{field: value}), _new_rec("S1", **{field: value}), _new_rec("S0")], seeds=SEEDS)
    assert not r["pass"] and r["n_match"] == 1 and [d["seed"] for d in r["diverged"]] == ["S1", "S2"]
    assert r["first_divergence"]["seed"] == "S1" and r["first_divergence"]["index"] == 1
    assert list(r["first_divergence"]["diff"]) == [field]
    assert "첫 분기 시드: S1" in D.render(r)


@pytest.mark.unit
def test_dual_eval_hook_difference_is_informational():
    r = D.compare(_ref([_ability_row(s) for s in SEEDS]), [_new_rec("S0", route=[1]), _new_rec("S1"), _new_rec("S2")], seeds=SEEDS)
    assert r["pass"] and r["hook_diff_seeds"]["route"] == 1


@pytest.mark.unit
def test_dual_eval_incomplete_is_rejected():
    r = D.compare(_ref([_ability_row(s) for s in SEEDS[:2]]), [_new_rec(s) for s in SEEDS[1:]], seeds=SEEDS)
    assert not r["pass"] and r["missing_ref"] == ["S2"] and r["missing_new"] == ["S0"] and r["n_paired"] == 1


@pytest.mark.unit
def test_dual_eval_refuses_uncomparable():
    with pytest.raises(D.DualEvalError):        # 같은 시드의 서로 다른 기록
        D.compare(_ref([_ability_row("S0"), _ability_row("S0", floor=3)]), [_new_rec("S0")], seeds=("S0",))
    with pytest.raises(D.DualEvalError):        # 승천 단계 불일치
        D.compare(_ref([_ability_row("S0", asc=9)]), [_new_rec("S0")], seeds=("S0",))


def _write_dirs(tmp_path, new_version=3400, new_kw=None):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    (new / "runs").mkdir(parents=True)
    for k, s in enumerate(SEEDS):       # 샤드가 나뉜 ability_test 출력
        (old / f"runs_s{k}.jsonl").write_text(json.dumps(_ability_row(s)) + "\n")
    (new / "runs" / "w000.jsonl").write_text("".join(json.dumps(_new_rec(s, **(new_kw or {}))) + "\n" for s in SEEDS))
    (new / "manifest.json").write_text(json.dumps({"identity": {"policy": {"version": new_version}}}))
    spec = tmp_path / "s.toml"
    spec.write_text('name = "x"\nbackend = "csharp"\nweights = "state"\nseeds = ["S0", "S1", "S2"]\n')
    return [str(old), str(new), "--spec", str(spec)]


@pytest.mark.integration
def test_dual_eval_cli_exit_codes(tmp_path, capsys):
    out = tmp_path / "r.json"
    (tmp_path / "ok").mkdir()
    (tmp_path / "bad").mkdir()
    (tmp_path / "ver").mkdir()
    assert D.main(_write_dirs(tmp_path / "ok") + ["--json", str(out)]) == 0
    assert json.loads(out.read_text())["versions"] == {"ref": [3400], "new": [3400]}
    assert D.main(_write_dirs(tmp_path / "bad", new_kw={"win": False})) == 2
    assert D.main(_write_dirs(tmp_path / "ver", new_version=3600)) == 1
    assert D.main([str(tmp_path / "nope"), str(tmp_path / "nope")]) == 1
    assert "체크포인트 버전" in capsys.readouterr().err


# ---------------------------------------------------------------- 로더 위임(W3-4)


class _NoEngine:
    def __init__(self, *a, **kw):
        pass

    def close(self):
        pass


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """엔진 프로세스만 가짜로 바꾼 run_search의 실제 적재 경로. 조립 기본값 전역은 되돌린다."""
    monkeypatch.setattr(sts2env.env, "_Process", _NoEngine)
    for g in ("DEDUP", "ATTEND", "XMEM"):
        monkeypatch.setattr(features, g, getattr(features, g))

    def make(ckpt, *extra, ema=False):
        a = RS.parse(["--seeds", "-", "--ckpt", str(ckpt), "--out", str(tmp_path), "--sims", "0", "--device", "cpu", *extra])
        a.ema = ema             # boss_pimc·tree_search의 --ema
        a.k_shard = 0
        return RS.RunTreeRunner(a)
    return make


def _same_state(net, expect):
    got = net.state_dict()
    assert set(got) == set(expect)
    for k in got:
        assert torch.equal(got[k], expect[k].to(got[k].dtype)), k


@pytest.mark.integration
@pytest.mark.parametrize("kind,ema,key", [("infer", False, "state"), ("full", False, "state"),
                                          ("actor", False, "state"), ("actor", True, "ema_state")])
def test_runner_loads_requested_weights(tmp_path, runner, kind, ema, key):
    p = tmp_path / "c.pt"
    blob = write_ckpt(p, small_net(), kind=kind)
    r = runner(p, ema=ema)
    _same_state(r.net, load_policy(p, weights=key).net.state_dict())
    k = next(n for n, v in blob[key].items() if v.is_floating_point() and v.dim() >= 2 and float(v.abs().sum()) > 0)
    assert torch.equal(r.net.state_dict()[k], blob[key][k])
    assert r.version == 1000 and not r.net.training
    r.close()


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["infer", "full"])
def test_runner_ema_has_no_silent_fallback(tmp_path, runner, kind):
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), kind=kind)
    with pytest.raises(LoadError):
        runner(p, ema=True)


@pytest.mark.integration
@pytest.mark.parametrize("extra,dedup", [((), "all"), (("--no-action-dedup",), "off")])
def test_runner_dedup_override_still_forwards(tmp_path, runner, extra, dedup):
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), action_dedup=True, action_dedup_scope="all")
    r = runner(p, *extra)
    assert r.dedup == r.net.action_dedup == dedup
    logits, values = r.ev.forward([combat_frame()], [RS.MODE_RUN])      # W1-7 전방 대조를 지난다
    assert len(logits) == len(values) == 1
    r.close()


@pytest.mark.integration
def test_runner_zeroes_new_vocab_and_prints(tmp_path, runner, monkeypatch):
    from sts2rl.catalog import Catalog
    n = Catalog().vocab_size
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), vocab_n=n - 5)
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    r = runner(p)
    assert f"词表 {n - 5} → {n} 项" in buf.getvalue()
    _same_state(r.net, load_policy(p, weights="state").net.state_dict())
    r.close()
