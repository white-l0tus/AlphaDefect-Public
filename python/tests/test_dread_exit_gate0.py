"""tools/dread_exit_gate0.py: CRN 통계·판정, 시드 분리, 평가 시드 거부, 실엔진 공포 모드 snapshot + CRN 롤아웃."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import dread_exit_gate0 as g0  # noqa: E402
from sts2env import runtime  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind  # noqa: E402
from sts2rl import hard_case  # noqa: E402

ENVD = os.environ.get("STS2_RUST_BIN") or "/home/bluearan/wt/hardcase_rust/release/fool-envd"
DREAD_CKPT = os.environ.get("STS2_DREAD_CKPT") or "/home/bluearan/v5000_export/ckpt/dread_v6000_ema.pt"


# ---------------------------------------------------------------- 통계·판정·시드

def test_paired_stats():
    s = g0.paired_stats([1.0, 0.5, 0.0, 1.0], [0.0, 0.5, 0.0, 0.0])
    d = np.array([1.0, 0.0, 0.0, 1.0])
    assert s["n"] == 4 and s["mean"] == pytest.approx(0.5)
    assert s["se"] == pytest.approx(d.std(ddof=1) / 2) and s["t"] == pytest.approx(0.5 / s["se"])
    assert g0.paired_stats([1, 1], [0, 0])["t"] == g0.T_CAP and g0.paired_stats([0, 0], [1, 1])["t"] == -g0.T_CAP
    assert g0.paired_stats([1, 1], [1, 1])["t"] == 0.0 and g0.paired_stats([1], [0])["t"] == 0.0
    json.dumps(g0.paired_stats([1, 1], [0, 0]), allow_nan=False)
    with pytest.raises(ValueError):
        g0.paired_stats([], [])


def test_gate0_verdict():
    good = [0.05, 0.07] * 25
    v = g0.gate0_verdict(good)
    assert v["verdict"] == "GO" and v["n_records"] == 50 and v["regression_rate"] == 0.0
    assert v["mean_holdout_gain"] == pytest.approx(0.06) and v["root_level_z"] >= 3
    assert g0.gate0_verdict(good[:49])["verdict"] == "NO-GO"                             # 표본 부족
    assert g0.gate0_verdict([0.02, 0.025] * 30)["verdict"] == "NO-GO"                    # 이득 부족
    assert g0.gate0_verdict([0.1] * 56 + [-0.01] * 4)["verdict"] == "NO-GO"              # 회귀 4/60 > 5%
    assert g0.gate0_verdict([1.0] * 3 + [0.0] * 57)["root_level_z"] < 3                  # 몇 국면에 몰린 이득
    assert g0.gate0_verdict([1.0] * 3 + [0.0] * 57)["verdict"] == "NO-GO"
    empty = g0.gate0_verdict([])
    assert empty["verdict"] == "NO-GO" and empty["n_records"] == 0
    json.dumps(empty, allow_nan=False)


def test_crn_seeds_disjoint_and_deterministic():
    for step in range(50):
        s1, s2, hold = g0.crn_seeds("EXITG00000001", step, 6, 10, 32)
        assert (len(s1), len(s2), len(hold)) == (6, 10, 32)
        every = s1 + s2 + hold
        assert len(set(every)) == 48 and all(0 < x < 2**32 for x in every)
        assert (s1, s2, hold) == g0.crn_seeds("EXITG00000001", step, 6, 10, 32)
    assert g0.crn_seeds("EXITG00000001", 0, 6, 10, 32) != g0.crn_seeds("EXITG00000002", 0, 6, 10, 32)


@pytest.mark.parametrize("prefix", ["W1", "RV1", "val", "CANARY", "EVAL"])
def test_eval_seeds_rejected(prefix, tmp_path):
    with pytest.raises(hard_case.HardCaseError):
        g0.check_prefix(prefix, 0)
    with pytest.raises(SystemExit):      # 체크포인트(없는 파일)를 읽기 전에 멈춘다
        g0.main(["--ckpt", str(tmp_path / "none.pt"), "--out", str(tmp_path / "o"), "--seed-prefix", prefix])
    assert not (tmp_path / "o").exists()


def test_eval_pool_seed_rejected(monkeypatch):
    monkeypatch.setattr(hard_case, "eval_pool_seeds", lambda: frozenset({"POOL0000005"}))
    assert g0.run_seed("POOL", 4) == "POOL0000004"
    with pytest.raises(hard_case.HardCaseError):      # 접두사는 멀쩡해도 이어 붙인 시드가 고정 평가 풀에 있다
        g0.run_seed("POOL", 5)
    with pytest.raises(hard_case.HardCaseError):
        g0.run_seed("W", 1000000)      # 이어 붙여 생기는 W1 접두사


def test_target_rooms():
    rooms = frozenset({"Boss", "Elite"})
    assert g0.is_target_room("Elite", 0, rooms) and not g0.is_target_room("Elite", 1, rooms)
    assert all(g0.is_target_room("Boss", act, rooms) for act in (0, 1, 2))
    assert not g0.is_target_room("Monster", 0, rooms) and not g0.is_target_room(None, 0, rooms)


# ---------------------------------------------------------------- 점수 척도

def _frame(**kw):
    return SimpleNamespace(**{"stuck": False, "done": False, "victory": False, "num_actions": 3, "hp": 20, "max_hp": 80, **kw})


DEATHS = (_frame(done=True), _frame(stuck=True), _frame(num_actions=0), _frame(done=True, victory=True, stuck=True))


def test_resolve_score_head():
    assert g0.resolve_score_head("auto", True, True) == "surv_win"
    assert g0.resolve_score_head("auto", False, True) == "v_pub"
    assert g0.resolve_score_head("v_pub", True, True) == "v_pub"
    assert g0.resolve_score_head("auto", False, False) == g0.resolve_score_head("v_pub", True, False) == "hp_ratio"
    with pytest.raises(SystemExit, match="survival_head"):
        g0.resolve_score_head("surv_win", False, True)
    assert g0.parse_args(["--ckpt", "c", "--out", "o"]).score_head == "auto"


def test_surv_win_scale():
    terminal = g0.terminal_scores("surv_win", {"victory_reward": 2.0, "act3_boss2_reward": 2.0})
    assert terminal == (0.0, 1.0)
    assert all(g0.terminal_score(o, "surv_win", terminal) == 0.0 for o in DEATHS)
    assert g0.terminal_score(_frame(done=True, victory=True), "surv_win", terminal) == 1.0
    assert g0.terminal_score(_frame(), "surv_win", terminal) is None
    logits = np.zeros((5, 4 + 64), np.float32)
    logits[:, :3] = 50.0                        # 다른 마일스톤은 읽지 않는다
    logits[:, g0.SURV_WIN_INDEX] = [-1e4, -2.0, 0.0, 3.0, 1e4]
    p = g0.surv_win_prob(logits)
    assert p.dtype == np.float32 and ((p >= 0.0) & (p <= 1.0)).all() and (np.diff(p) > 0).all()
    assert p[1:4] == pytest.approx(1 / (1 + np.exp([2.0, 0.0, -3.0])))


def test_v_pub_scale():
    terminal = g0.terminal_scores("v_pub", {"victory_reward": 2.0, "act3_boss2_reward": 2.0})
    assert terminal == (-1.0, 4.0) and g0.terminal_scores("v_pub", {}) == (-1.0, 1.0)
    assert all(g0.terminal_score(o, "v_pub", terminal) == -1.0 for o in DEATHS)
    assert g0.terminal_score(_frame(done=True, victory=True), "v_pub", terminal) == 4.0
    assert g0.terminal_score(_frame(), "v_pub", terminal) is None
    assert g0.terminal_score(_frame(done=True), "v_pub", terminal) < -0.5        # 음수 V_pub 생존이 죽음보다 위


def test_rollout_step_cap_scores_as_death():
    o = _frame(in_combat=True, combats_won=0, decision=DecisionKind.COMBAT)
    for head in ("surv_win", "v_pub"):
        cfg = {"score_head": head, "terminal": g0.terminal_scores(head, {}), "max_combat_steps": 1}
        gen = g0.rollout(o, 0, 1, cfg)
        next(gen)
        with pytest.raises(StopIteration) as stop:
            gen.send(o)
        assert stop.value.value[0] == cfg["terminal"][0]


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_surv_win_policy_reads_final_clear_logit(monkeypatch, cuda_graph):
    """surv_win 정책은 --cuda-graph여도 BucketNet 없이 일반 전방의 surv[:, 3]을 값으로 낸다."""
    pytest.importorskip("torch")
    from sts2eval.policy import PolicyRunner
    surv = np.full((2, 68), 9.0, np.float32)
    surv[:, 3] = [0.0, -2.0]

    class Fake:
        def forward(self, obs, kinds, want=()):
            assert want == ("surv",)
            return SimpleNamespace(logits=np.zeros((2, 3)), value=np.array([7.0, -7.0]), extras={"surv": surv})

    monkeypatch.setattr(PolicyRunner, "from_checkpoint", classmethod(lambda cls, *a, **k: Fake()))
    policy = g0.make_policy({"threads": 1, "ckpt": "c", "weights": "auto", "device": "cuda:0", "precision": "fp32_strict",
                             "cuda_graph": cuda_graph, "score_head": "surv_win"})
    assert [v for _, v in policy([None, None])] == pytest.approx([0.5, 1 / (1 + math.exp(2.0))])


# ---------------------------------------------------------------- 감사 흐름(가짜 롤아웃)

def _run_audit(monkeypatch, table, *, score_head="surv_win", thresholds=(0.04, 0.03, 2.2)):
    """table(action, seed) → (score, after_v)로 롤아웃을 바꿔 audit_root를 돌린다."""
    calls = []

    def fake(root, action, reseed, cfg):
        calls.append((action, reseed))
        score, v = table(action, reseed)
        return score, v, 1
        yield

    monkeypatch.setattr(g0, "rollout", fake)
    seeds = g0.crn_seeds("EXITG00000000", 3, 6, 10, 32)
    cfg = {"score_head": score_head, "thresholds": dict(zip(("gain_all_min", "gain_s2_min", "t_all_min"), thresholds))}
    gen = g0.audit_root(None, [5, 1, 2], seeds, cfg)
    with pytest.raises(StopIteration) as stop:
        next(gen)
    return (*stop.value.value, calls, seeds)


def test_audit_root_emits_and_shares_crn_seeds(monkeypatch):
    value = {5: 0.2, 1: 0.5, 2: 0.9}
    res, ok, calls, (s1, s2, hold) = _run_audit(monkeypatch, lambda a, s: (value[a] + (s % 7) * 1e-3, value[a]))
    assert ok and res["a_best"] == 2 and res["a0"] == 5
    assert res["gain_all"] == pytest.approx(0.7) and res["dv_pub"] == pytest.approx(0.7) and res["holdout"]["n"] == 32
    assert [s for a, s in calls if a == 1] == s1                      # 1단계에만 도는 후보
    for a in (5, 2):
        assert [s for x, s in calls if x == a] == s1 + s2 + hold      # 비교하는 두 행동은 같은 시드를 같은 순서로
    assert res["rollouts"] == len(calls) == 3 * 6 + 2 * 10 + 2 * 32


def test_audit_root_filters(monkeypatch):
    res, ok, calls, _ = _run_audit(monkeypatch, lambda a, s: (0.5 if a == 5 else 0.52, 0.5))
    assert not ok and not res["stage2"] and len(calls) == 18           # 1단계 이득 < 0.03
    gain = lambda dv: (lambda a, s: (0.5, 0.5) if a == 5 else (0.6, 0.5 + dv))
    res, ok, calls, _ = _run_audit(monkeypatch, gain(-0.1))
    assert not ok and res["stage2"] and len(calls) == 38              # dv_pub ≤ 0이면 holdout을 돌지 않는다
    assert _run_audit(monkeypatch, gain(-0.1), score_head="hp_ratio")[1]      # 망 값이 없으면 dv_pub 조건 없음
    s1 = set(g0.crn_seeds("EXITG00000000", 3, 6, 10, 32)[0])
    res, ok, _, _ = _run_audit(monkeypatch, lambda a, s: (0.5, 0.5) if a == 5 else (0.6 if s in s1 else 0.5, 0.6))
    assert not ok and res["gain_s2"] == 0.0                           # 1단계에서만 보인 이득


# ---------------------------------------------------------------- 실엔진

def test_fool_envd_snapshot_probe():
    """현재 fool-envd에는 snapshot/restore가 없다. 생기면 사유가 None이 되고 --engine auto가 그것을 쓴다."""
    if not os.access(ENVD, os.X_OK):
        pytest.skip("fool-envd 없음")
    reason = g0.snapshot_support([ENVD, "frames"])
    if reason is None:
        assert g0.resolve_engine("rust", ENVD)["kind"] == "rust"
    else:
        with pytest.raises(SystemExit, match="snapshot"):
            g0.resolve_engine("rust", ENVD)


def _engine():
    try:
        return g0.resolve_engine("auto", ENVD if os.access(ENVD, os.X_OK) else "")
    except (runtime.RuntimeNotFound, SystemExit) as e:
        pytest.skip(f"snapshot 가능한 엔진 없음: {str(e).splitlines()[0]}")


def _scripted(obs):
    """체크포인트 없는 결정적 정책: 카드를 낼 수 있으면 첫 카드, 값은 체력 비율."""
    out = []
    for o in obs:
        logits = np.zeros(o.num_actions, np.float32)
        kinds = o.cand_ints[:o.num_actions, 0]
        logits[kinds == ActionKind.PLAY_CARD] = 0.5
        logits[kinds == ActionKind.DISCARD_POTION] = -5.0
        logits[0] += 0.25
        out.append((logits, o.hp / max(1, o.max_hp)))
    return out


def _cfg(**kw):
    return {"reset": {"op": "reset", "mode": "run", "character": "FOOL", "ascension": 10, "snapshots": True,
                      "route_summary": True, "game_mode": "dread", "loop_cut": True, "stall_turns": 8},
            "rooms": frozenset({"Monster"}), "k_top": 3, "m": (2, 2, 3), "max_p_greedy": 0.99,
            "thresholds": {"gain_all_min": 0.04, "gain_s2_min": 0.03, "t_all_min": 2.2}, "score_head": "surv_win",
            "terminal": (0.0, 1.0),
            "max_combat_steps": 400, "max_run_steps": 40, **kw}


def _play(engine, game_of, tmp_path):
    events = []
    emit = lambda kind, payload: events.append((kind, payload))
    games = iter([game_of(emit)])
    with open(tmp_path / "engine.log", "ab") as log:
        g0.drive(lambda: g0.Engine(engine["cmd"], engine["env"], log), _scripted, lambda: next(games, None), 1, emit)
    return events


def test_engine_dread_crn_rollout_end_to_end(tmp_path):
    """공포 모드 첫 전투: 같은 reseed는 같은 롤아웃, 다른 reseed는 다른 뽑기, 감사 뒤의 본 런은 감사 없는 런과 같다."""
    engine = _engine()
    cfg = _cfg()
    seed = "EXITG00000000"
    seen: dict = {}

    def probe(emit):
        o = yield "env", {**cfg["reset"], "seed": seed}
        while not (o.in_combat and o.decision == DecisionKind.COMBAT):
            logits, _ = yield "net", o
            o = yield "env", {"op": "step", "action": int(np.argmax(logits))}
        root = o
        seen["combat"] = root
        yield "env", {"op": "snapshot", "slot": g0.SLOT}
        cands, p = g0.pick_candidates(root, _scripted([root])[0][0], 3)
        assert len(cands) >= 2 and 0 < p < 1
        seen["a"], seen["b"] = [], []
        for _ in range(2):
            seen["a"].append((yield from g0.rollout(root, cands[0], 11, cfg)))
        for s in range(100, 106):
            seen["b"].append((yield from g0.rollout(root, cands[0], s, cfg)))

        def line(reseed):      # 턴을 넘긴 직후의 프레임(뽑은 손패가 reseed를 따른다)
            end = int(np.flatnonzero(root.cand_ints[:, 0] == ActionKind.END_TURN)[0])
            o = yield "env", {"op": "restore", "slot": g0.SLOT, "reseed": reseed, "first": end, "keep_top": True,
                              "rewards": False}
            return o.tok_ints.tobytes() + o.tok_feats.tobytes()

        seen["hands"] = []
        for s in (11, 11, 12, 13, 14):
            seen["hands"].append((yield from line(s)))
        back = yield "env", {"op": "restore", "slot": g0.SLOT}
        for k in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"):
            np.testing.assert_array_equal(getattr(back, k), getattr(root, k), err_msg=k)

    _play(engine, probe, tmp_path)
    assert seen["a"][0] == seen["a"][1] and seen["a"][0][2] > 1 and 0.0 <= seen["a"][0][0] <= 1.0
    assert len({(s, n) for s, _, n in seen["b"]}) > 1                  # reseed가 실제로 결과를 바꾼다
    assert seen["hands"][0] == seen["hands"][1] and len(set(seen["hands"])) > 1

    plain = _play(engine, lambda emit: g0.audit_game(seed, cfg, lambda: False, emit), tmp_path)
    left = [2]

    def take():
        left[0] -= 1
        return left[0] >= 0

    audited = _play(engine, lambda emit: g0.audit_game(seed, cfg, take, emit), tmp_path)
    roots = [p for k, p in audited if k == "root"]
    assert len(roots) == 2 and all(r["rollouts"] >= 6 for r in roots)
    assert [p for k, p in audited if k == "run"] == [p for k, p in plain if k == "run"]
    assert not any(k == "engine_error" for k, _ in audited + plain)


def test_cli_with_dread_checkpoint(tmp_path):
    """실제 공포 체크포인트로 CLI 전체(spawn 워커, 기록, 요약). 문턱을 낮춰 1단계를 넘은 국면은 모두 방출한다."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    assert g0.main(["--ckpt", DREAD_CKPT, "--out", str(out), "--rooms", "Monster", "--workers", "1", "--envs-per-worker", "2",
                    "--max-roots", "4", "--m1", "2", "--m2", "2", "--m-holdout", "2", "--max-p-greedy", "0.999",
                    "--gain-all-min=-1", "--gain-s2-min=-1", "--t-all-min=-1000000000",
                    *(["--rust-bin", ENVD] if os.access(ENVD, os.X_OK) else [])]) == 0
    s = json.loads((out / "gate0_summary.json").read_text())
    assert s["roots_evaluated"] == 4 and s["engine_errors"] == 0 and s["verdict"] == "NO-GO"
    assert s["config"]["game_mode"] == "dread" and math.isfinite(s["root_level_z"])
    assert (s["score_head"], s["death_score"], s["victory_score"]) == ("surv_win", 0.0, 1.0)      # auto + 생존 헤드
    records = [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines()]
    assert len(records) == s["n_records"]
    for r in records:
        assert not set(r["seeds_stage1"]) & set(r["seeds_stage2"] + r["seeds_holdout"])
        assert not set(r["seeds_stage2"]) & set(r["seeds_holdout"])
        assert r["a_best"] != r["a0"] and r["reset"]["game_mode"] == "dread"
        scores = [x for k in ("scores_stage1", "scores_stage2", "scores_holdout") for v in r[k].values() for x in v]
        assert all(0.0 <= x <= 1.0 for x in [*scores, r["root_value"]])
