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

@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
def test_crn_seeds_disjoint_and_deterministic():
    for step in range(50):
        s1, s2, hold = g0.crn_seeds("EXITG00000001", step, 6, 10, 32)
        assert (len(s1), len(s2), len(hold)) == (6, 10, 32)
        every = s1 + s2 + hold
        assert len(set(every)) == 48 and all(0 < x < 2**32 for x in every)
        assert (s1, s2, hold) == g0.crn_seeds("EXITG00000001", step, 6, 10, 32)
    assert g0.crn_seeds("EXITG00000001", 0, 6, 10, 32) != g0.crn_seeds("EXITG00000002", 0, 6, 10, 32)


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["W1", "RV1", "val", "CANARY", "EVAL"])
def test_eval_seeds_rejected(prefix, tmp_path):
    with pytest.raises(hard_case.HardCaseError):
        g0.check_prefix(prefix, 0)
    with pytest.raises(SystemExit):      # 체크포인트(없는 파일)를 읽기 전에 멈춘다
        g0.main(["--ckpt", str(tmp_path / "none.pt"), "--out", str(tmp_path / "o"), "--seed-prefix", prefix])
    assert not (tmp_path / "o").exists()


@pytest.mark.unit
def test_eval_pool_seed_rejected(monkeypatch):
    monkeypatch.setattr(hard_case, "eval_pool_seeds", lambda: frozenset({"POOL0000005"}))
    assert g0.run_seed("POOL", 4) == "POOL0000004"
    with pytest.raises(hard_case.HardCaseError):      # 접두사는 멀쩡해도 이어 붙인 시드가 고정 평가 풀에 있다
        g0.run_seed("POOL", 5)
    with pytest.raises(hard_case.HardCaseError):
        g0.run_seed("W", 1000000)      # 이어 붙여 생기는 W1 접두사


@pytest.mark.unit
def test_target_rooms():
    rooms = frozenset({"Boss", "Elite"})
    assert g0.is_target_room("Elite", 0, rooms) and not g0.is_target_room("Elite", 1, rooms)
    assert all(g0.is_target_room("Boss", act, rooms) for act in (0, 1, 2))
    assert not g0.is_target_room("Monster", 0, rooms) and not g0.is_target_room(None, 0, rooms)


# ---------------------------------------------------------------- 점수 척도

def _frame(**kw):
    return SimpleNamespace(**{"stuck": False, "done": False, "victory": False, "num_actions": 3, "hp": 20, "max_hp": 80, **kw})


DEATHS = (_frame(done=True), _frame(stuck=True), _frame(num_actions=0), _frame(done=True, victory=True, stuck=True))


@pytest.mark.unit
def test_resolve_score_head():
    assert g0.resolve_score_head("auto", True, True) == "surv_win"
    assert g0.resolve_score_head("auto", False, True) == "v_pub"
    assert g0.resolve_score_head("v_pub", True, True) == "v_pub"
    assert g0.resolve_score_head("auto", False, False) == g0.resolve_score_head("v_pub", True, False) == "hp_ratio"
    with pytest.raises(SystemExit, match="survival_head"):
        g0.resolve_score_head("surv_win", False, True)
    assert g0.parse_args(["--ckpt", "c", "--out", "o"]).score_head == "auto"


@pytest.mark.unit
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


@pytest.mark.unit
def test_v_pub_scale():
    terminal = g0.terminal_scores("v_pub", {"victory_reward": 2.0, "act3_boss2_reward": 2.0})
    assert terminal == (-1.0, 4.0) and g0.terminal_scores("v_pub", {}) == (-1.0, 1.0)
    assert all(g0.terminal_score(o, "v_pub", terminal) == -1.0 for o in DEATHS)
    assert g0.terminal_score(_frame(done=True, victory=True), "v_pub", terminal) == 4.0
    assert g0.terminal_score(_frame(), "v_pub", terminal) is None
    assert g0.terminal_score(_frame(done=True), "v_pub", terminal) < -0.5        # 음수 V_pub 생존이 죽음보다 위


@pytest.mark.integration
def test_rollout_step_cap_scores_as_death():
    o = _frame(in_combat=True, combats_won=0, decision=DecisionKind.COMBAT)
    for head in ("surv_win", "v_pub"):
        cfg = {"score_head": head, "terminal": g0.terminal_scores(head, {}), "max_combat_steps": 1}
        gen = g0.rollout(o, 0, 1, cfg)
        next(gen)
        with pytest.raises(StopIteration) as stop:
            gen.send(o)
        assert stop.value.value[0] == cfg["terminal"][0]


@pytest.mark.integration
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


@pytest.mark.integration
def test_audit_root_emits_and_shares_crn_seeds(monkeypatch):
    value = {5: 0.2, 1: 0.5, 2: 0.9}
    res, ok, calls, (s1, s2, hold) = _run_audit(monkeypatch, lambda a, s: (value[a] + (s % 7) * 1e-3, value[a]))
    assert ok and res["a_best"] == 2 and res["a0"] == 5
    assert res["gain_all"] == pytest.approx(0.7) and res["dv_pub"] == pytest.approx(0.7) and res["holdout"]["n"] == 32
    assert [s for a, s in calls if a == 1] == s1                      # 1단계에만 도는 후보
    for a in (5, 2):
        assert [s for x, s in calls if x == a] == s1 + s2 + hold      # 비교하는 두 행동은 같은 시드를 같은 순서로
    assert res["rollouts"] == len(calls) == 3 * 6 + 2 * 10 + 2 * 32


@pytest.mark.integration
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

@pytest.mark.e2e
@pytest.mark.experimental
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


@pytest.mark.e2e
@pytest.mark.experimental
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


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_with_dread_checkpoint(tmp_path):
    """실제 공포 체크포인트로 CLI 전체(spawn 워커, 기록, 요약). 문턱을 낮춰 1단계를 넘은 국면은 모두 방출한다."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    assert g0.main(["--ckpt", DREAD_CKPT, "--protocol", "1", "--out", str(out), "--rooms", "Monster", "--workers", "1", "--envs-per-worker", "2",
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


# ================================================================ 프로토콜 2 (Gate 0 v2) — 설계 7.2절 7·8·10·11과 감사 흐름

import threading  # noqa: E402

from sts2rl import exit_teacher as et  # noqa: E402

SURV_DIM = 4 + 56


def _surv(z=0.0):
    row = np.zeros(SURV_DIM, np.float32)
    row[3] = z
    return row


def _fo(**kw):
    """롤아웃·점수 프레임을 흉내 내는 합성 관측(필요한 속성만)."""
    h = np.zeros(34, np.int32)
    h[g0.HEADER_BOSSES_BEATEN] = kw.pop("beaten", 0)
    z = kw.pop("z", 0.0)
    o = SimpleNamespace(**{"stuck": False, "done": False, "victory": False, "num_actions": 3, "hp": 20, "max_hp": 80, "in_combat": True,
                           "combats_won": 0, "act": 2, "floor": 48, "decision": DecisionKind.COMBAT, "header": h, "extra": None, **kw})
    o.z = z
    return o


def _pump(gen, frames, nets):
    """제너레이터를 직접 구동한다: env 요청에는 frames를 차례로, net 요청에는 (로짓, surv)를 돌려준다. 반환 (반환값, 요청 기록)."""
    log, it = [], iter(frames)
    out = next(gen)
    try:
        while True:
            log.append(out)
            kind, req = out
            if kind == "env":
                out = gen.send(next(it))
            else:
                nets.append(req)
                out = gen.send((np.array([1.0, 0.5, 0.0, -1.0])[:req.num_actions], _surv(req.z)))
    except StopIteration as e:
        return e.value, log


def _cfg2(**kw):
    return {"scorer": g0.Scorer(et.PwinCalibrator.identity()), "max_combat_steps": 3, "max_run_steps": 40, **kw}


JOINT_SCRIPT = [
    _fo(z=1.0),                                                       # restore(first) 직후: 1보스 전투 중
    _fo(num_actions=1),                                               # 단일 후보: 망을 부르지 않는다
    _fo(in_combat=False, combats_won=1, beaten=1, num_actions=4, z=2.0),          # 1보스 종료 프레임(score_b1_frame)
    _fo(in_combat=False, combats_won=1, beaten=1, num_actions=1),
    _fo(combats_won=1, beaten=1, num_actions=3, z=0.0),               # 2보스 전투
    _fo(done=True, victory=True, num_actions=0),                      # 런 승리
]


def _sig(x):
    return 1 / (1 + math.exp(-x))


# ---- 7. joint 롤아웃

@pytest.mark.integration
def test_joint_rollout_runs_through_second_boss():
    nets: list = []
    root = _fo(combats_won=0)
    roll, log = _pump(g0.rollout2(root, 1, 77, _cfg2(), "joint"), list(JOINT_SCRIPT), nets)
    assert roll.score == 1.0 and not roll.capped and roll.steps == len(JOINT_SCRIPT)           # 1보스 종료를 지나 런 승리까지
    assert roll.b1 == pytest.approx(_sig(2.0)) and roll.after == pytest.approx(_sig(1.0))        # score_b1_frame, 첫 수 직후 p_cal
    assert len(nets) == 3                                                                       # 단일 후보 프레임 2개는 건너뜀(첫 프레임·b1 프레임·2보스 프레임)
    req = log[0][1]
    assert req == {"op": "restore", "slot": g0.SLOT, "reseed": 77, "keep_top": True, "rewards": True, "first": 1}
    assert all(r.get("rewards") is True for k, r in log if k == "env" and r["op"] == "restore")


@pytest.mark.integration
def test_joint_rollout_death_and_stuck_score_zero():
    for end in (_fo(done=True, victory=False, num_actions=0), _fo(stuck=True), _fo(num_actions=0)):
        script = [*JOINT_SCRIPT[:4], end]
        roll, _ = _pump(g0.rollout2(_fo(), 0, 5, _cfg2(), "joint"), script, [])
        assert roll.score == 0.0 and roll.b1 == pytest.approx(_sig(2.0))                        # 1보스는 넘겼어도 2보스에서 죽으면 0


@pytest.mark.integration
def test_joint_rollout_step_cap_counts_as_stuck():
    forever = (_fo(num_actions=2) for _ in range(500))
    roll, _ = _pump(g0.rollout2(_fo(), 0, 5, _cfg2(max_combat_steps=3), "joint"), forever, [])
    assert roll.capped and roll.score == 0.0 and roll.steps == 2 * 3 + 64                       # joint 상한: 2 × max_combat_steps + 64
    roll, _ = _pump(g0.rollout2(_fo(), 0, 5, _cfg2(max_combat_steps=3), "combat"), (_fo(num_actions=2) for _ in range(500)), [])
    assert roll.capped and roll.steps == 3
    roll, _ = _pump(g0.rollout2(_fo(), 0, 5, _cfg2(max_run_steps=17), "run"), (_fo(num_actions=2) for _ in range(500)), [])
    assert roll.capped and roll.steps == 17


@pytest.mark.integration
def test_combat_mode_stops_at_first_boss_and_scores_by_pcal():
    nets: list = []
    roll, _ = _pump(g0.rollout2(_fo(), 1, 7, _cfg2(), "combat"), list(JOINT_SCRIPT), nets)
    assert roll.score == pytest.approx(_sig(2.0)) and roll.steps == 3 and roll.b1 is None       # --joint-double-boss off와 같은 동작
    assert g0.stratum_mode("A3B1", {"joint_double_boss": True}) == "joint" and g0.stratum_mode("A3B1", {"joint_double_boss": False}) == "combat"
    assert g0.stratum_mode("A3B2", {"joint_double_boss": True}) == "combat" and g0.stratum_mode("A1E", {"joint_double_boss": True}) == "combat"
    assert g0.score_scale("A3B1", "joint") == "terminal" and g0.score_scale("A3B2", "combat") == "terminal" and g0.score_scale("A1E", "combat") == "p_cal"


@pytest.mark.integration
def test_rollout_first_move_ends_combat_gives_after_equal_score():
    roll, _ = _pump(g0.rollout2(_fo(), 0, 1, _cfg2(), "combat"), [_fo(in_combat=False, combats_won=1, num_actions=2, z=-1.0)], [])
    assert roll.score == roll.after == pytest.approx(_sig(-1.0)) and roll.steps == 1
    roll, _ = _pump(g0.rollout2(_fo(), 0, 1, _cfg2(), "combat"), [_fo(done=True, num_actions=0)], [])
    assert roll.score == roll.after == 0.0


@pytest.mark.unit
def test_scorer_uses_act_bucket_and_bosses_beaten():
    cal = et.PwinCalibrator({"act1": (1.0, -1.0, 9), "act2": (1.0, -2.0, 9), "act3_pre": (1.0, -3.0, 9), "act3_post_b1": (1.0, -4.0, 9)},
                            (1.0, 0.0, 0))
    sc = g0.Scorer(cal)
    row = _surv(0.0)
    assert sc.p_cal(_fo(act=0), row) == pytest.approx(_sig(-1.0)) and sc.p_cal(_fo(act=1), row) == pytest.approx(_sig(-2.0))
    assert sc.p_cal(_fo(act=2, beaten=0), row) == pytest.approx(_sig(-3.0)) and sc.p_cal(_fo(act=2, beaten=1), row) == pytest.approx(_sig(-4.0))
    assert 0.0 < sc.p_die(_fo(floor=10), row) < 0.05


# ---- 6(나머지). 감사 흐름(가짜 롤아웃): 가지치기·m3·보류 범위

def _audit(monkeypatch, table, stratum="A1E", *, scope="stage2_loose", mode="combat"):
    """table(action, seed) → (score, after_pcal)로 rollout2를 바꿔 audit_root2를 돌린다."""
    calls = []

    def fake(root, action, reseed, cfg, mode_):
        calls.append((action, reseed))
        score, after = table(action, reseed)
        return g0.Roll(score, after, 1, None, False)
        yield

    monkeypatch.setattr(g0, "rollout2", fake)
    scfg = et.STRATUM_CFG[stratum]
    seeds = et.crn_seeds5("EXITG0V200000000", 3, scfg.m1, scfg.m2, scfg.m3, scfg.m_holdout, 32)
    gen = g0.audit_root2(None, [5, 1, 2, 3], seeds, {"holdout_scope": scope}, scfg, mode)
    with pytest.raises(StopIteration) as stop:
        next(gen)
    return (*stop.value.value, calls, seeds, scfg)


@pytest.mark.integration
def test_audit_all_candidates_pruned_ends_root(monkeypatch):
    res, ok, calls, seeds, scfg = _audit(monkeypatch, lambda a, s: (0.9, 0.9) if a == 5 else (0.5, 0.5))    # 비탐욕 전부 −0.4
    assert not ok and res["a_best"] is None and not res["stage2"] and res["pruned"] == [1, 2, 3]
    assert len(calls) == 4 * scfg.m1a                                                                  # m1a × 후보 4개에서 끝
    assert [s for a, s in calls if a == 5] == seeds["m1"][:scfg.m1a]


@pytest.mark.integration
def test_audit_pruned_candidates_skip_m1b(monkeypatch):
    val = {5: 0.5, 1: 0.2, 2: 0.6, 3: 0.52}       # 1번은 −0.3로 m1a 뒤 가지치기
    res, ok, calls, seeds, scfg = _audit(monkeypatch, lambda a, s: (val[a], val[a]))
    assert res["pruned"] == [1]
    assert [s for a, s in calls if a == 1] == seeds["m1"][:scfg.m1a]                                  # 가지치기된 후보는 m1a에서 끝
    for a in (5, 2, 3):
        assert [s for x, s in calls if x == a][:scfg.m1] == seeds["m1"]
    assert res["a_best"] == 2 and res["gain_s1"] == pytest.approx(0.1)


@pytest.mark.integration
def test_audit_emits_with_stratum_thresholds_and_loose_holdout(monkeypatch):
    val = {5: 0.4, 1: 0.45, 2: 0.6, 3: 0.4}
    res, ok, calls, seeds, scfg = _audit(monkeypatch, lambda a, s: (val[a] + (s % 5) * 1e-4, val[a]))
    assert ok and res["a_best"] == 2 and res["stage2"] and not res["stage3"] and res["holdout"]["n"] == 32
    assert res["dv_cal"] == pytest.approx(0.2) and res["gain_all"] == pytest.approx(0.2, abs=1e-3) and res["emitted_ok"]
    for a in (5, 2):
        assert [s for x, s in calls if x == a] == seeds["m1"] + seeds["m2"] + seeds["holdout"]       # 비교하는 두 행동은 같은 시드·같은 순서
    assert res["rollouts"] == len(calls) and res["p0"] == pytest.approx(0.4, abs=1e-3) and res["p_best"] == pytest.approx(0.6, abs=1e-3)
    assert set(res["scores_stage1"]) == {"5", "1", "2", "3"} and "scores_stage3" not in res
    # 통과하지 못했지만 gain_all ≥ 0.010이면 보류만 재측정한다(stage2_loose), emitted 범위면 재측정하지 않는다
    weak = {5: 0.5, 1: 0.2, 2: 0.53, 3: 0.2}
    res, ok, _, _, _ = _audit(monkeypatch, lambda a, s: (weak[a], weak[a] + 0.01))
    assert not ok and res["stage2"] and "holdout" in res and res["gain_all"] == pytest.approx(0.03)
    res, ok, _, _, _ = _audit(monkeypatch, lambda a, s: (weak[a], weak[a] + 0.01), scope="emitted")
    assert not ok and "holdout" not in res
    res, ok, _, _, _ = _audit(monkeypatch, lambda a, s: (0.5, 0.5) if a == 5 else (0.505, 0.5))
    assert not ok and not res["stage2"] and res["gain_s1"] < 0.02                                    # gain_s1 문턱 미달: 2단계 없음


@pytest.mark.unit
def test_audit_dv_cal_must_be_positive(monkeypatch):
    val = {5: 0.4, 1: 0.5, 2: 0.6, 3: 0.4}
    res, ok, _, _, _ = _audit(monkeypatch, lambda a, s: (val[a], 0.5 if a != 2 else 0.45))        # 첫 수 직후 p_cal이 내려간다
    assert not ok and res["dv_cal"] < 0 and "holdout" in res                                        # 이득은 크니 loose 보류는 잰다


def _stage3_table(seeds, g_s1, g_s2, g_s3):
    s1, s2, s3 = seeds["m1"], seeds["m2"], seeds["m3"]
    gain = {**dict(zip(s1, g_s1)), **dict(zip(s2, g_s2)), **dict(zip(s3, g_s3))}

    def table(a, s):
        if a == 5:
            return 0.4, 0.4
        if a == 2:
            return 0.4 + gain.get(s, 0.1), 0.45
        return 0.38, 0.4
    return table


@pytest.mark.integration
def test_stage3_runs_once_on_border_and_judges_on_all_seeds(monkeypatch):
    """gain_all은 문턱을 넘고 1.0 ≤ t_all < 2.0이면 m3 세계를 더해 전체로 다시 판정한다(1회 한정)."""
    scfg = et.STRATUM_CFG["A1E"]
    seeds = et.crn_seeds5("EXITG0V200000000", 3, scfg.m1, scfg.m2, scfg.m3, scfg.m_holdout, 32)
    g1, g2 = [0.2] * 4, [0.3, -0.2] * 4                                    # 2단계 뒤: 평균 0.1, t = 1.54(경계)
    res, ok, calls, _, _ = _audit(monkeypatch, _stage3_table(seeds, g1, g2, [0.1] * 12))
    assert res["stage3"] and ok and res["seeds_stage3"] == seeds["m3"] and len(res["scores_stage3"]["2"]) == 12
    assert res["t_all"] == pytest.approx(3.13, abs=0.02) and res["gain_all"] == pytest.approx(0.1)          # 24세계 전체로 재판정
    assert [s for a, s in calls if a == 2 and s in set(seeds["m3"])] == seeds["m3"] and [s for a, s in calls if a == 5 and s in set(seeds["m3"])] == seeds["m3"]
    assert res["gain_s2"] == pytest.approx(0.08)                          # 선별에 안 쓴 시드(2단계 + 3단계)의 이득
    assert len(res["scores_stage2"]["2"]) == 8 and res["rollouts"] == len(calls)
    # 3단계 뒤에도 못 넘으면 탈락하고 더 연장하지 않는다
    res, ok, calls, _, _ = _audit(monkeypatch, _stage3_table(seeds, g1, g2, [0.0] * 12))
    assert res["stage3"] and not ok and res["t_all"] < 2.0
    assert len([1 for a, s in calls if s in set(seeds["m3"])]) == 2 * 12
    # t_all < 1.0이면 확장하지 않는다
    res, ok, calls, _, _ = _audit(monkeypatch, _stage3_table(seeds, g1, [0.5, -0.5] * 4, [0.1] * 12))
    assert not res["stage3"] and not ok and res["t_all"] < 1.0 and not [1 for a, s in calls if s in set(seeds["m3"])]
    # 처음부터 통과하면 확장하지 않는다
    res, ok, calls, _, _ = _audit(monkeypatch, _stage3_table(seeds, g1, [0.2] * 8, [0.1] * 12))
    assert ok and not res["stage3"] and "scores_stage3" not in res


@pytest.mark.integration
def test_binary_scale_joint_audit_uses_stratum_thresholds(monkeypatch):
    """A3B2(이진 점수, 18세계 = m1 6 + m2 12): 순 뒤집힘 3개 통과, 2개는 3단계(m3)로 넘어간다."""
    def table(flips):
        def f(a, s):
            return (1.0 if (a == 2 and s in flips) else 0.0), 0.5 + (0.01 if a == 2 else 0.0)
        return f
    scfg = et.STRATUM_CFG["A3B2"]
    seeds = et.crn_seeds5("EXITG0V200000000", 3, scfg.m1, scfg.m2, scfg.m3, scfg.m_holdout, 32)
    three = {seeds["m1"][0], seeds["m2"][0], seeds["m2"][1]}
    res, ok, _, _, _ = _audit(monkeypatch, table(three), "A3B2")
    assert ok and not res["stage3"] and res["t_all"] == pytest.approx(1.84, abs=0.01) and res["gain_all"] == pytest.approx(1 / 6)
    two = {seeds["m1"][0], seeds["m2"][0]}
    res, ok, _, _, _ = _audit(monkeypatch, table(two), "A3B2")
    assert not ok and res["stage3"] and res["gain_all"] < 0.1               # 2개(t = 1.46)는 경계라 m3 16세계를 더하고, 더 뒤집힘이 없어 탈락


# ---- 8. 정지 규칙

class FakeEngine:
    def __init__(self):
        self.o = _fo(done=False)

    def send(self, req):
        self.req = req

    def reply(self, req):
        return self.o

    def close(self):
        pass


def _shared():
    return {"lock": threading.Lock(), **{k: SimpleNamespace(value=0) for k in ("started", "completed", "roots", "truncated", "rec_A1", "rec_A2", "rec_A3")}}


def _drive_fake(ctl, n_envs=4, roots_per_run=2, group_of=None):
    """가짜 게임 제너레이터를 drive로 돌린다. 각 게임은 env 요청 몇 번 + 감사(add_root/add_record) + run 이벤트."""
    log = []

    def emit(kind, payload):
        if kind == "run":
            ctl.finish_run()
        log.append((kind, payload))

    def game(k):
        yield "env", {"op": "reset"}
        for _ in range(3):
            yield "env", {"op": "step", "action": 0}
            if ctl.audits_open():
                ctl.add_root()
        grp = group_of(k) if group_of else None
        if grp and ctl.audits_open():
            ctl.add_record(grp)
        emit("run", {"seed": f"S{k}", "floor": 3, "act": 0, "win": False, "stuck": False, "truncated": False})

    def next_game():
        k = ctl.start_run()
        return None if k is None else game(k)

    g0.drive(FakeEngine, lambda obs: [None] * len(obs), next_game, n_envs, emit)
    return log


@pytest.mark.unit
def test_stop_rule_max_runs_and_completion():
    s = _shared()
    ctl = g0.RunControl(s, min_runs=3, max_runs=11, quotas={"A1": 1, "A2": 1, "A3": 1}, abort_roots=10 ** 9)
    log = _drive_fake(ctl)
    assert s["started"].value == s["completed"].value == 11 == len([1 for k, _ in log if k == "run"])     # 정원 미충족: max_runs까지, 시작 = 완료
    assert not s["truncated"].value


@pytest.mark.unit
def test_stop_rule_quota_met_stops_new_runs_after_min_runs():
    s = _shared()
    ctl = g0.RunControl(s, min_runs=8, max_runs=100, quotas={"A1": 1, "A2": 1, "A3": 1}, abort_roots=10 ** 9)
    log = _drive_fake(ctl, n_envs=4, group_of=lambda k: ("A1", "A2", "A3")[k % 3])
    done = len([1 for k, _ in log if k == "run"])
    assert s["started"].value == s["completed"].value == done and 8 <= done <= 8 + 3                       # min_runs 도달 뒤 새 런을 시작하지 않고, 진행 중 런은 완주
    assert min(s["rec_A1"].value, s["rec_A2"].value, s["rec_A3"].value) >= 1


@pytest.mark.unit
def test_stop_rule_min_runs_not_reached_keeps_starting_even_if_quota_met():
    s = _shared()
    s["rec_A1"].value = s["rec_A2"].value = s["rec_A3"].value = 99
    ctl = g0.RunControl(s, min_runs=6, max_runs=100, quotas={"A1": 1, "A2": 1, "A3": 1}, abort_roots=10 ** 9)
    _drive_fake(ctl, n_envs=1)
    assert s["started"].value == s["completed"].value == 6
    s2 = _shared()
    s2["rec_A1"].value = s2["rec_A2"].value = 99
    ctl2 = g0.RunControl(s2, min_runs=2, max_runs=9, quotas={"A1": 1, "A2": 1, "A3": 1}, abort_roots=10 ** 9)     # A3 정원 미달: max_runs까지
    _drive_fake(ctl2, n_envs=1)
    assert s2["started"].value == s2["completed"].value == 9


@pytest.mark.integration
def test_abort_roots_truncates_but_completes_runs_and_marks_invalid():
    s = _shared()
    ctl = g0.RunControl(s, min_runs=1, max_runs=5, quotas={"A1": 99, "A2": 99, "A3": 99}, abort_roots=7)
    log = _drive_fake(ctl, n_envs=2)
    assert s["truncated"].value == 1 and not ctl.audits_open() and s["roots"].value == 7                   # 차단기 뒤에는 감사가 열리지 않는다
    assert s["started"].value == s["completed"].value == 5                                                  # 그래도 시작한 런은 전부 완주
    counts = g0.new_counts()
    for kind, p in log:
        g0.tally(counts, kind, p)
    v = g0.validity(counts, truncated=bool(s["truncated"].value), calib_ok=True, engine_kind="csharp", rust_gates=None,
                    started=s["started"].value, completed=s["completed"].value)
    assert not v["ok"] and "truncated" in v["reasons"][0]


@pytest.mark.unit
def test_validity_rules():
    c = g0.new_counts()
    c.update(roots=1000, rollouts=100000)
    ok = dict(truncated=False, calib_ok=True, engine_kind="csharp", rust_gates=None, started=400, completed=400)
    assert g0.validity(c, **ok)["ok"]
    assert not g0.validity(c, **{**ok, "completed": 399})["ok"]
    assert not g0.validity(c, **{**ok, "calib_ok": False})["ok"]
    assert not g0.validity({**c, "engine_errors": 6}, **ok)["ok"] and g0.validity({**c, "engine_errors": 5}, **ok)["ok"]          # 0.5%
    assert not g0.validity({**c, "capped": 1001}, **ok)["ok"] and g0.validity({**c, "capped": 1000}, **ok)["ok"]                  # 1%
    rust = {**ok, "engine_kind": "rust"}
    assert not g0.validity(c, **rust)["ok"] and not g0.validity(c, **rust, ) ["ok"]
    assert g0.validity(c, **{**rust, "rust_gates": {g: True for g in g0.RUST_GATES}})["ok"]
    assert not g0.validity(c, **{**rust, "rust_gates": {**{g: True for g in g0.RUST_GATES}, "R3": False}})["ok"]
    assert g0.validity({**c, "truncated_runs": 1}, **ok)["ok"] is False


@pytest.mark.unit
def test_tally_counts_triggers_and_strata():
    c = g0.new_counts()
    g0.tally(c, "fight", {"stratum": "A1E", "filter_pass": True, "sampled": True, "audited": True})
    g0.tally(c, "fight", {"stratum": "A1E", "filter_pass": False, "sampled": True, "audited": False})
    g0.tally(c, "root", {"stratum": "A1E", "triggers": ["T1", "T3"], "stage2": True, "stage3": False, "emitted": True, "rollouts": 40, "capped": 0})
    g0.tally(c, "root", {"stratum": "A1E", "triggers": ["T1"], "stage2": False, "stage3": False, "emitted": False, "rollouts": 8, "capped": 1})
    assert c["fights"] == 2 and c["fights_filter_pass"] == 1 and c["fights_audited"] == 1 and c["roots"] == 2 and c["rollouts"] == 48
    assert c["by_trigger"]["T1"] == {"roots": 2, "stage2": 1, "emitted": 1} and c["by_trigger"]["T3"] == {"roots": 1, "stage2": 1, "emitted": 1}
    assert c["by_stratum"]["A1E"]["emitted"] == 1 and c["by_stratum"]["A1E"]["fights"] == 2
    json.dumps(c, allow_nan=False)


@pytest.mark.unit
def test_summarize_end_to_end_with_synthetic_records():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(300):
        grp = ("A1", "A2", "A3")[i % 3]
        recs.append({"run_id": f"r{i % 130}", "combat_id": f"r{i % 130}:{i}", "group": grp, "gain_all": 0.08,
                     "holdout": {"mean": float(0.06 + rng.normal(0, 0.02)), "t": 3.0}})
    truth = [{"run": f"r{i}", "mismatch": False, "truth_gain": 0.05 + 0.002 * (i % 7), "holdout_gain": 0.05 + 0.003 * (i % 7)} for i in range(60)]
    counts = g0.new_counts()
    counts.update(roots=900, rollouts=90000, fights=2000, fights_filter_pass=1000)
    ok = {"ok": True, "reasons": []}
    s = g0.summarize(recs, counts, truth=truth, elapsed_s=3600.0, n_gpus=1, gpu_share=1.0, validity_=ok, n_boot=500)
    assert s["Y"] == pytest.approx(300.0) and s["verdict"] in ("GO_THROTTLED_ONLINE", "NO-GO")
    if s["verdict"] == "GO_THROTTLED_ONLINE":
        assert s["decision"]["checks"]["Q7"] and s["decision"]["active_groups"] == ["A1", "A2", "A3"]
    s2 = g0.summarize(recs, counts, truth=truth, elapsed_s=3600.0, n_gpus=1, gpu_share=2.0, validity_=ok, n_boot=500)
    assert s2["Y"] == pytest.approx(600.0) and s2["verdict"] in ("GO_ONLINE", "NO-GO")
    bad = g0.summarize(recs, counts, truth=truth, elapsed_s=3600.0, n_gpus=1, gpu_share=2.0, validity_={"ok": False, "reasons": ["x"]}, n_boot=500)
    assert bad["verdict"] == "INVALID"
    json.dumps(s, allow_nan=False)
    assert s["records_by_group"] == {"A1": 100, "A2": 100, "A3": 100} and s["rollouts_per_record"] == pytest.approx(300.0)


# ---- 10. 시드

@pytest.mark.unit
def test_crn_seeds5_exposed_and_v1_unchanged():
    s = g0.crn_seeds("EXITG00000001", 5, 6, 10, 32)
    assert len(s) == 3                                                                      # v1 3구간은 그대로
    five = et.crn_seeds5("EXITG0V200000001", 5, 4, 8, 12, 32, 32)
    assert set(five) == {"m1", "m2", "m3", "holdout", "truth"} and len({x for v in five.values() for x in v}) == 88


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["W1", "RV1", "val", "CANARY", "EVAL"])
def test_eval_seeds_rejected_protocol2(prefix, tmp_path):
    with pytest.raises(SystemExit):
        g0.main(["--ckpt", str(tmp_path / "none.pt"), "--out", str(tmp_path / "o"), "--seed-prefix", prefix])
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit):
        g0.main(["--ckpt", str(tmp_path / "none.pt"), "--out", str(tmp_path / "o"), "--protocol", "2", "--start-seed", "-1"])
    g0.check_prefix(g0.V2_PREFIX, 0)
    g0.check_prefix(g0.CAL_PREFIX, 0)


@pytest.mark.unit
def test_parse_args_protocol_split():
    a = g0.parse_args(["--ckpt", "c", "--out", "o"])
    assert (a.protocol, a.seed_prefix, a.min_runs, a.max_runs, a.joint_double_boss, a.holdout_scope) == (2, "EXITG0V2", 400, 1200, "on", "stage2_loose")
    assert a.abort_roots == 2_000_000 and (a.quota_a1, a.quota_a2, a.quota_a3) == (40, 25, 40) and a.rooms == frozenset({"Boss", "Elite"})
    assert a.calib_runs == 1000 and a.truth_n == 60 and a.m_truth == 32 and a.danger_p == 0.04 and a.calib_prefix == "EXITCAL"
    b = g0.parse_args(["--ckpt", "c", "--out", "o", "--protocol", "1"])
    assert (b.seed_prefix, b.max_runs, b.target_records, b.max_roots, b.m1, b.m2, b.m_holdout) == ("EXITG0", 100000, 200, 4000, 6, 10, 32)
    for bad in (["--max-roots", "5"], ["--m1", "3"], ["--target-records", "9"], ["--gain-all-min", "0.1"]):
        with pytest.raises(SystemExit):
            g0.parse_args(["--ckpt", "c", "--out", "o", *bad])
    with pytest.raises(SystemExit):
        g0.parse_args(["--ckpt", "c", "--out", "o", "--min-runs", "50", "--max-runs", "10"])
    with pytest.raises(SystemExit):
        g0.parse_args(["--ckpt", "c", "--out", "o", "--gpu-share", "0"])


@pytest.mark.unit
def test_truth_tasks_pick_a1_a2_only():
    recs = [{"run_id": f"r{i}", "step": i, "group": ("A1", "A2", "A3")[i % 3], "stratum": ("A1E", "A2B", "A3B2")[i % 3], "reset": {"op": "reset"},
             "actions": [0, 1], "obs": {"header": [1, 2]}, "a0": 0, "a_best": 1, "combat_id": f"r{i}:3", "holdout": {"mean": 0.05}} for i in range(90)]
    tasks = g0.truth_tasks(recs, 10, 32)
    assert len(tasks) == 10 and {t["stratum"] for t in tasks} <= {"A1E", "A2B"} and all(len(t["seeds"]) == 32 for t in tasks)
    assert [t["run_id"] for t in g0.truth_tasks(recs, 10, 32)] == [t["run_id"] for t in tasks]             # 결정적
    assert len(g0.truth_tasks(recs[:6], 10, 32)) == 4                                                       # 부족하면 전부(A1·A2만 4건)
    five = et.crn_seeds5(recs[0]["run_id"], 0, 4, 8, 12, 32, 32)
    assert g0.truth_tasks(recs[:1], 10, 32)[0]["seeds"] == five["truth"]                                    # 감사 때와 같은 truth 구간


# ---- 정책(surv)

@pytest.mark.integration
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_make_policy2_returns_surv_rows(monkeypatch, cuda_graph):
    """CPU에서는 --cuda-graph여도 eager 전방의 surv를 낸다(CUDA에서만 BucketNet)."""
    pytest.importorskip("torch")
    from sts2eval.policy import PolicyRunner
    surv = np.arange(2 * SURV_DIM, dtype=np.float32).reshape(2, SURV_DIM)

    class Fake:
        def forward(self, obs, kinds, want=()):
            assert want == ("surv",)
            return SimpleNamespace(logits=np.zeros((2, 3)), extras={"surv": surv})

    monkeypatch.setattr(PolicyRunner, "from_checkpoint", classmethod(lambda cls, *a, **k: Fake()))
    policy = g0.make_policy2({"threads": 1, "ckpt": "c", "weights": "auto", "device": "cpu", "precision": "fp32_strict", "cuda_graph": cuda_graph})
    out = policy([None, None])
    assert len(out) == 2 and all(row.shape == (SURV_DIM,) for _, row in out) and out[1][1][3] == surv[1, 3]


# ---- 11. 실엔진(Rust 단일 게임 바이너리 또는 C#)

def _adapter_cmd(kind):
    try:
        return g0.resolve_engine2(kind, os.environ.get("STS2_RUST_ADAPTER", ""))
    except (runtime.RuntimeNotFound, SystemExit) as e:
        pytest.skip(f"{kind} 엔진 없음/snapshot 불가: {str(e).splitlines()[0]}")


def _scripted2(obs):
    out = []
    for logits, hp_ratio in _scripted(obs):
        r = min(0.9, max(0.1, hp_ratio))
        out.append((logits, _surv(math.log(r / (1 - r)))))
    return out


def _cfg2e(**kw):
    return {**_cfg(), "scorer": g0.Scorer(et.PwinCalibrator.identity()), "calibrator_sha": "t", "rooms": frozenset({"Monster"}), "danger_p": 0.0,
            "danger_p_monster": 0.0, "m_truth": 4, "sample_scale_a12": 2.0, "joint_double_boss": True, "holdout_scope": "stage2_loose", **kw}


class StubCtl:
    def __init__(self, max_roots=2):
        self.roots, self.max_roots, self.records = 0, max_roots, []

    def audits_open(self):
        return self.roots < self.max_roots

    def add_root(self):
        self.roots += 1

    def add_record(self, group):
        self.records.append(group)


def _play2(engine, game_of, tmp_path, log_reqs=None):
    events = []
    emit = lambda kind, payload: events.append((kind, payload))      # noqa: E731
    games = iter([game_of(emit)])

    class Spy(g0.Engine):
        def send(self, req):
            if log_reqs is not None:
                log_reqs.append(req)
            super().send(req)

    with open(tmp_path / "engine.log", "ab") as log:
        g0.drive(lambda: Spy(engine["cmd"], engine["env"], log), _scripted2, lambda: next(games, None), 1, emit)
    return events


@pytest.mark.e2e
@pytest.mark.experimental
@pytest.mark.parametrize("kind", ["csharp", "rust"])
def test_engine_v2_rollouts_use_rewards_true_and_audit_matches_plain_run(tmp_path, kind):
    """v2 롤아웃은 restore에 rewards: true, keep_top: true를 보내고, 같은 reseed는 같은 롤아웃이며, 감사 뒤의 본 런은 감사 없는 런과 같다."""
    engine = _adapter_cmd(kind)
    assert engine["kind"] == kind
    cfg, seed = _cfg2e(), "EXITG0V200000000"
    seen: dict = {}

    def probe(emit):
        o = yield "env", {**cfg["reset"], "seed": seed}
        while not (o.in_combat and o.decision == DecisionKind.COMBAT):
            logits, _ = yield "net", o
            o = yield "env", {"op": "step", "action": int(np.argmax(logits))}
        yield "env", {"op": "snapshot", "slot": g0.SLOT}
        from sts2rl.greedy import equivalence_classes
        cands = et.reserve_candidates(o.cand_ints[:o.num_actions, 0], _scripted([o])[0][0], equivalence_classes(o), 4)
        assert len(cands["cands"]) >= 2
        seen["a"], seen["b"] = [], []
        for _ in range(2):
            seen["a"].append((yield from g0.rollout2(o, cands["cands"][0], 11, cfg)))
        for sd in range(100, 106):
            seen["b"].append((yield from g0.rollout2(o, cands["cands"][0], sd, cfg)))
        back = yield "env", {"op": "restore", "slot": g0.SLOT}
        np.testing.assert_array_equal(back.header, o.header)

    reqs: list = []
    _play2(engine, probe, tmp_path, reqs)
    assert seen["a"][0] == seen["a"][1] and seen["a"][0].steps > 1 and 0.0 <= seen["a"][0].score <= 1.0
    assert len({(r.score, r.steps) for r in seen["b"]}) > 1                                             # reseed가 실제로 결과를 바꾼다
    restores = [r for r in reqs if r["op"] == "restore" and "reseed" in r]
    assert restores and all(r["rewards"] is True and r["keep_top"] is True for r in restores)           # 보상 비누수
    assert not any(r.get("rewards") is False for r in reqs)

    plain = _play2(engine, lambda emit: g0.audit_game2(seed, cfg, StubCtl(0), emit), tmp_path)
    ctl = StubCtl(2)
    audited = _play2(engine, lambda emit: g0.audit_game2(seed, cfg, ctl, emit), tmp_path)
    roots = [p for k, p in audited if k == "root"]
    assert len(roots) == 2 and ctl.roots == 2 and all(r["rollouts"] >= 4 * 2 for r in roots)
    assert all(r["stratum"] == "A1M" and r["triggers"] for r in roots) and all(r["protocol"] == 2 for r in roots)
    assert [p for k, p in audited if k == "run"] == [p for k, p in plain if k == "run"]                  # 본 런은 순수 그리디 궤적
    assert not any(k == "engine_error" for k, _ in audited + plain)
    fights = [p for k, p in audited if k == "fight"]
    assert fights and all({"stratum", "p_die_here", "door_pcal", "filter_pass", "sampled", "audited"} <= set(p) for p in fights)
    assert not any(p["audited"] for k, p in plain if k == "fight")                                      # 감사 창구가 닫힌 런은 감사하지 않는다


@pytest.mark.e2e
@pytest.mark.experimental
@pytest.mark.parametrize("kind", ["csharp", "rust"])
def test_engine_v2_probe_and_calib_game(tmp_path, kind):
    engine = _adapter_cmd(kind)
    assert g0.probe_engine(engine["cmd"], engine["env"]) is None
    cfg = _cfg2e(max_run_steps=60)
    events = _play2(engine, lambda emit: g0.calib_game("EXITCAL0000000", cfg, emit), tmp_path)
    ((_, p),) = [e for e in events if e[0] == "calib"]
    assert p["run"] == "EXITCAL0000000" and isinstance(p["win_rows"], list) and isinstance(p["complete"], bool)
    for b, z in p["win_rows"]:
        assert b in et.BUCKETS and math.isfinite(z)
    for z, y in p["die_rows"]:
        assert y in (0, 1) and math.isfinite(z)


@pytest.mark.unit
def test_find_rust_single_cmd():
    assert runtime.rust_single_cmd("/x/fool-alphadefect-adapter") == ["/x/fool-alphadefect-adapter", "frames"]


# ---- CLI

def _write_calibration(out, ckpt):
    from sts2eval.policy import _file_sha256
    sha = _file_sha256(Path(ckpt))
    cal = et.PwinCalibrator.identity(sha)
    out.mkdir(parents=True, exist_ok=True)
    cal.save(out / "calibrator.json")
    (out / "calibration_report.json").write_text(json.dumps({"gate": {"passed": True}, "buckets": {}}))
    return out / "calibrator.json"


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_v2_calibration_gate_blocks_audit(tmp_path):
    """보정 사전 패스를 아주 작게 돌리면 표본이 모자라 게이트가 막고, 감사는 시작하지 않는다(INVALID)."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    assert g0.main(["--ckpt", DREAD_CKPT, "--out", str(out), "--engine", "csharp", "--workers", "1", "--envs-per-worker", "2", "--calib-runs", "2",
                    "--max-combat-steps", "50"]) == 3
    s = json.loads((out / "gate0_summary.json").read_text())
    assert s["verdict"] == "INVALID" and "게이트" in s["reason"] and not s["calibration"]["gate"]["passed"]
    assert (out / "calibration_report.json").exists() and (out / "calibrator.json").exists()
    assert not (out / "records.jsonl").exists()
    cal = et.PwinCalibrator.load(out / "calibrator.json")
    assert cal.ckpt_sha256 and cal.sha() == s["calibration"]["calibrator_sha"]


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_v2_wrong_checkpoint_calibrator_rejected(tmp_path):
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    cal = et.PwinCalibrator.identity("0" * 64)
    cal.save(tmp_path / "calibrator.json")
    with pytest.raises(SystemExit, match="다른 체크포인트"):
        g0.main(["--ckpt", DREAD_CKPT, "--out", str(tmp_path / "o"), "--engine", "csharp", "--calibrator", str(tmp_path / "calibrator.json")])


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_v2_audit_smoke_with_abort(tmp_path):
    """항등 보정기로 감사까지: 안전 차단기(--abort-roots 2)가 작동하면 truncated, 판정 INVALID이고 시작한 런은 모두 완주한다."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    cal_path = _write_calibration(tmp_path / "cal", DREAD_CKPT)
    assert g0.main(["--ckpt", DREAD_CKPT, "--out", str(out), "--engine", "csharp", "--workers", "1", "--envs-per-worker", "2", "--calibrator", str(cal_path),
                    "--rooms", "Monster", "--danger-p-monster", "0", "--sample-scale-a12", "2", "--min-runs", "2", "--max-runs", "2",
                    "--abort-roots", "2", "--truth-n", "2", "--max-combat-steps", "60", "--n-boot", "200"]) == 0
    s = json.loads((out / "gate0_summary.json").read_text())
    assert s["protocol"] == 2 and s["truncated"] is True and s["verdict"] == "INVALID"
    assert s["runs_started"] == s["runs_completed"] == 2 and s["counts"]["roots"] >= 2 and s["counts"]["engine_errors"] == 0
    assert any("truncated" in r for r in s["validity"]["reasons"])
    assert s["config"]["calibrator_sha"] == et.PwinCalibrator.load(cal_path).sha() and set(s["config"]["strata"]) == set(et.ALL_STRATA)
    assert (out / "records.jsonl").exists() and (out / "stage2_records.jsonl").exists()
    json.dumps(s, allow_nan=False)


@pytest.mark.integration
def test_report_tool_recomputes_verdict(tmp_path):
    import exit_gate0_report as rep
    rng = np.random.default_rng(0)
    recs = [{"run_id": f"r{i % 130}", "combat_id": f"r{i % 130}:{i}", "group": ("A1", "A2", "A3")[i % 3], "gain_all": 0.08,
             "holdout": {"mean": float(0.06 + rng.normal(0, 0.02)), "t": 3.0}} for i in range(300)]
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    counts = g0.new_counts()
    counts.update(roots=900, rollouts=90000, fights=2000, fights_filter_pass=1000)
    (tmp_path / "gate0_summary.json").write_text(json.dumps({"protocol": 2, "counts": counts, "elapsed_audit_s": 3600.0, "gpu_share": 1.0,
                                                             "validity": {"ok": True, "reasons": []}}))
    assert rep.main(["--out", str(tmp_path), "--n-boot", "200"]) == 0
    out = json.loads((tmp_path / "gate0_report.json").read_text())
    assert out["Y"] == pytest.approx(300.0) and out["decision"]["checks"]["Q7"] is False and out["verdict"] == "NO-GO"     # 진실 감사 없음 → Q7 미달
    assert rep.main(["--out", str(tmp_path), "--n-boot", "200", "--gpu-share", "0.5"]) == 0
    assert json.loads((tmp_path / "gate0_report.json").read_text())["Y"] == pytest.approx(150.0)
    (tmp_path / "gate0_summary.json").write_text(json.dumps({"protocol": 1}))
    with pytest.raises(SystemExit):
        rep.main(["--out", str(tmp_path)])
