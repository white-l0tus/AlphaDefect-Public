"""tools/dread_exit_gate0.py: CRN 통계·판정, 시드 분리, 평가 시드 거부, 실엔진 공포 모드 snapshot + CRN 롤아웃."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.dread_exit_gate0 import (
    SURV_DIM,
    _audit,
    _drive_fake,
    _fo,
    _frame,
    _shared,
    _sig,
    _surv,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

import dread_exit_gate0 as g0  # noqa: E402
from sts2env.protocol import DecisionKind  # noqa: E402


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

from sts2rl import exit_teacher as et  # noqa: E402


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
