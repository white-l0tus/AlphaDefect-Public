"""tools/dread_exit_gate0.py: CRN 통계·판정, 시드 분리, 평가 시드 거부, 실엔진 공포 모드 snapshot + CRN 롤아웃."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.support.dread_exit_gate0 import (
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
from sts2env import runtime  # noqa: E402
from sts2rl import hard_case  # noqa: E402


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

from sts2rl import exit_teacher as et  # noqa: E402


@pytest.mark.unit
def test_scorer_uses_act_bucket_and_bosses_beaten():
    cal = et.PwinCalibrator({"act1": (1.0, -1.0, 9), "act2": (1.0, -2.0, 9), "act3_pre": (1.0, -3.0, 9), "act3_post_b1": (1.0, -4.0, 9)},
                            (1.0, 0.0, 0))
    sc = g0.Scorer(cal)
    row = _surv(0.0)
    assert sc.p_cal(_fo(act=0), row) == pytest.approx(_sig(-1.0)) and sc.p_cal(_fo(act=1), row) == pytest.approx(_sig(-2.0))
    assert sc.p_cal(_fo(act=2, beaten=0), row) == pytest.approx(_sig(-3.0)) and sc.p_cal(_fo(act=2, beaten=1), row) == pytest.approx(_sig(-4.0))
    assert 0.0 < sc.p_die(_fo(floor=10), row) < 0.05


@pytest.mark.unit
def test_audit_dv_cal_must_be_positive(monkeypatch):
    val = {5: 0.4, 1: 0.5, 2: 0.6, 3: 0.4}
    res, ok, _, _, _ = _audit(monkeypatch, lambda a, s: (val[a], 0.5 if a != 2 else 0.45))        # 첫 수 직후 p_cal이 내려간다
    assert not ok and res["dv_cal"] < 0 and "holdout" in res                                        # 이득은 크니 loose 보류는 잰다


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


@pytest.mark.unit
def test_find_rust_single_cmd():
    assert runtime.rust_single_cmd("/x/fool-alphadefect-adapter") == ["/x/fool-alphadefect-adapter", "frames"]
