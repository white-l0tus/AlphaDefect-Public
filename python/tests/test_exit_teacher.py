"""sts2rl.exit_teacher / exit_stats 순수 함수(설계 design_exit_gate0_v2_20261209.md 7.2절 항목 1–6, 9, 10).

  PYTHONPATH=python pytest -q python/tests/test_exit_teacher.py
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from sts2env.protocol import ActionKind, DecisionKind
from sts2rl import exit_stats as st
from sts2rl import exit_teacher as et

AK = ActionKind
DK = DecisionKind


# ================================================================ 1. 층위 판별

@pytest.mark.unit
@pytest.mark.parametrize("room,act,ordinal,want", [
    ("Elite", 0, 0, "A1E"), ("Elite", 1, 0, "A2E"), ("Elite", 2, 0, "A3E"),
    ("Boss", 0, 0, "A1B"), ("Boss", 1, 0, "A2B"),
    ("Boss", 2, 0, "A3B1"), ("Boss", 2, 1, "A3B2"), ("Boss", 2, 2, "A3B2"),
    ("Boss", 0, 1, "A1B"), ("Boss", 1, 1, "A2B"),        # 순번은 3막 보스에만 영향
    ("Monster", 0, 0, "A1M"), ("Monster", 1, 0, "A2M"), ("Monster", 2, 0, "A3M"),
    (None, 0, 0, None), ("Event", 1, 0, None), ("Boss", 3, 0, None), ("Elite", -1, 0, None),
])
def test_stratum_of(room, act, ordinal, want):
    assert et.stratum_of(room, act, ordinal) == want


@pytest.mark.unit
def test_strata_table_matches_design():
    assert et.STRATA == ("A1E", "A1B", "A2E", "A2B", "A3E", "A3B1", "A3B2")
    probs = {k: et.STRATUM_CFG[k].sample_prob for k in et.STRATA}
    assert probs == {"A1E": 0.5, "A1B": 0.5, "A2E": 0.75, "A2B": 0.75, "A3E": 1.0, "A3B1": 1.0, "A3B2": 1.0}
    assert {k: et.group_of(k) for k in et.STRATA} == {"A1E": "A1", "A1B": "A1", "A2E": "A2", "A2B": "A2", "A3E": "A3", "A3B1": "A3", "A3B2": "A3"}
    for k in ("A1E", "A2E", "A3E", "A1B", "A2B"):         # 3.4 표: m1 4(2+2), m2 8, m3 12, 보류 32
        c = et.STRATUM_CFG[k]
        assert (c.k, c.m1a, c.m1b, c.m2, c.m3, c.m_holdout, c.gain_s1, c.gain_all, c.gain_s2, c.t_all, c.joint) == \
            (4, 2, 2, 8, 12, 32, 0.020, 0.035, 0.020, 2.0, False)
    for k in ("A3B1", "A3B2"):
        c = et.STRATUM_CFG[k]
        assert (c.k, c.m1a, c.m1b, c.m2, c.m3, c.m_holdout, c.gain_s1, c.gain_all, c.gain_s2, c.t_all) == (4, 3, 3, 12, 16, 48, 0.020, 0.030, 0.015, 1.8)
        assert c.p_greedy_trigger == 0.90 and c.max_decs_fight == 60
    assert et.STRATUM_CFG["A3B1"].joint and not et.STRATUM_CFG["A3B2"].joint
    assert et.STRATUM_CFG["A1E"].p_greedy_trigger == 0.85 and et.STRATUM_CFG["A1E"].max_decs_fight == 25
    assert et.GROUP_QUOTA == {"A1": 40, "A2": 25, "A3": 40}


# ================================================================ 2. 전투 필터·표집

@pytest.mark.unit
def test_fight_filter_boss_always():
    for s in ("A1B", "A2B", "A3B1", "A3B2"):
        assert et.should_trigger_fight(s, p_die_here=0.0, hp=80, max_hp=80, door_pcal=0.3)
    assert not et.should_trigger_fight("A3B2", p_die_here=0.5, hp=1, max_hp=80, door_pcal=0.94)       # 공통 제외: 문 앞 승률 ≥ 0.94
    assert et.should_trigger_fight("A3B2", p_die_here=0.5, hp=1, max_hp=80, door_pcal=0.9399)


@pytest.mark.unit
def test_fight_filter_elite_boundaries():
    kw = dict(hp=80, max_hp=80, door_pcal=0.3)
    assert et.should_trigger_fight("A1E", p_die_here=0.04, **kw)             # 경계 포함
    assert not et.should_trigger_fight("A1E", p_die_here=0.0399, **kw)
    assert et.should_trigger_fight("A2E", p_die_here=0.0, hp=40, max_hp=80, door_pcal=0.3)        # hp/max_hp ≤ 0.50
    assert not et.should_trigger_fight("A2E", p_die_here=0.0, hp=41, max_hp=80, door_pcal=0.3)
    assert et.should_trigger_fight("A3E", p_die_here=0.2, hp=80, max_hp=80, door_pcal=0.3)
    assert not et.should_trigger_fight("A3E", p_die_here=0.9, hp=1, max_hp=80, door_pcal=0.95)
    assert et.should_trigger_fight("A1E", p_die_here=0.02, danger_p=0.02, **kw)                   # 문턱은 조정 가능(사전 패스에서 한 번만)
    # 일반 전투: p_die_here ≥ 0.10만
    assert et.should_trigger_fight("A2M", p_die_here=0.10, hp=80, max_hp=80, door_pcal=0.3)
    assert not et.should_trigger_fight("A2M", p_die_here=0.099, hp=10, max_hp=80, door_pcal=0.3)


@pytest.mark.unit
def test_combat_sampling_deterministic_and_calibrated():
    got = [et.combat_sampled("EXITG0V200000007", f, 0.5) for f in range(1, 400)]
    assert got == [et.combat_sampled("EXITG0V200000007", f, 0.5) for f in range(1, 400)]       # 같은 시드·층은 같은 결과
    assert 0.40 < np.mean(got) < 0.60
    other = [et.combat_sampled("EXITG0V200000008", f, 0.5) for f in range(1, 400)]
    assert got != other
    assert all(et.combat_sampled("S", f, 1.0) for f in range(50)) and not any(et.combat_sampled("S", f, 0.0) for f in range(50))
    assert 0.65 < np.mean([et.combat_sampled(f"R{k}", 5, 0.75) for k in range(2000)]) < 0.85      # 시드에 걸쳐 확률 0.75


# ================================================================ 3. 결정 트리거

def kinds(*ks):
    return np.array([int(k) for k in ks])


def trig(tr, decision, ks, a0, p):
    return tr.triggers(decision, ks, a0, p)


@pytest.mark.unit
def test_trigger_t2_card_select():
    tr = et.FightTracker("A1E")
    tr.new_turn = False
    assert trig(tr, DK.CARD_SELECT, kinds(AK.SELECT_CARD, AK.SELECT_CARD), 0, 0.99) == ["T2"]
    assert trig(tr, DK.COMBAT, kinds(AK.PLAY_CARD, AK.PLAY_CARD), 0, 0.99) == []


@pytest.mark.unit
def test_trigger_t5_end_turn_check():
    tr = et.FightTracker("A1E")
    tr.new_turn = False
    ks = kinds(AK.END_TURN, AK.PLAY_CARD, AK.PLAY_CARD)
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == ["T5"]                                  # a0 = END_TURN이고 낼 카드가 남음
    assert trig(tr, DK.COMBAT, kinds(AK.END_TURN, AK.USE_POTION), 0, 0.99)[0] == "T5"     # 포션도 '남은 수'로 센다
    assert trig(tr, DK.COMBAT, ks, 1, 0.99) == []                                      # a0가 END_TURN이 아님
    assert "T5" not in trig(tr, DK.COMBAT, kinds(AK.END_TURN, AK.DISCARD_POTION), 0, 0.99)       # 낼 수가 없음


@pytest.mark.unit
def test_trigger_t4_potion_once_per_turn():
    tr = et.FightTracker("A2B")
    tr.new_turn = False
    ks = kinds(AK.PLAY_CARD, AK.USE_POTION)
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == ["T4"]
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == []                                      # 같은 턴 두 번째는 아님
    assert trig(tr, DK.COMBAT, kinds(AK.USE_POTION, AK.PLAY_CARD), 0, 0.99) == []      # a0가 포션이면 해당 없음
    tr.after_action(AK.END_TURN)
    tr.new_turn = False
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == ["T4"]                                  # 새 턴에서 다시 1회


@pytest.mark.unit
def test_trigger_t3_uncertain_thresholds():
    ks = kinds(AK.PLAY_CARD, AK.PLAY_CARD)
    for stratum, th in (("A1E", 0.85), ("A3E", 0.85), ("A3B1", 0.90), ("A3B2", 0.90)):
        tr = et.FightTracker(stratum)
        tr.new_turn = False
        assert trig(tr, DK.COMBAT, ks, 0, th - 1e-6) == ["T3"], stratum
        assert trig(tr, DK.COMBAT, ks, 0, th) == [], stratum              # 경계는 포함하지 않음


@pytest.mark.unit
def test_trigger_t1_turn_start_and_turn_counting():
    tr = et.FightTracker("A1E")
    ks = kinds(AK.PLAY_CARD, AK.PLAY_CARD)
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == ["T1"] and tr.turn_idx == 0       # 전투 시작 = 새 턴
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == []
    tr.after_action(AK.PLAY_CARD)
    assert tr.turn_idx == 0
    tr.after_action(AK.USE_POTION)
    assert tr.turn_idx == 0                                                          # 카드·포션은 턴을 넘기지 않는다
    tr.after_action(AK.END_TURN)
    assert tr.turn_idx == 1 and tr.decs_turn == 0
    assert trig(tr, DK.CARD_SELECT, kinds(AK.SELECT_CARD), 0, 0.99) == ["T2"]       # CARD_SELECT는 '첫 COMBAT 결정'을 소비하지 않는다
    assert trig(tr, DK.COMBAT, ks, 0, 0.99) == ["T1"]
    tr.after_action(AK.END_TURN)
    tr.after_action(AK.END_TURN)
    assert tr.turn_idx == 3


@pytest.mark.unit
def test_trigger_priority_order_and_single_count():
    tr = et.FightTracker("A1E")
    ks = kinds(AK.END_TURN, AK.PLAY_CARD, AK.USE_POTION)
    got = trig(tr, DK.COMBAT, ks, 0, 0.5)
    assert got == ["T5", "T4", "T3", "T1"]                                            # 우선순위 순으로 모두 기록
    assert tr.admit()
    tr.consume()
    assert (tr.decs_turn, tr.decs_fight) == (1, 1)                                    # 여러 트리거가 걸려도 하나로 센다


@pytest.mark.unit
def test_trigger_caps_turn_and_fight():
    tr = et.FightTracker("A1E")
    for _ in range(3):
        assert tr.admit()
        tr.consume()
    assert not tr.admit()                                                             # 턴당 3
    tr.after_action(AK.END_TURN)
    assert tr.admit()                                                                 # 새 턴이면 다시 열림
    short, long_ = et.FightTracker("A2E"), et.FightTracker("A3B2")
    for tr, cap in ((short, 25), (long_, 60)):
        for _ in range(cap):
            assert tr.admit()
            tr.consume()
            tr.after_action(AK.END_TURN)                                              # 턴 상한을 피해 전투 상한만 본다
        assert not tr.admit(), cap
    assert et.MAX_DECS_PER_TURN == 3


# ================================================================ 4. 후보 예약

def logits_of(*vals):
    return np.log(np.asarray(vals, np.float64) / np.sum(vals))


@pytest.mark.unit
def test_reserve_role_order():
    ks = kinds(AK.PLAY_CARD, AK.PLAY_CARD, AK.END_TURN, AK.USE_POTION, AK.PLAY_CARD, AK.USE_POTION)
    cls = list(range(6))
    r = et.reserve_candidates(ks, logits_of(.4, .25, .02, .05, .2, .08), cls, k=4)
    assert r["cands"] == [0, 1, 2, 5] and r["roles"] == ["greedy", "top2", "end_turn", "potion"]      # 포션은 확률이 더 큰 5번
    assert r["p_greedy"] == pytest.approx(.4) and r["n_classes"] == 6


@pytest.mark.unit
def test_reserve_class_dedup_and_discard_excluded():
    ks = kinds(AK.PLAY_CARD, AK.PLAY_CARD, AK.PLAY_CARD, AK.DISCARD_POTION, AK.END_TURN)
    cls = [0, 0, 2, 3, 4]                                  # 0·1은 같은 부류(스트라이크 두 장)
    r = et.reserve_candidates(ks, logits_of(.3, .3, .2, .15, .05), cls, k=4)
    assert r["cands"] == [1, 2, 4] or r["cands"] == [0, 2, 4]                          # 합산 확률 0.6의 부류가 탐욕, 대표는 한 번만
    assert r["p_greedy"] == pytest.approx(.6)
    assert 3 not in r["cands"]                                                          # DISCARD_POTION은 후보가 아니다
    assert len(r["cands"]) == len({cls[c] for c in r["cands"]})
    assert r["roles"] == ["greedy", "top2", "end_turn"]


@pytest.mark.unit
def test_reserve_end_turn_is_greedy():
    ks = kinds(AK.END_TURN, AK.PLAY_CARD, AK.PLAY_CARD, AK.USE_POTION)
    r = et.reserve_candidates(ks, logits_of(.6, .2, .1, .1), [0, 1, 2, 3], k=4)
    assert r["cands"][0] == 0 and r["roles"][0] == "greedy"
    assert r["roles"].count("end_turn") == 0 and r["roles"] == ["greedy", "top2", "potion", "fill"]


@pytest.mark.unit
def test_reserve_no_potion_and_fill_by_probability():
    ks = kinds(AK.PLAY_CARD, AK.PLAY_CARD, AK.PLAY_CARD, AK.PLAY_CARD, AK.PLAY_CARD, AK.END_TURN)
    r = et.reserve_candidates(ks, logits_of(.3, .2, .15, .12, .1, .13), list(range(6)), k=4)
    assert r["roles"] == ["greedy", "top2", "end_turn", "fill"] and r["cands"] == [0, 1, 5, 2]       # 남는 자리는 확률 순


@pytest.mark.unit
def test_reserve_card_select_has_no_end_turn_or_potion_roles():
    ks = kinds(AK.SELECT_CARD, AK.SELECT_CARD, AK.SELECT_CARD, AK.SELECT_CARD, AK.SELECT_CARD)
    r = et.reserve_candidates(ks, logits_of(.4, .3, .1, .1, .1), list(range(5)), k=4, decision=DK.CARD_SELECT)
    assert r["roles"] == ["greedy", "top2", "fill", "fill"] and r["cands"] == [0, 1, 2, 3]
    # CARD_SELECT에 END_TURN·USE_POTION 후보가 섞여 있어도 역할을 주지 않는다
    r = et.reserve_candidates(kinds(AK.SELECT_CARD, AK.END_TURN, AK.USE_POTION), logits_of(.5, .3, .2), [0, 1, 2], k=4, decision=DK.CARD_SELECT)
    assert "end_turn" not in r["roles"] and "potion" not in r["roles"]


@pytest.mark.unit
def test_reserve_single_class_gives_one_candidate():
    r = et.reserve_candidates(kinds(AK.PLAY_CARD, AK.PLAY_CARD), logits_of(.5, .5), [0, 0], k=4)
    assert r["cands"] == [0] and r["n_classes"] == 1 and r["p_greedy"] == pytest.approx(1.0)


# ================================================================ 5. 보정기

def synth(rng, n, a, b, scale=2.0):
    z = rng.normal(0, scale, n)
    y = (rng.random(n) < et.sigmoid(a * z + b)).astype(int)
    return z, y


@pytest.mark.unit
def test_platt_recovers_parameters():
    rng = np.random.default_rng(0)
    z, y = synth(rng, 40000, 0.6, -1.1)
    a, b = et.fit_platt(z, y)
    assert a == pytest.approx(0.6, abs=0.05) and b == pytest.approx(-1.1, abs=0.06)
    a2, b2 = et.fit_platt([0.0] * 5, [1, 0, 1, 0, 1])           # 표본이 적으면 항등으로 끌려간다(정규화)
    assert abs(a2 - 1.0) < 0.2 and abs(b2) < 0.5


@pytest.mark.unit
def test_calibrator_buckets_are_separate():
    rng = np.random.default_rng(1)
    truth = {"act1": (0.4, -1.5), "act2": (0.8, -0.5), "act3_pre": (1.0, 0.0), "act3_post_b1": (1.3, 0.4)}
    rows = {b: synth(rng, 20000, *truth[b]) for b in et.BUCKETS}
    zd = rng.normal(-3, 1, 20000)
    yd = (rng.random(20000) < et.sigmoid(0.8 * zd + 0.2)).astype(int)
    cal = et.PwinCalibrator.fit(rows, (zd, yd), "sha")
    for b in et.BUCKETS:
        a, bb, n = cal.win[b]
        assert (a, bb) == pytest.approx(truth[b], abs=0.08) and n == 20000
    assert cal.die[0] == pytest.approx(0.8, abs=0.08)
    assert cal.p_win("act1", 0.0) < cal.p_win("act3_post_b1", 0.0)                # 막마다 같은 로짓이 다른 승률이 된다
    assert et.bucket_of(0, 0) == "act1" and et.bucket_of(1, 1) == "act2" and et.bucket_of(2, 0) == "act3_pre" and et.bucket_of(2, 1) == "act3_post_b1"


@pytest.mark.integration
def test_calibrator_serialization_roundtrip_and_hash_guard(tmp_path):
    rng = np.random.default_rng(2)
    cal = et.PwinCalibrator.fit({b: synth(rng, 500, 0.7, -0.3) for b in et.BUCKETS}, synth(rng, 500, 1.0, 0.0), "abc123")
    path = tmp_path / "calibrator.json"
    cal.save(path)
    back = et.PwinCalibrator.load(path, "abc123")
    assert back.to_dict() == cal.to_dict() and back.sha() == cal.sha()
    json.loads(path.read_text())
    with pytest.raises(et.CalibratorError, match="다른 체크포인트"):
        et.PwinCalibrator.load(path, "def456")                                      # 체크포인트 해시 불일치 시 거부
    d = cal.to_dict()
    d["version"] = 99
    with pytest.raises(et.CalibratorError, match="버전"):
        et.PwinCalibrator.from_dict(d)
    ident = et.PwinCalibrator.identity()
    assert ident.p_win("act2", 0.0) == pytest.approx(0.5) and ident.p_win("act2", 2.0) == pytest.approx(float(et.sigmoid(2.0)))


@pytest.mark.unit
def test_die_probability_reads_floor_bin():
    row = np.zeros(et.SURV_MILESTONES + et.SURV_BINS)
    row[et.SURV_DIE_FIRST + 17] = 10.0
    assert et.die_prob_raw(row, 17) > 0.9 and et.die_prob_raw(row, 3) < 0.01
    assert et.die_prob_raw(row, 500) == pytest.approx(et.die_prob_raw(row, 54))        # 층은 0..54로 자른다(클리어 범주 제외)
    assert et.win_logit(np.arange(60.0)) == 3.0


def build_calib_data(rng, n_per=20000, bad=None):
    win, runs = {}, 0
    for b, (a, bb) in {"act1": (0.5, -1.0), "act2": (0.7, -0.4), "act3_pre": (0.9, 0.1), "act3_post_b1": (1.1, 0.3)}.items():
        z, y = synth(rng, n_per if b != bad else 8, a, bb)
        win[b] = {"run": [f"R{runs + i}" for i in range(len(z))], "z": z.tolist(), "y": y.tolist()}
        runs += len(z)
    zd = rng.normal(-3, 1, 600)
    yd = (rng.random(600) < et.sigmoid(zd)).astype(int)
    return win, {"run": [f"D{i}" for i in range(600)], "z": zd.tolist(), "y": yd.tolist()}


@pytest.mark.unit
def test_ece_gate_passes_and_fails():
    rng = np.random.default_rng(3)
    win, die = build_calib_data(rng)
    cal = et.PwinCalibrator.fit({b: (d["z"], d["y"]) for b, d in win.items()}, (die["z"], die["y"]))
    rep = et.calibration_report(win, die, cal)
    assert rep["gate"]["passed"], rep
    for b, row in rep["buckets"].items():
        assert row["holdout_ece_cal"] <= 0.05 and row["holdout_brier_cal"] < row["holdout_brier_raw"]
        assert set(row) >= {"raw_mean", "cal_mean", "greedy_win_rate", "a", "b"}
    assert rep["buckets"]["act1"]["raw_mean"] > 0 and rep["buckets"]["act1"]["cal_mean"] < rep["buckets"]["act1"]["raw_mean"]   # 1막 척도 압축 보정
    # 표본이 모자란 버킷은 항등이라 판정 불가 → 게이트 미통과
    win2, die2 = build_calib_data(np.random.default_rng(3), bad="act3_post_b1")
    cal2 = et.PwinCalibrator.fit({b: (d["z"], d["y"]) for b, d in win2.items()}, (die2["z"], die2["y"]))
    rep2 = et.calibration_report(win2, die2, cal2)
    assert not rep2["gate"]["passed"] and rep2["gate"]["unfit"] == ["act3_post_b1"]


@pytest.mark.unit
def test_ece_and_brier_basics():
    p, y = np.array([0.1, 0.1, 0.9, 0.9]), np.array([0, 0, 1, 1])
    assert et.ece(p, y) == pytest.approx(0.1) and et.brier(p, y) == pytest.approx(0.01)
    assert et.ece([], []) == 0.0
    assert set(et.split_runs([f"r{i}" for i in range(2000)], 0.2).tolist()) == {True, False}
    assert 0.15 < et.split_runs([f"r{i}" for i in range(2000)], 0.2).mean() < 0.25


# ================================================================ 6. 단계 판정

def paired(flips_s1, flips_s2, n1=6, n2=12):
    """이진 점수: a_best가 a0보다 +1인 세계(순 뒤집힘). 반환 (stats_all, stats_s2)."""
    b = np.array([1.0] * flips_s1 + [0.0] * (n1 - flips_s1) + [1.0] * flips_s2 + [0.0] * (n2 - flips_s2))
    a = np.zeros(n1 + n2)
    return st.paired_stats(b, a), st.paired_stats(b[n1:], a[n1:])


@pytest.mark.unit
def test_binary_boundary_three_flips_pass_two_fail():
    cfg = et.STRATUM_CFG["A3B2"]
    all3, s2_3 = paired(1, 2)
    assert all3["mean"] == pytest.approx(1 / 6, abs=1e-9) and all3["t"] == pytest.approx(1.84, abs=0.01)       # 설계 3.4: 0.167, t=1.84
    assert et.stage_pass(cfg, gain_all=all3["mean"], gain_s2=s2_3["mean"], t_all=all3["t"], dv_cal=0.01)
    all2, s2_2 = paired(0, 2)
    assert all2["mean"] == pytest.approx(1 / 9, abs=1e-9) and all2["t"] == pytest.approx(1.46, abs=0.01)       # 0.111, t=1.46
    assert not et.stage_pass(cfg, gain_all=all2["mean"], gain_s2=s2_2["mean"], t_all=all2["t"], dv_cal=0.01)
    assert et.needs_stage3(cfg, gain_all=all2["mean"], t_all=all2["t"])                                        # 경계 확장 통로


@pytest.mark.unit
def test_stage_pass_stratum_thresholds_and_dv():
    kw = dict(gain_all=0.032, gain_s2=0.017, t_all=1.9, dv_cal=0.001)
    assert et.stage_pass(et.STRATUM_CFG["A3B1"], **kw) and et.stage_pass(et.STRATUM_CFG["A3B2"], **kw)       # 3막은 0.030 / 0.015 / 1.8
    assert not et.stage_pass(et.STRATUM_CFG["A1E"], **kw) and not et.stage_pass(et.STRATUM_CFG["A2B"], **kw)  # 그 외는 0.035 / 0.020 / 2.0
    ok = dict(gain_all=0.04, gain_s2=0.03, t_all=2.5)
    assert et.stage_pass(et.STRATUM_CFG["A1E"], dv_cal=0.0001, **ok)
    assert not et.stage_pass(et.STRATUM_CFG["A1E"], dv_cal=0.0, **ok) and not et.stage_pass(et.STRATUM_CFG["A1E"], dv_cal=None, **ok)
    assert not et.stage_pass(et.STRATUM_CFG["A1E"], **{**ok, "gain_s2": 0.0199}, dv_cal=0.1)
    assert not et.stage_pass(et.STRATUM_CFG["A1E"], **{**ok, "t_all": 1.99}, dv_cal=0.1)


@pytest.mark.unit
def test_stage3_entry_condition_boundaries():
    cfg = et.STRATUM_CFG["A1E"]
    assert et.needs_stage3(cfg, gain_all=0.035, t_all=1.0) and et.needs_stage3(cfg, gain_all=0.05, t_all=1.999)
    assert not et.needs_stage3(cfg, gain_all=0.05, t_all=2.0)                    # 이미 통과 영역
    assert not et.needs_stage3(cfg, gain_all=0.05, t_all=0.99)                   # 너무 약함
    assert not et.needs_stage3(cfg, gain_all=0.0349, t_all=1.5)                  # gain_all 문턱 미달


@pytest.mark.unit
def test_prune_candidates():
    assert et.prune_candidates({1: -0.06, 2: -0.05, 3: 0.0, 4: 0.2}) == [2, 3, 4]       # −0.05는 남고 미만만 뺀다
    assert et.prune_candidates({1: -0.2, 2: -0.5}) == []                                  # 전부 소멸 → 국면 종료
    assert et.prune_candidates({}) == []


@pytest.mark.unit
def test_crn_seeds5_five_disjoint_segments_deterministic():
    for step in range(40):
        s = et.crn_seeds5("EXITG0V200000001", step, 4, 8, 12, 32, 32)
        assert [len(s[k]) for k in ("m1", "m2", "m3", "holdout", "truth")] == [4, 8, 12, 32, 32]
        every = [x for k in ("m1", "m2", "m3", "holdout", "truth") for x in s[k]]
        assert len(set(every)) == 88 and all(0 < x < 2 ** 32 for x in every)
        assert s == et.crn_seeds5("EXITG0V200000001", step, 4, 8, 12, 32, 32)
    assert et.crn_seeds5("EXITG0V200000001", 0, 4, 8, 12, 32) != et.crn_seeds5("EXITG0V200000002", 0, 4, 8, 12, 32)
    assert et.crn_seeds5("EXITG0V200000001", 0, 4, 8, 12, 32) != et.crn_seeds5("EXITG0V200000001", 1, 4, 8, 12, 32)
    big = et.crn_seeds5("EXITG0V200000001", 3, 6, 12, 16, 48, 32)                       # 3막 크기
    assert len({x for k in big for x in big[k]}) == 6 + 12 + 16 + 48 + 32


# ================================================================ 9. 통계

@pytest.mark.unit
def test_se_cl_hand_example():
    # x=[1,2,3,4], 군집 [a,a,b,b]: mean 2.5, S_a=−2, S_b=2, G=2 → se = sqrt(2/1 × 8) / 4 = 1.0
    cs = st.cluster_stats([1, 2, 3, 4], ["a", "a", "b", "b"])
    assert cs["n"] == 4 and cs["G"] == 2 and cs["mean"] == pytest.approx(2.5)
    assert cs["se_cl"] == pytest.approx(1.0) and cs["z_cl"] == pytest.approx(2.5)
    assert cs["deff"] == pytest.approx(1.0 ** 2 / (np.std([1, 2, 3, 4], ddof=1) / 2) ** 2) and cs["n_eff"] == pytest.approx(4 / cs["deff"])
    assert not cs["degenerate"]


@pytest.mark.unit
def test_se_cl_extremes():
    one = st.cluster_stats([0.1, 0.2, 0.3], ["r", "r", "r"])
    assert one["G"] == 1 and one["degenerate"] and one["z_cl"] == 0.0 and one["se_cl"] == 0.0           # 군집 1개: 판정 불가
    x = np.array([0.5, -0.1, 0.3, 0.9, 0.2])
    singles = st.cluster_stats(x, list("abcde"))                                                         # 전부 단독 군집이면 보통 표준오차와 같다
    assert singles["se_cl"] == pytest.approx(x.std(ddof=1) / math.sqrt(5)) and singles["deff"] == pytest.approx(1.0)
    json.dumps(singles, allow_nan=False)
    with pytest.raises(ValueError):
        st.cluster_stats([], [])
    same = st.cluster_stats([0.1, 0.1, 0.1, 0.1], ["a", "a", "b", "b"])                                  # 분산 0
    assert same["z_cl"] == st.T_CAP
    big = st.cluster_stats([1, 1, 1, 1], list("aabb"))
    assert big["deff"] == 1.0                                                                            # se_naive == 0일 때 deff 안전값
    json.dumps(big, allow_nan=False)


@pytest.mark.unit
def test_cluster_inflates_se_for_correlated_runs():
    rng = np.random.default_rng(0)
    run_eff = rng.normal(0.05, 0.1, 40)
    x = np.concatenate([e + rng.normal(0, 0.01, 6) for e in run_eff])
    runs = np.repeat(np.arange(40), 6)
    cs = st.cluster_stats(x, runs)
    naive = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
    assert cs["z_cl"] < naive / 2 and cs["deff"] > 4                                                      # 같은 런의 레코드는 독립이 아니다


@pytest.mark.unit
def test_clopper_pearson_upper():
    assert st.clopper_pearson_upper(0, 16) == pytest.approx(0.171, abs=0.001)                              # 설계 6.1: 0/16 → 17.1%
    assert st.clopper_pearson_upper(0, 29) <= 0.10 and st.clopper_pearson_upper(0, 28) > 0.10
    assert st.clopper_pearson_upper(1, 46) <= 0.10 < st.clopper_pearson_upper(1, 44)
    assert st.clopper_pearson_upper(3, 76) <= 0.10 and st.clopper_pearson_upper(7, 150) <= 0.10      # 7/150 = 4.7%도 Q4의 5% 점추정 안
    assert st.clopper_pearson_upper(5, 5) == 1.0 and st.clopper_pearson_upper(0, 0) == 1.0


@pytest.mark.unit
def test_cluster_bootstrap_deterministic_and_covers():
    rng = np.random.default_rng(1)
    x = rng.normal(0.06, 0.05, 120)
    runs = np.repeat(np.arange(40), 3)
    b1, b2 = st.cluster_bootstrap(x, runs, 2000, 0), st.cluster_bootstrap(x, runs, 2000, 0)
    assert b1 == b2 and b1["mean_lo"] < x.mean() < b1["mean_hi"] and b1["mean_lo"] > 0.03
    neg = st.cluster_bootstrap(np.array([0.1, -0.1, 0.1, 0.1, 0.1, 0.1]), list("aabbcc"), 2000, 0)
    assert 0 <= neg["regression_upper"] <= 1


def mk_records(n, runs, gain=0.06, sel=0.08, group_split=(0.4, 0.3, 0.3), neg=0, seed=0):
    rng = np.random.default_rng(seed)
    groups = rng.choice(["A1", "A2", "A3"], size=n, p=list(group_split))
    recs = [{"run": f"r{i % runs}", "combat": f"r{i % runs}:{i}", "group": groups[i], "gain": float(gain + rng.normal(0, 0.02)),
             "gain_all": sel, "t": 3.0} for i in range(n)]
    for r in recs[:neg]:
        r["gain"], r["t"] = -0.02, -2.0
    return recs


@pytest.mark.unit
def test_record_quality_all_pass_and_each_failure():
    q = st.record_quality(mk_records(300, 120), n_boot=2000)
    assert all(q["checks"].values()), q["checks"]
    assert q["runs"] == 120 and q["shrink"] == pytest.approx(0.06 / 0.08, rel=0.1)
    assert not st.record_quality(mk_records(100, 120), n_boot=500)["checks"]["Q1"]                      # n < 150
    assert not st.record_quality(mk_records(300, 50), n_boot=500)["checks"]["Q1"]                       # G < 60
    assert not st.record_quality(mk_records(300, 120, gain=0.02), n_boot=500)["checks"]["Q3"]           # 평균 < 0.030
    assert not st.record_quality(mk_records(300, 120, neg=20), n_boot=500)["checks"]["Q4"]              # 역행 6.7%
    assert not st.record_quality(mk_records(300, 120, gain=0.03, sel=0.2), n_boot=500)["checks"]["Q5"]  # shrink < 0.5
    bad_group = mk_records(300, 120)
    for r in bad_group:
        if r["group"] == "A2":
            r["gain"] = -0.01
    q6 = st.record_quality(bad_group, n_boot=500)
    assert not q6["checks"]["Q6"] and not q6["groups"]["A2"]["pass"]
    small = st.record_quality([r for r in mk_records(300, 120) if r["group"] != "A3"], n_boot=500)         # 25건 미만 묶음은 미판정
    assert not small["groups"]["A3"]["decided"] and small["checks"]["Q6"]
    empty = st.record_quality([])
    assert not any(empty["checks"].values()) and empty["n"] == 0
    json.dumps(q, allow_nan=False)


@pytest.mark.unit
def test_truth_verdict():
    rng = np.random.default_rng(0)
    h = rng.uniform(0.03, 0.15, 60)
    good = st.truth_verdict(h * 0.8 + rng.normal(0, 0.02, 60), h, [f"r{i}" for i in range(60)])
    assert good["pass"] and good["slope"] >= 0.5 and good["z_cl"] >= 2.0
    assert not st.truth_verdict(rng.normal(0, 0.05, 60), h, [f"r{i}" for i in range(60)])["pass"]           # 이득 없음
    assert not st.truth_verdict(h * 0.2 + 0.05, h, [f"r{i}" for i in range(60)])["pass"]                    # 기울기 < 0.5
    assert st.truth_verdict([], [], [])["pass"] is False


@pytest.mark.unit
def test_decision_tree_branches():
    q_ok = st.record_quality(mk_records(300, 120), n_boot=500)
    ok, bad = {"ok": True, "reasons": []}, {"ok": False, "reasons": ["truncated"]}
    truth = {"pass": True}
    assert st.verdict(q_ok, bad, 900, truth)["verdict"] == "INVALID"                                       # 유효성이 먼저
    r = st.verdict(q_ok, ok, 900, {"pass": False})                                                          # Q7 미달
    assert r["verdict"] == "NO-GO" and r["failed"] == ["Q7"] and "품질" in r["reason"]
    q1 = st.record_quality(mk_records(100, 120), n_boot=500)
    assert st.verdict(q1, ok, 900, truth)["extend_runs"] is False or "Q1" in st.verdict(q1, ok, 900, truth)["failed"]
    q_only1 = {**q_ok, "checks": {**q_ok["checks"], "Q1": False}}
    assert st.verdict(q_only1, ok, 900, truth)["extend_runs"] is True                                       # Q1만 미달이면 연장 허용
    assert st.verdict(q_ok, ok, 450, truth)["verdict"] == "GO_ONLINE"
    assert st.verdict(q_ok, ok, 400, truth)["verdict"] == "GO_ONLINE"
    mid = st.verdict(q_ok, ok, 250, truth)
    assert mid["verdict"] == "GO_THROTTLED_ONLINE" and mid["step_period_versions"] == 2                   # ceil(400/250)
    assert st.verdict(q_ok, ok, 200, truth)["verdict"] == "GO_THROTTLED_ONLINE"
    assert st.verdict(q_ok, ok, 150, truth)["verdict"] == "GO_OFFLINE_KL"
    assert st.verdict(q_ok, ok, 100, truth)["verdict"] == "GO_OFFLINE_KL"
    low = st.verdict(q_ok, ok, 39.8, truth)
    assert low["verdict"] == "NO-GO" and "비용" in low["reason"]
    one_group = {**q_ok, "groups": {"A1": {"decided": True, "pass": True}, "A2": {"decided": False, "pass": False}, "A3": {"decided": False, "pass": False}}}
    assert st.verdict(one_group, ok, 900, truth)["verdict"] == "NO-GO"                                      # 통과 묶음 2개 미만
    assert st.verdict(q_ok, ok, 900, truth)["active_groups"] == ["A1", "A2", "A3"]


@pytest.mark.unit
def test_yield_and_reuse():
    assert st.yield_per_gpu_hour(16, 1447.0) == pytest.approx(39.8, abs=0.1)                                # v1 실측 수율
    assert st.yield_per_gpu_hour(100, 3600.0, n_gpus=2, teacher_share=0.5) == pytest.approx(25.0)
    r = st.reuse_stats(400.0)
    assert r["R"] == pytest.approx(16.0) and r["N"] == pytest.approx(800.0)
    assert st.reuse_stats(39.8)["R"] > 150


# ================================================================ 10. 시드·평가 시드 거부

@pytest.mark.unit
def test_prefixes_not_eval_seeds():
    from sts2rl import hard_case
    for prefix in ("EXITG0V2", "EXITCAL"):
        hard_case.check_not_eval_seed(f"{prefix}0000000")
    with pytest.raises(hard_case.HardCaseError):
        hard_case.check_not_eval_seed("W10000000")
