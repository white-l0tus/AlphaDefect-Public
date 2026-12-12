"""sts2eval 절편 3B: `OocRegretHook`(W3-2, `G0-C`·`T2-D` 짝 분기 원형)과 `value_audit` 어댑터·요약(W3-3).

짝 분기 훅은 실제 `PyDriver`·`ResetSpec` 위에서 가짜 풀(자식 결과를 `(스텝, 후보, 월드)`로 정하는 대본)로 돈다.
`value_audit` 요약은 합성 결정 줄로 지터·절벽·승자의 저주·동점률·격자 검출을 하나씩 확인한다.
"""
from __future__ import annotations
import math
import struct

import numpy as np
import pytest
from sts2eval.audit_rust import (ValueAudit, ValueAuditPrecisionError, adapt_value_audit, on_bf16_grid, summarize_value_audit)
from sts2eval.branch_probe import OocRegretHook, aggregate_ooc_regret, stable_hash, top2
from sts2eval.contract import Cap
from sts2eval.report import lint_markdown

from tests.support.sts2eval_w3_3b import dec


# ------------------------------------------------------- OocRegretHook ----

@pytest.mark.unit
def test_top2_skips_invalid_and_breaks_ties_by_index():
    assert top2(np.array([0.0, -np.inf, 0.5, 0.5]), 4) == (2, 3, 0.0)
    assert top2(np.array([1.0, -np.inf]), 2) is None
    assert top2(np.array([0.0, -0.25, 9.0]), 2) == (0, 1, 0.25)          # num_actions 밖 열은 보지 않는다


@pytest.mark.unit
def test_stable_hash_sampling_is_deterministic():
    assert stable_hash("a", 3) == stable_hash("a", 3) != stable_hash("a", 4)
    h = OocRegretHook(stride=7)
    picked = sum(h.sampled("SEED", s) for s in range(7000))
    assert 800 < picked < 1200 and picked == sum(h.sampled("SEED", s) for s in range(7000))
    with pytest.raises(ValueError):
        OocRegretHook(worlds=1)
    assert {Cap.REPLAY, Cap.BRANCH, Cap.FIRST} <= OocRegretHook.requires


def _child(parent, step, rank, world, win, *, played=None, margin=0.1, stuck=False, stride=7, kind="EVENT"):
    tag = {"probe": "ooc_regret", "step": step, "rank": rank, "cand": rank, "world": world, "margin": margin, "kind": kind,
           "played": rank == 0 if played is None else played, "stride": stride}
    return {"key": {"parent": parent, "seed": "S", "tag": tag}, "result": {"win": win, "stuck": stuck}, "hooks": {}}


@pytest.mark.unit
def test_aggregate_crn_pairing_split_half_and_played_rank():
    # 월드 3의 2순위가 정체: 그 월드는 짝에서 빠진다. 남은 월드 0–2, 5에서 두 후보가 같다 → 이득 0
    recs = [_child("P", 4, r, w, w % 2 == 0, stuck=(r == 1 and w == 3)) for r in (0, 1) for w in (0, 1, 2, 3, 5)]
    s = aggregate_ooc_regret(recs)
    assert s["stuck_children"] == 1 and s["all"]["decisions"] == 1 and s["all"]["diff"]["mean"] == 0.0
    assert s["all"]["recoverable"]["mean"] == 0.0 and s["all"]["per_run"] == 0.0

    # 다른 훅이 2순위를 두게 했다(played=True on rank 1): 기준이 2순위가 되고, 1순위가 모든 월드에서 이기면 이득 1
    recs = [_child("Q", 9, r, w, r == 0, played=(r == 1), margin=0.9) for r in (0, 1) for w in range(8)]
    s = aggregate_ooc_regret(recs, contested=0.3)
    assert s["all"]["diff"]["mean"] == 1.0 and s["all"]["recoverable"]["mean"] == 1.0
    assert s["contested"]["decisions"] == 0 and s["contested"]["per_run"] is None
    assert s["all"]["per_run"] == pytest.approx(1.0 * 1 / 1 * 7)


@pytest.mark.unit
def test_aggregate_split_half_is_not_fooled_by_noise():
    # 월드마다 승자가 엇갈리는 순수 잡음: 전 월드 최대는 위로 치우치지만(naive > 0) 절반 선택의 이득은 평균 0 근처
    rng = np.random.default_rng(0)
    recs = []
    for d in range(400):
        for w in range(8):
            for r in (0, 1):
                recs.append(_child(f"P{d}", 0, r, w, bool(rng.random() < 0.5)))
    s = aggregate_ooc_regret(recs)
    assert s["all"]["naive_regret"]["mean"] > 0.08
    assert abs(s["all"]["recoverable"]["mean"]) < 3 * s["all"]["recoverable"]["se"] + 0.01
    assert s == aggregate_ooc_regret(recs)                                 # 결정적(시드 고정 분할)


# --------------------------------------------------------- value_audit ----

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def run_line(seed, fights=()):
    return {"seed": seed, "run": True, "win": 1, "floor": 17, "decisions_seen": 3, "audited": 2, "err": None,
            "fights": list(fights), "s": 1.5}


@pytest.mark.unit
def test_on_bf16_grid():
    assert on_bf16_grid(1.5) and on_bf16_grid(0.75390625) and on_bf16_grid(-3.0)
    assert not on_bf16_grid(f32(0.7312345)) and not on_bf16_grid(0.0) and not on_bf16_grid(math.nan)


@pytest.mark.unit
def test_jitter_curse_cliff_from_synthetic_decisions():
    rows = [
        # 결정론적 그리디 수: 모든 월드 q1이 같다 → 지터 abs(V − Q1) = 0.03
        dec("A", 3.40, [[3.37] * 4, [3.30, 3.50, 3.32, 3.48]], qr=[[3.0] * 4, [3.1] * 4]),
        # 확률적 그리디 수: 지터 표본에서 빠진다. 2순위 평균이 더 높다(승자의 저주)
        dec("A", 2.00, [[1.9, 2.1, 1.8, 2.2], [2.1, 2.3, 2.0, 2.2]], qr=[[1.6] * 4, [1.7] * 4]),
        run_line("A", fights=[{"v_last": 3.0, "v_post": 2.6}, {"v_last": 1.0, "v_post": None}]),
    ]
    s = summarize_value_audit(rows)
    assert s["decisions"] == 2 and s["runs"] == 1 and s["rooms"] == {"Boss": 2}
    assert s["jitter"]["n"] == 1 and s["jitter"]["p50"] == pytest.approx(0.03)
    assert s["residual_greedy"]["mean"] == pytest.approx((0.03 + 0.0) / 2)
    w = s["winners_curse"]
    assert w["v_minus_max_q1"] == pytest.approx(((3.40 - 3.40) + (2.0 - 2.15)) / 2)          # 첫 결정은 2순위 평균 3.40이 최대
    assert w["bias"] == pytest.approx(w["v_minus_q1_greedy"] - w["v_minus_max_q1"]) and w["bias"] > 0
    assert s["cliff"]["v_minus_qr_greedy"]["mean"] == pytest.approx((0.4 + 0.4) / 2)
    assert s["cliff"]["real_drift"]["n"] == 1 and s["cliff"]["real_drift"]["mean"] == pytest.approx(0.4)


@pytest.mark.unit
def test_tie_rate_and_lattice_detect_bf16():
    rng = np.random.default_rng(1)

    def bf16(x):        # bf16로 잘라 낸 값(하위 16비트 0)
        return struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", x))[0] & 0xFFFF0000))[0]

    def rows(quant):
        out = []
        for k in range(64):
            v = 1.2 + 0.3 * rng.random()
            base = v + 0.002 * rng.standard_normal()
            q = [[quant(base + 0.003 * m)] * 4 for m in range(3)]      # 근접 형제(격차 0.003)
            out.append(dec("S", quant(v), q, prior=[0.4, 0.3, 0.3]))
        return out

    fp = summarize_value_audit(rows(f32))
    assert fp["ties"]["tie_rate"] == 0.0 and fp["ties"]["near_tie_rate"] == 0.0 and fp["ties"]["contested_pairs"] == 64 * 3
    assert fp["lattice"]["v"] < 0.05 and not fp["lattice"]["on_grid"]
    bq = summarize_value_audit(rows(bf16))
    assert bq["lattice"]["v"] == 1.0 and bq["lattice"]["on_grid"] and bq["lattice"]["q1"] == 1.0
    assert bq["ties"]["tie_rate"] > 0.25 and bq["ties"]["near_tie_rate"] > 0.25        # 격자 간격 0.0078 > 형제 격차 0.003
    # 사전확률이 낮은 쌍은 경합 쌍에서 빠진다
    low = summarize_value_audit([dec("S", 1.0, [[1.0] * 4, [1.0] * 4], prior=[0.99, 0.01])])
    assert low["ties"]["contested_pairs"] == 0 and low["ties"]["tie_rate"] is None and low["ties"]["near_tie_rate"] == 1.0
    with pytest.raises(ValueAuditPrecisionError, match="격자"):
        ValueAudit().reduce(rows(bf16))
    assert ValueAudit(strict=False).reduce(rows(bf16))["lattice"]["on_grid"]
    rep = ValueAudit().render(ValueAudit().reduce(rows(f32)))
    assert lint_markdown(rep.markdown) == [] and "경합 형제 동점률" in rep.markdown


@pytest.mark.unit
def test_adapter_groups_decisions_and_drops_unfinished_runs():
    raw = [dec("A", 1.0, [[1.0] * 4, [0.9] * 4]), run_line("A"),
           dec("B", 1.0, [[1.0] * 4, [0.9] * 4]), dec("B", 2.0, [[2.0] * 4, [1.9] * 4]), run_line("B", [{"v_last": 1, "v_post": 0.5}]),
           dec("C", 1.0, [[1.0] * 4, [0.9] * 4])]                         # 런 줄이 없는 C: 중단된 런
    recs = adapt_value_audit(raw, arm="va")
    assert [r["key"]["seed"] for r in recs] == ["A", "B"]
    assert [len(r["hooks"]["value_audit"]["decisions"]) for r in recs] == [1, 2]
    assert recs[0]["schema"] == "sts2eval.run/1" and recs[0]["key"]["arm"] == "va" and recs[0]["result"]["win"] is True
    a, b = summarize_value_audit(recs), summarize_value_audit(raw[:5])
    assert a == b and a["decisions"] == 3 and a["cliff"]["real_drift"]["n"] == 1
