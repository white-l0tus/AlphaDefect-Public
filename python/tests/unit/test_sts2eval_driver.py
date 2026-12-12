"""sts2eval 절편 1C: EnvPool·FrameGuard·PyDriver·ShardSink·stats (설계서 4.4–4.7절, G1-e 부정 대조, G2-c 재개 원형).

과제는 1A의 실제 `ResetSpec`을 쓴다. 계약·러너는 대본 구동을 위해 경량 스텁(설계서 4.2–4.3절 덕 타입)으로 대신한다.
실제 계약·러너까지 잇는 1A+1B+1C 종단 스모크는 test_sts2eval_integration.py에 있다.
실제 엔진 스모크(C#, fool-envd)는 `sts2env.runtime`이 실행 파일을 찾을 때만 돈다.
"""
from __future__ import annotations
import struct

import numpy as np
import pytest

from sts2env.env import EngineError
from sts2env.protocol import HEADER_INTS, DecisionKind as D, TokenKind as T
from sts2eval.envpool import (COMBAT, RUN, FrameGuard, FrameGuardError, _decode_envd)
from sts2eval.stats import diff, first_divergence, mcnemar_exact, paired_z, summarize, top2_gap, wilson

from tests.support.driver import (
    Contract,
    _rec,
    mk,
)


MAP_OK = dict(toks=(T.GLOBAL, T.ROUTE_SUMMARY, T.ROUTE_SUMMARY))


# --------------------------------------------------------- FrameGuard ----

@pytest.mark.unit
def test_guard_accepts_valid_frames():
    g = FrameGuard(Contract())
    g.check(mk(D.MAP, 3, **MAP_OK), RUN)
    g.check(mk(D.COMBAT, 2), COMBAT)
    g.check(mk(D.GAME_OVER, 0, done=True), RUN)


@pytest.mark.unit
def test_guard_map_without_route_summary_raises():
    with pytest.raises(FrameGuardError, match="경로 요약"):
        FrameGuard(Contract()).check(mk(D.MAP, 3), RUN)
    FrameGuard(Contract(route_summary=False)).check(mk(D.MAP, 3), RUN)     # 계약이 요구하지 않으면 통과


@pytest.mark.unit
@pytest.mark.parametrize("kind", [None, True, "run", 2, -1])
def test_guard_modeless_frame_raises(kind):
    with pytest.raises(FrameGuardError, match="런 종류"):
        FrameGuard(Contract()).check(mk(D.COMBAT, 2), kind)


@pytest.mark.unit
@pytest.mark.parametrize("dk", [D.MAP, D.SHOP, D.REST_SITE, D.EVENT, D.TREASURE])
def test_guard_run_frame_under_combat_kind_raises(dk):
    with pytest.raises(FrameGuardError, match="런 전용 결정"):
        FrameGuard(Contract()).check(mk(dk, 2, combat=False, **MAP_OK), COMBAT)


@pytest.mark.unit
def test_guard_format_and_corruption():
    with pytest.raises(FrameGuardError, match="관측 형식"):
        FrameGuard(Contract()).check(mk(fmt=29), RUN)
    o = mk(D.COMBAT, 3)
    o.header[3] = 4
    with pytest.raises(FrameGuardError, match="프레임 파손"):
        FrameGuard(Contract()).check(o, RUN)


@pytest.mark.unit
def test_guard_privileged_first_frames():
    with pytest.raises(FrameGuardError, match="특권"):
        FrameGuard(Contract()).check(mk(priv=True), RUN)
    with pytest.raises(FrameGuardError, match="특권"):
        FrameGuard(Contract()).check(mk(D.EVENT, 2, combat=False, toks=(T.GLOBAL, T.FUTURE_CONTENT)), RUN)
    g = FrameGuard(Contract(), priv_frames=3)
    for _ in range(3):
        g.check(mk(), RUN)
    g.check(mk(priv=True), RUN)            # 첫 N프레임만 본다


def _envd_body(rows, extras=(), errors=()):
    """server.rs poll 응답 형식으로 직렬화(오류 슬롯은 기본 헤더·빈 토큰)."""
    n = len(rows)
    ids = [i for i, _ in rows]
    hdr = [o.header if o is not None else np.zeros(HEADER_INTS, np.int32) for _, o in rows]
    tok = np.cumsum([0] + [len(o.tok_ints) if o is not None else 0 for _, o in rows]).astype("<i8")
    cand = np.cumsum([0] + [len(o.cand_ints) if o is not None else 0 for _, o in rows]).astype("<i8")
    live = [o for _, o in rows if o is not None]
    cat = lambda f, w, dt: np.concatenate([f(o) for o in live] or [np.zeros((0, w))]).astype(dt).tobytes()
    b = struct.pack("<I", n) + np.array(ids, "<i4").tobytes() + bytes(int(o is None) for _, o in rows)
    b += np.stack(hdr).astype("<i4").tobytes() + tok.tobytes() + cand.tobytes()
    b += cat(lambda o: o.tok_ints, 5, "<i4") + cat(lambda o: o.tok_feats[:, :22], 22, "<f4") + cat(lambda o: o.tok_priv, 2, "<f4")
    b += cat(lambda o: o.cand_ints, 5, "<i4") + cat(lambda o: o.cand_feats[:, :14], 14, "<f4")
    for recs in (extras, errors):
        b += struct.pack("<I", len(recs))
        for i, s in recs:
            b += struct.pack("<II", i, len(s.encode())) + s.encode()
    return b + struct.pack("<I", 0)


@pytest.mark.unit
def test_decode_envd_isolates_slot_errors():
    a, c = mk(D.COMBAT, 3), mk(D.MAP, 2, **MAP_OK)
    body = _envd_body([(0, a), (1, None), (2, c)], extras=[(2, '{"snapshot":"x"}')], errors=[(1, "panic")])
    got = dict(_decode_envd(body, {0, 1, 2}))
    assert isinstance(got[1], EngineError) and "panic" in str(got[1])
    assert np.array_equal(got[0].header, a.header) and got[0].num_actions == 3
    assert got[2].extra == {"snapshot": "x"} and (got[2].tok_ints[:, 0] == int(T.ROUTE_SUMMARY)).sum() == 2
    with pytest.raises(EngineError, match="슬롯 불일치"):
        _decode_envd(body, {0, 1})


# -------------------------------------------------------------- stats ----

@pytest.mark.unit
def test_wilson_and_mcnemar_and_paired_z():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.40383) < 1e-4 and abs(hi - 0.59617) < 1e-4
    assert wilson(0, 0) == (0.0, 1.0) and wilson(0, 10)[0] == 0.0
    assert mcnemar_exact(0, 0) == 1.0 and abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12 and mcnemar_exact(5, 5) == 1.0
    assert 0.0 < mcnemar_exact(3000, 2800) < 0.01                    # 큰 n에서도 넘침 없음
    z = paired_z([1, 1, 0, 1], [0, 1, 0, 0])
    assert abs(z["mean"] - 0.5) < 1e-12 and z["n"] == 4 and z["ci95"][0] < 0.5 < z["ci95"][1]


@pytest.mark.unit
def test_diff_pairs_by_seed_ignoring_arm():
    a = [dict(_rec(s, w), key=dict(_rec(s)["key"], arm="ad")) for s, w in [("A", 1), ("B", 1), ("C", 0), ("D", 1), ("X", 1)]]
    b = [dict(_rec(s, w), key=dict(_rec(s)["key"], arm="greedy")) for s, w in [("A", 1), ("B", 0), ("C", 0), ("D", 0), ("Y", 0)]]
    a[0]["trace"] = {"hash": "11", "n": 3, "actions": [0, 1, 2]}
    b[0]["trace"] = {"hash": "22", "n": 3, "actions": [0, 2, 2]}
    r = diff(a, b, ident_a={"arm": "ad", "contract": "x"}, ident_b={"arm": "greedy", "contract": "x"})
    assert r["identity_mismatch"] == ["arm"] and r["n_pairs"] == 4 and r["only_a"] == 1 and r["only_b"] == 1
    assert r["table"] == {"both": 1, "a_only": 2, "b_only": 0, "neither": 1} and r["delta"] == 0.5
    assert r["a"]["wins"] == 3 and r["b"]["wins"] == 1 and r["mcnemar_p"] == 0.5
    assert r["same_trace"] == 3 and [v for _, v in r["diverged"]] == [1]
    assert summarize(a)["n"] == 5


@pytest.mark.unit
def test_first_divergence_and_top2_gap():
    t = lambda h, acts=None: {"trace": {"hash": h, **({"actions": acts} if acts is not None else {})}}
    assert first_divergence(t("a"), t("a")) is None
    assert first_divergence(t("a"), t("b")) == -1
    assert first_divergence(t("a", [1, 2, 3]), t("b", [1, 2, 4])) == 2
    assert first_divergence(t("a", [1, 2]), t("b", [1, 2, 3])) == 2
    assert abs(top2_gap([0.5, -np.inf, 0.49995, 0.1]) - 5e-5) < 1e-9 and top2_gap([1.0]) == np.inf
