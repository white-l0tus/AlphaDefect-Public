"""승률 구간 추정과 페어드 CRN A/B 비교(설계서 4.1절 `stats.py`, 6.4절 G1-c의 첫 분기 스텝 진단).

두 arm은 같은 시드 목록(공통 난수)으로 돌므로 시드별로 짝을 지어 McNemar(정확 이항)와 paired-z로 비교한다.
짝 키는 기록 키에서 `arm`만 뺀 것이다. 두 결과의 실행 조건(identity)이 다르면 다른 필드를 먼저 내놓는다.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from .sink import KEY_FIELDS, identity_diff, key_id

Z95 = 1.959963984540054
TIE_GAP = 1e-4          # G1-c: 이보다 작은 상위 두 로짓 격차의 분기는 "설명된 불일치"다


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p, z2 = k / n, z * z
    c = (p + z2 / (2 * n)) / (1 + z2 / n)
    h = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, c - h), min(1.0, c + h)


def summarize(records: Iterable[dict]) -> dict:
    rs = list(records)
    n, w = len(rs), sum(bool(r["result"]["win"]) for r in rs)
    lo, hi = wilson(w, n)
    return {"n": n, "wins": w, "rate": w / n if n else 0.0, "ci95": [lo, hi],
            "stuck": sum(bool(r["result"].get("stuck")) for r in rs), "err": sum(r["result"].get("err") is not None for r in rs)}


def mcnemar_exact(b: int, c: int) -> float:
    """불일치 쌍 b(A만 승), c(B만 승)의 양측 정확 이항 검정 p값."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def mcnemar_z(b: int, c: int) -> float:
    """McNemar z = (b − c) / sqrt(b + c). 불일치 쌍이 없으면 0.0(제안 6 설계서 4.2절)."""
    n = b + c
    return (b - c) / math.sqrt(n) if n else 0.0


def mcnemar_one_sided(b: int, c: int, direction: int = 1) -> float:
    """불일치 쌍 b(개입만 승), c(기준선만 승)의 단측 정확 이항 p값. direction > 0이면 H1: b > c, 아니면 H1: b < c."""
    n = b + c
    if n == 0:
        return 1.0
    k = b if direction > 0 else c            # 방향이 맞는 쪽의 수: P(X ≥ k), X ~ Bin(n, 1/2)
    return min(1.0, sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def bh_fdr(pvals: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg q값(입력 순서 그대로, 단조, 1로 잘림). 빈 입력은 빈 목록. NaN은 거부한다."""
    p = [float(x) for x in pvals]
    m = len(p)
    if any(math.isnan(x) for x in p):
        raise ValueError("bh_fdr: NaN p값")
    order = sorted(range(m), key=lambda i: p[i])
    q = [0.0] * m
    run = 1.0
    for rank in range(m, 0, -1):             # 큰 p부터 누적 최솟값
        i = order[rank - 1]
        run = min(run, p[i] * m / rank)
        q[i] = min(1.0, run)
    return q


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni 보정 p값(입력 순서 그대로, 단조, 1로 잘림)."""
    p = [float(x) for x in pvals]
    m = len(p)
    if any(math.isnan(x) for x in p):
        raise ValueError("holm: NaN p값")
    order = sorted(range(m), key=lambda i: p[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_z(xa: Sequence[float], xb: Sequence[float]) -> dict:
    d = np.asarray(xa, np.float64) - np.asarray(xb, np.float64)
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else 0.0, "se": float("nan"), "z": float("nan"), "p": float("nan"), "ci95": None}
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))
    z = m / se if se > 0 else (0.0 if m == 0 else math.copysign(math.inf, m))
    return {"n": n, "mean": m, "se": se, "z": z, "p": math.erfc(abs(z) / math.sqrt(2)), "ci95": [m - Z95 * se, m + Z95 * se]}


def pair_key(key: dict) -> str:
    return key_id({k: key.get(k) for k in KEY_FIELDS if k != "arm"})


def first_divergence(ra: dict, rb: dict) -> int | None:
    """두 기록의 행동 열이 처음 갈린 스텝. 궤적 해시가 같으면 None, 행동 열이 없어 모르면 -1."""
    ta, tb = ra.get("trace") or {}, rb.get("trace") or {}
    if ta.get("hash") is not None and ta.get("hash") == tb.get("hash"):
        return None
    aa, ab = ta.get("actions"), tb.get("actions")
    if aa is None or ab is None:
        return -1
    for i, (x, y) in enumerate(zip(aa, ab)):
        if x != y:
            return i
    return None if len(aa) == len(ab) else min(len(aa), len(ab))


def top2_gap(logits: Sequence[float]) -> float:
    """첫 분기 스텝의 상위 두 로짓 격차(무효 후보 -inf 제외). 격차가 `TIE_GAP` 미만이면 근접 동점에 의한 분기다."""
    x = np.asarray(logits, np.float64)
    v = np.sort(x[np.isfinite(x)])
    return float(v[-1] - v[-2]) if len(v) >= 2 else math.inf


def diff(a: Iterable[dict], b: Iterable[dict], *, ident_a: dict | None = None, ident_b: dict | None = None) -> dict:
    """페어드 A/B 비교. `delta`는 A 승률 − B 승률(짝이 된 런만)."""
    ia, ib = {pair_key(r["key"]): r for r in a}, {pair_key(r["key"]): r for r in b}
    both = sorted(ia.keys() & ib.keys())
    wa = [bool(ia[k]["result"]["win"]) for k in both]
    wb = [bool(ib[k]["result"]["win"]) for k in both]
    t = {"both": sum(x and y for x, y in zip(wa, wb)), "a_only": sum(x and not y for x, y in zip(wa, wb)),
         "b_only": sum(y and not x for x, y in zip(wa, wb)), "neither": sum(not x and not y for x, y in zip(wa, wb))}
    div = {k: first_divergence(ia[k], ib[k]) for k in both}
    return {"identity_mismatch": identity_diff(ident_a, ident_b) if ident_a is not None and ident_b is not None else [],
            "n_pairs": len(both), "only_a": len(ia.keys() - ib.keys()), "only_b": len(ib.keys() - ia.keys()),
            "a": summarize(ia[k] for k in both), "b": summarize(ib[k] for k in both), "table": t,
            "delta": (sum(wa) - sum(wb)) / len(both) if both else 0.0,
            "mcnemar_p": mcnemar_exact(t["a_only"], t["b_only"]), "paired_z": paired_z(wa, wb),
            "same_trace": sum(v is None for v in div.values()),
            "diverged": sorted(([k, v] for k, v in div.items() if v is not None), key=lambda x: x[0])}
