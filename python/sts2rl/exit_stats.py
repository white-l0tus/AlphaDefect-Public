"""ExIt Gate 0 v2 통계·판정(설계 `design_exit_gate0_v2_20261209.md` 6절). numpy와 표준 라이브러리만 쓰는 순수 함수.

표본 x_i는 레코드 i의 보류 평균 이득, 군집은 런(run_id)이다. 같은 런의 전투들은 덱·유물을 공유하므로 판정은 런 군집으로 한다.
  se_cl = sqrt(G/(G−1) × Σ_g S_g²) / n,  S_g = Σ_{i∈g}(x_i − mean)      (CR1 샌드위치)
"""
from __future__ import annotations

import math

import numpy as np

T_CAP = 1e6                     # 분산 0인 짝지은 차의 t(JSON에 Infinity를 쓰지 않는다)

# 6.2 품질 기준
Q1_MIN_RECORDS, Q1_MIN_RUNS = 150, 60
Q2_MIN_Z = 3.0
Q3_MIN_MEAN, Q3_MIN_LOWER = 0.030, 0.015
Q4_MAX_RATE, Q4_MAX_UPPER = 0.05, 0.10
Q5_MIN_SHRINK = 0.5
Q6_MIN_RECORDS, Q6_MIN_Z = 25, 1.64
Q7_MIN_Z, Q7_MIN_SLOPE = 2.0, 0.5
# 6.4 수율 → 판정 분기
Y_ONLINE, Y_THROTTLED, Y_OFFLINE = 400.0, 200.0, 100.0
GROUPS = ("A1", "A2", "A3")


def paired_stats(x, y) -> dict:
    """짝지은 차 x − y의 n, 평균, 표준오차, t. n < 2면 se·t는 0."""
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64)
    if d.ndim != 1 or not len(d):
        raise ValueError("paired_stats: 길이가 같은 비어 있지 않은 1차원 표본이 필요하다")
    n, mean = len(d), float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if se > 1e-12:
        t = max(-T_CAP, min(T_CAP, mean / se))
    else:
        se, t = 0.0, math.copysign(T_CAP, mean) if n > 1 and abs(mean) > 1e-12 else 0.0
    return {"n": n, "mean": mean, "se": se, "t": float(t)}


# ---------------------------------------------------------------- 군집 강건 통계

def _group(clusters) -> tuple[np.ndarray, np.ndarray]:
    ids, inv = np.unique(np.asarray([str(c) for c in clusters]), return_inverse=True)
    return ids, inv


def cluster_stats(x, clusters) -> dict:
    """CR1 군집 강건 평균 통계. G < 2면 se_cl·z_cl은 0(판정 불가)이고 `degenerate`가 참이다."""
    x = np.asarray(x, np.float64)
    if x.ndim != 1 or not len(x) or len(x) != len(clusters):
        raise ValueError("cluster_stats: x와 clusters는 길이가 같고 비어 있지 않아야 한다")
    n, mean = len(x), float(x.mean())
    _, inv = _group(clusters)
    G = int(inv.max()) + 1
    s = np.bincount(inv, weights=x - mean, minlength=G)
    se_naive = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if G < 2:
        return {"n": n, "G": G, "mean": mean, "se_cl": 0.0, "z_cl": 0.0, "se_naive": se_naive, "deff": 1.0, "n_eff": float(n),
                "degenerate": True}
    se_cl = math.sqrt(G / (G - 1) * float((s ** 2).sum())) / n
    z = max(-T_CAP, min(T_CAP, mean / se_cl)) if se_cl > 1e-12 else (math.copysign(T_CAP, mean) if abs(mean) > 1e-12 else 0.0)
    deff = (se_cl / se_naive) ** 2 if se_naive > 1e-12 else 1.0
    return {"n": n, "G": G, "mean": mean, "se_cl": se_cl, "z_cl": float(z), "se_naive": se_naive, "deff": deff,
            "n_eff": n / deff if deff > 1e-12 else float(n), "degenerate": False}


def cluster_bootstrap(x, clusters, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> dict:
    """런(군집) 단위 부트스트랩: 평균의 양측 level 구간 하한·상한과 역행률(x < 0 비율)의 level 단측 상한."""
    x = np.asarray(x, np.float64)
    _, inv = _group(clusters)
    G = int(inv.max()) + 1
    run_n = np.bincount(inv, minlength=G).astype(np.float64)
    run_sum = np.bincount(inv, weights=x, minlength=G)
    run_neg = np.bincount(inv, weights=(x < 0).astype(np.float64), minlength=G)
    rng = np.random.default_rng(seed)
    means, regs = np.empty(n_boot), np.empty(n_boot)
    step = max(1, 4_000_000 // G)                     # 메모리: 한 번에 step × G 인덱스
    for lo in range(0, n_boot, step):
        hi = min(n_boot, lo + step)
        idx = rng.integers(0, G, size=(hi - lo, G))
        cnt = run_n[idx].sum(1)
        means[lo:hi] = run_sum[idx].sum(1) / cnt
        regs[lo:hi] = run_neg[idx].sum(1) / cnt
    a = (1 - level) / 2
    return {"n_boot": n_boot, "mean_lo": float(np.quantile(means, a)), "mean_hi": float(np.quantile(means, 1 - a)),
            "regression_upper": float(np.quantile(regs, level))}


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
                        for i in range(k + 1)))


def clopper_pearson_upper(k: int, n: int, level: float = 0.95) -> float:
    """k/n의 Clopper–Pearson 단측 level 상한(0/16 → 0.171). 이분법으로 P(X ≤ k | p) = 1 − level을 푼다."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > 1 - level:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2)


# ---------------------------------------------------------------- 품질 기준 Q1–Q7

def record_quality(recs: list[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    """recs: {"run", "group", "gain"(보류 평균 이득), "gain_all"(선별 평균 이득), "t"(보류 t)}.

    Q1–Q6와 보조 지표(shrink, 유의한 역행 수, 전투 군집 값)를 낸다. Q7(종단 진실 감사)은 `truth_verdict`가 따로 낸다.
    """
    n = len(recs)
    if not n:
        empty = {"n": 0, "runs": 0}
        return {"n": 0, "runs": 0, "checks": {f"Q{i}": False for i in (1, 2, 3, 4, 5, 6)}, "groups": {}, "stats": empty,
                "mean": 0.0, "z_cl": 0.0, "shrink": 0.0, "regressions": 0, "significant_regressions": 0}
    gain = np.array([r["gain"] for r in recs], np.float64)
    runs = [r["run"] for r in recs]
    cs = cluster_stats(gain, runs)
    boot = cluster_bootstrap(gain, runs, n_boot, seed) if cs["G"] >= 2 else {"mean_lo": float(gain.mean()), "mean_hi": float(gain.mean()),
                                                                          "regression_upper": 1.0, "n_boot": 0}
    reg = int((gain < 0).sum())
    sel = float(np.mean([r["gain_all"] for r in recs]))
    shrink = float(gain.mean() / sel) if abs(sel) > 1e-12 else 0.0
    sig = int(sum(1 for r in recs if r.get("t", 0.0) <= -1.64))
    cp = clopper_pearson_upper(reg, n)
    groups = {}
    for g in GROUPS:
        sub = [r for r in recs if r["group"] == g]
        if len(sub) < Q6_MIN_RECORDS:
            groups[g] = {"n": len(sub), "decided": False, "pass": False}
            if sub:
                c = cluster_stats([r["gain"] for r in sub], [r["run"] for r in sub])
                groups[g].update(mean=c["mean"], z_cl=c["z_cl"], G=c["G"])
            continue
        c = cluster_stats([r["gain"] for r in sub], [r["run"] for r in sub])
        groups[g] = {"n": len(sub), "decided": True, "mean": c["mean"], "z_cl": c["z_cl"], "G": c["G"],
                     "pass": c["mean"] > 0 and c["z_cl"] >= Q6_MIN_Z}
    checks = {
        "Q1": n >= Q1_MIN_RECORDS and cs["G"] >= Q1_MIN_RUNS,
        "Q2": cs["z_cl"] >= Q2_MIN_Z,
        "Q3": cs["mean"] >= Q3_MIN_MEAN and boot["mean_lo"] >= Q3_MIN_LOWER,
        "Q4": reg / n <= Q4_MAX_RATE and cp <= Q4_MAX_UPPER,
        "Q5": shrink >= Q5_MIN_SHRINK,
        "Q6": all(v["pass"] for v in groups.values() if v["decided"]) and any(v["decided"] for v in groups.values()),
    }
    combat = [str(r.get("combat", i)) for i, r in enumerate(recs)]
    return {"n": n, "runs": cs["G"], "mean": cs["mean"], "z_cl": cs["z_cl"], "se_cl": cs["se_cl"], "deff": cs["deff"], "n_eff": cs["n_eff"],
            "z_combat": cluster_stats(gain, combat)["z_cl"] if len(set(combat)) >= 2 else 0.0,
            "bootstrap": boot, "regressions": reg, "regression_rate": reg / n, "regression_cp_upper": cp,
            "significant_regressions": sig, "shrink": shrink, "selection_mean": sel, "groups": groups, "checks": checks,
            "stats": cs}


def truth_verdict(truth_gain, holdout_gain, runs) -> dict:
    """Q7(3.5절): 종단 이득의 군집 강건 평균 > 0(z_cl ≥ 2.0)이고, 종단 이득을 p_cal 보류 이득에 회귀한 기울기 ≥ 0.5."""
    t, h = np.asarray(truth_gain, np.float64), np.asarray(holdout_gain, np.float64)
    if not len(t) or len(t) != len(h):
        return {"n": 0, "pass": False, "z_cl": 0.0, "slope": 0.0, "mean": 0.0}
    cs = cluster_stats(t, runs)
    var = float(((h - h.mean()) ** 2).sum())
    slope = float(((h - h.mean()) * (t - t.mean())).sum() / var) if var > 1e-18 else 0.0
    ok = cs["mean"] > 0 and cs["z_cl"] >= Q7_MIN_Z and slope >= Q7_MIN_SLOPE
    return {"n": len(t), "mean": cs["mean"], "z_cl": cs["z_cl"], "G": cs["G"], "slope": slope, "pass": bool(ok)}


# ---------------------------------------------------------------- 수율·판정 트리

def yield_per_gpu_hour(n_records: int, elapsed_s: float, n_gpus: int = 1, teacher_share: float = 1.0) -> float:
    """records / GPU시간 × 교사가 쓸 수 있는 GPU 비율(6.4: 교사 예산 기준 Y)."""
    hours = max(elapsed_s, 1e-9) / 3600.0 * max(1, n_gpus)
    return float(n_records / hours * teacher_share)


def reuse_stats(y: float, versions_per_hour: float = 200.0, batch: int = 32, max_age: int = 400) -> dict:
    """R = B × V / Y(레코드당 재사용 횟수), N = Y × max_age / V(정상 상태 버퍼 크기)."""
    return {"R": batch * versions_per_hour / y if y > 0 else math.inf, "N": y * max_age / versions_per_hour}


def verdict(quality: dict, validity: dict, y: float, truth: dict | None = None) -> dict:
    """6.5 판정 트리. validity: {"ok": bool, "reasons": [...]}.

    INVALID → NO-GO(품질) → NO-GO(비용, Y<100) → GO_OFFLINE_KL → GO_THROTTLED_ONLINE → GO_ONLINE.
    GO 분기는 Q6을 통과한 판정 묶음이 2개 이상이어야 하며, 그 묶음의 트리거만 켠다.
    """
    checks = dict(quality["checks"])
    checks["Q7"] = bool(truth and truth.get("pass"))
    failed = [k for k, v in checks.items() if not v]
    passing = [g for g, v in quality["groups"].items() if v.get("decided") and v.get("pass")]
    out = {"checks": checks, "failed": failed, "active_groups": passing, "Y": y}
    if not validity["ok"]:
        return {**out, "verdict": "INVALID", "reason": "유효성 위반: " + "; ".join(validity["reasons"]), "extend_runs": False}
    if failed:
        return {**out, "verdict": "NO-GO", "reason": "품질 미달: " + ",".join(failed), "extend_runs": failed == ["Q1"]}
    if len(passing) < 2:
        return {**out, "verdict": "NO-GO", "reason": f"Q6 통과 판정 묶음 {len(passing)}개 < 2", "extend_runs": False}
    if y >= Y_ONLINE:
        return {**out, "verdict": "GO_ONLINE", "reason": f"Y={y:.0f} ≥ {Y_ONLINE:.0f}", "extend_runs": False}
    if y >= Y_THROTTLED:
        return {**out, "verdict": "GO_THROTTLED_ONLINE", "reason": f"{Y_THROTTLED:.0f} ≤ Y={y:.0f} < {Y_ONLINE:.0f}", "extend_runs": False,
                "step_period_versions": math.ceil(Y_ONLINE / max(y, 1e-9))}
    if y >= Y_OFFLINE:
        return {**out, "verdict": "GO_OFFLINE_KL", "reason": f"{Y_OFFLINE:.0f} ≤ Y={y:.0f} < {Y_THROTTLED:.0f}", "extend_runs": False}
    return {**out, "verdict": "NO-GO", "reason": f"비용 불합격 Y={y:.0f} < {Y_OFFLINE:.0f}", "extend_runs": False}
