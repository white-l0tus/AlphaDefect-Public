"""제안 5 0단계(읽기 전용 계측, config.stage0_telemetry): pmax 분포·가치 분산비·OOC 유형별 어드밴티지 분산분해·막별 OOC V_pub 설명분산.
입력 배열을 바꾸지 않고, 난수를 쓰지 않으며, 결과는 log.jsonl["stage0"]에만 간다(손실·그래디언트·어드밴티지 비트 동일).
설계: research_notes/design_proposal5_confident_keep_ooc_20261209.md 5.1절(S0-1, S0-2, S0-3, S0-4)."""
from __future__ import annotations

import numpy as np
from sts2env.protocol import DecisionKind

from .advantage import explained_variance

PMAX_TAUS = (0.90, 0.95, 0.98, 0.99)
CONF_TAU = 0.98            # 가치 분산비의 확신/비확신 경계(설계 2.1·5.2의 기본 τ)
KAPPA_POINTS = ((0.98, 0.25), (0.99, 0.25))     # (τ, keep): 예측 유지 비율 κ를 찍을 점
KIND_MIN_ROWS = 256        # N 암의 규칙: 다선택 행이 이보다 적은 유형은 OOC 전체 통계로 대체(= 유형 간 분산에서 0 기여)


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _ratio(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None or b <= 0 else _r(a / b)


def _mean_sq(x: np.ndarray) -> float | None:
    return float(np.mean(np.square(x, dtype=np.float64))) if len(x) else None


def stage0_pmax_ok(fresh, macro, forced, det, legacy, pmax) -> np.ndarray:
    """설계 2.1의 적격 행에서 'pmax >= τ'를 뺀 부분: 신선한 전투 행 중 강제 탐색·det·legacy가 아니고 pmax가 기록된 행."""
    return fresh & ~macro & ~forced & ~det & ~legacy & np.isfinite(pmax)


def pmax_stats(pmax, fresh, macro, forced, det, legacy, use) -> dict:
    """S0-1: 적격 행 중 pmax >= τ 비율 f(τ), 예측 유지 비율 κ(τ, keep) = 1 − s_e·(1 − keep)(s_e = 입훈 행 중 확신 행 비중)."""
    ok = stage0_pmax_ok(fresh, macro, forced, det, legacy, pmax)
    base = fresh & ~macro & ~forced & ~det & ~legacy        # pmax가 없는(구 액터) 행까지 포함한 분모: 커버리지 확인용
    n_ok = int(ok.sum())
    in_use = np.zeros(len(pmax), bool); in_use[use] = True
    n_use = max(int(in_use.sum()), 1)
    out: dict = {"n_combat": int((fresh & ~macro).sum()), "n_elig": n_ok,
                 "pmax_cov": _r(n_ok / base.sum()) if base.any() else None,
                 "pmax_mean": _r(float(pmax[ok].mean())) if n_ok else None}
    for tau in PMAX_TAUS:
        out[f"pmax_f{int(round(tau * 100))}"] = _r(float((pmax[ok] >= tau).mean())) if n_ok else None
    for tau, keep in KAPPA_POINTS:
        out[f"kappa_t{int(round(tau * 100))}_k{int(round(keep * 100))}"] = _r(1.0 - float((ok & in_use & (pmax >= tau)).sum()) / n_use * (1.0 - keep))
    return out


def value_ratio_stats(pmax, fresh, macro, forced, det, legacy, values, ret, w_pi, adv_n, old_logp) -> dict:
    """S0-2: 확신(pmax >= 0.98) 대 비확신 전투 행의 비. rho_v = 평균 (V − R)² 비(keep* ≈ sqrt(rho)), ret_var_ratio = Var(R) 비,
    rho_pi = 평균 (W·abs(adv_n)·(1 − π(a)))² 비(정책 그래디언트 잡음 대리)."""
    ok = stage0_pmax_ok(fresh, macro, forced, det, legacy, pmax)
    conf = ok & (pmax >= CONF_TAU); non = ok & ~(pmax >= CONF_TAU)
    res = values.astype(np.float64) - ret.astype(np.float64)
    pol = w_pi.astype(np.float64) * np.abs(adv_n.astype(np.float64)) * (1.0 - np.exp(old_logp.astype(np.float64)))
    mse_c, mse_n = _mean_sq(res[conf]), _mean_sq(res[non])
    var_c = float(np.var(ret[conf].astype(np.float64))) if conf.sum() > 1 else None
    var_n = float(np.var(ret[non].astype(np.float64))) if non.sum() > 1 else None
    pi_c, pi_n = _mean_sq(pol[conf]), _mean_sq(pol[non])
    return {"n_conf98": int(conf.sum()), "n_non98": int(non.sum()),
            "v_mse_conf": _r(mse_c), "v_mse_non": _r(mse_n), "rho_v": _ratio(mse_c, mse_n),
            "ret_var_conf": _r(var_c), "ret_var_non": _r(var_n), "ret_var_ratio": _ratio(var_c, var_n),
            "rho_pi": _ratio(pi_c, pi_n)}


def kind_variance_stats(adv, fresh, macro, legacy, multi, dec) -> dict:
    """S0-3: OOC(신선·legacy 아님) 다선택 행의 원 어드밴티지 분산을 결정 유형 평균 간 분산(between)과 전체 분산으로 분해.
    kind_between_ratio는 다선택 행이 KIND_MIN_ROWS 미만인 유형을 전체 평균으로 대체한 값(N 암 kind_center가 실제로 제거할 분산),
    kind_between_ratio_raw는 모든 유형을 쓴 값. 게이트(5.2): kind_between_ratio >= 0.05."""
    g = fresh & macro & ~legacy
    gm = g & multi
    out: dict = {"ooc_n": int(g.sum()), "ooc_n_multi": int(gm.sum())}
    per: dict = {}
    for d in np.unique(dec[g]):
        mk = gm & (dec == d); sk = g & ~multi & (dec == d)
        a = adv[mk].astype(np.float64)
        per[DecisionKind(int(d)).name] = [int(mk.sum()), int(sk.sum()), _r(a.mean()) if len(a) else None, _r(a.std()) if len(a) else None]
    out["kind"] = per       # 유형 → [다선택 행 수, 단일 선택 행 수, 다선택 행 원 어드밴티지 평균, 표준편차]
    if gm.sum() < 2:
        return {**out, "ooc_adv_var": None, "kind_between_var": None, "kind_between_ratio": None, "kind_between_ratio_raw": None}
    a = adv[gm].astype(np.float64); k = dec[gm]
    mu, tot = float(a.mean()), float(a.var())
    between = between_raw = 0.0
    for d in np.unique(k):
        ad = a[k == d]
        term = len(ad) * (float(ad.mean()) - mu) ** 2 / len(a)
        between_raw += term
        if len(ad) >= KIND_MIN_ROWS:
            between += term
    return {**out, "ooc_adv_var": _r(tot), "kind_between_var": _r(between),
            "kind_between_ratio": _ratio(between, tot), "kind_between_ratio_raw": _ratio(between_raw, tot)}


def act_ev_stats(values, ret, fresh, macro, legacy, act) -> dict:
    """S0-4: OOC(신선·legacy 아님) V_pub(= 액터가 기록한 values)의 회귀 대비 설명분산을 막(1·2·3막)별로. 막은 관측 헤더의 막(0..2로 자름)."""
    g = fresh & macro & ~legacy
    a = np.clip(act, 0, 2)
    ev, n, rv = [], [], []
    for k in range(3):
        m = g & (a == k)
        n.append(int(m.sum()))
        ev.append(explained_variance(values[m].astype(np.float64), ret[m].astype(np.float64)))
        rv.append(_r(float(np.var(ret[m].astype(np.float64)))) if m.sum() > 1 else None)
    return {"ooc_ev_act": ev, "ooc_n_act": n, "ooc_ret_var_act": rv,
            "ooc_ev_all": explained_variance(values[g].astype(np.float64), ret[g].astype(np.float64))}


def stage0_stats(*, pmax, fresh, macro, forced, det, legacy, use, adv, adv_n, ret, values, w_pi, old_logp, dec, multi, act) -> dict:
    """0단계 계측 전부: log.jsonl["stage0"]에 들어가는 dict. 모든 입력은 읽기만 한다. pmax는 float32, 기록이 없는 행(구 액터·지연 OOC 조각)은 NaN."""
    return {**pmax_stats(pmax, fresh, macro, forced, det, legacy, use),
            **value_ratio_stats(pmax, fresh, macro, forced, det, legacy, values, ret, w_pi, adv_n, old_logp),
            **kind_variance_stats(adv, fresh, macro, legacy, multi, dec),
            **act_ev_stats(values, ret, fresh, macro, legacy, act)}


def concat_pmax(trajs: list[dict]) -> np.ndarray:
    """궤적들의 pmax를 이어 붙인다. 키가 없거나 길이가 안 맞는 궤적(구 액터, 지연 OOC 조각, 계측 꺼진 액터)은 NaN."""
    return np.concatenate([np.asarray(t["pmax"], np.float32) if t.get("pmax") is not None and len(t["pmax"]) == t["len"]
                           else np.full(t["len"], np.nan, np.float32) for t in trajs]) if trajs else np.zeros(0, np.float32)
