"""제안 5 K 암(confident_keep): 확신 전투 행의 역확률 가중(IPW) 서브샘플링.
설계: research_notes/design_proposal5_confident_keep_ooc_20261209.md 2.1–2.4(ipw_all 모드), 2.6(미니배치 크기).

prep(collect_and_prep)에서 GAE·fight_end_center·adv_n 정규화가 모두 끝난 뒤 적격 행(신선한 전투 행 중 forced·det·legacy가 아니고 pmax >= tau)을
확률 confident_keep로 남기고, 남긴 행마다 ipw = 1/confident_keep(그 밖의 행은 1.0)를 per_step["ppo_vw"]로 싣는다.
학습기(train.py)는 같은 ipw를 모든 행별 손실(정책·엔트로피·V·V_pub·HL·aux·fh·co·KL)에 곱하고 Σipw로 나눠, 기댓값이 대조군과 같다.
confident_keep == 1.0(기본)이면 이 모듈의 어떤 함수도 불리지 않고 학습 경로는 기존과 비트 동일하다."""
from __future__ import annotations

import math

import numpy as np

MODES = ("ipw_all",)
SAMPLINGS = ("bernoulli", "systematic")


def keep_k(keep: float) -> int:
    """confident_keep = 1/k 의 k(정수 >= 2). 아니면 ValueError. keep == 1.0은 호출하지 않는다(꺼짐)."""
    if not isinstance(keep, (int, float)) or isinstance(keep, bool) or not math.isfinite(keep) or not 0.0 < keep < 1.0:
        raise ValueError(f"confident_keep must be 1.0 (off) or 1/k for an integer k >= 2, got {keep!r}")
    k = round(1.0 / keep)
    if k < 2 or abs(1.0 / keep - k) > 1e-9:
        raise ValueError(f"confident_keep must be 1.0 (off) or 1/k for an integer k >= 2, got {keep!r}")
    return int(k)


def validate_confident(cfg) -> None:
    """시작 시 검증: confident_keep 은 1.0 또는 1/k(k >= 2 정수), tau ∈ (0, 1], mode·sampling 허용값, 켰을 때 범위 밖 손실과의 동시 사용 금지(설계 2.4)."""
    keep = cfg.confident_keep
    if cfg.confident_mode not in MODES:
        raise ValueError(f"confident_mode must be one of {MODES}, got {cfg.confident_mode!r}")
    if cfg.confident_sampling not in SAMPLINGS:
        raise ValueError(f"confident_sampling must be one of {SAMPLINGS}, got {cfg.confident_sampling!r}")
    if not (isinstance(cfg.confident_tau, (int, float)) and math.isfinite(cfg.confident_tau) and 0.0 < cfg.confident_tau <= 1.0):
        raise ValueError(f"confident_tau must be in (0, 1], got {cfg.confident_tau!r}")
    if keep == 1.0:
        return
    keep_k(keep)
    clash = [name for name, bad in (("combat_anchor_coef > 0", cfg.combat_anchor_coef > 0), ("ppg_every > 0", cfg.ppg_every > 0),
                                    ("combat_value_frac < 1", cfg.combat_value_frac < 1), ("macro_only_pi", cfg.macro_only_pi),
                                    ("combat_only_pi", cfg.combat_only_pi)) if bad]
    if clash:
        raise ValueError("confident_keep < 1 cannot be combined with " + ", ".join(clash))


def wants_pmax(cfg) -> bool:
    """액터가 스텝마다 pmax를 기록해야 하는가(0단계 계측 또는 confident_keep 켬)."""
    return bool(getattr(cfg, "stage0_telemetry", False)) or float(getattr(cfg, "confident_keep", 1.0)) < 1.0


def eligible_rows(pmax, macro, forced, det, legacy, tau) -> np.ndarray:
    """적격 판정(설계 2.1): 전투 행(~macro)이고 forced·det·legacy가 아니며 pmax가 유한하고 pmax >= tau. 신선도는 호출하는 쪽이 use로 거른다.
    OOC·forced·det·legacy·pmax 없음(NaN)은 항상 False(= 항상 유지, ipw 1.0)."""
    with np.errstate(invalid="ignore"):
        return ~macro & ~forced & ~det & ~legacy & np.isfinite(pmax) & (pmax >= tau)


def subsample(use: np.ndarray, elig: np.ndarray, n_rows: int, keep: float, rng: np.random.Generator, sampling: str = "bernoulli"):
    """use(신선 행 번호)에서 적격 행을 확률 keep로 남긴다. elig 는 전체 행 길이의 bool.
    반환 (use_kept, ipw_full, stats): use_kept 는 use 의 순서를 유지한 부분집합, ipw_full 은 전체 행 길이 float32(남긴 적격 행 1/keep, 그 밖 1.0)."""
    k = keep_k(keep)
    e = elig[use]
    pos = np.flatnonzero(e)
    kept_e = np.zeros(len(use), bool)
    if sampling == "systematic":
        kept_e[pos[int(rng.integers(k))::k]] = True       # 적격 행을 등장 순서로 놓고 오프셋 하나로 k번째마다: 포함 확률 정확히 1/k
    elif sampling == "bernoulli":
        kept_e[pos] = rng.random(len(pos)) < keep
    else:
        raise ValueError(f"unknown confident_sampling {sampling!r}")
    keep_mask = ~e | kept_e
    use_kept = use[keep_mask]
    ipw_full = np.ones(n_rows, np.float32)
    ipw_full[use[kept_e]] = np.float32(k)
    n_total, n_kept = len(use), len(use_kept)
    stats = {"ck_n_total": int(n_total), "ck_n_kept": int(n_kept), "ck_kappa": round(n_kept / max(n_total, 1), 6),
             "ck_kept_conf": int(kept_e.sum()), "ck_dropped_conf": int(e.sum() - kept_e.sum()),
             "ck_ipw_mean": round(float(ipw_full[use_kept].mean()), 6) if n_kept else 1.0}
    return use_kept, ipw_full, stats


def scaled_minibatch(base: int, n_total: int, n_kept: int, align: int = 1) -> int:
    """K 암의 미니배치 크기(설계 2.6): 버전당(에폭당) 옵티마이저 스텝 수를 대조군(ceil(n_total / base))과 같게 맞춘다
    (Schedule-Free Muon 의 스텝당 갱신 크기를 대조군과 같은 시간축에 둔다). 가능하면 align(DDP 세계 크기)의 배수로 올림해 분할이 고르게 나뉜다.
    n_kept == n_total 이면 base 그대로."""
    n_mb = -(-n_total // base)
    if n_kept >= n_total or n_mb <= 1 or n_kept <= 0:
        return base
    lo = -(-n_kept // n_mb)
    if align > 1:
        up = -(-lo // align) * align
        if -(-n_kept // up) == n_mb:
            return up
    size = lo
    for _ in range(64):
        if -(-n_kept // size) >= n_mb or size <= 1:
            break
        size -= 1
    return max(size, 1)


def ck_seed(cfg, version_ref: int) -> np.random.Generator:
    """서브샘플링용 전용 난수: (seed, 이 배치가 입훈하는 버전)만의 함수. 전역 np.random(미니배치 순열)을 건드리지 않고, 스레드·프로세스 조립에서 같다."""
    return np.random.default_rng(np.random.SeedSequence([int(cfg.seed) & 0xFFFFFFFF, int(version_ref) & 0xFFFFFFFF, 0x5CC0F]))
