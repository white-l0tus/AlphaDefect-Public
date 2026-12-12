"""제안 5 K 암(confident_keep, ipw_all 모드)의 테스트.

  python -m pytest -q python/tests/unit/test_prop5_arm_k.py

엔진·GPU 없이 합성 궤적과 작은 실제 네트로 확인한다:
  - 설정 검증: confident_keep 은 1.0(꺼짐) 또는 1/k(k >= 2 정수), tau·mode·sampling 허용값, 범위 밖 손실과의 동시 사용 금지, 액터의 pmax 기록 조건
  - 꺼짐(1.0) 비트 동일: prep 결과(배열 전부·전역 np.random 소비), per_step 에 새 키 없음, 실제 train.main 의 로그·체크포인트가 켬-무효(ω = 1) 경로와 허용오차 이내
  - 적격 판정: OOC·forced·det·legacy·pmax 없음(NaN)은 항상 유지되고 ipw = 1.0, 적격 행만 1/keep, adv_n·ret·GAE 는 대조군과 동일(드롭은 정규화 뒤)
  - 비편향성: 포함 확률(베르누이·체계 추출) 정확성, 몬테카를로로 Σipw·x 와 Σipw·x / Σipw 가 전체 값과 1% 이내, 실제 train.main 의 손실·그래디언트 평균이 대조군과 일치
  - 미니배치 크기: 버전당 스텝 수가 대조군과 같고 DDP 세계 크기의 배수, KL 가중, DDP 2·3랭크 패리티
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from tests.support.prop5_arm_k import (
    _items,
    _prep,
    _rng_sig,
)


from sts2rl import confident_keep as CK  # noqa: E402
from sts2rl import ddp  # noqa: E402
from sts2rl import stage0 as S0  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from tests.support.batches import PREP_KW, ListSource, make_cfg, same  # noqa: E402


# ---------------------------------------------------------------- 설정 검증

@pytest.mark.unit
@pytest.mark.parametrize("keep", [0.5, 0.25, 1 / 3, 0.125, 1 / 7, 1 / 16])
def test_validation_accepts_inverse_integers(keep):
    cfg = TrainConfig()
    cfg.confident_keep = keep
    cfg.check_confident()
    assert CK.keep_k(keep) == round(1 / keep) >= 2


@pytest.mark.unit
@pytest.mark.parametrize("keep", [0.3, 0.0, -0.5, 1.5, 0.75, 0.6, 2.0, 0.9999, 0.3333, float("nan"), float("inf")])
def test_validation_rejects_non_inverse_integers(keep):
    cfg = TrainConfig()
    cfg.confident_keep = keep
    with pytest.raises(ValueError):
        cfg.check_confident()


@pytest.mark.unit
def test_validation_defaults_and_other_fields():
    cfg = TrainConfig()
    assert (cfg.confident_keep, cfg.confident_tau, cfg.confident_mode) == (1.0, 0.98, "ipw_all")
    assert cfg.confident_sampling == "bernoulli"
    cfg.check_confident()                       # 기본값(꺼짐)은 통과
    for k, v in (("confident_mode", "pi_only_mask"), ("confident_mode", "drop"), ("confident_sampling", "stratified"),
                 ("confident_tau", 0.0), ("confident_tau", 1.5), ("confident_tau", float("nan"))):
        bad = TrainConfig()
        setattr(bad, k, v)
        with pytest.raises(ValueError):
            bad.check_confident()
    for k, v in (("combat_anchor_coef", 0.1), ("ppg_every", 4), ("combat_value_frac", 0.5), ("macro_only_pi", True), ("combat_only_pi", True)):
        bad = TrainConfig()
        bad.confident_keep = 0.5
        setattr(bad, k, v)
        with pytest.raises(ValueError, match="cannot be combined"):
            bad.check_confident()
        off = TrainConfig()
        setattr(off, k, v)
        off.check_confident()                   # 꺼져 있으면 기존 설정과의 조합에 영향 없음


@pytest.mark.unit
@pytest.mark.parametrize("sampling", ["bernoulli", "systematic"])
def test_eligibility_never_drops_protected_rows(sampling):
    kw = dict(confident_keep=0.5, confident_tau=0.98, confident_sampling=sampling)
    np.random.seed(5)
    ctl = _prep(make_cfg(), n_batches=2)
    r_ctl = _rng_sig()
    np.random.seed(5)
    ckb = _prep(make_cfg(**kw), n_batches=2)
    r_ck = _rng_sig()
    assert np.array_equal(r_ctl[0], r_ck[0]) and r_ctl[1] == r_ck[1]        # 전역 np.random(미니배치 순열) 소비량 동일: 서브샘플링은 전용 난수만 쓴다
    saw = {"kept": 0, "dropped": 0, "nan": 0, "forced": 0, "det": 0, "legacy": 0, "macro": 0}
    for c, k in zip(ctl, ckb):
        # 드롭은 GAE·fight_end_center·adv_n 정규화 뒤: 이 모든 배열이 대조군과 비트 동일
        for name in ("adv", "ret", "adv_n", "macro", "fresh", "forced", "legacy", "det", "w_pi", "actions", "old_logp", "beh_logp", "fight_end"):
            same(getattr(c, name), getattr(k, name), name)
        same(c.data, k.data, "data")
        pmax = S0.concat_pmax(k.trajs)
        elig = k.fresh & ~k.macro & ~k.forced & ~k.det & ~k.legacy & np.isfinite(pmax) & (pmax >= 0.98)
        assert elig.any() and (k.fresh & ~elig).any()
        use0, use = c.use, k.use
        assert np.array_equal(use0, np.flatnonzero(c.fresh)) and np.all(np.diff(use) > 0) and np.all(np.isin(use, use0))
        ipw = k.per_step["ppo_vw"]
        assert ipw.dtype == np.float32 and len(ipw) == len(k.fresh)
        prot = np.flatnonzero(k.fresh & ~elig)
        assert np.all(np.isin(prot, use))                                       # OOC·forced·det·legacy·NaN pmax·pmax < tau: 절대 드롭되지 않음
        assert np.all(ipw[prot] == 1.0)
        assert np.all(ipw[use[elig[use]]] == 2.0)                               # 남은 적격 행은 1/keep = 2
        assert np.all(ipw[use[~elig[use]]] == 1.0)
        saw["kept"] += int(elig[use].sum()); saw["dropped"] += int(elig[use0].sum() - elig[use].sum())
        for key, m in (("nan", ~np.isfinite(pmax) & k.fresh & ~k.macro), ("forced", k.forced & k.fresh), ("det", k.det & k.fresh),
                       ("legacy", k.legacy & k.fresh), ("macro", k.macro & k.fresh)):
            assert np.all(np.isin(np.flatnonzero(m), use)) and np.all(ipw[m] == 1.0)
            saw[key] += int(m.sum())
        # 통계
        s = k.ck
        assert s["ck_n_total"] == len(use0) and s["ck_n_kept"] == len(use) == k.N
        assert s["ck_kappa"] == pytest.approx(len(use) / len(use0), abs=1e-6)
        assert s["ck_kept_conf"] == int(elig[use].sum()) and s["ck_dropped_conf"] == int(elig[use0].sum() - elig[use].sum())
        assert s["ck_ipw_mean"] == pytest.approx(float(ipw[use].mean()), abs=1e-5)
        assert ipw[use].sum() == pytest.approx(len(use0), rel=0.15)             # Σipw ≈ 처리 행 수(역확률 가중의 기댓값)
        json.dumps(s)
        # per_step: 정책·KL·보조·fh·co 열에 ipw 가 곱해짐, 원 배열은 불변
        assert np.array_equal(k.per_step["ppo_w"], c.per_step["ppo_w"] * ipw)
        assert np.array_equal(k.per_step["ppo_klw"], c.per_step["ppo_klw"] * ipw)
        for key in ("aux_m", "fh_m", "co_m"):
            assert np.array_equal(k.per_step[key], c.per_step[key] * ipw), key
        for key in ("ppo_a", "ppo_olp", "ppo_adv", "ppo_ret", "ppo_klp", "ppo_g", "aux_win", "fh_y", "co_hp"):
            assert np.array_equal(k.per_step[key], c.per_step[key]), key
        assert np.array_equal(k.w_pi, c.w_pi)
        if sampling == "bernoulli":
            assert 0 < s["ck_dropped_conf"]
    assert all(v > 0 for v in saw.values()), saw                                # 모든 면제 범주가 실제로 검증됨
    # 같은 (seed, version)이면 같은 마스크, 버전이 다르면 다른 마스크
    again = _prep(make_cfg(**kw), n_batches=2)
    for a, b in zip(ckb, again):
        assert np.array_equal(a.use, b.use) and np.array_equal(a.per_step["ppo_vw"], b.per_step["ppo_vw"])
    other = _prep(make_cfg(**kw), n_batches=1, version=11)[0]
    assert not np.array_equal(other.use, ckb[0].use)


@pytest.mark.unit
def test_eligibility_helper_edge_cases():
    pmax = np.array([1.0, 0.98, 0.9799, np.nan, 1.0, 1.0, 1.0, 1.0, 0.0], np.float32)
    z = np.zeros(len(pmax), bool)
    macro, forced, det, legacy = z.copy(), z.copy(), z.copy(), z.copy()
    macro[4] = forced[5] = det[6] = legacy[7] = True
    el = CK.eligible_rows(pmax, macro, forced, det, legacy, 0.98)
    assert el.tolist() == [True, True, False, False, False, False, False, False, False]      # pmax >= tau 경계 포함, NaN 제외
    assert not CK.eligible_rows(np.full(5, np.nan, np.float32), z[:5], z[:5], z[:5], z[:5], 0.5).any()


# ---------------------------------------------------------------- 포함 확률과 비편향성

class _Offset:
    """체계 추출의 오프셋을 고정하는 난수 대역."""
    def __init__(self, o): self.o = o
    def integers(self, k): return self.o


@pytest.mark.unit
@pytest.mark.parametrize("k", [2, 3, 4])
def test_systematic_each_row_included_exactly_once_over_offsets(k):
    rng = np.random.default_rng(0)
    n = 211
    elig = rng.random(n) < 0.6
    use = np.arange(n)
    count = np.zeros(n)
    sizes = []
    for o in range(k):
        kept, ipw, st = CK.subsample(use, elig, n, 1.0 / k, _Offset(o), "systematic")
        count[kept] += 1
        sizes.append(st["ck_kept_conf"])
        assert np.all(ipw[kept][elig[kept]] == k) and np.all(ipw[kept][~elig[kept]] == 1.0)
    assert np.all(count[~elig] == k)                         # 면제 행은 모든 오프셋에서 유지
    assert np.all(count[elig] == 1)                          # 적격 행은 오프셋 k가지 중 정확히 한 번
    n_e = int(elig.sum())
    assert set(sizes) <= {n_e // k, -(-n_e // k)} and sum(sizes) == n_e


@pytest.mark.unit
@pytest.mark.parametrize("sampling", ["bernoulli", "systematic"])
def test_monte_carlo_unbiased_sums_and_self_normalized_means(sampling):
    """T5(식 수준): 고정 배치에서 드롭 난수 4,000회, Σipw·x 와 Σipw·x / Σipw 의 평균이 전체 합·평균과 1% 이내."""
    rng = np.random.default_rng(1)
    n, keep, draws = 3000, 0.5, 4000
    elig = rng.random(n) < 0.6
    x = rng.gamma(2.0, 1.0, n) * (1 + 2 * elig)              # 적격 행과 비적격 행의 값 분포가 다름(상태 의존 가중이 편향을 만들 수 있는 최악 형태)
    use = np.arange(n)
    num, ratio, kappa = [], [], []
    gen = np.random.default_rng(2)
    for _ in range(draws):
        kept, ipw, st = CK.subsample(use, elig, n, keep, gen, sampling)
        w = ipw[kept].astype(np.float64)
        num.append((w * x[kept]).sum()); ratio.append((w * x[kept]).sum() / w.sum()); kappa.append(st["ck_kappa"])
    assert abs(np.mean(num) / x.sum() - 1) < 0.01
    assert abs(np.mean(ratio) / x.mean() - 1) < 0.01
    assert abs(np.mean(kappa) - (1 - elig.mean() * (1 - keep))) < 0.005
    # 행별 포함 확률은 정확히 keep
    inc = np.zeros(n)
    gen = np.random.default_rng(3)
    for _ in range(draws):
        kept, _, _ = CK.subsample(use, elig, n, keep, gen, sampling)
        inc[kept] += 1
    assert np.all(inc[~elig] == draws)
    assert abs(inc[elig].mean() / draws - keep) < 0.01 and np.abs(inc[elig] / draws - keep).max() < 0.06


@pytest.mark.unit
def test_scaled_minibatch_keeps_step_count_and_alignment():
    rng = np.random.default_rng(0)
    cases = [(4096, 524288, 400000, 4), (4096, 524288, 347000, 3), (6144, 524288, 262144, 4), (2048, 100000, 61234, 1), (4096, 524288, 524288, 4)]
    cases += [(int(rng.integers(64, 4096)), int(rng.integers(20000, 600000)), 0, int(rng.integers(1, 5))) for _ in range(200)]
    for base, total, kept, ws in cases:
        if kept == 0:
            kept = int(total * rng.uniform(0.5, 1.0))
        mb = CK.scaled_minibatch(base, total, kept, ws)
        n_mb = -(-total // base)
        steps = -(-kept // mb)
        window = kept / (n_mb * (n_mb - 1)) if n_mb > 1 else float("inf")        # 스텝 수가 정확히 n_mb 가 되는 미니배치 크기 구간의 폭
        if window >= max(ws, 1):
            assert steps == n_mb, (base, total, kept, ws, mb)                    # 에폭당 옵티마이저 스텝 수가 대조군과 같음(정렬 가능한 구간이 있으면 항상)
            assert mb == base or mb % ws == 0
        elif window >= 1:
            assert steps == n_mb, (base, total, kept, ws, mb)
        else:
            assert abs(steps - n_mb) <= 1 + int(1 / max(window, 1e-9))           # 정수 크기로는 불가능한 극단적 설정(스텝 수 수천): 가장 가까운 값
        assert mb <= base
    assert CK.scaled_minibatch(4096, 524288, 524288, 4) == 4096                          # 안 솎았으면 그대로
    assert CK.scaled_minibatch(4096, 1000, 400, 2) == 4096                               # 작은 배치(스텝 1개)는 그대로
    assert CK.scaled_minibatch(100, 50, 0, 1) == 100


@pytest.mark.unit
def test_host_count_columns_and_batch_counts_vw():
    """호스트 집계 열(ipw 정수값)이 None 이 아니고, vw 가 미니배치 전역 Σppo_vw 이며 ppo_vw 가 없으면 행 수와 같다."""
    items = _items(seed=4, n_groups=10, n_combat=20)
    B = T.collect_and_prep(T.PrepState(), ListSource(items), 10, make_cfg(confident_keep=0.5, batch_steps=300), **PREP_KW)
    cols = ddp.host_count_columns(B.data, B.per_step)
    assert cols is not None and cols.shape[1] == 6
    idx = B.use[:50]
    out = ddp.host_batch_counts(cols, idx)
    assert len(out) == len(ddp.BatchCounts._fields) == 7 and out[5] == 50
    assert out[6] == pytest.approx(B.per_step["ppo_vw"][idx].sum()) and out[0] == pytest.approx(B.per_step["ppo_w"][idx].sum())
    ctl = T.collect_and_prep(T.PrepState(), ListSource(_items(seed=4, n_groups=10, n_combat=20)), 10, make_cfg(batch_steps=300), **PREP_KW)
    cols0 = ddp.host_count_columns(ctl.data, ctl.per_step)
    assert ddp.host_batch_counts(cols0, ctl.use[:50])[6] == 50


@pytest.mark.unit
def test_stats_fuse_signature_stable_and_ipw_branch():
    """pub_stats_step: w=None 이면 기존과 같은 길이·값, w 가 있으면 끝에 (Σw·e², Σw) 두 칸(그래프 분기는 인자 유무로만 갈림)."""
    from sts2rl.stats_fuse import pub_stats_step
    g = torch.Generator().manual_seed(0)
    pub, R, v = torch.randn(17, generator=g), torch.randn(17, generator=g), torch.randn(17, generator=g)
    w = torch.randint(1, 4, (17,), generator=g).float()
    bad = torch.zeros(())
    base = pub_stats_step(pub, R, v, bad)
    assert base.shape == (3,) and torch.equal(pub_stats_step(pub, R, v, bad, None, None, None), base)
    ipw = pub_stats_step(pub, R, v, bad, None, None, w)
    assert ipw.shape == (5,) and torch.equal(ipw[:3], base)
    assert ipw[3].item() == pytest.approx(float((w * (pub - R) ** 2).sum()), rel=1e-6) and ipw[4].item() == float(w.sum())
    assert torch.all(pub_stats_step(pub, R, v, torch.ones(()), None, None, w) == 0)
