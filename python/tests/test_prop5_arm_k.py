"""제안 5 K 암(confident_keep, ipw_all 모드)의 테스트.

  python -m pytest -q python/tests/test_prop5_arm_k.py

엔진·GPU 없이 합성 궤적과 작은 실제 네트로 확인한다:
  - 설정 검증: confident_keep 은 1.0(꺼짐) 또는 1/k(k >= 2 정수), tau·mode·sampling 허용값, 범위 밖 손실과의 동시 사용 금지, 액터의 pmax 기록 조건
  - 꺼짐(1.0) 비트 동일: prep 결과(배열 전부·전역 np.random 소비), per_step 에 새 키 없음, 실제 train.main 의 로그·체크포인트가 켬-무효(ω = 1) 경로와 허용오차 이내
  - 적격 판정: OOC·forced·det·legacy·pmax 없음(NaN)은 항상 유지되고 ipw = 1.0, 적격 행만 1/keep, adv_n·ret·GAE 는 대조군과 동일(드롭은 정규화 뒤)
  - 비편향성: 포함 확률(베르누이·체계 추출) 정확성, 몬테카를로로 Σipw·x 와 Σipw·x / Σipw 가 전체 값과 1% 이내, 실제 train.main 의 손실·그래디언트 평균이 대조군과 일치
  - 미니배치 크기: 버전당 스텝 수가 대조군과 같고 DDP 세계 크기의 배수, KL 가중, DDP 2·3랭크 패리티
"""
from __future__ import annotations

import json
import math
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2rl import confident_keep as CK  # noqa: E402
from sts2rl import ddp  # noqa: E402
from sts2rl import stage0 as S0  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from test_async_prep import PREP_KW, ListSource, _common, _log_lines, make_cfg, make_items, same  # noqa: E402
from test_cand_attn import varied_frame  # noqa: E402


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


@pytest.mark.integration
def test_from_args_and_check_entry_validate_at_startup(capsys):
    cfg = TrainConfig.from_args(["--confident-keep", "0.5", "--confident-tau", "0.98", "--confident-mode", "ipw_all"])
    assert (cfg.confident_keep, cfg.confident_tau, cfg.confident_mode) == (0.5, 0.98, "ipw_all") and "confident_keep" in cfg.to_dict()
    assert TrainConfig.from_args([]).confident_keep == 1.0
    for argv in (["--confident-keep", "0.3"], ["--confident-keep", "0.0"], ["--confident-keep", "0.5", "--confident-mode", "drop"],
                 ["--confident-keep", "0.5", "--macro-only-pi", "True"]):
        with pytest.raises(SystemExit):
            TrainConfig.from_args(argv)
    bad = TrainConfig()
    bad.confident_keep = 0.3
    with pytest.raises(SystemExit):
        T.check_entry(bad)                      # 코드에서 직접 만든 cfg도 train.main 시작 시 한 번 더 검증


@pytest.mark.integration
def test_actor_records_pmax_when_enabled():
    from sts2rl import actor as A
    assert CK.wants_pmax(TrainConfig()) is False
    on = TrainConfig(); on.confident_keep = 0.5
    assert CK.wants_pmax(on) is True
    tele = TrainConfig(); tele.stage0_telemetry = True
    assert CK.wants_pmax(tele) is True
    assert "pmax" in A.Trajectory.__slots__
    import inspect
    assert 'getattr(cfg, "confident_keep", 1.0) < 1.0' in inspect.getsource(A._actor_loop)


# ---------------------------------------------------------------- prep: 꺼짐 비트 동일 · 적격 판정

def _items(seed=3, n_groups=60, n_combat=120):
    """pmax 를 0.5 / 0.985 / 0.99 / 1.0 중에서 뽑아 붙인다(일부 궤적은 구 액터처럼 pmax 키 없음 → NaN)."""
    items = make_items(seed, version=10, n_groups=n_groups, n_combat=n_combat)
    rng = np.random.default_rng(seed + 100)
    for _, _, it in items:
        if rng.random() < 0.75:
            it["pmax"] = rng.choice(np.array([0.5, 0.985, 0.99, 1.0], np.float32), it["len"])
    return items


def _prep(cfg, seed=3, n_batches=1, version=10, **kw):
    items = _items(seed)
    st, src = T.PrepState(), ListSource(items)
    return [T.collect_and_prep(st, src, version + i, cfg, **{**PREP_KW, **kw}) for i in range(n_batches)]


def _rng_sig():
    s = np.random.get_state()
    return s[1].copy(), s[2]


@pytest.mark.integration
def test_off_is_bit_identical_and_adds_nothing():
    np.random.seed(99)
    base = _prep(make_cfg(), n_batches=2)
    r0 = _rng_sig()
    np.random.seed(99)
    off = _prep(make_cfg(confident_keep=1.0, confident_tau=0.5, confident_sampling="systematic"), n_batches=2)     # 꺼짐이면 tau·sampling 은 무의미
    r1 = _rng_sig()
    assert np.array_equal(r0[0], r1[0]) and r0[1] == r1[1]
    for a, b in zip(base, off):
        assert a.ck is None and b.ck is None
        assert "ppo_vw" not in a.per_step and set(a.per_step) == set(b.per_step)
        for k in T.PreparedBatch.__dataclass_fields__:
            if k not in ("t_collect", "t_prep"):
                same(getattr(a, k), getattr(b, k), k)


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


# ---------------------------------------------------------------- 실제 train.main: 손실·그래디언트·KL·스텝 수·DDP

N_ROWS = 96


def _model_cfg():
    return {"d": 64, "heads": 4, "layers": 1, "unified_cand": True, "cand_attn": True, "cand_attn_cross": False, "cand_edge_bias": True,
            "cand_zero_sum": True, "combat_aux": True, "future_head": True, "public_value_head": True, "value_hl": True, "public_value_hl": True}


class Replay:
    """train.collect_and_prep 의 대역: 같은 전투 궤적을 매번 새로 만들어 진짜 collect_and_prep 에 먹인다. draw 로 prep 에 넘기는 버전을 바꿔 드롭 마스크만 달리한다."""

    def __init__(self, collect, n=N_ROWS, pmax_mode="mixed"):
        self.collect, self.n, self.pmax_mode, self.draw, self.versions = collect, n, pmax_mode, 0, []

    def __call__(self, st, src, version, cfg, **kwargs):
        n = self.n
        rng = np.random.default_rng(49)
        modes = np.full(n, T.MODE_COMBAT)
        item = {"mode": T.MODE_COMBAT, "slot": None, "stuck": 0, "win": True,
                "ragged": Ragged.from_obs([varied_frame(2 + i % 5, i) for i in range(n)], modes), "macro": np.zeros(n, bool), "hp_delta": -0.2}
        v = version + self.draw
        _common(rng, item, n, v, cfg.model.fh_dims)
        item["vers"].fill(v)
        item["forced"].fill(False)
        item["forced"][5] = item["forced"][40] = True
        item.pop("det", None)
        item.pop("phi_label", None)
        item.pop("wp", None)
        item["logp_mu"] = item["logp"].copy()
        item["fh_m"][:] = np.arange(n) % 3 != 0
        item["rewards"] = item["rewards"] + np.float32(0.05)      # 보상 표류: 리턴이 스텝 위치에 따라 크게 달라진다
        if self.pmax_mode == "mixed":        # 앞쪽 절반은 확신(0.99), 뒤쪽 절반은 아님(0.6): 적격 여부가 리턴·가치 잔차와 상관 → 가중을 빼먹으면 손실·그래디언트가 크게 편향된다
            item["pmax"] = np.where(np.arange(n) < n // 2, 0.99, 0.6).astype(np.float32)
        elif self.pmax_mode == "none_eligible":
            item["pmax"] = np.full(n, 0.9, np.float32)
        self.versions.append(v)
        return self.collect(st, ListSource([("traj", 0, item)]), v, cfg, **kwargs)


def _main_config(n=N_ROWS, **extra):
    return {"actors": 0, "eval_runs": 0, "learner_threads": 1, "batch_steps": n, "total_steps": 1, "minibatch": n, "grad_accum": 1, "epochs": 1,
            "target_kl": 1e9, "sf_adam": True, "sf_muon": True, "optimizer": "muon", "muon_lr": 1e-4, "lr": 1e-4, "fh_coef": 0.2, "fh_lr": 1e-4,
            "co_heads": True, "max_policy_lag": 0, "model": _model_cfg(), **extra}


def _run_main(tmp_path, monkeypatch, config, device="cpu", draw=0, pmax_mode="mixed", capture=None, n=N_ROWS, name="run"):
    """진짜 train.main 을 한 버전 돌리고 (마지막 로그, 체크포인트, 첫 미니배치의 원 그래디언트)를 돌려준다."""
    replay = Replay(_REAL_COLLECT, n=n, pmax_mode=pmax_mode)
    replay.draw = draw
    monkeypatch.setattr(T, "collect_and_prep", replay)
    monkeypatch.setattr(T, "start_sampler", lambda *a: None)
    grads = []
    real_step = _REAL_STEP

    def spy(net, opt, max_norm, own_clip, **kw):
        if not grads:
            grads.append({k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None})
        out = real_step(net, opt, max_norm, own_clip, **kw)
        spy.last_gn, spy.last_bad_host = real_step.last_gn, real_step.last_bad_host
        return out

    monkeypatch.setattr(T, "guarded_step", spy)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    run_dir = tmp_path / name
    handler = signal.getsignal(signal.SIGTERM)
    rng_state = np.random.get_state()
    try:
        np.random.seed(9876)
        T.main(["--config", str(path), "--learner-device", device, "--run-dir", str(run_dir)])
    finally:
        signal.signal(signal.SIGTERM, handler)
        np.random.set_state(rng_state)
    log = _log_lines(run_dir)[-1]
    blob = torch.load(run_dir / "latest.pt", weights_only=False)
    return log, blob, grads[0] if grads else None


_REAL_COLLECT = T.collect_and_prep
_REAL_STEP = T.guarded_step

SCALARS = ("loss_pi", "loss_v", "entropy", "approx_kl", "loss_hl", "loss_v_scalar", "aux_win_loss", "aux_hp_loss", "fh_loss", "co_hp_loss")


@pytest.mark.integration
def test_real_main_ck_with_no_eligible_rows_matches_control(tmp_path, monkeypatch):
    """confident_keep 켬이지만 적격 행이 하나도 없으면(ω = 1 전부) 가중 손실 경로가 대조군과 같은 손실·그래디언트·가중치를 낸다(비가중 식 ↔ 가중 식 동치)."""
    ctl_log, ctl_blob, ctl_g = _run_main(tmp_path, monkeypatch, _main_config(), pmax_mode="none_eligible", name="ctl")
    on_log, on_blob, on_g = _run_main(tmp_path, monkeypatch, _main_config(confident_keep=0.5, confident_tau=0.98), pmax_mode="none_eligible", name="on")
    assert ctl_log["nan_skipped"] == on_log["nan_skipped"] == 0 and "ck_kappa" not in ctl_log
    assert on_log["ck_kappa"] == 1.0 and on_log["ck_kept_conf"] == 0 and on_log["ck_dropped_conf"] == 0 and on_log["ck_ipw_mean"] == 1.0
    assert on_log["ck_minibatch"] == N_ROWS and on_log["ck_n_mb_ep"] == 1
    for k in SCALARS:
        assert on_log[k] == pytest.approx(ctl_log[k], rel=1e-4, abs=1e-6), k
    assert on_log["loss_v_pub_ipw"] == pytest.approx(ctl_log["loss_v_pub"], rel=1e-4, abs=1e-6)
    assert on_log["loss_v_pub"] == pytest.approx(ctl_log["loss_v_pub"], rel=1e-4, abs=1e-6)
    assert ctl_g.keys() == on_g.keys() and len(ctl_g) > 0
    for k in ctl_g:
        torch.testing.assert_close(on_g[k], ctl_g[k], rtol=1e-4, atol=1e-6, msg=k)
    assert ctl_blob["state"].keys() == on_blob["state"].keys()                    # 새 파라미터·키 0
    for k in ctl_blob["state"]:
        torch.testing.assert_close(on_blob["state"][k], ctl_blob["state"][k], rtol=0, atol=1e-5, msg=k)
    assert set(ctl_blob) == set(on_blob)


@pytest.mark.integration
def test_real_main_off_is_bit_identical_to_explicit_defaults(tmp_path, monkeypatch):
    a_log, a_blob, a_g = _run_main(tmp_path, monkeypatch, _main_config(), name="a")
    b_log, b_blob, b_g = _run_main(tmp_path, monkeypatch, _main_config(confident_keep=1.0, confident_tau=0.5, confident_mode="ipw_all"), name="b")
    assert not any(k.startswith("ck_") for k in a_log) and not any(k.startswith("ck_") for k in b_log) and "loss_v_pub_ipw" not in a_log
    for k in a_g:
        assert torch.equal(a_g[k], b_g[k]), k
    for k in a_blob["state"]:
        assert torch.equal(a_blob["state"][k], b_blob["state"][k]), k
    for k in SCALARS:
        assert a_log[k] == b_log[k], k


@pytest.mark.integration
@pytest.mark.experimental
def test_real_main_unbiased_loss_and_gradient_monte_carlo(tmp_path, monkeypatch):
    """T5(실제 학습기): 같은 가중치·같은 배치에서 드롭 난수만 바꾼 K 암 학습기 출력의 평균이 대조군(confident_keep = 1.0)의 손실·그래디언트와 같다.
    ipw 를 빼먹거나 정규화가 틀리면 상태 간 비중이 바뀌어 크게 어긋나는 규모(아래 허용오차)다."""
    ctl_log, _, ctl_g = _run_main(tmp_path, monkeypatch, _main_config(), name="ctl")
    draws = 64
    logs, grads = [], []
    for j in range(draws):
        lg, _, g = _run_main(tmp_path, monkeypatch, _main_config(confident_keep=0.5, confident_tau=0.98), draw=j + 1, name=f"d{j}")
        assert lg["nan_skipped"] == 0 and 0.5 < lg["ck_kappa"] < 1.0 and lg["ck_dropped_conf"] > 0
        logs.append(lg); grads.append(g)
    kappa = np.array([lg["ck_kappa"] for lg in logs])
    assert abs(kappa.mean() - (1 - 0.5 * 0.5)) < 0.04                                 # 적격 비율 약 0.5 - 유지 비율 κ ≈ 0.75
    errs = {}
    for k in SCALARS + ("loss_v_pub_ipw",):
        want = ctl_log["loss_v_pub" if k == "loss_v_pub_ipw" else k]
        vals = np.array([lg[k] for lg in logs])
        errs[k] = abs(vals.mean() - want) / (abs(want) + 1e-9)
        sem = vals.std(ddof=1) / math.sqrt(draws) / (abs(want) + 1e-9)
        tol = 0.06 if k in ("loss_pi", "approx_kl") else 0.01 if k != "loss_hl" else 1e-6      # 정책 손실은 0 근처 상쇄라 상대 오차가 큼
        assert errs[k] < max(tol, 4 * sem if k in ("loss_pi", "approx_kl") else 0.0), (k, errs[k], sem, vals.mean(), want)
    num = den = 0.0
    for k in ctl_g:
        mean_g = torch.stack([g[k] for g in grads]).mean(0)
        num += float((mean_g - ctl_g[k]).pow(2).sum()); den += float(ctl_g[k].pow(2).sum())
    rel = math.sqrt(num / den)
    print("unbiased MC rel errors", {k: round(v, 4) for k, v in errs.items()}, "grad rel L2", round(rel, 4))
    single = np.mean([math.sqrt(sum(float((g[k] - ctl_g[k]).pow(2).sum()) for k in ctl_g) / den) for g in grads])
    assert rel < 0.5 * single and rel < 0.25, (rel, single)                         # 평균하면 한 번 뽑은 것보다 훨씬 가깝다(편향이 아니라 분산)
    cos = sum(float((torch.stack([g[k] for g in grads]).mean(0) * ctl_g[k]).sum()) for k in ctl_g) / math.sqrt(
        sum(float(torch.stack([g[k] for g in grads]).mean(0).pow(2).sum()) for k in ctl_g) * den)
    assert cos > 0.97


@pytest.mark.integration
def test_real_main_ck_step_count_minibatch_kl_and_stats(tmp_path, monkeypatch):
    """K 암: 에폭당 미니배치 수가 대조군과 같고(미니배치가 κ배로 줄어듦), KL 이 가중되어 약 전체 배치 KL 이며, 로그에 ck_* 가 찍힌다."""
    n = 192
    cfg_kw = dict(minibatch=48, epochs=2, total_steps=1, batch_steps=n)
    ctl_log, _, _ = _run_main(tmp_path, monkeypatch, _main_config(n=n, **cfg_kw), n=n, name="ctl")
    ck_log, _, _ = _run_main(tmp_path, monkeypatch, _main_config(n=n, confident_keep=0.25, confident_tau=0.98, **cfg_kw), n=n, name="ck")
    assert ctl_log["epochs"] == ck_log["epochs"] == 2
    n_mb_ctl = -(-n // 48)
    assert ck_log["ck_n_mb_ep"] == n_mb_ctl == 4                                      # 에폭당 스텝 수 동일
    kept = ck_log["ck_n_kept"]
    assert kept < n and -(-kept // ck_log["ck_minibatch"]) == n_mb_ctl and ck_log["ck_minibatch"] < 48
    assert ck_log["ck_kappa"] == pytest.approx(kept / n, abs=1e-6) and ck_log["total_steps"] == kept
    assert ck_log["sps_collect"] >= ck_log["sps"]
    assert ctl_log["nan_skipped"] == ck_log["nan_skipped"] == 0
    # 가중 KL 은 전체 배치 KL 의 추정(확신 행은 KL 이 작아 가중 없이 평균하면 거의 최대 1/κ 배로 부풀 수 있음)
    assert ck_log["approx_kl"] == pytest.approx(ctl_log["approx_kl"], rel=0.5, abs=1e-5)
    assert math.isfinite(ck_log["loss_v_pub_ipw"]) and "kl_mb_max" in ck_log


@pytest.mark.e2e
def test_resume_control_checkpoint_with_ck_on_is_lossless(tmp_path, monkeypatch):
    """T10: 대조군이 저장한 체크포인트를 K 암 설정으로 그대로 재개한다: 누락·잉여 키 0(새 파라미터·옵티마이저 상태 없음), nan_skipped 0, 버전·total_steps 이어짐."""
    log1, blob1, _ = _run_main(tmp_path, monkeypatch, _main_config(), name="r")
    assert log1["version"] == 1 and blob1["version"] == 1
    log2, blob2, _ = _run_main(tmp_path, monkeypatch, _main_config(total_steps=100, confident_keep=0.5, confident_tau=0.98), name="r")
    assert log2["version"] == 2 and blob2["version"] == 2 and log2["nan_skipped"] == 0 and log2["ck_n_kept"] < log2["ck_n_total"]
    assert blob2["total_steps"] == blob1["total_steps"] + log2["ck_n_kept"]
    assert set(blob1) == set(blob2) and blob1["state"].keys() == blob2["state"].keys()
    for k in blob1["state"]:
        assert blob1["state"][k].shape == blob2["state"][k].shape and torch.isfinite(blob2["state"][k].float()).all(), k
    for k in ("opt", "muon", "sf_x", "fh_opt", "fh_sd"):
        if k in blob1:
            assert type(blob1[k]) is type(blob2[k]), k


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3])
def test_ddp_parity_with_ipw(tmp_path, monkeypatch, ws):
    """T7: K 암을 켠 DDP(2·3랭크)가 단일 프로세스와 같은 손실·로그·가중치를 낸다(Σipw 전역 집계 counts.vw, 가중 KL, 호스트 집계 열)."""
    n = 67
    base = dict(minibatch=33, epochs=2, grad_accum=2, confident_keep=0.5, confident_tau=0.98, total_steps=1, batch_steps=n)
    logs, blobs = [], []
    for device in ("cpu", ",".join(["cpu"] * ws)):
        lg, blob, _ = _run_main(tmp_path, monkeypatch, _main_config(n=n, **base), device=device, n=n, name=f"ws{ws}_{len(device)}")
        logs.append(lg); blobs.append(blob)
        assert lg["nan_skipped"] == 0 and lg["ck_n_kept"] < n and lg["ck_dropped_conf"] > 0
    assert logs[0]["ck_n_kept"] == logs[1]["ck_n_kept"] and logs[0]["ck_minibatch"] % 1 == 0
    assert logs[1]["ck_minibatch"] % ws == 0 or logs[1]["ck_minibatch"] == 33
    for metric in ("approx_kl", "loss_pi", "loss_v", "entropy", "loss_v_pub_ipw", "co_hp_loss", "co_pot_loss", "fh_loss", "aux_win_loss"):
        assert abs(logs[0][metric] - logs[1][metric]) <= 1e-4 * max(1.0, abs(logs[0][metric])), (metric, logs[0][metric], logs[1][metric])
    for key in blobs[0]["state"]:
        if "fh_res.2.bias" in key:
            continue
        torch.testing.assert_close(blobs[0]["state"][key], blobs[1]["state"][key], rtol=0, atol=5e-5, msg=key)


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


@pytest.mark.integration
def test_stats_fuse_compiled_no_recompile_storm_with_variable_minibatch_sizes():
    """T6(CPU 대용): dynamic=True 로 컴파일된 pub_stats_step 이 미니배치 크기가 달라져도(κ 로 줄인 크기·에폭 끝의 짧은 배치) 재컴파일하지 않는다.
    w 인자가 있는 호출은 첫 호출에서 그래프 하나가 더 생길 뿐(프로세스 시작 시 한 번, ppo_it 선례)이고 이후 크기가 바뀌어도 늘지 않는다."""
    from torch._dynamo.utils import counters
    from sts2rl.stats_fuse import make_stats_fns
    _, pub, _ = make_stats_fns(True)
    torch._dynamo.reset()
    counters.clear()
    g = torch.Generator().manual_seed(0)

    def call(n, ipw):
        p, R, v = torch.randn(n, generator=g), torch.randn(n, generator=g), torch.randn(n, generator=g)
        return pub(p, R, v, torch.zeros(()), None, None, torch.randint(1, 5, (n,), generator=g).float() if ipw else None)

    sizes = [4096, 4096, 3071, 3071, 3072, 3070, 3069, 1331, 2999, 3071, 3070, 3069, 3072, 3071, 3068, 3067, 3071, 3066, 3071, 3072]
    for n in sizes:
        call(n, False)
    assert counters["stats"]["unique_graphs"] == 1                  # 20 미니배치, 크기가 모두 달라도 그래프 1개(첫 2미니배치 이후 재컴파일 0건)
    for n in sizes:
        call(n, True)
    assert counters["stats"]["unique_graphs"] == 2                  # ipw 분기: 시작 시 한 번만 추가
    for n in sizes:
        call(n, True); call(n, False)
    assert counters["stats"]["unique_graphs"] == 2


def _vw_worker(rank, path, ws):
    import torch.distributed as dist
    from test_wave1_speed import _data, _per_step, bits
    from sts2rl.minibatch import minibatches
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=path)
    try:
        r = _data(n_frames=53, seed=2)
        ps = _per_step(r, seed=3)
        rng = np.random.default_rng(11)
        w = rng.integers(1, 5, len(r)).astype(np.float32)             # ipw: 정수 가중(1/keep ∈ {1, 2, 3, 4})
        ps["ppo_vw"] = w
        ps["ppo_w"] = ps["ppo_w"] * w; ps["ppo_klw"] = ps["ppo_klw"] * w; ps["aux_m"] = ps["aux_m"] * w
        cols = ddp.host_count_columns(r, ps)
        assert cols is not None
        perm = np.random.default_rng(7).permutation(len(r))
        for size in (16, 7):
            for idx, b in minibatches(r, perm, size, torch.device("cpu"), per_step=ps, shard_rank=rank, world_size=ws, host_cols=cols):
                if b is None:
                    ddp.batch_counts(None, torch.device("cpu"))
                    continue
                host = b.pop("_counts")
                ref = ddp.batch_counts(b, torch.device("cpu"))
                assert bits(host, torch.stack(list(ref))), (host, ref)           # 호스트 집계와 all_reduce 집계가 vw 까지 비트 동일
                assert float(ref.vw) >= float(ref.rows)                          # ipw ≥ 1 이므로 Σvw ≥ 행 수
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3])
def test_batch_counts_vw_host_and_device_agree(tmp_path, ws):
    """T7/T8: ipw 가 있는 미니배치의 전역 Σppo_vw 를 호스트 집계 열과 all_reduce 가 같은 값(비트 동일)으로 낸다."""
    import torch.multiprocessing as mp
    mp.spawn(_vw_worker, args=((tmp_path / "init").as_uri(), ws), nprocs=ws)
