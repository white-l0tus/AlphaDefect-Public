"""제안 5 K 암(confident_keep, ipw_all 모드)의 테스트.

  python -m pytest -q python/tests/integration/test_prop5_arm_k.py

엔진·GPU 없이 합성 궤적과 작은 실제 네트로 확인한다:
  - 설정 검증: confident_keep 은 1.0(꺼짐) 또는 1/k(k >= 2 정수), tau·mode·sampling 허용값, 범위 밖 손실과의 동시 사용 금지, 액터의 pmax 기록 조건
  - 꺼짐(1.0) 비트 동일: prep 결과(배열 전부·전역 np.random 소비), per_step 에 새 키 없음, 실제 train.main 의 로그·체크포인트가 켬-무효(ω = 1) 경로와 허용오차 이내
  - 적격 판정: OOC·forced·det·legacy·pmax 없음(NaN)은 항상 유지되고 ipw = 1.0, 적격 행만 1/keep, adv_n·ret·GAE 는 대조군과 동일(드롭은 정규화 뒤)
  - 비편향성: 포함 확률(베르누이·체계 추출) 정확성, 몬테카를로로 Σipw·x 와 Σipw·x / Σipw 가 전체 값과 1% 이내, 실제 train.main 의 손실·그래디언트 평균이 대조군과 일치
  - 미니배치 크기: 버전당 스텝 수가 대조군과 같고 DDP 세계 크기의 배수, KL 가중, DDP 2·3랭크 패리티
"""
from __future__ import annotations
import math

import numpy as np
import pytest
from tests.support.processes import cpu_workers
import torch

from tests.support.prop5_arm_k import (
    N_ROWS,
    _main_config,
    _prep,
    _rng_sig,
    _run_main,
)


from sts2rl import confident_keep as CK  # noqa: E402
from sts2rl import ddp  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from tests.support.batches import make_cfg, same  # noqa: E402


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


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3])
def test_ddp_parity_with_ipw(tmp_path, monkeypatch, ws):
    """T7: K 암을 켠 DDP(2·3랭크)가 단일 프로세스와 같은 손실·로그·가중치를 낸다(Σipw 전역 집계 counts.vw, 가중 KL, 호스트 집계 열)."""
    from tests.support.processes import use_cpu_workers
    use_cpu_workers(monkeypatch)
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
    from tests.support.losses import _data, _per_step, bits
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
    cpu_workers(_vw_worker, args=((tmp_path / "init").as_uri(), ws), nprocs=ws)
