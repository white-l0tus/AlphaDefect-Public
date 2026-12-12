"""BucketNet이 surv 로짓(최종 클리어 + 사망 층)을 CUDA Graph 경로에서 함께 낸다: eager 대비 패리티와 하위 호환(CPU).

  PYTHONPATH=python pytest -q python/tests/test_bucketnet_surv.py

GPU 없이 CPU에서 같은 정적 버킷 경로(StaticBatch + 고정 형상 전방)를 돈다. CUDA Graph 캡처 자체는 포드에서만 시험할 수 있다.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from test_sts2eval_policy import KR, combat_frame, map_frame, write_ckpt
from test_v4_a1_arch import A1, net_of

from sts2eval.policy import PolicyRunner
from sts2eval.policy_batch import BatchPolicy, BucketNet
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import SURV_BINS, SURV_MILESTONES

ARCH = {"v4_surv": A1, "v4_no_surv": {**A1, "survival_head": False}}


def policy(tmp_path, arch):
    path = tmp_path / "model.pt"
    write_ckpt(path, net_of(**arch))
    return PolicyRunner.from_checkpoint(path, precision="fp32_strict")


def batch_of(reference, frames):
    return collate_ragged(Ragged.from_obs(frames, np.ones(len(frames), np.int64)), **reference.contract.collate_kwargs())


@pytest.mark.unit
def test_constants_match_model():
    from sts2rl import exit_teacher
    assert (exit_teacher.SURV_MILESTONES, exit_teacher.SURV_BINS) == (SURV_MILESTONES, SURV_BINS)


@pytest.mark.integration
@pytest.mark.parametrize("overflow", [False, True], ids=["bucket", "eager_fallback"])
def test_surv_parity_with_eager(tmp_path, overflow):
    """surv 6번째 출력은 PolicyRunner.forward(want=surv)와 1e-5 안에서 같고, 앞 5개는 surv=False와 바이트 동일."""
    ref = policy(tmp_path, ARCH["v4_surv"])
    frames = [combat_frame(), map_frame(), combat_frame(5)]
    expected = ref.forward(frames, [KR] * len(frames), want=("surv",))
    bnet = BucketNet(ref, **({"buckets": ()} if overflow else {}))
    plain = BucketNet(ref, surv=False, **({"buckets": ()} if overflow else {}))
    assert bnet.surv and not plain.surv
    with torch.inference_mode():
        out, base = bnet(batch_of(ref, frames).to("cpu")), plain(batch_of(ref, frames).to("cpu"))
    assert len(out) == 6 and len(base) == 5
    for a, b in zip(out[:5], base):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    surv = out[5].numpy()
    assert surv.shape == (3, SURV_MILESTONES + SURV_BINS) and surv.dtype == np.float32
    np.testing.assert_allclose(surv, expected.extras["surv"], rtol=0, atol=1e-5)
    # surv_win과 전투 사망 분포를 같은 출력에서 읽을 수 있다
    win = 1 / (1 + np.exp(-surv[:, 3].astype(np.float64)))
    np.testing.assert_allclose(win, 1 / (1 + np.exp(-expected.extras["surv"][:, 3].astype(np.float64))), atol=1e-6)
    die = torch.softmax(out[5][:, SURV_MILESTONES:], -1).numpy()
    assert die.shape == (3, SURV_BINS) and np.allclose(die.sum(-1), 1.0, atol=1e-5)


@pytest.mark.integration
def test_surv_slice_compat(tmp_path):
    """[:2]·[:5]로 받는 기존 호출자(hard_case_scout, ADINFER1 서버)는 surv 유무와 무관하게 같은 값을 받는다."""
    ref = policy(tmp_path, ARCH["v4_surv"])
    frames = [combat_frame(), map_frame()]
    b = batch_of(ref, frames).to("cpu")
    with torch.inference_mode():
        logits, value = BucketNet(ref)(b)[:2]
        logits2, value2 = BucketNet(ref, surv=False)(b)[:2]
    torch.testing.assert_close(logits, logits2, rtol=0, atol=0)
    torch.testing.assert_close(value, value2, rtol=0, atol=0)


@pytest.mark.integration
def test_no_survival_head_unchanged(tmp_path):
    """survival_head=False면 기존 5-튜플 그대로이고 surv=True는 거부한다."""
    ref = policy(tmp_path, ARCH["v4_no_surv"])
    frames = [combat_frame(), map_frame()]
    bnet = BucketNet(ref)
    assert not bnet.surv
    with torch.inference_mode():
        assert len(bnet(batch_of(ref, frames).to("cpu"))) == 5
    with pytest.raises(ValueError, match="survival_head"):
        BucketNet(ref, surv=True)


@pytest.mark.integration
def test_batch_policy_server_keeps_five_outputs(tmp_path):
    """ADINFER1 서버(BatchPolicy)는 생존 헤드가 있어도 5개를 풀어 받는다."""
    ref = policy(tmp_path, ARCH["v4_surv"])
    server = BatchPolicy(ref)
    assert not server.runner.surv
    frames = [combat_frame(), map_frame()]
    job = server.submit([(f.header, f.tok_ints, f.tok_feats, f.tok_priv, f.cand_ints, f.cand_feats) for f in frames])
    assert len(server.collect(job)) == 2


@pytest.mark.unit
def test_surv_trim_pads_to_frames(tmp_path):
    """트림은 surv를 실제 프레임 수까지만 돌려준다(버킷 패딩 행 제외)."""
    ref = policy(tmp_path, ARCH["v4_surv"])
    frames = [combat_frame()]
    with torch.inference_mode():
        out = BucketNet(ref)(batch_of(ref, frames).to("cpu"))
    assert out[5].shape[0] == out[0].shape[0] == out[1].shape[0] == 1
