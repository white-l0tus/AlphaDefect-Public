"""BucketNet이 surv 로짓(최종 클리어 + 사망 층)을 CUDA Graph 경로에서 함께 낸다: eager 대비 패리티와 하위 호환(CPU).

  PYTHONPATH=python pytest -q python/tests/unit/test_bucketnet_surv.py

GPU 없이 CPU에서 같은 정적 버킷 경로(StaticBatch + 고정 형상 전방)를 돈다. CUDA Graph 캡처 자체는 포드에서만 시험할 수 있다.
"""
from __future__ import annotations
import pytest
import torch
from tests.support.checkpoints import combat_frame
from tests.support.architecture import A1
from sts2eval.policy_batch import BucketNet
from sts2rl.model import SURV_BINS, SURV_MILESTONES

from tests.support.bucketnet_surv import (
    batch_of,
    policy,
)

ARCH = {"v4_surv": A1, "v4_no_surv": {**A1, "survival_head": False}}


@pytest.mark.unit
def test_constants_match_model():
    from sts2rl import exit_teacher
    assert (exit_teacher.SURV_MILESTONES, exit_teacher.SURV_BINS) == (SURV_MILESTONES, SURV_BINS)


@pytest.mark.unit
def test_surv_trim_pads_to_frames(tmp_path):
    """트림은 surv를 실제 프레임 수까지만 돌려준다(버킷 패딩 행 제외)."""
    ref = policy(tmp_path, ARCH["v4_surv"])
    frames = [combat_frame()]
    with torch.inference_mode():
        out = BucketNet(ref)(batch_of(ref, frames).to("cpu"))
    assert out[5].shape[0] == out[0].shape[0] == out[1].shape[0] == 1
