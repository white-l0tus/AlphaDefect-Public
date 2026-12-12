"""候选之间的注意力头（ModelConfig.cand_attn，Candidate-to-Candidate Transformer Head）的测试。

  python -m pytest -q python/tests/e2e/test_cand_attn.py

合成帧（不需要引擎；帧的造法借 test_action_dedup.py）覆盖全部断言。可选：
  STS2_BASELINE_MODEL=<改动前的 model.py>   与它逐位对照默认关（cand_attn=False）的输出
  STS2_CA_CKPT=<检查点>                    真实检查点的清零初始化逐位相同（默认 weights/files_v5/fool_ema_v24181.pt，没有就跳过）
  STS2_CA_BENCH=1                          打印前向+反向的耗时对照（默认也跑，只是规模小）
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.models import (
    MODE_COMBAT,
    MODE_RUN,
    batch_of,
    maxdiff,
    mixed_obs,
    packed_cpu,
    run,
    strikes_frame,
    varied_frame,
)

ROOT = Path(__file__).resolve().parents[3]
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402


def _real_ckpt():
    p = Path(os.environ.get("STS2_CA_CKPT", ROOT / "weights/files_v5/fool_ema_v24181.pt"))
    return p if p.exists() else None


@pytest.mark.e2e
@pytest.mark.skipif(_real_ckpt() is None, reason="没有真实检查点")
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_zero_init_identity_real_ckpt(fast, bf16):
    blob = torch.load(_real_ckpt(), map_location="cpu", weights_only=False)
    mc = blob["config"]["model"]
    base = PolicyValueNet(ModelConfig(**mc)).eval(); load_state(base, blob["state"], blob.get("content_names"))
    ca = PolicyValueNet(ModelConfig(**{**mc, "cand_attn": True})).eval(); load_state(ca, blob["state"], blob.get("content_names"))
    assert any(n.startswith("ca_") for n in ca.state_dict())
    if fast:
        packed_cpu(base); packed_cpu(ca)
    obs, modes = mixed_obs()
    obs = obs + [varied_frame(8, 3), strikes_frame(3, 4)]
    modes = np.concatenate([modes, [MODE_RUN, MODE_COMBAT]])
    for dedup in ("off", "all"):
        b = batch_of(obs, modes, dedup)
        for fn in ("forward_all", "forward_infer"):
            (l0, v0), (l1, v1) = run(base, b, fn, bf16), run(ca, b, fn, bf16)
            assert maxdiff(l0, l1) == 0.0 and maxdiff(v0, v1) == 0.0
            assert torch.equal(l0, l1) and torch.equal(v0, v1)
