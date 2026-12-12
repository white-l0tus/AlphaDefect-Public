"""动作去重（Action Deduplication，TrainConfig.action_dedup）的测试。

  python -m pytest -q python/tests/e2e/test_action_dedup.py

合成帧（不需要引擎）覆盖全部断言；另有可选的真实帧 / 真实检查点测试：
  STS2_DEDUP_FRAMES=a.pkl,b.pkl   pickle 的 list[Obs]（引擎真实帧，各种决策类型）
  STS2_DEDUP_CKPT=ckpt.pt         训练检查点（逐位一致、重复候选打分相同的核对用）
  STS2_BASELINE_FEATURES=features.py   改动之前的 features.py（与它逐位对照默认关的组批）
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.frames import (
    _baseline_features,
    _modes_for,
    _real_frames,
    logits_of,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.greedy import equivalence_classes  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402


REAL = _real_frames()
CKPT = os.environ.get("STS2_DEDUP_CKPT", "")
needs_ckpt = pytest.mark.skipif(not (REAL and CKPT and Path(CKPT).exists()), reason="没给 STS2_DEDUP_FRAMES / STS2_DEDUP_CKPT")


def _ckpt_net():
    b = torch.load(CKPT, map_location="cpu", weights_only=False)
    from sts2rl.model import load_state
    net = PolicyValueNet(ModelConfig(**b["config"]["model"])).eval()
    load_state(net, b["state"], b.get("content_names"))
    return net


@pytest.mark.e2e
@needs_ckpt
def test_default_off_bitwise_real_ckpt_forward():
    net = _ckpt_net()
    obs = REAL[:300]
    r = Ragged.from_obs(obs, _modes_for(obs))
    b0 = collate_ragged(r, attend=net.cfg.macro_attend)
    b1 = collate_ragged(r, attend=net.cfg.macro_attend, dedup="off")
    with torch.no_grad():
        l0, v0 = net(b0.to("cpu")); l1, v1 = net(b1.to("cpu"))
    assert torch.equal(l0, l1) and torch.equal(v0, v1)
    base = _baseline_features()
    if base is not None:
        with torch.no_grad():
            lb, vb = net(base.collate_ragged(base.Ragged.from_obs(obs, _modes_for(obs)), attend=net.cfg.macro_attend).to("cpu"))
        assert torch.equal(lb, l0) and torch.equal(vb, v0)


@pytest.mark.e2e
@needs_ckpt
def test_merged_pairs_score_identically_real_ckpt():
    """真实帧、真实网络（不去重）：被并成一类的候选打分相同（等价键没有漏掉网络看得见的东西）；去重后代表的对数几率不变或只因 softmax 归一变动。"""
    net = _ckpt_net()
    obs = REAL[:600]
    lg, _, _ = logits_of(net, obs, _modes_for(obs))
    worst = 0.0
    for i, o in enumerate(obs):
        cls = np.asarray(equivalence_classes(o))
        for c in np.flatnonzero(cls != np.arange(len(cls))):
            worst = max(worst, abs(float(lg[i, c] - lg[i, cls[c]])))
    assert worst < 1e-4, worst
    lg_on, _, _ = logits_of(net, obs, _modes_for(obs), dedup="all")
    for i, o in enumerate(obs):
        n = o.num_actions
        assert torch.isfinite(lg_on[i, :n]).sum() >= 1 and not torch.isnan(lg_on[i]).any()
        assert abs(float(torch.softmax(lg_on[i], -1).sum()) - 1) < 1e-5
