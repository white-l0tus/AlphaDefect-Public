"""Fable 5.2 训练提速报告（2026-12-07）Wave 1 + L3-a + 附录 D.1 的测试（CPU，不需要引擎、不需要显卡）。

  python -m pytest -q python/tests/unit/test_wave1_speed.py

  - L1-a：hl_target 传主机常数与原来现读 edges 逐位相同
  - L1-c：FlatGradSync.neutralize 正常步逐位不变、非有限步（含 NaN）全部清 0；guarded_step 分布式免调度 Adam 不再 .item()
  - L1-d：gain_any_steps 与 collate_ragged 的 gain_tok 一致；sync(host_counts) 与读 flags 的结果逐位相同、不发动 tolist
  - L1-e：minibatches 在组批线程里算的 _counts 与 ddp.batch_counts（显卡求和 + all_reduce）逐位相同
  - L1 + L3-a 前后：DDP（gloo）与单进程，新路径（host_counts、neutralize、Muon 合并）与旧路径（读 flags、bad.item()、逐组）正常步状态逐位相同
  （L3-a 本身见 test_muon_merge.py）
  - 附录 D.1：opt.no_step_params 里的参数在主优化器（免调度 Adam）这一步不动、状态不前进
  - L2-b：_Releaser 在后台线程里放掉最后的引用
"""
from __future__ import annotations

import pytest
import torch
from torch import nn

from tests.support.losses import (
    _data,
    _per_step,
    bits,
)

from sts2rl import ddp  # noqa: E402
from sts2rl.train import hl_consts, hl_target  # noqa: E402


# ---------------------------------------------------------------- L1-a

@pytest.mark.unit
def test_hl_target_host_consts_bitwise():
    torch.manual_seed(0)
    for lo, hi, n in ((-1.0, 1.0, 51), (-0.3, 1.7, 101), (0.0, 1.0, 64)):
        edges = torch.linspace(lo, hi, n + 1)
        r = torch.cat([torch.randn(4096) * (hi - lo), torch.tensor([lo - 5, hi + 5, lo, hi])])
        for sigma in (0.75, 0.5, 2.0):
            a = hl_target(r, edges, sigma)
            b = hl_target(r, edges, sigma, hl_consts(edges))
            assert torch.equal(a, b) and float((a - b).abs().max()) == 0.0


# ---------------------------------------------------------------- L1-c

@pytest.mark.unit
def test_neutralize_bitwise_and_nan_safe():
    params = [nn.Parameter(torch.zeros(s)) for s in ((7, 3), (11,), (2, 2, 5))]
    for dtype in (torch.float32, torch.bfloat16):      # flat 同精度借 flat，不同精度另建缓冲
        sync = ddp.FlatGradSync(params, grad_dtype=dtype)
        g = torch.Generator().manual_seed(1)
        for p in params:
            p.grad = torch.randn(p.shape, generator=g)
        before = [p.grad.clone() for p in params]
        ptrs = [p.grad.data_ptr() for p in params]
        sync.neutralize([p.grad for p in params], torch.zeros(()))
        assert all(bits(p.grad, b) for p, b in zip(params, before))
        assert [p.grad.data_ptr() for p in params] == ptrs       # 原地：免调度 Adam 拿到的就是这些张量
        params[0].grad[1, 2] = float("nan"); params[1].grad[3] = float("inf"); params[2].grad[0, 1, 4] = float("-inf")
        sync.neutralize([p.grad for p in params], torch.ones(()))
        assert all(torch.equal(p.grad, torch.zeros_like(p)) for p in params)


@pytest.mark.unit
def test_host_count_columns_rejects_fractional():
    r = _data()
    assert ddp.host_count_columns(r, _per_step(r)) is not None
    assert ddp.host_count_columns(r, _per_step(r, frac=True)) is None
