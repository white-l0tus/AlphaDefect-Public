"""L3-a（Fable 5.2 训练提速报告 4.3 节，2026-12-07）：Muon 的 (m, n) 与 (n, m) 两组合并正交化的测试。

  python -m pytest -q python/tests/test_muon_merge.py

  - 默认（显卡上自检后合并、CPU 上不合并）与不合并逐位相同，state_dict 键、形状不变（含实物尺寸 (1024, 256) / (256, 512)）
  - 强行合并的接线正确（CPU 上只能比到 bf16 噪声：CPU 的 bf16 矩阵乘按存放不同累加）
  - 显卡上（Vast 4090，有显卡才跑）：强行合并与逐组逐位相同，自检 3 步后开始合并
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2rl.muon import Muon, select as muon_select  # noqa: E402
from test_ddp import digest  # noqa: E402


def bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


class Shapes(nn.Module):
    """成对的 (m, n) / (n, m) 组（含实物尺寸）、方阵组与一个落单的竖组。"""
    def __init__(self, real=False):
        super().__init__()
        if real:
            self.up = nn.ModuleList(nn.Linear(256, 1024) for _ in range(3))      # (1024, 256)
            self.down = nn.ModuleList(nn.Linear(1024, 256) for _ in range(2))    # (256, 1024)
            self.p = nn.ModuleList(nn.Linear(256, 512) for _ in range(2))        # (512, 256)
            self.q = nn.Linear(512, 256)                                          # (256, 512)
        else:
            self.up = nn.ModuleList(nn.Linear(64, 192) for _ in range(3))
            self.down = nn.ModuleList(nn.Linear(192, 64) for _ in range(2))
            self.sq = nn.ModuleList(nn.Linear(64, 64) for _ in range(2))
            self.lone = nn.Linear(64, 128)


def _muon_run(real, sf, nesterov, merge, steps=4, seed=0, dev="cpu"):
    torch.manual_seed(seed)
    net = Shapes(real).to(dev)
    mu = Muon(muon_select(net), lr=0.02, nesterov=nesterov, sf=sf, sf_warmup=2, sf_r=0.5)
    mu.merge_ns = merge
    for step in range(steps):
        g = torch.Generator().manual_seed(seed * 100 + step)
        for n, p in net.named_parameters():
            p.grad = (torch.randn(p.shape, generator=g) * (1 + step)).to(dev)
            if step == 1 and n == "up.0.weight":
                p.grad.view(-1)[5] = float("nan")
        mu.step(torch.tensor(0.0 if step == 2 else 1.0, device=dev))
    return net, mu


def _same_muon(net_a, mu_a, net_b, mu_b):
    for (n1, p1), (n2, p2) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert n1 == n2 and bits(p1.detach(), p2.detach()), n1
    sa, sb = mu_a.state_dict(), mu_b.state_dict()
    assert sa.keys() == sb.keys() and sa["buf"].keys() == sb["buf"].keys()
    assert digest(sa) == digest(sb)
    assert all(sa["buf"][k].shape == p.shape for k, p in ((n, p) for n, p, _ in mu_a.items))


@pytest.mark.unit
@pytest.mark.parametrize("real", [False, pytest.param(True, marks=pytest.mark.slow)])     # real=True: 실물 크기(약 19초)
@pytest.mark.parametrize("sf", [False, True])
@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_merge_bitwise(real, sf, nesterov):
    """默认与不合并逐位相同：CPU 上不合并（bf16 矩阵乘按存放不同累加，见 test_muon_merge_forced_close），显卡上自检通过才合并。"""
    torch.set_num_threads(1)
    if real and not (sf and nesterov):
        pytest.skip("实物尺寸只跑运行配置（sf、Nesterov）")
    net_a, mu_a = _muon_run(real, sf, nesterov, True)
    net_b, mu_b = _muon_run(real, sf, nesterov, False)
    keys = {(m, n) for m, n, _ in mu_a._stk}
    assert any((n, m) in keys for m, n in keys if m != n)       # 确实有可合并的组
    assert not mu_a._merge_ok and not mu_b._merge_ok        # CPU：一对也不合并、不自检
    _same_muon(net_a, mu_a, net_b, mu_b)


@pytest.mark.integration
def test_muon_merge_forced_close():
    """强行合并（不自检）的接线正确：切开、转置回去、写回各参数。CPU 的 bf16 矩阵乘按存放不同累加（与数据有关，第一步可能还相同），
    只能比到 bf16 的噪声：这就是 CPU 上不合并的原因。"""
    torch.set_num_threads(1)
    net_a, mu_a = _muon_run(False, True, True, "force")
    net_b, mu_b = _muon_run(False, True, True, False)
    assert not mu_a._merge_ok
    for (n1, p1), (_, p2) in zip(net_a.named_parameters(), net_b.named_parameters()):
        torch.testing.assert_close(p1.detach(), p2.detach(), rtol=0, atol=2e-3, msg=n1)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要显卡：L3-a 合并在显卡上逐位相同（报告 4.3 节的 4090 实测）")
def test_muon_merge_bitwise_cuda():
    """在要上线的显卡上（Vast 4090）强行合并与逐组逐位相同：运行时的自检会让它真正合并（否则只是退回逐组，速度不变）。"""
    net_a, mu_a = _muon_run(True, True, True, "force", dev="cuda")
    net_b, mu_b = _muon_run(True, True, True, False, dev="cuda")
    _same_muon(net_a, mu_a, net_b, mu_b)
    net_c, mu_c = _muon_run(True, True, True, True, steps=6, dev="cuda")
    net_d, mu_d = _muon_run(True, True, True, False, steps=6, dev="cuda")
    assert mu_c._merge_ok and all(v is True for v in mu_c._merge_ok.values())      # 自检 3 步都过、之后合并
    _same_muon(net_c, mu_c, net_d, mu_d)
