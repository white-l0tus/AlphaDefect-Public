"""muon_merge 공용 테스트 도구."""
from __future__ import annotations

import torch
from torch import nn


from sts2rl.muon import Muon, select as muon_select  # noqa: E402
from tests.support.distributed import digest  # noqa: E402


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
