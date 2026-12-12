"""schedulefree_foreach 공용 테스트 도구."""
from __future__ import annotations

import pytest
import torch

from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
TOL = 1e-6


class _RefSF(AdamScheduleFree):
    """改动之前的逐参数循环（原样照抄）。"""

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            beta1, beta2 = g["betas"]
            k, warm = g["k"], g["warmup_steps"]
            sched = (k + 1) / warm if k < warm else 1.0
            lr = g["lr"] * sched
            g["lr_max"] = lr_max = max(lr, g["lr_max"])
            weight = ((k + 1) ** g["r"]) * (lr_max ** g["weight_lr_power"])
            g["weight_sum"] = ws = g["weight_sum"] + weight
            ckp1 = weight / ws if ws > 0 else 0.0
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "z" not in st:
                    st["z"] = p.detach().clone()
                    st["exp_avg_sq"] = torch.zeros_like(p)
                    st["n"] = 0
                z, v = st["z"], st["exp_avg_sq"]
                st["n"] += 1
                st["sf_steps"] = st.get("sf_steps", 0) + 1
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1.0 - beta2)
                bc2 = 1.0 - beta2 ** min(st["n"], 100_000)
                gh = p.grad / (v / bc2).sqrt().add_(g["eps"])
                p.lerp_(z, ckp1)
                p.add_(gh, alpha=lr * (beta1 * (1.0 - ckp1) - 1.0))
                z.sub_(gh, alpha=lr)
            g["k"] = k + 1
        return loss


# ---------------------------------------------------------------- 网络与梯度

SHAPES = [("g0", (48, 32), torch.float32), ("g0", (32,), torch.float32), ("g0", (), torch.float32), ("g0", (6, 5, 4), torch.float64),
          ("g0", (17,), torch.float32),
          ("g1", (32, 16), torch.float32), ("g1", (16,), torch.float32), ("g1", (5,), torch.float32),       # g1[2] 从不出梯度
          ("g2", (24, 8), torch.float32), ("g2", (8,), torch.float32), ("g2", (3, 3), torch.float32)]      # g2[2] 第 10 步才出梯度
NEVER, LATE = ("g1", 2), ("g2", 2)


class Net(torch.nn.Module):
    def __init__(self, device, seed=0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.ps = torch.nn.ParameterList([torch.nn.Parameter((torch.randn(s, generator=gen, dtype=torch.float64) * 0.5).to(dt).to(device))
                                          for _, s, dt in SHAPES])
        self.register_buffer("buf", torch.arange(3.0, device=device))

    def groups(self):
        out = {}
        for (gname, _, _), p in zip(SHAPES, self.ps):
            out.setdefault(gname, []).append(p)
        return out


def _gidx(gname, j):
    return [i for i, (g, _, _) in enumerate(SHAPES) if g == gname][j]


def make_grads(step: int, seed: int) -> list[torch.Tensor | None]:
    """第 step 步各参数的梯度（CPU、float64 生成再转精度）；按规则与随机设 None。"""
    gen = torch.Generator().manual_seed(seed * 1000 + step)
    drop = torch.rand(len(SHAPES), generator=gen, dtype=torch.float64) < 0.2
    out = []
    for i, (gname, s, dt) in enumerate(SHAPES):
        scale = 10.0 ** (i % 4 - 2)
        gr = (torch.randn(s, generator=gen, dtype=torch.float64) * scale).to(dt)
        if i == _gidx(*NEVER) or (i == _gidx(*LATE) and step < 10) or (drop[i] and step > 0):
            gr = None
        out.append(gr)
    return out


def set_grads(net: Net, grads):
    for p, gr in zip(net.ps, grads):
        p.grad = None if gr is None else gr.to(p.device).clone()


def build(cls, net: Net, cfg: dict):
    gs = net.groups()
    groups = [{"params": gs["g0"]},
              {"params": gs["g1"], "lr": cfg["lr"] * 0.3, "warmup_steps": cfg.get("warm1", 0)},
              {"params": gs["g2"], "lr": cfg["lr"] * 2.0}]
    opt = cls(groups, lr=cfg["lr"], betas=cfg["betas"], eps=1e-5, warmup_steps=cfg["warmup"], r=cfg["r"], weight_lr_power=cfg["power"])
    if cfg.get("k2"):           # 第三组像续训时那样已走过一些步（各组自己的 k、平均权重）
        opt.param_groups[2].update(k=cfg["k2"], weight_sum=cfg["k2"] * cfg["lr"] ** cfg["power"], lr_max=cfg["lr"] * 2.0)
    if cfg.get("inherit"):      # 从 Adam 接过来的二阶矩（n 记为很大）：g0 的头两个参数
        gen = torch.Generator().manual_seed(77)
        for p in gs["g0"][:2]:
            v = (torch.rand(p.shape, generator=gen, dtype=torch.float64) * 1e-3).to(p.dtype).to(p.device)
            opt.state[p] = {"z": p.detach().clone(), "exp_avg_sq": v, "n": 100_000}
    return opt


def max_diff(a, b) -> float:
    return max([float((x.detach().double() - y.detach().double()).abs().max()) if x.numel() else 0.0 for x, y in zip(a, b)] or [0.0])


def compare(a_net, a_opt, b_net, b_opt, exact: bool) -> float:
    """两边参数、状态、组参数全对照；返回最大绝对误差。"""
    d = max_diff(list(a_net.ps), list(b_net.ps))
    sa, sb = a_opt.state_dict(), b_opt.state_dict()
    assert sa["param_groups"] == sb["param_groups"]
    assert sa["state"].keys() == sb["state"].keys()
    for i in sa["state"]:
        A, B = sa["state"][i], sb["state"][i]
        assert A.keys() == B.keys(), i
        for k in A:
            if torch.is_tensor(A[k]):
                assert A[k].dtype == B[k].dtype and A[k].shape == B[k].shape and A[k].device == B[k].device
                d = max(d, max_diff([A[k]], [B[k]]))
            else:
                assert type(A[k]) is type(B[k]) and A[k] == B[k], (i, k, A[k], B[k])
    if exact:
        assert d == 0.0, d
    assert d < TOL, d
    return d


def run_pair(cfg, device, steps=20, seed=0, a=None, b=None, start=0):
    if a is None:
        na, nb = Net(device, seed), Net(device, seed)
        a, b = (na, build(_RefSF, na, cfg)), (nb, build(AdamScheduleFree, nb, cfg))
    diffs = []
    for t in range(start, start + steps):
        grads = make_grads(t, seed)
        for net, opt in (a, b):
            set_grads(net, grads)
            opt.step()
            if cfg["wd"] > 0:           # train.py：解耦权重衰减在优化器之外
                with torch.no_grad():
                    torch._foreach_mul_(list(net.ps), 1.0 - cfg["lr"] * cfg["wd"])
            if cfg.get("restart_at") == t:
                opt.restart_average()
        diffs.append(compare(a[0], a[1], b[0], b[1], exact=device == "cpu"))
    return a, b, diffs


# ---------------------------------------------------------------- 测试

@pytest.fixture(params=[None, True, False], ids=["merge_auto", "merge_on", "merge_off"])
def merge(request, monkeypatch):
    """跨参数组合并（AdamScheduleFree.merge_groups）：默认（CPU 上不合并）、强制合并、强制不合并，数值都要与原来相同。"""
    monkeypatch.setattr(AdamScheduleFree, "merge_groups", request.param)
    return request.param
