"""muon_opt 공용 테스트 도구."""
from __future__ import annotations

import contextlib
import copy
from collections import defaultdict
import torch
from torch import nn

from sts2rl.muon import Muon, orthogonalize, select as muon_select  # noqa: E402
GPU_TOL = 1e-5


@contextlib.contextmanager
def one_thread():
    """CPU 多线程时逐元素算子按线程切块、块尾走标量路径，逐参数与整组的切法不同可能差 1 ulp（原实现自己换线程数也一样）：对照时用单线程。"""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


def same(a: torch.Tensor, b: torch.Tensor, dev: str = "cpu") -> None:
    if dev == "cpu":
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    else:
        torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=GPU_TOL, equal_nan=True)


# ---------------------------------------------------------------- 改动之前的实现（原样照抄）

class _RefMuon:
    def __init__(self, items: list[tuple[str, nn.Parameter, int]], lr: float, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, rms: float = 0.2, sf: bool = False, sf_beta: float = 0.9, sf_warmup: int = 0, sf_power: float = 2.0,
                 sf_r: float = 0.0):
        self.items = items
        self.params = [p for _, p, _ in items]
        self.lr, self.momentum, self.nesterov, self.ns_steps, self.rms = lr, momentum, nesterov, ns_steps, rms
        self.buf = {n: torch.zeros_like(p, dtype=torch.float32) for n, p, _ in items}
        self.sf, self.sf_beta, self.sf_warmup, self.sf_power, self.sf_r = sf, sf_beta, int(sf_warmup), sf_power, sf_r
        self.sf_k, self.sf_weight_sum, self.sf_lr_max = 0, 0.0, -1.0
        self.z = {n: p.detach().float().clone() for n, p, _ in items} if sf else {}
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for n, p, k in items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((n, p, k))

    def init_from_adam(self, opt: torch.optim.Optimizer) -> int:
        """动量接着 Adam 的一阶矩（同为 μ = 0.9 左右的梯度滑动平均）；返回接上的个数，没有状态的从零开始。"""
        n_ok = 0
        for n, p, _ in self.items:
            st = opt.state.get(p) or {}
            m = st.get("exp_avg")
            if m is not None and m.shape == p.shape:
                self.buf[n].copy_(m.float()); n_ok += 1
        return n_ok

    @torch.no_grad()
    def step(self, ok: torch.Tensor) -> None:
        """ok：显卡上的 0 维张量，1 为正常更新，0 为这一步跳过（梯度不是有限值）——动量与参数都不变，主机不用等显卡。
        梯度为 None 的参数（只训价值一侧时）不动。"""
        mu = self.momentum
        okf = ok.float()
        if self.sf:     # 免调度：这一步的学习率与平均系数（预热按步数线性升）
            k = self.sf_k
            lr = self.lr * ((k + 1) / self.sf_warmup if k < self.sf_warmup else 1.0)
            self.sf_lr_max = max(lr, self.sf_lr_max)
            w = ((k + 1) ** self.sf_r) * (self.sf_lr_max ** self.sf_power)
            self.sf_weight_sum += w
            ckp1 = w / self.sf_weight_sum if self.sf_weight_sum > 0 else 0.0
            self.sf_k = k + 1
        for (m, n), its in self.by_shape.items():
            its = [x for x in its if x[1].grad is not None]
            if not its:
                continue
            us = []
            for name, p, k in its:
                g = torch.nan_to_num(p.grad.float(), nan=0.0, posinf=0.0, neginf=0.0)
                buf = self.buf[name]
                buf.lerp_(g, okf * (1.0 - mu))
                us.append((g.lerp(buf, mu) if self.nesterov else buf).view(k, m, n))
            o = orthogonalize(torch.cat(us), self.ns_steps)
            off = 0
            if self.sf:
                scale = self.rms * max(m, n) ** 0.5
                for name, p, kk in its:
                    d = o[off:off + kk].reshape(p.shape).float() * scale
                    z = self.z[name]
                    p.lerp_(z.to(p.dtype), (okf * ckp1).to(p.dtype))
                    p.add_((d * (okf * lr * (self.sf_beta * (1.0 - ckp1) - 1.0))).to(p.dtype))
                    z.sub_(d * (okf * lr))
                    off += kk
                continue
            step = okf * (-self.lr * self.rms * max(m, n) ** 0.5)
            for name, p, k in its:
                p.add_(o[off:off + k].reshape(p.shape).to(p.dtype) * step)
                off += k

    @torch.no_grad()
    def x_of(self, name: str, p: torch.Tensor) -> torch.Tensor:
        """免调度的平均点 x；没开免调度或还没走过一步时就是 p 本身。"""
        if not self.sf or not self.sf_k or name not in self.z:
            return p.detach()
        return ((p.detach().float() - (1.0 - self.sf_beta) * self.z[name]) / self.sf_beta).to(p.dtype)

    @torch.no_grad()
    def restart_average(self) -> int:
        """从当前平均点重新开始免调度平均（config.sf_restart，愚者决策记录第 19 条），同 AdamScheduleFree.restart_average：
        参数（y）与 z 都换成 x，累计权重清零、lr_max 重记；步数 sf_k 照留（不再预热），动量照留。没开免调度时什么都不做。返回处理的参数个数。"""
        if not self.sf:
            return 0
        n = 0
        for name, p, _ in self.items:
            if name not in self.z:
                continue
            if self.sf_k:
                p.copy_(self.x_of(name, p))
            self.z[name].copy_(p.detach().float())
            n += 1
        self.sf_weight_sum, self.sf_lr_max = 0.0, -1.0
        return n

    def state_dict(self) -> dict:
        sd = {"buf": {n: b.detach().cpu() for n, b in self.buf.items()}, "lr": self.lr, "momentum": self.momentum}
        if self.sf:
            sd["sf"] = {"z": {n: z.detach().cpu() for n, z in self.z.items()}, "k": self.sf_k, "weight_sum": self.sf_weight_sum,
                        "lr_max": self.sf_lr_max}
        return sd

    def load_state_dict(self, sd: dict) -> int:
        """返回接上动量的个数；免调度时检查点里有 sf 就接着它（z 与平均的进度），没有就从当前参数起（构造时已设好）。"""
        n_ok = 0
        for n, b in (sd.get("buf") or {}).items():
            if n in self.buf and self.buf[n].shape == b.shape:
                self.buf[n].copy_(b.to(self.buf[n].device)); n_ok += 1
        sf = sd.get("sf")
        if self.sf and sf:
            for n, z in (sf.get("z") or {}).items():
                if n in self.z and self.z[n].shape == z.shape:
                    self.z[n].copy_(z.to(self.z[n].device))
            self.sf_k, self.sf_weight_sum, self.sf_lr_max = int(sf.get("k", 0)), float(sf.get("weight_sum", 0.0)), float(sf.get("lr_max", -1.0))
        return n_ok


def _ref_guarded_step(net, opt, max_norm: float, own: list | None = None) -> torch.Tensor:
    """裁剪梯度后更新一步；梯度范数不是有限值（NaN、inf）时跳过，参数和 Adam 状态都不变（决策记录 173）。
    融合的 Adam 靠 found_inf 跳过（与混合精度 GradScaler 同一机制），主机不用等显卡；不融合的（CPU 上调试）同步判断。
    own：各自单独裁剪的几组参数（分类价值头、战斗辅助头，决策记录 261 补记二），不算进全局范数：它们自身的梯度大，
    算进去会让全局裁剪几乎每个小批都把策略的梯度一起缩小。返回显卡上的 1.0（跳过）或 0.0。
    opt.muon（储君决策记录第 25 条）：有时先由 Muon 更新它管的二维权重（同样按 bad 跳过），再清掉这些参数的梯度，融合 Adam 跳过它们。"""
    sep = {id(p) for g in (own or []) for p in g}
    gn = torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if id(p) not in sep] if sep else net.parameters(), max_norm)
    for g in own or []:
        gn = gn + 0.0 * torch.nn.utils.clip_grad_norm_(g, max_norm)       # 只为让非有限值也算作跳过
    _ref_guarded_step.last_gn = gn.detach()      # 裁剪前的梯度范数（训练健康统计用，决策记录 220）
    bad = (~torch.isfinite(gn)).float()
    muon = getattr(opt, "muon", None)
    if muon is not None:
        muon.step(1.0 - bad)
        for p in muon.params:
            p.grad = None
    _ref_skip_step(opt, bad)
    return bad


def _ref_skip_step(opt, bad: torch.Tensor) -> None:
    """bad（显卡上的 1.0 / 0.0）为 1 时跳过这一步：参数、Adam 的矩与步数都不变。
    融合的 Adam 靠 found_inf 跳过（与混合精度 GradScaler 同一机制），主机不用等显卡；不融合的（CPU 上调试）同步判断。
    免调度 Adam（AdamScheduleFree）也走同步判断：它这一步的 lr（预热）、平均系数 ckp1、各参数的偏差修正都由主机上的计数
    （组的 k、weight_sum、lr_max，各参数的 n、sf_steps，均为 Python 数、原样存进检查点）算出，跳过的一步这些计数都不能前进；
    不同步就得把计数搬到显卡上（检查点格式随之变）或按 bad 在显卡上逐张量择值（没有 _foreach_where，逐参数调用又回来了），
    为每小批省一次同步不值得冒计数漂移的风险（2026-12-03）。"""
    if opt.defaults.get("fused") and all(g.get("fused") for g in opt.param_groups):     # 载入的组可能带 fused=None（免调度存的 adam_state_dict）：那时 found_inf 不起作用，改为同步判断
        opt.found_inf = bad
        try: opt.step()
        finally: del opt.found_inf
    elif not bad.item():
        opt.step()


# ---------------------------------------------------------------- Muon

class Net(nn.Module):
    """各种形状组：注意力（in_proj 切 3 块，与 out_proj、ff 同为 (64, 64)）、两个 (64, 64) 线性层、(128, 64)、(64, 128)、
    一个头（Sequential 的最后一层不交给 Muon）、偏置与小维投影（不交给 Muon）。"""
    def __init__(self, d=64):
        super().__init__()
        self.att = nn.MultiheadAttention(d, 4, batch_first=True)
        self.a = nn.Linear(d, d)
        self.b = nn.Linear(d, d)
        self.up = nn.Linear(d, 2 * d)
        self.down = nn.Linear(2 * d, d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
        self.small = nn.Linear(8, d)


def make_pair(dev, sf, nesterov, seed=0, net_fn=Net):
    torch.manual_seed(seed)
    net = net_fn().to(dev)
    net2 = copy.deepcopy(net)
    kw = dict(lr=0.02, momentum=0.95, nesterov=nesterov, sf=sf, sf_warmup=3, sf_r=0.5)
    ref = _RefMuon(muon_select(net), **kw)
    new = Muon(muon_select(net2), **kw)
    return net, ref, net2, new


def gen_grads(net, step, seed, dev, nan=False, none=()):
    g = torch.Generator().manual_seed(seed * 1000 + step)
    out = {}
    for n, p in net.named_parameters():
        if any(n.startswith(x) for x in none):
            out[n] = None
            continue
        t = torch.randn(p.shape, generator=g) * (0.1 + step)
        if nan and n.startswith(("a.", "att.in_proj")):
            t.view(-1)[3] = float("nan"); t.view(-1)[5] = float("inf"); t.view(-1)[7] = float("-inf")
        out[n] = t.to(dev)
    return out


def put_grads(net, grads):
    for n, p in net.named_parameters():
        p.grad = None if grads[n] is None else grads[n].clone()


def compare_muon(net, ref, net2, new, dev):
    for (n1, p1), (n2, p2) in zip(net.named_parameters(), net2.named_parameters()):
        assert n1 == n2
        same(p1.detach(), p2.detach(), dev)
    assert ref.buf.keys() == new.buf.keys()
    for n in ref.buf:
        same(ref.buf[n], new.buf[n], dev)
    assert ref.z.keys() == new.z.keys()
    for n in ref.z:
        same(ref.z[n], new.z[n], dev)
    assert (ref.sf_k, ref.sf_weight_sum, ref.sf_lr_max) == (new.sf_k, new.sf_weight_sum, new.sf_lr_max)


# 每步：(nan, ok, 没有梯度的参数前缀)
SCHED = [(False, 1.0, ()), (True, 1.0, ()), (False, 0.0, ()), (False, 1.0, ("a.",)), (False, 1.0, ("up.", "down.")),
         (True, 0.0, ("b.",)), (False, 1.0, ()), (False, 1.0, ("att.",))]


def run_sched(net, ref, net2, new, dev, sched=SCHED, seed=0, start=0):
    for i, (nan, ok, none) in enumerate(sched):
        grads = gen_grads(net, start + i, seed, dev, nan, none)
        put_grads(net, grads); put_grads(net2, grads)
        okt = torch.tensor(ok, device=dev)
        ref.step(okt); new.step(okt)
        compare_muon(net, ref, net2, new, dev)


# ---------------------------------------------------------------- 裁剪与单次同步

class ClipNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 32))
        self.hl = nn.Linear(32, 64)
        self.aux = nn.Linear(32, 2)
        self.fh = nn.Linear(32, 5)
        self.ca = nn.Linear(32, 1)        # 永远没有梯度


def clip_case(kind, dev, seed=0):
    torch.manual_seed(seed)
    net = ClipNet().to(dev)
    g = torch.Generator().manual_seed(seed)
    scale = {"body": 3.0, "hl": 50.0, "aux": 0.01, "fh": 7.0}
    for n, p in net.named_parameters():
        if n.startswith("ca"):
            continue
        p.grad = (torch.randn(p.shape, generator=g) * scale[n.split(".")[0]]).to(dev)
    if kind == "nan_own":
        net.aux.weight.grad.view(-1)[0] = float("nan")
    elif kind == "inf_main":
        net.body[0].weight.grad.view(-1)[1] = float("inf")
    elif kind == "inf_fh":
        net.fh.bias.grad[0] = float("-inf")
    elif kind == "small":
        for p in net.parameters():
            if p.grad is not None:
                p.grad.mul_(1e-4)
    own = [list(net.hl.parameters()), list(net.aux.parameters()), list(net.ca.parameters()), list(net.fh.parameters())]
    if kind == "mixed_dtype":
        net.hl.double()
        net.hl.weight.grad = torch.randn(net.hl.weight.shape, generator=g, dtype=torch.float64).to(dev)
        net.hl.bias.grad = torch.randn(net.hl.bias.shape, generator=g, dtype=torch.float64).to(dev)
        own = [list(net.hl.parameters()), list(net.aux.parameters()), list(net.ca.parameters()), list(net.fh.parameters())]
    if kind == "overlap":
        own = [list(net.hl.parameters()), list(net.hl.parameters()) + list(net.aux.parameters()), list(net.fh.parameters())]
    if kind == "no_own":
        own = None
    return net, own
