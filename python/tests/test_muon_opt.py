"""Muon 分组整步、逐组裁剪单次同步、采集端 bf16 推理的对照测试（2026-12-03，Vast 4×4090 CUDA 事件吞吐分析）。

  python -m pytest -q python/tests/test_muon_opt.py

_RefMuon、_ref_guarded_step / _ref_skip_step 是改动之前 muon.Muon 与 train.guarded_step / skip_step 的原样照抄，两边喂同样的梯度逐步对照：
  - Muon.step：免调度开 / 关、Nesterov 开 / 关；同一形状组里混注意力 in_proj（切 3 块）与普通线性层；梯度含 NaN / ±inf；
    ok=0（跳过）的步；组里只有一部分有梯度（退回逐参数）与整组没有梯度的步。CPU 单线程逐位相同，显卡（有就测）< 1e-5
  - state_dict 键、值、计数相同且各张量独立（不是分组张量的视图）；torch.save 往返后新旧两边互相载入接着走仍逐位相同；
    init_from_adam、x_of、restart_average 相同；真实规模（FOOL 检查点配置的网络，44 个二维权重）逐位相同
  - 裁剪：主组 + 三个单独裁剪的组（含空组、NaN、inf、混合精度与组间重叠时的退回）梯度、last_gn、bad 与原来逐位相同；
    免调度 Adam 跳过时 k / weight_sum / lr_max 不动；guarded_step + 读数头 skip_step 每小批至多一次 .item()
  - actor_bf16：关（及 CPU 设备）时与 net.forward_phi 逐位相同（同一张量）；开时输出 fp32、-inf 位置不变、logp / 价值在 bf16 容差内；命令行解析
"""
from __future__ import annotations

import contextlib
import copy
import io
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "tests"))

from sts2rl import actor as A  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from sts2rl.muon import Muon, orthogonalize, select as muon_select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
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


@pytest.mark.unit
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sf", [False, True])
@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_step_parity(dev, sf, nesterov):
    with one_thread():
        net, ref, net2, new = make_pair(dev, sf, nesterov)
        assert len(new._stk) == 3 and sum(len(s["its"]) for s in new._stk.values()) == len(new.items)    # (64,64) / (128,64) / (64,128)
        run_sched(net, ref, net2, new, dev)


@pytest.mark.unit
def test_muon_buf_views_share_group_storage():
    net, ref, net2, new = make_pair("cpu", True, True)
    for st in new._stk.values():
        for name, p, k in st["its"]:
            for t, big in ((new.buf[name], st["buf"]), (new.z[name], st["z"])):
                assert t.shape == p.shape and t.dtype == torch.float32
                assert t.untyped_storage().data_ptr() == big.untyped_storage().data_ptr()
    same(new.z["a.weight"], net2.a.weight.detach())      # z 从当前参数起


@pytest.mark.integration
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sf", [False, True])
def test_muon_state_dict_roundtrip(dev, sf):
    with one_thread():
        net, ref, net2, new = make_pair(dev, sf, True)
        run_sched(net, ref, net2, new, dev, SCHED[:4])
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert sd_r.keys() == sd_n.keys() and sd_r["buf"].keys() == sd_n["buf"].keys()
        for n in sd_r["buf"]:
            b = sd_n["buf"][n]
            same(sd_r["buf"][n], b)
            assert b.device.type == "cpu" and b.untyped_storage().nbytes() == b.numel() * b.element_size()     # 独立张量，不带整组存储
        if sf:
            assert {k: v for k, v in sd_r["sf"].items() if k != "z"} == {k: v for k, v in sd_n["sf"].items() if k != "z"}
            assert type(sd_n["sf"]["k"]) is int and type(sd_n["sf"]["weight_sum"]) is float
            for n in sd_r["sf"]["z"]:
                same(sd_r["sf"]["z"][n], sd_n["sf"]["z"][n])
                assert sd_n["sf"]["z"][n].untyped_storage().nbytes() == sd_n["sf"]["z"][n].numel() * 4
        # 状态字典与活的状态不共享：之后再走不改它
        snap = {n: b.clone() for n, b in sd_n["buf"].items()}
        run_sched(net, ref, net2, new, dev, SCHED[:1], start=50)
        assert all(torch.equal(snap[n], sd_n["buf"][n]) for n in snap)

        def roundtrip(sd):
            f = io.BytesIO(); torch.save(sd, f); f.seek(0)
            return torch.load(f, weights_only=False)

        # 交叉载入：旧实现存的给新实现、新实现存的给旧实现，同一起点接着走
        sd_r, sd_n = roundtrip(ref.state_dict()), roundtrip(new.state_dict())
        net_a, net_b = copy.deepcopy(net), copy.deepcopy(net)
        kw = dict(lr=0.02, momentum=0.95, nesterov=True, sf=sf, sf_warmup=3, sf_r=0.5)
        ref2, new2 = _RefMuon(muon_select(net_a), **kw), Muon(muon_select(net_b), **kw)
        assert ref2.load_state_dict(sd_n) == new2.load_state_dict(sd_r) == len(new.items)
        compare_muon(net_a, ref2, net_b, new2, dev)
        run_sched(net_a, ref2, net_b, new2, dev, SCHED, start=100)


@pytest.mark.integration
@pytest.mark.parametrize("sf", [False, True])
def test_muon_init_from_adam_x_of_restart(sf):
    with one_thread():
        net, ref, net2, new = make_pair("cpu", sf, True)
        opts = []
        for m in (net, net2):
            o = torch.optim.Adam(m.parameters(), lr=1e-3)
            put_grads(m, gen_grads(m, 0, 3, "cpu")); o.step()
            opts.append(o)
        assert ref.init_from_adam(opts[0]) == new.init_from_adam(opts[1]) == len(new.items)
        compare_muon(net, ref, net2, new, "cpu")
        run_sched(net, ref, net2, new, "cpu", SCHED[:3])
        for (n, p, _), (_, p2, _) in zip(ref.items, new.items):
            same(ref.x_of(n, p), new.x_of(n, p2))
        assert ref.restart_average() == new.restart_average()
        compare_muon(net, ref, net2, new, "cpu")
        run_sched(net, ref, net2, new, "cpu", SCHED[3:6], start=20)


def _real_net():
    mc = dict(vocab_size=4096, d=256, layers=6, heads=4, ff_mult=4, content_enchant=True, content_upgrade=True, obs_v16=True, obs_v17=True,
              obs_v18=True, obs_v19=True, obs_v26=True, obs_v27=True, future_content=True, value_hl=True, hl_bins=128, combat_aux=True, future_head=True)
    return PolicyValueNet(ModelConfig(**{k: v for k, v in mc.items() if k in ModelConfig.__dataclass_fields__}))


@pytest.mark.integration
@pytest.mark.slow
def test_muon_real_scale_parity():
    """FOOL 检查点（fool_ema_v24181）同配置的网络：44 个二维权重、9 个形状组，免调度 + Nesterov，两步（第二步跳过）逐位相同。"""
    with one_thread():
        net, ref, net2, new = make_pair("cpu", True, True, net_fn=_real_net)
        assert len(new.items) == 44 and len(new._stk) == 9
        run_sched(net, ref, net2, new, "cpu", [(True, 1.0, ()), (False, 0.0, ())])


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


KINDS = ["finite", "small", "nan_own", "inf_main", "inf_fh", "mixed_dtype", "overlap", "no_own"]


class _NoopOpt:
    """只记 step 调用（不融合：走同步判断）。"""
    def __init__(self):
        self.defaults, self.param_groups, self.n = {}, [], 0

    def step(self):
        self.n += 1


@pytest.mark.unit
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_clip_groups_bitwise(dev, kind):
    net_a, own_a = clip_case(kind, dev)
    net_b, own_b = clip_case(kind, dev)
    oa, ob = _NoopOpt(), _NoopOpt()
    bad_a = _ref_guarded_step(net_a, oa, 1.0, own_a)
    gn_a = _ref_guarded_step.last_gn
    bad_b = T.guarded_step(net_b, ob, 1.0, own_b)
    gn_b = T.guarded_step.last_gn
    torch.testing.assert_close(gn_a, gn_b, rtol=0, atol=0, equal_nan=True)      # 显卡上同样逐位（_foreach_norm 每张量的结果与同批无关）
    assert torch.equal(bad_a, bad_b) and oa.n == ob.n
    assert T.guarded_step.last_bad_host is bool(bad_b.item())
    for (n, pa), (_, pb) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert (pa.grad is None) == (pb.grad is None), n
        if pa.grad is not None:
            torch.testing.assert_close(pa.grad, pb.grad, rtol=0, atol=0, equal_nan=True, msg=n)
    expect_bad = kind in ("nan_own", "inf_main", "inf_fh")
    assert bool(bad_b.item()) == expect_bad
    # 主循环的健康统计：原来的 (1 − bad)·isfinite(last_gn) 与 1 − bad 相同
    assert torch.equal((1.0 - bad_b) * torch.isfinite(gn_b).float(), 1.0 - bad_b)


@pytest.mark.unit
def test_clip_groups_actually_clips_each_group():
    net, own = clip_case("finite", "cpu")
    before = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
    sep = {id(p) for g in own for p in g}
    groups = [[p for p in net.parameters() if id(p) not in sep]] + own
    norms = [torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in g if p.grad is not None])) if any(p.grad is not None for p in g) else torch.tensor(0.0) for g in groups]
    T.clip_groups_(groups, 1.0)
    for g, nm in zip(groups, norms):
        after = [p.grad for p in g if p.grad is not None]
        if after:
            tot = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t) for t in after]))
            assert abs(float(tot) - min(1.0, float(nm))) < 1e-4
    assert torch.equal(net.aux.weight.grad, before["aux.weight"])       # 范数小于 1 的组不缩放


@pytest.mark.integration
@pytest.mark.parametrize("bad_kind", ["finite", "inf_main"])
def test_guarded_step_schedulefree_with_muon(bad_kind):
    """免调度 Adam + Muon + 读数头 Adam：与原实现逐位相同；跳过时 k / weight_sum / lr_max 不动；每小批只 .item() 一次。"""
    def build():
        net, own = clip_case(bad_kind, "cpu")
        items = [("body.2.weight", net.body[2].weight, 1)]
        muon_ids = {id(net.body[2].weight)}
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        opt, _ = AdamScheduleFree.from_adam(opt, lr=1e-3, warmup_steps=2, exclude=muon_ids)
        opt.muon = Muon(items, 0.02, sf=True, sf_warmup=2)
        fh = list(net.fh.parameters())
        fh_opt = torch.optim.Adam(fh, lr=1e-3)
        return net, own, opt, fh_opt

    with one_thread():
        net_a, own_a, opt_a, fh_a = build()
        ra = _RefMuon(opt_a.muon.items, 0.02, sf=True, sf_warmup=2)       # 原实现的 Muon（同一组参数）
        opt_a.muon = ra
        net_b, own_b, opt_b, fh_b = build()
        k0 = [(g["k"], g["weight_sum"], g["lr_max"]) for g in opt_b.param_groups]
        bad_a = _ref_guarded_step(net_a, opt_a, 1.0, own_a)
        _ref_skip_step(fh_a, bad_a)

        seen = []
        orig_item = torch.Tensor.item

        def counting_item(self):
            seen.append(self)
            return orig_item(self)

        torch.Tensor.item = counting_item
        try:
            bad_b = T.guarded_step(net_b, opt_b, 1.0, own_b)
            T.skip_step(fh_b, bad_b, T.guarded_step.last_bad_host)
        finally:
            torch.Tensor.item = orig_item
        # 不融合的 torch.optim.Adam 自己对 CPU 上的 step 计数 .item()（显卡上也在 CPU，不是同步）：除去它们，其余只能有 bad 的一次
        steps = {id(st["step"]) for o in (fh_b,) for st in o.state.values() if "step" in st}
        syncs = [t for t in seen if id(t) not in steps]
        assert len(syncs) == 1 and syncs[0] is bad_b, len(syncs)      # 免调度 Adam 一次同步判断，读数头 Adam 用它的值不再同步
        assert torch.equal(bad_a, bad_b)
        for (n, pa), (_, pb) in zip(net_a.named_parameters(), net_b.named_parameters()):
            assert torch.equal(pa.detach(), pb.detach()), n
        k1 = [(g["k"], g["weight_sum"], g["lr_max"]) for g in opt_b.param_groups]
        if bad_kind == "finite":
            assert k1 != k0 and [g["k"] for g in opt_b.param_groups] == [g["k"] for g in opt_a.param_groups]
        else:
            assert k1 == k0
        sa, sb = opt_a.state_dict(), opt_b.state_dict()
        assert sa["param_groups"] == sb["param_groups"]
        for i in sa["state"]:
            for k, v in sa["state"][i].items():
                assert (torch.equal(v, sb["state"][i][k]) if torch.is_tensor(v) else v == sb["state"][i][k])
        assert (ra.sf_k, ra.sf_weight_sum) == (opt_b.muon.sf_k, opt_b.muon.sf_weight_sum)
        same(ra.buf["body.2.weight"], opt_b.muon.buf["body.2.weight"])
        for i, st in fh_a.state_dict()["state"].items():
            for k, v in st.items():
                assert torch.equal(v, fh_b.state_dict()["state"][i][k])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要显卡")
def test_guarded_step_fused_no_sync():
    net, own = clip_case("finite", "cuda")
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, fused=True)
    T.guarded_step(net, opt, 1.0, own)
    assert T.guarded_step.last_bad_host is None


# ---------------------------------------------------------------- 采集端 bf16 推理

def _actor_batch():
    from test_cand_attn import batch_of, make_net, mixed_obs
    obs, modes = mixed_obs()
    net = make_net(0, randomize=True, value_hl=True, combat_aux=True, future_head=True)
    return net, batch_of(obs, modes)


@pytest.mark.integration
def test_actor_bf16_off_bitwise():
    net, b = _actor_batch()
    with torch.no_grad():
        ref = net.forward_phi(b)
        for flag in (False, True):      # CPU 设备上开了也不起作用
            cfg = TrainConfig(); cfg.actor_bf16 = flag
            out = A.infer_phi(net, b, cfg, torch.device("cpu"))
            for r, o in zip(ref, out):
                assert o.dtype == torch.float32 and torch.equal(r, o)
    cfg = TrainConfig()
    assert cfg.actor_bf16 is False
    assert isinstance(A.infer_autocast(cfg, torch.device("cpu")), contextlib.nullcontext)


def _check_bf16(net, b, dev, monkeypatch):
    if dev == "cpu":
        monkeypatch.setattr(A, "_BF16_DEVICES", ("cuda", "cpu"))
    net = net.to(dev)
    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    cfg = TrainConfig(); cfg.actor_bf16 = True
    with torch.no_grad():
        lf, vf, zf = net.forward_phi(b)
        lb, vb, zb = A.infer_phi(net, b, cfg, torch.device(dev))
        assert lb.dtype == vb.dtype == zb.dtype == torch.float32
        assert torch.equal(torch.isneginf(lf), torch.isneginf(lb)) and torch.isfinite(vb).all() and torch.isfinite(zb).all()
        assert not torch.equal(lf, lb)       # 确实走了 bf16
        torch.manual_seed(0)
        dist = torch.distributions.Categorical(logits=lb)
        acts = dist.sample()
        lp_b = dist.log_prob(acts)
        lp_f = torch.distributions.Categorical(logits=lf).log_prob(acts)
        assert lp_b.dtype == torch.float32
        fin = torch.isfinite(lf)
        assert (lf[fin] - lb[fin]).abs().max() < 0.05
        assert (lp_f - lp_b).abs().max() < 0.05
        assert (vf - vb).abs().max() < 0.05 and (zf - zb).abs().max() < 0.05
        assert torch.allclose(torch.log_softmax(lb, -1).exp().sum(-1), torch.ones(lb.shape[0], device=dev), atol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize("dev", DEVICES)
def test_actor_bf16_on_close(dev, monkeypatch):
    net, b = _actor_batch()
    _check_bf16(net, b, dev, monkeypatch)


@pytest.mark.integration
def test_actor_bf16_cli_and_call_sites():
    assert TrainConfig.from_args([]).actor_bf16 is False
    assert TrainConfig.from_args(["--actor-bf16", "true"]).actor_bf16 is True
    assert TrainConfig.from_args(["--actor-bf16", "0"]).actor_bf16 is False
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--actor-bf16", "maybe"])
    import inspect
    src = inspect.getsource(A._actor_loop)
    assert "net.forward_phi(" not in src and "infer_phi(net, batch, cfg, device)" in src
    i = src.index("net.forward_all(bt)")
    assert "with infer_autocast(cfg, device):" in src[i - 200:i]
