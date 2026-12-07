"""Muon 优化器（储君决策记录第 25 条，2026-11-09）：二维权重的更新取动量的正交化。

Jordan 等 2024（modded-nanogpt）：动量 → Newton–Schulz 五次迭代近似 U·Vᵀ（把更新的奇异值都推到 1 附近）→ 更新。
Liu 等 2025（Moonlight，“Muon is Scalable for LLM Training”）：再乘 0.2·√max(行, 列)，每步更新的均方根约为 0.2 × 学习率，与 AdamW 同一量纲。
动量用插值式 buf ← μ·buf + (1 − μ)·g，与 Adam 的一阶矩 exp_avg 是同一个量，从 Adam 切过来时直接接着它（见 init_from_adam）。

免调度平均（sf=True，2026-11-15，愚者决策记录第 16 条；用户：“muon 也改为平均”）：照 schedulefree.AdamScheduleFree 的办法，参数里存 y（算梯度的点），
z 用 Muon 的正交化方向按固定学习率走，平均点 x = (y − (1−β)·z)/β 只在导出时算；每步 y ← (1−c)·y + c·z，y ← y + lr·(β·(1−c) − 1)·d，z ← z − lr·d，
d 为正交化后的方向（已乘 rms·√max(行, 列)），c = lr_max^power·k^r / Σ。Muon 自己的动量照留（正交化作用在动量上），与免调度的插值叠在一起，
没有现成的理论或先例，靠试验看。

只管隐藏层的二维权重（select）：编码器的注意力（in_proj_weight 按 Q、K、V 三块各自正交化）与前馈、各头的隐藏层、中间投影。
嵌入、输入维很小的特征投影、各头的输出层、偏置、LayerNorm 与门控标量仍由原来的 Adam 管：guarded_step 先走 Muon，
再把这些参数的梯度清掉，融合 Adam 跳过没有梯度的参数（与只训价值一侧时同一机制）。Adam 里这些参数的旧状态原样留着。
"""
from __future__ import annotations

import os
from collections import defaultdict

import torch
from torch import nn


MERGE_CHECKS = 3        # L3-a：显卡上每一对先自检几步才开始合并（见 Muon.step）


def select(net: nn.Module, min_dim: int = 64, deny: tuple | None = None) -> list[tuple[str, nn.Parameter, int]]:
    """交给 Muon 的参数：[(名字, 参数, 按第 0 维切成几块)]。nn.Linear（含注意力的 out_proj）的权重，两维都不小于 min_dim，
    且不是某个 nn.Sequential 头的最后一层（输出层）；注意力的 in_proj_weight 切成 3 块。
    候选未来读数头（fh_ 开头，model.future_head）有自己的 Adam，不交给 Muon；候选注意力头（ca_ 开头，model.cand_attn）清零初始化后
    单独成一组 Adam（同格式 29 的 _v29），也不交给 Muon：打开它续训时 Muon 管的参数集合与检查点里的完全相同。
    deny：排除的 (模块路径前缀, 后缀)；不给时取参数归属的唯一来源 optim_setup.muon_deny()（설계서 4.5절）。"""
    if deny is None:
        from .optim_setup import muon_deny      # 函数内导入：optim_setup 在模块顶层导入本模块
        deny = muon_deny()
    prefix, suffix = deny
    last = set()
    for mn, m in net.named_modules():
        if isinstance(m, nn.Sequential):
            lins = [f"{mn}.{cn}" if mn else cn for cn, c in m.named_children() if isinstance(c, nn.Linear)]
            if lins:
                last.add(lins[-1])
    out = []
    for mn, m in net.named_modules():
        if isinstance(m, nn.MultiheadAttention) and m.in_proj_weight is not None and m.in_proj_weight.requires_grad:
            out.append((f"{mn}.in_proj_weight", m.in_proj_weight, 3))
        elif isinstance(m, nn.Linear) and mn not in last and min(m.weight.shape) >= min_dim and m.weight.requires_grad and not mn.startswith(prefix) and not mn.endswith(suffix):
            out.append((f"{mn}.weight", m.weight, 1))
    return out


def orthogonalize(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """[B, m, n] 逐个矩阵做 Newton–Schulz 迭代（Jordan 等 2024 的五次多项式系数，bfloat16），近似 U·Vᵀ。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon:
    def __init__(self, items: list[tuple[str, nn.Parameter, int]], lr: float, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5, rms: float = 0.2, sf: bool = False, sf_beta: float = 0.9, sf_warmup: int = 0, sf_power: float = 2.0,
                 sf_r: float = 0.0):
        self.items = items
        self.params = [p for _, p, _ in items]
        self.lr, self.momentum, self.nesterov, self.ns_steps, self.rms = lr, momentum, nesterov, ns_steps, rms
        self.sf, self.sf_beta, self.sf_warmup, self.sf_power, self.sf_r = sf, sf_beta, int(sf_warmup), sf_power, sf_r
        self.sf_k, self.sf_weight_sum, self.sf_lr_max = 0, 0.0, -1.0
        self.merge_ns: bool | str = os.environ.get("STS2_MUON_MERGE", "1") != "0"     # L3-a：(m, n) 与 (n, m) 两组合并正交化（见 step）
        self._merge_ok: dict[tuple, bool | int] = {}    # 每一对（min 键）的自检：已过的步数、True 合并、False 逐组；不存进 state_dict（重启后再自检）
        self.by_shape: dict[tuple[int, int], list[tuple[str, nn.Parameter, int]]] = defaultdict(list)
        for n, p, k in items:
            self.by_shape[(p.shape[0] // k, p.shape[1])].append((n, p, k))
        # 按形状分组连续存放（2026-12-03，Vast 4×4090 吞吐分析：Muon.step 占学习一遍的 12%，大半是逐参数的小算子调用）：
        # 每组（同一设备）的动量与 z 各是一张 [Σk, m, n] 的 fp32 张量，self.buf[名字] / self.z[名字] 是它按参数切出的视图（形状同参数），
        # 所以 state_dict / load_state_dict / init_from_adam 与检查点格式都不变；step 对整组一次算（见 _step_group）
        self.buf, self.z = {}, {}
        self._stk: dict[tuple, dict] = {}       # (m, n, 设备) → {"its", "buf", "z"}
        dev_groups: dict[tuple, list] = defaultdict(list)
        for (m, n), its in self.by_shape.items():
            for it in its:
                dev_groups[(m, n, it[1].device)].append(it)
        for (m, n, dev), its in dev_groups.items():
            tot = sum(k for _, _, k in its)
            st = {"its": its, "buf": torch.zeros(tot, m, n, dtype=torch.float32, device=dev)}
            if sf:
                st["z"] = torch.cat([p.detach().float().reshape(k, m, n) for _, p, k in its])
            off = 0
            for name, p, k in its:
                self.buf[name] = st["buf"][off:off + k].view(p.shape)
                if sf:
                    self.z[name] = st["z"][off:off + k].view(p.shape)
                off += k
            self._stk[(m, n, dev)] = st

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
        lr_, ckp1_ = (lr, ckp1) if self.sf else (None, None)
        full: dict[tuple, dict] = {}        # 整组都有梯度、精度一致的组：先收起来，下面按“同一横向”配对后一起正交化
        for key, st in self._stk.items():
            m, n = key[0], key[1]
            its = st["its"]
            if all(x[1].grad is not None for x in its) and len({(x[1].grad.dtype, x[1].dtype) for x in its}) == 1:
                full[key] = st
                continue
            its = [x for x in its if x[1].grad is not None]     # 只有一部分有梯度（只训价值一侧等）：照原来逐参数做（视图上原地改，同样写进分组张量）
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
        # L3-a（2026-12-07，Fable 5.2 训练提速报告 4.3 节）：(m, n) 与 (n, m) 两组在 Newton–Schulz 里都按同一个横向 (min, max) 算
        # （orthogonalize 把竖的先转置），合成一批一起正交化：竖的那组先转置成横的再拼，算完切开、转置回去，少一组调用（14 → 12 组）。
        # 竖的那组在合批里是连续存放（原来是转置视图），逐位相同取决于矩阵乘、范数的内核对两种存放是否同序累加：报告在 4090 上实测相同；
        # CPU 的 bf16 矩阵乘不同，而且与数据有关（第一步相同、之后几步 55% 的元素差 1e-4，tests/test_wave1_speed.py），CPU 上一律不合并。
        # 显卡上每一对在每个进程里先自检 MERGE_CHECKS 步：合批与逐组都算、这几步用逐组的结果更新，全部逐位相同才开始只合批，
        # 有一次不同就这一对一直逐组算。环境变量 STS2_MUON_MERGE=0 整个关掉。动量、z 的分组存放（_stk）与 state_dict 都不变。
        # merge_ns：True 按上面（显卡、自检），False 不合并，"force" 任何设备都不自检直接合并（测试用）
        done = set()
        for key, st in full.items():
            if key in done:
                continue
            m, n, dev = key
            mate = (n, m, dev)
            if (self.merge_ns and m != n and mate in full and mate not in done
                    and (self.merge_ns == "force" or (dev.type == "cuda" and self._merge_ok.get(min(key, mate), 0) is not False))
                    and full[mate]["its"][0][1].grad.dtype == st["its"][0][1].grad.dtype
                    and full[mate]["its"][0][1].dtype == st["its"][0][1].dtype):
                pair = min(key, mate)
                wide, tall = ((st, (m, n)), (full[mate], (n, m))) if m < n else ((full[mate], (n, m)), (st, (m, n)))
                u_w = self._group_u(wide[0], *wide[1], okf, mu)
                u_t = self._group_u(tall[0], *tall[1], okf, mu)
                kw = sum(k for _, _, k in wide[0]["its"])
                o = orthogonalize(torch.cat([u_w, u_t.mT]), self.ns_steps)
                o_w, o_t = o[:kw], o[kw:].mT
                passed = self._merge_ok.get(pair, 0)
                if self.merge_ns != "force" and passed is not True:
                    s_w, s_t = orthogonalize(u_w, self.ns_steps), orthogonalize(u_t, self.ns_steps)
                    same = bool(torch.equal(o_w, s_w) and torch.equal(o_t, s_t))
                    self._merge_ok[pair] = (True if passed + 1 >= MERGE_CHECKS else passed + 1) if same else False
                    o_w, o_t = s_w, s_t
                del u_w, u_t
                self._group_apply(wide[0], *wide[1], o_w, okf, lr_, ckp1_)
                self._group_apply(tall[0], *tall[1], o_t, okf, lr_, ckp1_)
                done.update((key, mate))
                continue
            self._step_group(st, m, n, okf, mu, lr_, ckp1_)
            done.add(key)

    def _step_group(self, st: dict, m: int, n: int, okf: torch.Tensor, mu: float, lr: float | None, ckp1: float | None) -> None:
        """一个形状组（全部有梯度）的一步，与上面逐参数的写法逐式相同、逐元素同一个算子（只是整组一次发）：
        g = nan_to_num(梯度)；buf ← lerp(buf, g, ok·(1−μ))；u = lerp(g, buf, μ)（Nesterov）或 buf；o = 正交化(u)；
        免调度：d = o·rms·√max(m, n)，y ← lerp(y, z, ok·c)，y ← y + d·(ok·lr·(β(1−c) − 1))，z ← z − d·(ok·lr)；否则 p ← p + o·(ok·(−lr·rms·√max))。
        参数各自是独立的 nn.Parameter：免调度时先拼成一张整组的张量算完再 _foreach_copy_ 写回（lerp 没有带显卡标量权重的多张量版本），
        不开免调度时直接 _foreach_add_。逐元素算子在显卡上与张量大小、切法无关，CPU 单线程同样逐位相同（测试见 tests/test_muon_opt.py）。"""
        self._group_apply(st, m, n, orthogonalize(self._group_u(st, m, n, okf, mu), self.ns_steps), okf, lr, ckp1)

    def _group_u(self, st: dict, m: int, n: int, okf: torch.Tensor, mu: float) -> torch.Tensor:
        """_step_group 的前半：更新动量，返回要正交化的 u（[Σk, m, n]，fp32）。"""
        its = st["its"]
        g = torch.cat([p.grad.reshape(k, m, n) for _, p, k in its]).float()       # cat 总是新分配，下面原地改它不碰梯度本身
        torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)
        buf = st["buf"]
        buf.lerp_(g, okf * (1.0 - mu))
        return g.lerp(buf, mu) if self.nesterov else buf

    def _group_apply(self, st: dict, m: int, n: int, o: torch.Tensor, okf: torch.Tensor, lr: float | None, ckp1: float | None) -> None:
        """_step_group 的后半：按正交化结果 o（[Σk, m, n]）更新参数（与 z）。"""
        its = st["its"]
        ps = [p for _, p, _ in its]
        pv = [p.view(k, m, n) for _, p, k in its]
        sizes = [k for _, _, k in its]
        if self.sf:
            d = o.float() * (self.rms * max(m, n) ** 0.5)
            del o
            z = st["z"]
            dt = ps[0].dtype
            y = torch.cat(pv)
            y.lerp_(z.to(dt), (okf * ckp1).to(dt))
            y.add_((d * (okf * lr * (self.sf_beta * (1.0 - ckp1) - 1.0))).to(dt))
            z.sub_(d * (okf * lr))
            ys = y.split(sizes)
            if hasattr(torch, "_foreach_copy_"):
                torch._foreach_copy_(pv, list(ys))
            else:       # 旧版 PyTorch 没有 _foreach_copy_
                for a, b in zip(pv, ys):
                    a.copy_(b)
            return
        step = okf * (-self.lr * self.rms * max(m, n) ** 0.5)
        torch._foreach_add_(pv, list((o.to(ps[0].dtype) * step).split(sizes)))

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
        # 各自复制成独立的 CPU 张量（分组存放后它们是同一张量的视图；原来在 CPU 上也是活的张量本身）：存进检查点的大小、格式与原来相同
        sd = {"buf": {n: b.detach().to("cpu", copy=True) for n, b in self.buf.items()}, "lr": self.lr, "momentum": self.momentum}
        if self.sf:
            sd["sf"] = {"z": {n: z.detach().to("cpu", copy=True) for n, z in self.z.items()}, "k": self.sf_k, "weight_sum": self.sf_weight_sum,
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
