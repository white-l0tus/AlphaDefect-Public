"""免调度 Adam 多张量（torch._foreach_*）实现与原来逐参数循环的对照测试（2026-12-03，run7b 吞吐分析第 5、6 节）。

  python -m pytest -q python/tests/test_schedulefree_foreach.py

_RefSF 是改动之前的 AdamScheduleFree.step 原样照抄（其余方法继承，同一检查点格式），两边喂同样的梯度逐步对照：
  - 20 步：多参数组（各自 lr、warmup_steps、k）、grad=None（从不出梯度的、中途才出梯度的、每步随机缺的）、
    从 Adam 接过来的二阶矩（n=100000，bc2 恰为 1.0 / 不为 1.0 两种 β2）、新建状态的偏差修正、r≠0、weight_lr_power≠2、
    外部解耦权重衰减（train.py 的 _foreach_mul_，wd=0 与 >0）、中途 restart_average、同一组里混 float32 / float64（按设备与精度分桶）
  - CPU 上 _foreach_* 退回逐张量调用同样的算子：要求逐位相同；显卡（有就测）要求 max_abs_diff < 1e-6
  - 跨参数组合并（merge_groups）自动 / 开 / 关三种都测；合并时各组标量（k、lr、ckp1）不同的不会被并进同一次调用
  - state_dict 的键、类型（n / sf_steps / k 是 int，weight_sum / lr_max 是 float）与值相同，torch.save 往返后两个方向互相载入接着走仍对得上
  - from_adam（含 exclude、sf_state 续接）、adam_state_dict、x_of / x_state（平均点导出）相同
  - train.skip_step：bad=1 时参数、状态、k 都不动（同步判断照旧）
"""
from __future__ import annotations

import copy
import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from sts2rl import train as T  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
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


def snapshot(net: Net, opt) -> dict:
    sd = opt.state_dict()
    return {"params": [p.detach().clone() for p in net.ps], "sd": sd}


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


CONFIGS = {
    "base": dict(lr=1e-3, betas=(0.9, 0.999), warmup=0, r=0.0, power=2.0, wd=0.0),
    "warm_wd_r": dict(lr=2e-3, betas=(0.9, 0.999), warmup=6, warm1=11, r=0.5, power=1.5, wd=0.01, inherit=True),
    "beta2_9999": dict(lr=5e-4, betas=(0.95, 0.9999), warmup=3, r=1.0, power=2.5, wd=0.05, inherit=True, k2=40),   # 接过来的 bc2 ≠ 1
    "restart": dict(lr=1e-3, betas=(0.9, 0.999), warmup=4, r=0.0, power=2.0, wd=0.0, inherit=True, k2=7, restart_at=12),
}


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


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(CONFIGS))
def test_parity_20_steps(name, device, merge):
    cfg = CONFIGS[name]
    (na, oa), (nb, ob), diffs = run_pair(cfg, device)
    assert len(diffs) == 20
    # 覆盖面自查：从不出梯度的参数不建状态，中途出梯度的从第 10 步起建，接过来的 n 从 100000 往上数
    never, late = nb.ps[_gidx(*NEVER)], nb.ps[_gidx(*LATE)]
    assert never not in ob.state
    assert ob.state[late]["n"] == ob.state[late]["sf_steps"] <= 10
    if cfg.get("inherit"):
        assert ob.state[nb.ps[0]]["n"] > 100_000
    assert [g["k"] for g in ob.param_groups] == [20, 20, 20 + cfg.get("k2", 0)]
    # 参数确实动了
    assert max_diff(list(nb.ps), list(Net(device, 0).ps)) > 1e-4


@pytest.mark.unit
def test_mixed_bc2_scalarlist(merge):
    """同一桶里 bc2 有等于 1.0 的（接过来的）也有不等的（新建的）：走 _foreach_div 的标量表分支。"""
    cfg = dict(CONFIGS["warm_wd_r"])
    na, nb = Net("cpu"), Net("cpu")
    oa, ob = build(_RefSF, na, cfg), build(AdamScheduleFree, nb, cfg)
    bc = [1.0 - cfg["betas"][1] ** min(ob.state.get(p, {}).get("n", 0) + 1, 100_000) for p in nb.groups()["g0"] if p.dtype == torch.float32]
    assert 1.0 in bc and any(c != 1.0 for c in bc)
    run_pair(cfg, "cpu", steps=3, a=(na, oa), b=(nb, ob))


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
def test_state_dict_roundtrip_cross_load(device, merge):
    """前 10 步后存检查点（torch.save 往返），新旧两类互相载入接着走 10 步，与一直不断的旧实现对得上；格式逐项相同。"""
    cfg = CONFIGS["warm_wd_r"]
    (na, oa), (nb, ob), _ = run_pair(cfg, device, steps=10)
    sd_ref = oa.state_dict()

    def roundtrip(x):
        buf = io.BytesIO(); torch.save(x, buf); buf.seek(0)
        return torch.load(buf, map_location=device, weights_only=False)

    # 旧实现存的检查点 → 新实现；新实现存的 → 旧实现
    nc, nd = copy.deepcopy(na), copy.deepcopy(nb)
    oc = build(AdamScheduleFree, nc, {**cfg, "inherit": False}); oc.load_state_dict(roundtrip(sd_ref))
    od = build(_RefSF, nd, {**cfg, "inherit": False}); od.load_state_dict(roundtrip(ob.state_dict()))
    compare(na, oa, nc, oc, exact=device == "cpu")
    for k, v in sd_ref["state"].items():       # 状态的键与 Python 类型原样
        assert set(v) == set(oc.state_dict()["state"][k])
        assert isinstance(v["n"], int) and isinstance(v.get("sf_steps", 0), int)
    for g in sd_ref["param_groups"]:
        assert isinstance(g["k"], int) and isinstance(g["weight_sum"], float) and isinstance(g["lr_max"], float)
    run_pair(cfg, device, steps=10, a=(na, oa), b=(nc, oc), start=10)
    run_pair(cfg, device, steps=10, a=(nb, ob), b=(nd, od), start=10)
    compare(na, oa, nd, od, exact=device == "cpu")


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
def test_eval_exports(device):
    """平均点导出 x_of / x_state、adam_state_dict 两边相同（含没有状态、没走过免调度步的参数照原值）。"""
    cfg = CONFIGS["beta2_9999"]
    (na, oa), (nb, ob), _ = run_pair(cfg, device, steps=20)
    xa, xb = oa.x_state(na), ob.x_state(nb)
    assert xa.keys() == xb.keys()
    assert max_diff([xa[k] for k in xa], [xb[k] for k in xa]) <= (0.0 if device == "cpu" else TOL)
    assert all(v.device.type == "cpu" for v in xb.values())
    never = _gidx(*NEVER)
    assert torch.equal(xb[f"ps.{never}"], nb.ps[never].detach().cpu())
    aa, ab = oa.adam_state_dict(), ob.adam_state_dict()
    assert aa["param_groups"] == ab["param_groups"] and aa["state"].keys() == ab["state"].keys()
    for i in aa["state"]:
        for k in ("step", "exp_avg", "exp_avg_sq"):
            assert max_diff([aa["state"][i][k]], [ab["state"][i][k]]) <= (0.0 if device == "cpu" else TOL)


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
def test_from_adam_and_resume(device, merge):
    """from_adam（exclude 掉一部分参数、二阶矩接 Adam 的）走 20 步；再用 sf_state 续接（train.py 的续训路径）接着走。"""
    cfg = dict(lr=1e-3, betas=(0.9, 0.999), warmup=5, r=0.0, power=2.0, wd=0.0)
    pairs = []
    for cls in (_RefSF, AdamScheduleFree):
        net = Net(device, 3)
        gs = net.groups()
        adam = torch.optim.Adam([{"params": gs[k]} for k in ("g0", "g1", "g2")], lr=1e-3, eps=1e-5)
        for t in range(3):
            set_grads(net, make_grads(100 + t, 3)); adam.step()
        sf, msg = cls.from_adam(adam, lr=cfg["lr"], warmup_steps=cfg["warmup"], exclude={id(gs["g0"][0])})
        assert type(sf) is cls and "从 Adam 切过来" in msg
        pairs.append((net, sf))
    (na, oa), (nb, ob), _ = run_pair(cfg, device, steps=20, seed=3, a=pairs[0], b=pairs[1])
    sd = copy.deepcopy(ob.state_dict())
    res = []
    for cls, net in ((_RefSF, na), (AdamScheduleFree, nb), (AdamScheduleFree, nb)):
        net2 = copy.deepcopy(net); gs = net2.groups()
        adam = torch.optim.Adam([{"params": gs[k]} for k in ("g0", "g1", "g2")], lr=1e-3, eps=1e-5)
        sf, msg = cls.from_adam(adam, lr=cfg["lr"], warmup_steps=cfg["warmup"], sf_state=copy.deepcopy(sd))
        assert "已走 20 步" in msg
        res.append((net2, sf))
    run_pair(cfg, device, steps=10, seed=3, a=res[0], b=res[1], start=20)
    run_pair(cfg, device, steps=10, seed=3, a=(na, oa), b=res[2], start=20)       # 续接的与一直没断的也相同


@pytest.mark.unit
def test_skip_step_bad_keeps_everything():
    """train.skip_step 对免调度 Adam 仍是同步判断：bad=1 时参数、z、二阶矩、n、sf_steps、k、weight_sum、lr_max 都不动。"""
    cfg = CONFIGS["warm_wd_r"]
    (_, _), (nb, ob), _ = run_pair(cfg, "cpu", steps=5)
    before_p = [p.detach().clone() for p in nb.ps]
    before_sd = copy.deepcopy(ob.state_dict())
    set_grads(nb, [None if g is None else torch.full_like(g, float("nan")) for g in make_grads(5, 0)])
    T.skip_step(ob, torch.ones(()))
    assert all(torch.equal(a, b.detach()) for a, b in zip(before_p, nb.ps))
    sd = ob.state_dict()
    assert sd["param_groups"] == before_sd["param_groups"]
    for i, st in before_sd["state"].items():
        for k, v in st.items():
            assert (torch.equal(v, sd["state"][i][k]) if torch.is_tensor(v) else v == sd["state"][i][k])
    set_grads(nb, make_grads(5, 0))
    T.skip_step(ob, torch.zeros(()))
    assert [g["k"] for g in ob.param_groups] == [6, 6, 6]
    assert not all(torch.equal(a, b.detach()) for a, b in zip(before_p, nb.ps))


@pytest.mark.unit
def test_no_grad_step_only_advances_k():
    """一组里全没有梯度：不建状态、参数不动，只有 k 与平均权重前进（与原来相同）。"""
    cfg = CONFIGS["base"]
    na, nb = Net("cpu"), Net("cpu")
    oa, ob = build(_RefSF, na, cfg), build(AdamScheduleFree, nb, cfg)
    for opt in (oa, ob):
        opt.step()
    compare(na, oa, nb, ob, exact=True)
    assert not ob.state and [g["k"] for g in ob.param_groups] == [1, 1, 1]


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_merge_groups_call_count(device, monkeypatch):
    """合并时只把这一步标量完全相同的组并进同一次调用：三组同 lr 同 k → 每种精度一次；某组 k 不同（预热中 lr 不同）→ 单独一次。"""
    calls = []
    real = torch._foreach_lerp_
    monkeypatch.setattr(torch, "_foreach_lerp_", lambda ps, zs, w: (calls.append((len(ps), w)), real(ps, zs, w))[1])
    cfg = dict(lr=1e-3, betas=(0.9, 0.999), warmup=4, r=0.0, power=2.0)
    for merge, k2, expect in ((True, 0, 2), (False, 0, 4), (True, 2, 3)):
        monkeypatch.setattr(AdamScheduleFree, "merge_groups", merge)
        net = Net(device)
        gs = net.groups()
        opt = AdamScheduleFree([{"params": gs[k]} for k in ("g0", "g1", "g2")], lr=cfg["lr"], warmup_steps=cfg["warmup"])
        opt.param_groups[2]["k"] = k2
        set_grads(net, [None if i == _gidx(*NEVER) else torch.randn(s, dtype=dt) for i, (_, s, dt) in enumerate(SHAPES)])
        calls.clear()
        opt.step()
        assert len(calls) == expect, (merge, k2, calls)
        assert sum(n for n, _ in calls) == sum(1 for p in net.ps if p.grad is not None)
