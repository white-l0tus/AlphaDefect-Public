"""免调度 Adam 多张量（torch._foreach_*）实现与原来逐参数循环的对照测试（2026-12-03，run7b 吞吐分析第 5、6 节）。

  python -m pytest -q python/tests/unit/test_schedulefree_foreach.py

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

import pytest
import torch

from tests.support.schedulefree_foreach import (  # noqa: F401
    LATE,
    NEVER,
    Net,
    SHAPES,
    _RefSF,
    _gidx,
    build,
    compare,
    make_grads,
    max_diff,
    merge,
    run_pair,
    set_grads,
)


from sts2rl import train as T  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


CONFIGS = {
    "base": dict(lr=1e-3, betas=(0.9, 0.999), warmup=0, r=0.0, power=2.0, wd=0.0),
    "warm_wd_r": dict(lr=2e-3, betas=(0.9, 0.999), warmup=6, warm1=11, r=0.5, power=1.5, wd=0.01, inherit=True),
    "beta2_9999": dict(lr=5e-4, betas=(0.95, 0.9999), warmup=3, r=1.0, power=2.5, wd=0.05, inherit=True, k2=40),   # 接过来的 bc2 ≠ 1
    "restart": dict(lr=1e-3, betas=(0.9, 0.999), warmup=4, r=0.0, power=2.0, wd=0.0, inherit=True, k2=7, restart_at=12),
}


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
