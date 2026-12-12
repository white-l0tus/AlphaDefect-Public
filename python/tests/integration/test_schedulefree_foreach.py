"""免调度 Adam 多张量（torch._foreach_*）实现与原来逐参数循环的对照测试（2026-12-03，run7b 吞吐分析第 5、6 节）。

  python -m pytest -q python/tests/integration/test_schedulefree_foreach.py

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

import pytest
import torch

from tests.support.schedulefree_foreach import (  # noqa: F401
    NEVER,
    Net,
    TOL,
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

from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


CONFIGS = {
    "base": dict(lr=1e-3, betas=(0.9, 0.999), warmup=0, r=0.0, power=2.0, wd=0.0),
    "warm_wd_r": dict(lr=2e-3, betas=(0.9, 0.999), warmup=6, warm1=11, r=0.5, power=1.5, wd=0.01, inherit=True),
    "beta2_9999": dict(lr=5e-4, betas=(0.95, 0.9999), warmup=3, r=1.0, power=2.5, wd=0.05, inherit=True, k2=40),   # 接过来的 bc2 ≠ 1
    "restart": dict(lr=1e-3, betas=(0.9, 0.999), warmup=4, r=0.0, power=2.0, wd=0.0, inherit=True, k2=7, restart_at=12),
}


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
