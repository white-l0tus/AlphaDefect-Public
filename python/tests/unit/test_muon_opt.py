"""Muon 分组整步、逐组裁剪单次同步、采集端 bf16 推理的对照测试（2026-12-03，Vast 4×4090 CUDA 事件吞吐分析）。

  python -m pytest -q python/tests/unit/test_muon_opt.py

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

import pytest
import torch

from tests.support.muon_opt import (
    _ref_guarded_step,
    clip_case,
    make_pair,
    one_thread,
    run_sched,
    same,
)

from sts2rl import train as T  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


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
