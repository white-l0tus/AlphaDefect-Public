"""候选之间的注意力头（ModelConfig.cand_attn，Candidate-to-Candidate Transformer Head）的测试。

  python -m pytest -q python/tests/unit/test_cand_attn.py

合成帧（不需要引擎；帧的造法借 test_action_dedup.py）覆盖全部断言。可选：
  STS2_BASELINE_MODEL=<改动前的 model.py>   与它逐位对照默认关（cand_attn=False）的输出
  STS2_CA_CKPT=<检查点>                    真实检查点的清零初始化逐位相同（默认 weights/files_v5/fool_ema_v24181.pt，没有就跳过）
  STS2_CA_BENCH=1                          打印前向+反向的耗时对照（默认也跑，只是规模小）
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.support.models import (
    MODE_COMBAT,
    MODE_RUN,
    NOREC,
    SPECS_ALL,
    _meta_inputs,
    _np,
    batch_of,
    make_net,
    mixed_obs,
    randomize_zero,
    run,
    run7b_like,
    select_frame,
    synth_batch,
    varied_frame,
)

from sts2rl import model as M  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402


# ================================================================ 4. 候选之间确实互相看到，且不跨步

@pytest.mark.unit
def test_candidate_interaction_and_no_leak():
    obs = [varied_frame(5, 0), varied_frame(4, 1), select_frame()]
    modes = [MODE_COMBAT, MODE_COMBAT, MODE_RUN]
    for cross in (True, False):
        on = make_net(seed=1, randomize=True, **NOREC, cand_attn=True, cand_attn_cross=cross)
        randomize_zero(on, 1, only="ca_")
        off = make_net(seed=1, randomize=True, **NOREC)
        for net, expect_change in ((on, True), (off, False)):
            b = batch_of(obs, modes)
            l0, _ = run(net, b)
            cs, sl = b["cand_step"], b["cand_slot"]
            j = int(torch.nonzero((cs == 0) & (sl == 2))[0])     # 第 0 步的第 2 个候选
            b2 = dict(b); cf = b["cand_feats"].clone(); cf[j, :8] += 1.5; b2["cand_feats"] = cf
            l1, _ = run(net, b2)
            d = (l1 - l0).abs().nan_to_num(0.0)
            assert float(d[0, 2]) > 0                                      # 自己当然变
            others = float(d[0, [0, 1, 3, 4, 5]].max())
            assert (others > 1e-6) if expect_change else (others == 0.0), (cross, others)
            assert float(d[1:].max()) == 0.0                               # 别的步一点不变（不跨步）


@pytest.mark.unit
def test_k_zero_core_tokens_direct():
    """核心记录的列数为 0（K = 0）时直接调 _cand_attn：交叉注意力只剩占位键，输出有限。"""
    net = make_net(seed=3, randomize=True, cand_attn=True)
    randomize_zero(net, 3, only="ca_")
    obs, modes = mixed_obs()
    b = batch_of(obs, modes)
    B = b["core_idx"].shape[0]
    b0 = dict(b); b0["core_idx"] = b["core_idx"][:, :0]; b0["core_mask"] = b["core_mask"][:, :0]
    C, d = b["cand_step"].shape[0], net.cfg.d
    zc = torch.randn(C, 4 * d, requires_grad=True)
    ctx = torch.randn(b["tok_ints"].shape[0], d, requires_grad=True)
    cmac = b["macro"][b["cand_step"]]
    r = net._cand_attn(b0, zc, ctx, cmac)
    assert r.shape == (C,) and torch.isfinite(r).all()
    r.sum().backward()
    assert torch.isfinite(zc.grad).all()
    assert ctx.grad is None or float(ctx.grad.abs().sum()) == 0      # 没有核心记录：交叉注意力乘 0
    # 和完全不做交叉注意力的同一组权重相同（占位键的输出乘了 0）
    net2 = PolicyValueNet(ModelConfig(**{**net.cfg.__dict__, "cand_attn_cross": False})).eval()
    load_state(net2, {k: v for k, v in net.state_dict().items() if not any(s in k for s in (".n2.", ".q2.", ".kv2.", ".o2."))})
    with torch.no_grad():
        assert torch.allclose(net2._cand_attn(b0, zc, ctx, cmac), net._cand_attn(b0, zc, ctx, cmac), atol=1e-6)
    assert B == len(obs)
LAYOUT_ALL = [(8, 16, False), (16, 24, False), (8, 80, False), (70, 100, True)]      # 尾桶：(max n_cand, max n_core)，不取整


@pytest.mark.unit
def test_meta_partition_and_buckets():
    b = synth_batch(SPECS_ALL)
    meta = M.cand_attn_meta(*(_np(b[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")), b["width"])
    gs = meta["ca_groups"]
    assert M.CA_BUCKETS == ((8, 16), (16, 24), (8, 80))
    assert [(g["W"], g["K"], g["eager"]) for g in gs] == LAYOUT_ALL
    assert all(type(g["eager"]) is bool for g in gs)
    # 固定桶是普通 dict，尾桶装在 CaTail（只读映射、不是 dict：torch.compile 不展开它，见 model.CaTail）
    assert [type(g) for g in gs] == [dict, dict, dict, M.CaTail] and not isinstance(gs[-1], dict)
    C = b["cand_step"].shape[0]
    allc = np.concatenate([g["c_idx"] for g in gs])
    assert np.array_equal(np.sort(allc), np.arange(C))                             # 各桶的候选互不相交、合起来是全部
    cs = _np(b["cand_step"]); n_core = _np(b["core_mask"]).sum(1)
    # 没有候选的步（2、10）不进任何桶；(2, 20) 核心记录超 16 → (16, 24)；(2, 30)、(1, 65)、(8, 80) → 地图桶 (8, 80)
    expect = {0: {0, 3, 11, 12}, 1: {1, 9, 13}, 2: {6, 14, 15}, 3: {4, 5, 7, 8}}
    for j, g in enumerate(gs):
        steps = np.unique(cs[g["c_idx"]])
        assert set(steps.tolist()) == expect[j]
        assert np.all(np.diff(g["c_idx"]) > 0)                                        # 桶内候选行按整批的先后
        assert g["B"] == len(steps) and g["core_idx"].shape == (g["B"], g["K"]) and g["core_mask"].shape == (g["B"], g["K"])
        assert g["flat"].max() < g["B"] * g["W"] and len(np.unique(g["flat"])) == len(g["flat"])
        assert np.array_equal(g["core_mask"].sum(1), n_core[steps])
        for dt in (g["c_idx"], g["flat"], g["core_idx"]):
            assert dt.dtype == np.int64
        assert g["core_mask"].dtype == bool


@pytest.mark.unit
def test_meta_dense_remap_gapped_slots():
    """动作去重留下的 cand_slot 有空位：步内重排成 0..n−1，40 个槽里剩 5 个的步进第 0 桶（W = 8），不进尾桶。"""
    cs = np.zeros(5, np.int64); sl = np.array([0, 7, 19, 33, 39], np.int64)
    core_idx = np.arange(10, dtype=np.int64)[None]; core_mask = np.ones((1, 10), bool)
    gs = M.cand_attn_meta(core_idx, core_mask, cs, sl, 40)["ca_groups"]
    assert len(gs) == 1 and (gs[0]["W"], gs[0]["K"], gs[0]["eager"]) == (8, 16, False)
    assert gs[0]["flat"].tolist() == [0, 1, 2, 3, 4]
    # 同一步的候选打乱顺序给出：序号按原 cand_slot 排（c_idx 指回原行）
    cs2 = np.array([1, 0, 1, 0], np.int64); sl2 = np.array([9, 4, 2, 0], np.int64)
    gs2 = M.cand_attn_meta(np.zeros((2, 0), np.int64), np.zeros((2, 0), bool), cs2, sl2, 10)["ca_groups"]
    pos = dict(zip(gs2[0]["c_idx"].tolist(), gs2[0]["flat"].tolist()))
    assert pos == {3: 0, 1: 1, 2: 8, 0: 9}


@pytest.mark.unit
def test_meta_tail_tight_and_k_floor():
    """尾桶按实际最大值铺（不按 16 取整）；尾桶的步都没有核心记录时 K = 1（全 False 的一列），核心记录有 0 列时也一样。"""
    for K_all in (0, 3):
        core_idx = np.zeros((2, K_all), np.int64); core_mask = np.zeros((2, K_all), bool)
        cs = np.repeat(np.arange(2), [19, 23]); sl = np.concatenate([np.arange(19), np.arange(23)])
        gs = M.cand_attn_meta(core_idx, core_mask, cs, sl, 23)["ca_groups"]
        assert [(g["W"], g["K"], g["B"], g["eager"]) for g in gs] == [(23, 1, 2, True)]
        assert gs[0]["core_mask"].shape == (2, 1) and not gs[0]["core_mask"].any() and not gs[0]["core_idx"].any()


@pytest.mark.unit
def test_meta_empty():
    assert M.cand_attn_meta(np.zeros((0, 3), np.int64), np.zeros((0, 3), bool), np.zeros(0, np.int64), np.zeros(0, np.int64), 1) == {"ca_groups": []}
    # 有步、没有候选（全部 has_cand 为假）
    assert M.cand_attn_meta(np.zeros((3, 2), np.int64), np.ones((3, 2), bool), np.zeros(0, np.int64), np.zeros(0, np.int64), 1) == {"ca_groups": []}


def _old_layout(nc, nk):
    """改动前的三桶（(16, 24)、(32, 32)、尾桶按 16 取整）各桶的 (B, W, K)。"""
    c16 = lambda n: max(16, ((int(n) + 15) // 16) * 16)
    has = nc > 0
    b0 = has & (nc <= 16) & (nk <= 24); b1 = has & ~b0 & (nc <= 32) & (nk <= 32); b2 = has & ~b0 & ~b1
    out = [(int(b0.sum()), 16, 24), (int(b1.sum()), 32, 32)]
    if b2.any():
        out.append((int(b2.sum()), c16(nc[b2].max()), c16(nk[b2].max())))
    return [o for o in out if o[0]]


@pytest.mark.unit
def test_bucket_flops_run7b_like():
    """仿 run7b 分布的 4096 步：新分桶的自注意力 Σ B·W² 与交叉注意力 Σ B·W·(K + 1) 都明显小于改动前的三桶
    （真实 batch_dump.pkl 上实测 3.87× / 2.93×；这里只防布局退化）。"""
    nc, nk = run7b_like(4096)
    gs = M.cand_attn_meta(*_meta_inputs(nc, nk))["ca_groups"]
    new = [(g["B"], g["W"], g["K"]) for g in gs]
    old = _old_layout(nc, nk)
    self_ = lambda L: sum(b * w * w for b, w, _ in L)
    cross = lambda L: sum(b * w * (k + 1) for b, w, k in L)
    eff = lambda L: int(nc.sum()) / sum(b * w for b, w, _ in L)
    r_self, r_cross = self_(old) / self_(new), cross(old) / cross(new)
    print(f"\n[ca buckets] new {new}\n             old {old}\n  self {r_self:.2f}x  cross {r_cross:.2f}x  cand_eff {eff(old):.1%} -> {eff(new):.1%}")
    assert [g["eager"] for g in gs] == [False, False, False, True]
    assert r_self > 3.0 and r_cross > 2.0 and eff(new) > 0.5
