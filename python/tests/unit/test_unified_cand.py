"""架构 1+2 的测试（2026-12-03）：

  架构 1  ModelConfig.unified_cand    候选作为记录进主干编码器（核心记录 + N_POOLS 个汇总槽 + 候选），g 对三者一起平均
  架构 2  ModelConfig.cand_edge_bias  候选注意力头（cand_attn）自注意力的成对关系偏置 E_ij（ca_edge_mlp，最后一层清零）
          ModelConfig.cand_zero_sum   每步有效候选打分减去本步平均（零和）
  跨架构老师 KL                        train.build_teacher：老师按自己检查点的配置建网（旧架构老师 + 新架构学生共用同一批）

  python -m pytest -q python/tests/unit/test_unified_cand.py

合成帧（不需要引擎），帧与网络的造法借 test_cand_attn.py / test_action_dedup.py。可选：
  STS2_BASELINE_MODEL=<改动前（候选注意力头之前）的 model.py>   与它逐位对照默认关的输出（也由 test_cand_attn 覆盖）
  STS2_CA_SKIP_COMPILE=1                                        跳过 torch.compile 的测试
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from tests.support.unified_cand import (
    UC,
    _grads_close,
    _meta,
    big_obs,
    ca_edge_net,
    edge_batch,
    fwd_bwd,
    grad_maxdiff,
    regroup,
    uc_net,
    with_meta,
)

from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import N_POOLS, deck_view  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402
from tests.support.frames import strikes_frame  # noqa: E402
from tests.support.models import (FULL, MODE_COMBAT, MODE_RUN, _np, batch_of, deck_only_frame, make_net,  # noqa: E402
                            maxdiff, no_cand_frame, packed_cpu, run, varied_frame, with_ca)
ARCH2 = dict(cand_attn=True, cand_edge_bias=True, cand_zero_sum=True)


# ================================================================ 0. unified_packed_meta（组批线程的打包下标）

def _ref_layout(core_mask, cand_step):
    """逐步写的参考：每步 [核心记录, 汇总槽, 本步候选（按出现先后）]。"""
    B = core_mask.shape[0]
    L, dc, dp, dcand = [], {}, [], {}
    off = 0
    for i in range(B):
        cols = np.flatnonzero(core_mask[i])
        for j, c in enumerate(cols):
            dc[(i, c)] = off + j
        n = len(cols)
        dp += [off + n + p for p in range(N_POOLS)]
        rows = np.flatnonzero(cand_step == i)
        for r_, c in enumerate(rows):
            dcand[c] = off + n + N_POOLS + r_
        L.append(n + N_POOLS + len(rows)); off += L[-1]
    return np.array(L), dc, np.array(dp), dcand


@pytest.mark.unit
@pytest.mark.parametrize("shuffle", [False, True])
def test_unified_packed_meta_layout(shuffle):
    rng = np.random.default_rng(0)
    B, K = 9, 7
    nk = rng.integers(0, K + 1, B); nk[2] = 0
    core_mask = np.arange(K)[None] < nk[:, None]       # 核心记录在前缀（collate_ragged 的布局；packed_meta 同样按列号定位）
    core_idx = np.where(core_mask, rng.integers(0, 100, (B, K)), 0)
    nc = rng.integers(0, 6, B); nc[[0, 5]] = 0
    cs = np.repeat(np.arange(B), nc)
    if shuffle:
        cs = cs[rng.permutation(len(cs))]
    m = M.unified_packed_meta(core_idx, core_mask, cs)
    pk = M.packed_meta(core_idx, core_mask)
    L, dc, dp, dcand = _ref_layout(core_mask, cs)
    assert np.array_equal(m["upk_len"], L) and m["upk_T"] == int(L.sum()) and m["upk_max"] == int(L.max())
    assert np.array_equal(m["upk_offsets"], np.concatenate([[0], np.cumsum(L)]))
    rows, cols = np.nonzero(core_mask)
    assert np.array_equal(m["upk_dest_core"], [dc[(r, c)] for r, c in zip(rows, cols)])
    assert np.array_equal(m["upk_core_tok"], core_idx[rows, cols]) and np.array_equal(m["upk_core_tok"], pk["pk_core_tok"])
    assert np.array_equal(m["upk_dest_pool"], dp)
    assert np.array_equal(m["upk_dest_cand"], [dcand[c] for c in range(len(cs))])
    assert np.array_equal(m["upk_seg"], np.repeat(np.arange(B), L))
    # 位置互不重叠、正好铺满 [0, T)
    allpos = np.concatenate([m["upk_dest_core"], m["upk_dest_pool"], m["upk_dest_cand"]])
    assert np.array_equal(np.sort(allpos), np.arange(m["upk_T"]))
    for k in ("upk_offsets", "upk_len", "upk_core_tok", "upk_dest_core", "upk_dest_pool", "upk_dest_cand", "upk_seg"):
        assert m[k].dtype == np.int64, k
    assert type(m["upk_T"]) is int and type(m["upk_max"]) is int
    # pk_* 不受影响（与没有候选时的 unified_packed_meta 相同）
    m0 = M.unified_packed_meta(core_idx, core_mask, np.zeros(0, np.int64))
    for k in ("offsets", "len", "core_tok", "dest_core", "dest_pool", "seg", "T", "max"):
        assert np.array_equal(np.asarray(m0["upk_" + k]), np.asarray(pk["pk_" + k])), k


@pytest.mark.unit
def test_unified_packed_meta_empty():
    m = M.unified_packed_meta(np.zeros((3, 2), np.int64), np.ones((3, 2), bool), np.zeros(0, np.int64))
    assert m["upk_dest_cand"].shape == (0,) and m["upk_dest_cand"].dtype == np.int64
    assert m["upk_T"] == 3 * (2 + N_POOLS)
    e = M.unified_packed_meta(np.zeros((0, 2), np.int64), np.zeros((0, 2), bool), np.zeros(0, np.int64))
    assert e["upk_T"] == 0 and e["upk_max"] == N_POOLS and e["upk_dest_cand"].shape == (0,)


def _probe_net(heads=8):
    """ca_edge_mlp 设成“第 h 个头直接读第 h 个特征”（第一层取单位阵、GELU 后第二层取对应行）：E[b, h, i, j] = gelu(特征_h)。"""
    net = make_net(seed=9, cand_attn=True, cand_edge_bias=True, cand_attn_heads=heads)
    with torch.no_grad():
        l1, l2 = net.ca_edge_mlp[0], net.ca_edge_mlp[2]
        l1.weight.zero_(); l1.bias.zero_(); l2.weight.zero_(); l2.bias.zero_()
        for h in range(7):
            l1.weight[h, h] = 1.0
            if h < heads:
                l2.weight[h, h] = 1.0
    return net


@pytest.mark.unit
def test_edge_bias_features_exact():
    """7 维特征逐项核对：同一 A（≥ 0）、同一 B、同一动作、同一 ID（> 0）、费用之和（特征 0）、总伤害之和（特征 6）、格挡之和（特征 8）；无效的对为 0。"""
    net = _probe_net()
    gelu = torch.nn.functional.gelu
    a = torch.tensor([3, 3, -1, 5, 7]); bb = torch.tensor([-1, 9, 9, 9, -1]); act = torch.tensor([1, 1, 2, 2, 0])
    cid = torch.tensor([0, 11, 11, 12, 0])
    cf = torch.tensor([[1.0, 0.5, 2.0], [2.0, 0.0, 0.0], [0.0, 1.5, 0.0], [3.0, 0.0, 1.0], [0.5, 0.5, 0.5]])
    flat = torch.tensor([0, 1, 2, 3, 4])           # 两步、W = 4：第 0 步 4 个候选，第 1 步 1 个（第 1 步的位置 0），其余为填充
    B, W = 2, 4
    valid = torch.zeros(B * W, dtype=torch.bool).index_fill(0, flat, True).view(B, W)
    E = net._ca_edge_bias((a, bb, act, cid, cf), flat, B, W, valid, torch.float32)
    assert E.shape == (B, 8, W, W) and torch.isfinite(E).all()
    i, j = 0, 1     # 同一 A、不同 B、同一动作、不同 ID
    assert float(E[0, 0, i, j]) == pytest.approx(float(gelu(torch.tensor(1.0))))
    assert float(E[0, 1, i, j]) == 0.0 and float(E[0, 2, i, j]) == pytest.approx(float(gelu(torch.tensor(1.0))))
    assert float(E[0, 3, i, j]) == 0.0
    assert float(E[0, 4, i, j]) == pytest.approx(float(gelu(torch.tensor(3.0))))           # 费用 1 + 2
    assert float(E[0, 5, i, j]) == pytest.approx(float(gelu(torch.tensor(0.5))))           # 伤害 0.5 + 0
    assert float(E[0, 6, i, j]) == pytest.approx(float(gelu(torch.tensor(2.0))))           # 格挡 2 + 0
    assert float(E[0, 0, 2, 2]) == 0.0                                                     # A = −1 不算“同一 A”
    assert float(E[0, 1, 1, 2]) == pytest.approx(float(gelu(torch.tensor(1.0))))           # 同一 B（9）
    assert float(E[0, 3, 1, 2]) == pytest.approx(float(gelu(torch.tensor(1.0))))           # 同一 ID（11）
    assert float(E[0, 3, 0, 0]) == 0.0                                                     # ID 0 不算
    # 无效的对（填充位置）一律为 0；第 1 步只有自己
    assert float(E[1, :, 1:, :].abs().sum()) == 0 and float(E[1, :, :, 1:].abs().sum()) == 0
    assert float(E[1, 4, 0, 0]) == pytest.approx(float(gelu(torch.tensor(1.0))))           # 0.5 + 0.5
    # 改一个候选的费用：只有含它的对变
    cf2 = cf.clone(); cf2[3, 0] += 2.0
    E2 = net._ca_edge_bias((a, bb, act, cid, cf2), flat, B, W, valid, torch.float32)
    d = (E2 - E).abs()[0, 4]
    assert float(d[3].sum()) > 0 and float(d[:, 3].sum()) > 0 and float(d[:3, :3].sum()) == 0


@pytest.mark.unit
def test_edge_bias_old_feature_width():
    """候选特征不到 9 列（旧格式）：缺的列按 0，不报错。"""
    net = _probe_net()
    b = {"cand_feats": torch.ones(3, 4), "cand_ints": torch.zeros(3, 5, dtype=torch.long), "cand_a": torch.zeros(3, dtype=torch.long),
         "cand_b": torch.zeros(3, dtype=torch.long)}
    ea, eb, act, cid, cf = net._ca_edge_inputs(b)
    assert cf.shape == (3, 3) and torch.equal(cf[:, 0], torch.ones(3)) and float(cf[:, 1:].abs().sum()) == 0


# ================================================================ 5. 零和（cand_zero_sum）

@pytest.mark.unit
@pytest.mark.parametrize("kw", [{}, UC, {"cand_attn": True, "cand_edge_bias": True}, {**UC, **ARCH2, **FULL}])
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_zero_sum_mean_and_softmax(kw, dedup):
    """每步有效候选的对数几率平均为 0（< 1e-6）；log_softmax 与不开零和（同一组权重）相同；没有候选的行保持占位。"""
    kw = {k: v for k, v in kw.items() if k != "cand_zero_sum"}
    off = make_net(seed=13, randomize=True, **kw)
    on = PolicyValueNet(ModelConfig(**{**off.cfg.__dict__, "cand_zero_sum": True})).eval()
    load_state(on, off.state_dict())
    obs, modes = big_obs()
    b = batch_of(obs, modes, dedup)
    for fn in ("forward_all", "forward_infer"):
        (l0, v0), (l1, v1) = run(off, b, fn), run(on, b, fn)
        fin = torch.isfinite(l1)
        assert torch.equal(fin, torch.isfinite(l0))
        has = b["has_cand"]
        mean = (l1.nan_to_num(0.0, 0.0, 0.0) * fin).sum(-1) / fin.sum(-1).clamp(min=1)
        assert float(mean[has].abs().max()) < 1e-6
        assert torch.equal(l1[~has], l0[~has])                         # 没有候选的行：占位 0 与 −inf 不变
        lp0, lp1 = torch.log_softmax(l0, -1), torch.log_softmax(l1, -1)
        assert maxdiff(lp0, lp1) < 1e-5
        if not on.cfg.recycle:          # 回灌的第一遍分布统计对平移不变，但特征里的数值误差会被放大，只比较不回灌的价值
            assert torch.equal(v0, v1)


@pytest.mark.unit
def test_zero_sum_function_edge_cases():
    s = torch.tensor([1.0, 3.0, -2.0, 5.0])
    cs = torch.tensor([0, 0, 2, 2])
    out = M._zero_sum(s, cs, 4)
    assert torch.allclose(out, torch.tensor([-1.0, 1.0, -3.5, 3.5]))
    assert M._zero_sum(torch.zeros(0), torch.zeros(0, dtype=torch.long), 3).shape == (0,)
    o16 = M._zero_sum(s.bfloat16(), cs, 4)
    assert o16.dtype == torch.bfloat16


@pytest.mark.unit
def test_search_kl_signature():
    import inspect
    from sts2rl.search_kl import SearchKL
    assert "unified_cand" in inspect.signature(SearchKL.__init__).parameters


# ================================================================ 9. run8_v2 剖析第 2 / 3 优先级（2026-12-03）：pk_* 按需、cross=False 的候选桶、
#                                                                    单组快路径（_attend_single_uc）、不分桶候选头的宽度压缩（_ca_dense）

from tests.support.models import SPECS_ALL, _amax, _ca_fwd_bwd, _ca_inputs, synth_batch  # noqa: E402


# ---------------------------------------------------------------- 9.1 cand_attn_meta(cross=False)

@pytest.mark.unit
def test_meta_nocross_layout():
    """cross=False：只按候选数分桶（8、16、尾桶），core_idx / core_mask 为 None、K = 0；
    地图步 (n_cand ≤ 8, n_core = 65)、(2, 30)、(8, 80) 都并进 W = 8 的桶（cross 时它们单开 (8, 80)）。"""
    b = synth_batch(SPECS_ALL)
    args = [_np(b[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")]
    gs = M.cand_attn_meta(*args, b["width"], cross=False)["ca_groups"]
    assert M.CA_BUCKETS_NOCROSS == (8, 16)
    assert [(g["W"], g["K"], g["eager"]) for g in gs] == [(8, 0, False), (16, 0, False), (70, 0, True)]
    assert [type(g) for g in gs] == [dict, dict, M.CaTail]
    assert all(g["core_idx"] is None and g["core_mask"] is None for g in gs)
    cs = _np(b["cand_step"])
    expect = {0: {0, 3, 6, 8, 11, 12, 13, 14, 15}, 1: {1, 9}, 2: {4, 5, 7}}
    for j, g in enumerate(gs):
        steps = np.unique(cs[g["c_idx"]])
        assert set(steps.tolist()) == expect[j], j
        assert g["B"] == len(steps) and g["flat"].max() < g["B"] * g["W"] and len(np.unique(g["flat"])) == len(g["flat"])
        assert g["c_idx"].dtype == np.int64 and g["flat"].dtype == np.int64
    assert np.array_equal(np.sort(np.concatenate([g["c_idx"] for g in gs])), np.arange(cs.shape[0]))
    # 地图步单独成批时只有一个 W = 8 的桶（cross 时是 (8, 80)）
    m = synth_batch([(1, 65), (2, 70), (8, 80)])
    margs = [_np(m[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")]
    assert [(g["W"], g["K"]) for g in M.cand_attn_meta(*margs, m["width"], cross=False)["ca_groups"]] == [(8, 0)]
    assert [(g["W"], g["K"]) for g in M.cand_attn_meta(*margs, m["width"])["ca_groups"]] == [(8, 80)]
    # 空批、全部没有候选
    assert M.cand_attn_meta(np.zeros((3, 2), np.int64), np.ones((3, 2), bool), np.zeros(0, np.int64), np.zeros(0, np.int64), 1, cross=False) == {"ca_groups": []}
    # batch_to / batch_tensors：None 原样穿过，每桶只有 c_idx、flat 两个张量
    t = M.batch_to("ca_groups", gs, lambda a: torch.from_numpy(a))
    assert all(g["core_idx"] is None for g in t) and len(list(M.batch_tensors(t))) == 2 * len(gs)
    assert type(t[-1]) is M.CaTail


# ---------------------------------------------------------------- 9.2 pk_* 按需（need_pk / need_upk / batch_needs）

@pytest.mark.unit
def test_batch_needs():
    legacy = ModelConfig(d=32, layers=1, heads=2)
    uc = ModelConfig(d=32, layers=1, heads=2, **UC, cand_attn=True, cand_attn_cross=False)
    uc_x = ModelConfig(d=32, layers=1, heads=2, **UC, cand_attn=True)
    assert T.batch_needs(uc) == {"need_pk": False, "need_upk": True, "cand_attn_cross": False}
    assert T.batch_needs(uc, legacy) == {"need_pk": True, "need_upk": True, "cand_attn_cross": False}         # 旧架构老师读 pk_*
    assert T.batch_needs(uc, uc_x) == {"need_pk": False, "need_upk": True, "cand_attn_cross": True}          # 老师要交叉注意力的桶
    assert T.batch_needs(legacy) == {"need_pk": True, "need_upk": False, "cand_attn_cross": False}
    assert T.batch_needs(legacy, uc) == {"need_pk": True, "need_upk": True, "cand_attn_cross": False}


@pytest.mark.unit
def test_search_kl_need_flags():
    """SearchKL：need_pk / need_upk / cand_attn_cross 的默认值与改动前相同（pk_* 总附、upk_* 跟 unified_cand、cross=True）。"""
    import inspect
    from sts2rl.search_kl import SearchKL
    ps = inspect.signature(SearchKL.__init__).parameters
    assert {"need_pk", "need_upk", "cand_attn_cross"} <= set(ps)
    assert ps["need_pk"].default is None and ps["need_upk"].default is None and ps["cand_attn_cross"].default is True


# ---------------------------------------------------------------- 9.3 _attend_grouped_uc 的单组快路径（_attend_single_uc）

def _force_multi(net):
    """让 _attend_grouped_uc 一律走一般路径（_attend_multi_uc），作对照。"""
    n2 = copy.deepcopy(net)
    n2._attend_single_uc = lambda b, e, pools, u, kg: n2._attend_multi_uc(b, e, pools, u)
    return n2


@pytest.mark.unit
@pytest.mark.parametrize("kw", [UC, {**UC, **ARCH2}, {**UC, **ARCH2, **FULL}], ids=["uc", "uc_arch2", "uc_arch2_full"])
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_single_group_fast_path_parity(kw, dedup):
    """单组（collate 给小批的默认分组）：快路径与一般路径的输出、全部参数梯度相差 < 1e-5（实际逐位相同），与打包路径 < 1e-5。
    含没有候选的步、局面视图、没有核心记录的步、去重的 cand_mult、候选多到 20 个的步。"""
    net = uc_net(seed=34, **kw).train()
    obs, modes = big_obs()
    b = batch_of(obs, modes, dedup)
    assert len(b["groups"]) == 1 and b["groups"][0][0].shape[0] == len(obs)
    if dedup == "all":
        assert b["cand_mult"] is not None and float(b["cand_mult"].max()) > 1
    calls = []
    orig = net._attend_single_uc
    net._attend_single_uc = lambda *a: (calls.append(1), orig(*a))[1]
    bb = with_ca(b) if net.cfg.cand_attn else b
    l0, v0, p0, g0 = fwd_bwd(net, bb)
    assert calls, "快路径没被调用"
    l1, v1, p1, g1 = fwd_bwd(_force_multi(net), bb)
    assert maxdiff(l0, l1) < 1e-5 and float((v0 - v1).abs().max()) < 1e-5 and float((p0 - p1).abs().max()) < 1e-5
    assert grad_maxdiff(g0, g1) < 1e-5
    pnet = packed_cpu(copy.deepcopy(uc_net(seed=34, **kw).train()))
    l2, v2, p2, g2 = fwd_bwd(pnet, with_meta(b, pk=False, upk=True, ca=net.cfg.cand_attn))
    assert maxdiff(l0, l2) < 1e-5 and float((v0 - v2).abs().max()) < 1e-5 and float((p0 - p2).abs().max()) < 1e-5
    assert grad_maxdiff(g0, g2) < 1e-5
    # _encode 的四项（含 ctx 与候选的上下文表示）逐位相同
    with torch.no_grad():
        a = net._encode(b); c = _force_multi(net)._encode(b)
    for x, y in zip(a, c):
        assert x.shape == y.shape and torch.equal(x, y)


@pytest.mark.unit
def test_single_group_empty_candidates():
    """C = 0（全是局面视图 / 已结束 / 只有牌组）：快路径不碰空张量的 bincount / argsort / max，结果与一般路径、打包路径一致。"""
    net = uc_net(seed=35, **ARCH2).eval()
    obs = [deck_view(varied_frame(4, 1)), no_cand_frame(), deck_only_frame(), deck_view(strikes_frame())]
    b = batch_of(obs, [MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN])
    assert b["cand_step"].shape[0] == 0 and len(b["groups"]) == 1
    with torch.no_grad():
        a = net._encode(b); c = _force_multi(net)._encode(b)
        assert a[3].shape == (0, net.cfg.d)
        for x, y in zip(a, c):
            assert torch.equal(x, y)
        o0, o1 = net.forward_all(b), _force_multi(net).forward_all(b)
        o2 = packed_cpu(copy.deepcopy(net)).forward_all(with_meta(b, ca=True))
    for x, y, z in zip(o0[:3], o1[:3], o2[:3]):
        assert torch.isfinite(x).all() and maxdiff(x, y) == 0.0 and maxdiff(x, z) < 1e-5


@pytest.mark.unit
def test_single_group_permuted_and_partial_fallback():
    """순서가 바뀐 단일 그룹도 일반 경로로 계산한다.
    一组不含全部步、或多组时不走快路径（回到一般路径）。"""
    net = uc_net(seed=36, **ARCH2).train()
    obs, modes = big_obs()
    b = batch_of(obs, modes, "all")
    B = len(obs)
    calls = []
    orig = net._attend_single_uc
    net._attend_single_uc = lambda *a: (calls.append(1), orig(*a))[1]
    perm = torch.from_numpy(np.random.default_rng(0).permutation(B))
    bp = dict(b); bp["groups"] = [(perm, b["groups"][0][1])]
    l0, v0, p0, g0 = fwd_bwd(net, bp)
    assert not calls
    l1, v1, p1, g1 = fwd_bwd(_force_multi(net), bp)
    l2, v2, p2, g2 = fwd_bwd(net, b)
    assert len(calls) == 1
    for (l, v, p, g) in ((l1, v1, p1, g1), (l2, v2, p2, g2)):
        assert maxdiff(l0, l) < 1e-5 and float((v0 - v).abs().max()) < 1e-5 and float((p0 - p).abs().max()) < 1e-5
        assert grad_maxdiff(g0, g) < 1e-5
    calls.clear()
    fwd_bwd(net, regroup(b))                    # 多组
    half = dict(b); half["groups"] = [(torch.arange(B - 1), b["groups"][0][1])]      # 一组、少一步
    with torch.no_grad():
        net._encode(half)
    assert not calls


# ---------------------------------------------------------------- 9.4 不分桶候选头（ca_groups=None）的宽度压缩

def _old_dense(net):
    """改动前的不分桶写法：候选铺到原槽位 [B, b["width"], d]。"""
    def fn(b, zc, ctx, cmac):
        x = net.ca_in(zc)
        edge = net._ca_edge_inputs(b) if net.cfg.cand_edge_bias else None
        W = b["width"]
        f = net._ca_stack(x, b["cand_step"] * W + b["cand_slot"], b["core_idx"].shape[0], W, b.get("cand_mult"), b["core_idx"], b["core_mask"], ctx, edge)
        return torch.where(cmac, net.ca_out_m(f).squeeze(-1), net.ca_out(f).squeeze(-1))
    return fn


def _compact_slots(b):
    """同一批的候选槽位改成步内 0..n−1、width = 最大候选数（没有空位的参考批）。"""
    cs = _np(b["cand_step"]); sl = _np(b["cand_slot"])
    order = np.lexsort((sl, cs))
    nc = np.bincount(cs, minlength=b["core_idx"].shape[0])
    off = np.concatenate([[0], np.cumsum(nc)])
    rank = np.empty(len(cs), np.int64); rank[order] = np.arange(len(cs)) - off[cs[order]]
    out = dict(b); out["cand_slot"] = torch.from_numpy(rank); out["width"] = max(int(nc.max(initial=0)), 1)
    return out


SPECS_ACTOR = [(7, 12), (3, 10), (12, 14), (0, 9), (5, 0), (1, 65), (9, 13), (2, 11), (6, 16), (4, 12), (8, 20), (5, 12), (11, 9), (3, 15), (6, 12), (2, 8)]


@pytest.mark.unit
@pytest.mark.parametrize("cross", [True, False])
@pytest.mark.parametrize("mult", [False, True])
@pytest.mark.parametrize("specs", [SPECS_ACTOR, SPECS_ALL], ids=["actor16", "all_buckets"])
def test_dense_width_compaction_parity(cross, mult, specs):
    """width = 64（有大量空槽位，去重前很宽）：压缩后的不分桶候选头与改动前铺到原槽位的写法、与无空位（width = max n_cand）的批、
    与分桶（ca_groups）的输出、全部梯度在 fp32 下差 < 1e-5；含成对偏置（cand_edge_bias）、cand_mult、没有候选 / 没有核心记录的步。"""
    W0 = 64 if max(n for n, _ in specs) <= 64 else 96
    net = ca_edge_net(seed=37, cross=cross)
    b = edge_batch(specs, mult=mult, seed=6, width=W0)
    assert b["width"] == W0 and int(b["cand_slot"].max()) == W0 - 1
    zc, ctx, cmac, w = _ca_inputs(net, b, 7)
    r_new, g_new = _ca_fwd_bwd(net, b, zc, ctx, cmac, w)
    r_old, g_old = _ca_fwd_bwd(net, b, zc, ctx, cmac, w, fn=_old_dense(net))
    bc = _compact_slots(b)
    assert bc["width"] < W0
    r_cmp, g_cmp = _ca_fwd_bwd(net, bc, zc, ctx, cmac, w, fn=_old_dense(net))
    r_ca, g_ca = _ca_fwd_bwd(net, _meta(b, cross=cross), zc, ctx, cmac, w)
    assert torch.isfinite(r_new).all()
    for r, g in ((r_old, g_old), (r_cmp, g_cmp), (r_ca, g_ca)):
        assert _amax(r_new - r) < 1e-5
        _grads_close(g, g_new)
    assert float(g_new["ca_edge_mlp.0.weight"].abs().sum()) > 0


@pytest.mark.unit
def test_dense_width_compaction_unsorted_and_empty():
    """候选行不按步排序（一般布局）同样一致；一个候选都没有时返回 [0]。"""
    net = ca_edge_net(seed=38)
    b = edge_batch(SPECS_ACTOR, mult=True, seed=8, width=64)
    perm = torch.randperm(b["cand_step"].shape[0], generator=torch.Generator().manual_seed(1))
    bp = dict(b)
    for k in ("cand_step", "cand_slot", "cand_mult", "cand_a", "cand_b", "cand_ints", "cand_feats"):
        bp[k] = b[k][perm]
    zc, ctx, cmac, w = _ca_inputs(net, bp, 9)
    r_new, g_new = _ca_fwd_bwd(net, bp, zc, ctx, cmac, w)
    r_old, g_old = _ca_fwd_bwd(net, bp, zc, ctx, cmac, w, fn=_old_dense(net))
    assert _amax(r_new - r_old) < 1e-5
    _grads_close(g_old, g_new)
    e = edge_batch([(0, 3), (0, 0)], seed=2)
    zc, ctx, cmac, _ = _ca_inputs(net, e)
    assert net._cand_attn(e, zc, ctx, cmac).shape == (0,)
