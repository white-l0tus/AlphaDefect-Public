"""架构 1+2 的测试（2026-12-03）：

  架构 1  ModelConfig.unified_cand    候选作为记录进主干编码器（核心记录 + N_POOLS 个汇总槽 + 候选），g 对三者一起平均
  架构 2  ModelConfig.cand_edge_bias  候选注意力头（cand_attn）自注意力的成对关系偏置 E_ij（ca_edge_mlp，最后一层清零）
          ModelConfig.cand_zero_sum   每步有效候选打分减去本步平均（零和）
  跨架构老师 KL                        train.build_teacher：老师按自己检查点的配置建网（旧架构老师 + 新架构学生共用同一批）

  python -m pytest -q python/tests/test_unified_cand.py

合成帧（不需要引擎），帧与网络的造法借 test_cand_attn.py / test_action_dedup.py。可选：
  STS2_BASELINE_MODEL=<改动前（候选注意力头之前）的 model.py>   与它逐位对照默认关的输出（也由 test_cand_attn 覆盖）
  STS2_CA_SKIP_COMPILE=1                                        跳过 torch.compile 的测试
"""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2rl import features as Fe  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import N_POOLS, Ragged, deck_view  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402
from sts2rl.muon import select as muon_select  # noqa: E402
from test_action_dedup import select_frame, strikes_frame  # noqa: E402
from test_cand_attn import (FULL, MODE_COMBAT, MODE_RUN, NOREC, _np, _train_groups, batch_of, deck_only_frame, make_net,  # noqa: E402
                            maxdiff, mixed_obs, no_cand_frame, one_cand_frame, packed_cpu, randomize_zero, run, run7b_like,
                            varied_frame, with_ca)

UC = dict(unified_cand=True)
ARCH2 = dict(cand_attn=True, cand_edge_bias=True, cand_zero_sum=True)
SKIP_COMPILE = os.environ.get("STS2_CA_SKIP_COMPILE") == "1"


# ---------------------------------------------------------------- 帧、批、网络

def big_obs():
    """各种步混在一起：多候选、局外选牌、已结束（没有候选）、只有牌组（没有核心记录、没有候选）、局面视图（deck_view，没有候选）、
    候选多到进尾桶（> 16）的步、重复候选（去重时有 cand_mult > 1）。"""
    obs = [varied_frame(5, 0), select_frame(), no_cand_frame(), one_cand_frame(), strikes_frame(), varied_frame(3, 1),
           deck_only_frame(), deck_view(varied_frame(4, 2)), varied_frame(20, 3), strikes_frame(4, 4), varied_frame(9, 5),
           no_cand_frame(), varied_frame(2, 6), deck_view(strikes_frame(3, 4))]
    modes = np.array([MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT,
                      MODE_COMBAT, MODE_RUN, MODE_RUN, MODE_COMBAT, MODE_COMBAT])
    return obs, modes


def regroup(b, cuts=(1, 4)):
    """把 b["groups"]（小批默认只有一组，见 features.MIN_GROUPED）换成按核心记录数切开的几组，覆盖“多组 + 组内没有候选（M_g = 0）”。"""
    n_core = b["core_mask"].sum(1).numpy()
    bucket = np.searchsorted(np.array(cuts), n_core)
    out = []
    for g in np.unique(bucket):
        idx = np.flatnonzero(bucket == g)
        out.append((torch.from_numpy(idx), max(1, int(n_core[idx].max()))))
    bb = dict(b); bb["groups"] = out
    return bb


def to_t(d: dict) -> dict:
    return {k: M.batch_to(k, v, lambda a: torch.from_numpy(np.ascontiguousarray(a))) for k, v in d.items()}


def with_meta(b, pk=True, upk=True, ca=False):
    """附上组批线程算的下标：pk_*（packed_meta）、upk_*（unified_packed_meta）、ca_groups（cand_attn_meta）。"""
    out = dict(b)
    if pk:
        out.update(to_t(M.packed_meta(_np(b["core_idx"]), _np(b["core_mask"]))))
    if upk:
        out.update(to_t(M.unified_packed_meta(_np(b["core_idx"]), _np(b["core_mask"]), _np(b["cand_step"]))))
    if ca:
        out = with_ca(out)
    return out


def uc_net(seed=0, **kw):
    """打开架构 1（及 kw）的网络，清零初始化的层（含 ca_out、ca_edge_mlp 最后一层、uc_mult_emb）都给随机值，覆盖全部通路。"""
    net = make_net(seed=seed, randomize=True, **{**UC, **kw})
    return net


def fwd_bwd(net, b):
    """forward_all 的输出与全部参数的梯度（损失读对数几率、价值、牌组打分）。"""
    net.zero_grad(set_to_none=True)
    lg, v, phi, ex = net.forward_all(b)
    lp = torch.log_softmax(lg.float(), -1)
    loss = -(lp * torch.isfinite(lg)).nan_to_num(0.0).sum() + v.float().pow(2).sum() + phi.float().pow(2).sum()
    loss.backward()
    grads = {n: (p.grad.clone() if p.grad is not None else None) for n, p in net.named_parameters()}
    return lg.detach(), v.detach(), phi.detach(), grads


def grad_maxdiff(g0, g1):
    worst = 0.0
    for n, a in g0.items():
        c = g1[n]
        if a is None or c is None:
            z = (a if a is not None else c)
            assert z is None or float(z.abs().max()) < 1e-6, n
            continue
        assert torch.isfinite(c).all(), n
        worst = max(worst, float((a - c).abs().max()))
    return worst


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


@pytest.mark.integration
@pytest.mark.perf
def test_unified_packed_meta_cost(capsys):
    """组批线程里的开销（仿 run7b 分布 4096 步）：打印实测，断言放宽到 5 ms（只防退化成逐步 Python 循环）。"""
    nc, nk = run7b_like(4096, seed=2)
    rng = np.random.default_rng(2)
    B, K = len(nc), int(nk.max())
    core_mask = np.arange(K)[None] < nk[:, None]
    core_idx = np.where(core_mask, rng.integers(0, 10 ** 5, (B, K)), 0)
    cs = np.repeat(np.arange(B), nc)
    ts, tp = [], []
    for _ in range(30):
        t = time.perf_counter(); M.unified_packed_meta(core_idx, core_mask, cs); ts.append(time.perf_counter() - t)
        t = time.perf_counter(); M.packed_meta(core_idx, core_mask); tp.append(time.perf_counter() - t)
    dt, dp = float(np.min(ts)), float(np.min(tp))      # 최솟값: 같은 호스트의 다른 부하가 판정에 섞이지 않는다
    with capsys.disabled():
        print(f"\n[unified_packed_meta] B={B} C={len(cs)} min {dt * 1e3:.3f} ms（packed_meta {dp * 1e3:.3f} ms）")
    # 부하가 걸린 호스트에서는 두 함수가 함께 느려진다(8코어에 xdist 6개에서 5.01 ms): 같은 조건에서 잰 packed_meta 의 4배까지는 허용한다
    # (한가할 때 두 값은 비슷하고, 단계별 파이썬 루프로 퇴화하면 수십 배가 된다)
    assert dt < max(5e-3, 4 * dp)


# ================================================================ 1. 分组（_attend_grouped_uc）与打包（_attend_packed）等价

KWS = [UC, {**UC, "cand_attn": True}, {**UC, **ARCH2}, {**UC, **ARCH2, **NOREC}, {**UC, **ARCH2, **FULL}]


@pytest.mark.integration
@pytest.mark.parametrize("kw", KWS, ids=["uc", "uc_ca", "uc_arch2", "uc_arch2_norec", "uc_arch2_full"])
@pytest.mark.parametrize("dedup", ["off", "all"])
@pytest.mark.parametrize("meta", ["upk", "fly"])
def test_grouped_vs_packed_parity(kw, dedup, meta):
    """fp32：分组填充（采集、评测走的路径）与打包变长（学习端 fast）的对数几率、价值、牌组打分与全部参数的梯度相差 < 1e-5。
    含多组、组内没有候选（M_g = 0）、没有核心记录的步、局面视图、去重（cand_mult）、尾桶（cand_attn 时带 ca_groups）。"""
    net = uc_net(seed=1, **kw).train()
    pnet = packed_cpu(copy.deepcopy(net))
    obs, modes = big_obs()
    b = regroup(batch_of(obs, modes, dedup))
    assert len(b["groups"]) >= 3
    cs = b["cand_step"].numpy()
    has = np.bincount(cs, minlength=len(obs)) > 0
    assert any(not has[g.numpy()].any() for g, _ in b["groups"])            # 有一组完全没有候选
    if dedup == "all":
        assert b["cand_mult"] is not None and float(b["cand_mult"].max()) > 1
    bp = with_meta(b, pk=True, upk=(meta == "upk"), ca=net.cfg.cand_attn)
    bg = with_ca(b) if net.cfg.cand_attn else b
    l0, v0, p0, g0 = fwd_bwd(net, bg)
    l1, v1, p1, g1 = fwd_bwd(pnet, bp)
    assert maxdiff(l0, l1) < 1e-5 and float((v0 - v1).abs().max()) < 1e-5 and float((p0 - p1).abs().max()) < 1e-5
    assert grad_maxdiff(g0, g1) < 1e-5
    assert float(g0["uc_in.weight"].abs().sum()) > 0 and float(g0["uc_type_emb"].abs().sum()) > 0
    if dedup == "all":
        assert float(g0["uc_mult_emb"].abs().sum()) > 0


@pytest.mark.integration
def test_grouped_vs_packed_all_empty_candidates():
    """一个候选都没有（C = 0：全是局面视图 / 已结束的对局 / 只有牌组）：两条路径都不出错、结果一致；deck_score 照常（读 _encode 的 [2]）。"""
    net = uc_net(seed=2, **ARCH2).eval()
    pnet = packed_cpu(copy.deepcopy(net))
    obs = [deck_view(varied_frame(4, 1)), no_cand_frame(), deck_only_frame(), deck_view(strikes_frame())]
    b = batch_of(obs, [MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN])
    assert b["cand_step"].shape[0] == 0
    for bb in (b, regroup(b)):
        with torch.no_grad():
            out_g = net.forward_all(bb); out_p = pnet.forward_all(with_meta(bb, ca=True))
            e, ctx, g, c_ctx = net._encode(bb)
            assert c_ctx.shape == (0, net.cfg.d)
            ds_g, ds_p = net.deck_score(bb), pnet.deck_score(with_meta(bb))
        for a, c in zip(out_g[:3], out_p[:3]):
            assert torch.isfinite(a).all() and maxdiff(a, c) < 1e-5
        assert torch.isfinite(ds_g).all() and float((ds_g - ds_p).abs().max()) < 1e-5
        assert torch.equal(ds_g, out_g[2])


@pytest.mark.integration
def test_attend_packed_direct_upk_vs_fly():
    """_attend_packed 直接调用：用预先算好的 upk_* 与在前向里现算的结果相同（含候选的上下文表示 c_ctx）。"""
    net = packed_cpu(uc_net(seed=3)).eval()
    obs, modes = big_obs()
    b = batch_of(obs, modes, "all")
    with torch.no_grad():
        a = net._encode(b)
        c = net._encode(with_meta(b))
    assert len(a) == 4 and len(c) == 4
    for x, y in zip(a, c):
        assert torch.equal(x, y)


# ================================================================ 2. forward_all 与 forward_infer 逐位相同

@pytest.mark.integration
@pytest.mark.parametrize("kw", KWS, ids=["uc", "uc_ca", "uc_arch2", "uc_arch2_norec", "uc_arch2_full"])
@pytest.mark.parametrize("dedup", ["off", "all"])
@pytest.mark.parametrize("path", ["grouped", "packed", "bucketed"])
def test_forward_all_vs_infer_exact(kw, dedup, path):
    net = uc_net(seed=4, **kw).eval()
    obs, modes = big_obs()
    b = batch_of(obs, modes, dedup)
    if path == "packed":
        packed_cpu(net); b = with_meta(b)
    elif path == "bucketed":
        b = with_ca(b) if net.cfg.cand_attn else regroup(b)
    (l0, v0), (l1, v1) = run(net, b, "forward_all"), run(net, b, "forward_infer")
    assert torch.equal(l0, l1) and torch.equal(v0, v1), (maxdiff(l0, l1), float((v0 - v1).abs().max()))


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, {"cand_attn": True}, ARCH2, {**ARCH2, **FULL}])
def test_forward_all_vs_infer_exact_without_uc(kw):
    """架构 2 单独打开（unified_cand 关）时 forward_all 与 forward_infer 同样逐位相同。"""
    net = make_net(seed=5, randomize=True, **kw).eval()
    obs, modes = big_obs()
    for dedup in ("off", "all"):
        b = batch_of(obs, modes, dedup)
        for bb in ((b, with_ca(b)) if net.cfg.cand_attn else (b,)):
            (l0, v0), (l1, v1) = run(net, bb, "forward_all"), run(net, bb, "forward_infer")
            assert torch.equal(l0, l1) and torch.equal(v0, v1)


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{**UC, **ARCH2}, {**UC, **ARCH2, **FULL}], ids=["uc_arch2", "uc_arch2_full"])
def test_bf16_autocast(kw):
    """bf16 自动混合精度（学习端 learner_bf16 / 推理）：两种前向逐位相同、有限；打包与分组相近。"""
    net = uc_net(seed=24, **kw).eval()
    pnet = packed_cpu(copy.deepcopy(net))
    obs, modes = big_obs()
    b = batch_of(obs, modes, "all")
    bb = with_ca(b)
    (l0, v0), (l1, v1) = run(net, bb, "forward_all", bf16=True), run(net, bb, "forward_infer", bf16=True)
    assert torch.equal(l0, l1) and torch.equal(v0, v1)
    assert not torch.isnan(l0).any() and torch.isfinite(v0).all()
    l2, v2 = run(pnet, with_meta(bb), "forward_all", bf16=True)
    assert maxdiff(l0, l2) < 0.1 and float((v0 - v2).abs().max()) < 0.1


# ================================================================ 3. 价值 V(s) 看得到候选特征

@pytest.mark.integration
@pytest.mark.parametrize("uc", [True, False])
@pytest.mark.parametrize("kw", [{}, ARCH2, {**ARCH2, **FULL}], ids=["plain", "arch2", "arch2_full"])
def test_value_grad_from_cand_feats(uc, kw):
    """价值对候选特征 cand_feats 的梯度：unified_cand 时非零（g 平均了候选记录）；关时恰为 0（价值只读核心记录、汇总槽与特权汇总；
    回灌的第一遍不求梯度，也不把候选特征的梯度带进价值）。"""
    net = make_net(seed=6, randomize=True, **kw, unified_cand=uc).train()
    obs, modes = big_obs()
    b = dict(batch_of(obs, modes, "all"))
    cf = b["cand_feats"].clone().requires_grad_(True)
    b["cand_feats"] = cf
    lg, v, phi, ex = net.forward_all(b)
    gv, = torch.autograd.grad(v.sum(), cf, retain_graph=True, allow_unused=True)
    gp, = torch.autograd.grad(phi.sum(), cf, retain_graph=True, allow_unused=True)
    if uc:
        assert gv is not None and torch.isfinite(gv).all() and float(gv.abs().sum()) > 0
        assert gp is not None and float(gp.abs().sum()) > 0                    # 牌组打分（读 g）同样看得到
    else:
        assert gv is None or float(gv.abs().max()) == 0.0
        assert gp is None or float(gp.abs().max()) == 0.0
    # 策略对候选特征的梯度两种情况都有
    gl, = torch.autograd.grad(torch.log_softmax(lg, -1).nan_to_num(0.0, 0.0, 0.0).sum(), cf, allow_unused=True)
    assert gl is not None and float(gl.abs().sum()) > 0


@pytest.mark.integration
def test_value_sees_candidate_set():
    """unified_cand：同一局面去掉一个候选，价值就变（候选集合进了 g）；关时价值不变。"""
    for uc in (True, False):
        net = make_net(seed=7, randomize=True, unified_cand=uc).eval()
        b5 = batch_of([varied_frame(5, 0)], [MODE_COMBAT])
        b4 = dict(b5)
        keep = torch.arange(b5["cand_step"].shape[0]) != 2
        for k in ("cand_ints", "cand_feats", "cand_step", "cand_slot", "cand_a", "cand_b"):
            b4[k] = b5[k][keep]
        _, v5 = run(net, b5); _, v4 = run(net, b4)
        assert (float((v5 - v4).abs().max()) > 1e-6) if uc else torch.equal(v5, v4)


# ================================================================ 4. 成对关系偏置（cand_edge_bias）

@pytest.mark.integration
@pytest.mark.parametrize("uc", [False, True])
@pytest.mark.parametrize("dedup", ["off", "all"])
@pytest.mark.parametrize("bucketed", [False, True])
def test_edge_bias_zero_init_identity(uc, dedup, bucketed):
    """ca_edge_mlp 最后一层清零：载入没有它的网络的权重后，输出与不开 cand_edge_bias 逐位相同（分桶、尾桶、去重都一样）。"""
    base = make_net(seed=8, randomize=True, **NOREC, cand_attn=True, unified_cand=uc)
    randomize_zero(base, 8, only="ca_")
    eb = PolicyValueNet(ModelConfig(**{**base.cfg.__dict__, "cand_edge_bias": True})).eval()
    load_state(eb, base.state_dict())
    assert float(eb.ca_edge_mlp[2].weight.abs().sum()) == 0 and float(eb.ca_edge_mlp[2].bias.abs().sum()) == 0
    obs, modes = big_obs()
    b = batch_of(obs, modes, dedup)
    if bucketed:
        b = with_ca(b)
        assert isinstance(b["ca_groups"][-1], M.CaTail)                     # 有尾桶（20 个候选的步）
    for fn in ("forward_all", "forward_infer"):
        (l0, v0), (l1, v1) = run(base, b, fn), run(eb, b, fn)
        assert maxdiff(l0, l1) < 1e-6 and torch.equal(v0, v1)
        assert torch.equal(l0, l1), maxdiff(l0, l1)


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


@pytest.mark.integration
def test_edge_bias_reacts_in_forward():
    """随机的 ca_edge_mlp：同一步别的候选的 A / 费用变了，这个候选的对数几率跟着变；别的步一点不变。"""
    net = make_net(seed=10, randomize=True, **NOREC, cand_attn=True, cand_edge_bias=True)
    randomize_zero(net, 10, only="ca_")
    ref = PolicyValueNet(ModelConfig(**{**net.cfg.__dict__, "cand_edge_bias": False})).eval()
    load_state(ref, {k: v for k, v in net.state_dict().items() if not k.startswith("ca_edge_")})
    obs = [varied_frame(5, 0), varied_frame(4, 1)]
    b = batch_of(obs, [MODE_COMBAT, MODE_COMBAT])
    l0, _ = run(net, b); r0, _ = run(ref, b)
    assert maxdiff(l0, r0) > 1e-6                                   # 偏置确实起作用
    cs, sl = b["cand_step"], b["cand_slot"]
    j = int(torch.nonzero((cs == 0) & (sl == 2))[0])
    b2 = dict(b); cf = b["cand_feats"].clone(); cf[j, 0] += 2.0; cf[j, 6] += 1.0; cf[j, 8] += 1.0; b2["cand_feats"] = cf
    l1, _ = run(net, b2)
    d = (l1 - l0).abs().nan_to_num(0.0)
    assert float(d[0, [0, 1, 3, 4]].max()) > 1e-6 and float(d[1].max()) == 0.0


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, UC, {**UC, **FULL}, {"macro_attend": True}])
@pytest.mark.parametrize("dedup", ["off", "all"])
@pytest.mark.parametrize("bucketed", [False, True])
def test_edge_bias_finite_edge_cases(kw, dedup, bucketed):
    """随机的 ca_edge_mlp + 没有候选 / 没有核心记录 / 填充位置 / 尾桶：前向、反向都没有 NaN / Inf，ca_edge_mlp 拿到梯度。"""
    net = make_net(seed=11, randomize=True, **kw, **ARCH2).train()
    randomize_zero(net, 11, only="ca_")
    obs, modes = big_obs()
    b = batch_of(obs, modes, dedup, attend=net.cfg.macro_attend)
    if bucketed:
        b = with_ca(b)
    lg, v, phi, ex = net.forward_all(b)
    assert not torch.isnan(lg).any() and torch.isfinite(lg).any(1).all()
    assert torch.isfinite(v).all() and torch.isfinite(phi).all()
    (-(torch.log_softmax(lg, -1) * torch.isfinite(lg)).nan_to_num(0.0).sum() + v.pow(2).sum()).backward()
    for n, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), n
    assert float(net.ca_edge_mlp[2].weight.grad.abs().sum()) > 0 and float(net.ca_edge_mlp[0].weight.grad.abs().sum()) > 0


@pytest.mark.integration
@pytest.mark.parametrize("uc", [False, True])
def test_edge_bias_bucket_parity(uc):
    """分桶（含尾桶 CaTail）与整批铺满：输出与全部参数的梯度相差 < 1e-5（成对偏置按 c_idx 取出的逐行输入与整批一致）。"""
    net = make_net(seed=12, randomize=True, **FULL, **ARCH2, unified_cand=uc).train()
    randomize_zero(net, 12, only="ca_")
    obs, modes = big_obs()
    obs = obs + [varied_frame(30, 7), varied_frame(12, 8)]
    modes = np.concatenate([modes, [MODE_COMBAT, MODE_RUN]])
    b = batch_of(obs, modes, "all")
    bb = with_ca(b)
    assert len(bb["ca_groups"]) >= 3 and isinstance(bb["ca_groups"][-1], M.CaTail)
    l0, v0, p0, g0 = fwd_bwd(net, b)
    l1, v1, p1, g1 = fwd_bwd(net, bb)
    assert maxdiff(l0, l1) < 1e-5 and float((v0 - v1).abs().max()) < 1e-5
    assert grad_maxdiff(g0, g1) < 1e-5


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


# ================================================================ 6. torch.compile(dynamic=True)

def _compile_batches():
    """批大小（小步个数）与尾桶的 W 每批都变；各批的桶结构相同（(8, 16)、(16, 24) 桶各 ≥ 2 步、一个尾桶）：
    桶的集合本身变了（多出一个桶）是另一张图，属于正常的重新编译，不是这里要测的。"""
    out = []
    for i, (k, tn) in enumerate(((4, 22), (6, 31), (5, 47), (7, 19), (4, 60))):
        obs = [varied_frame(2 + j % 5, 10 * i + j) for j in range(k)] + [varied_frame(10 + j, 50 + 10 * i + j) for j in range(2)]
        obs += [select_frame(), no_cand_frame(), deck_view(varied_frame(3, i)), varied_frame(tn, 100 + i), strikes_frame(4, 4)]
        out.append((obs, [MODE_COMBAT] * (k + 2) + [MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_COMBAT]))
    return out


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(SKIP_COMPILE, reason="STS2_CA_SKIP_COMPILE=1")
@pytest.mark.parametrize("kw", [{**UC, **ARCH2, **FULL}, ARCH2], ids=["uc_arch2_full", "arch2"])
def test_compile_dynamic_smoke(kw):
    """torch.compile(net.forward_all, dynamic=True)（CPU、分组路径）：批大小、尾桶 (W, K) 每批都变；前向、反向与即时执行一致（< 1e-4）、有限；
    热身之后编译次数不再增加。"""
    from torch._dynamo.testing import CompileCounterWithBackend
    torch._dynamo.reset()
    net = make_net(seed=14, randomize=True, **kw).train()
    randomize_zero(net, 14, only="ca_")
    cnt = CompileCounterWithBackend("inductor")
    fwd = torch.compile(net.forward_all, dynamic=True, backend=cnt)
    counts = []
    for obs, modes in _compile_batches():
        b = with_ca(batch_of(obs, modes, "all"))
        assert isinstance(b["ca_groups"][-1], M.CaTail)
        assert [(g["W"], g["K"]) for g in b["ca_groups"][:-1]] == list(M.CA_BUCKETS[:2])
        assert all(g["B"] >= 2 for g in b["ca_groups"][:-1])

        def fb(f):
            net.zero_grad(set_to_none=True)
            lg, v, phi, ex = f(b)
            (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward()
            return lg.detach(), v.detach(), {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

        le, ve, ge = fb(net.forward_all)
        lc, vc, gc = fb(fwd)
        assert maxdiff(lc, le) < 1e-4 and float((vc - ve).abs().max()) < 1e-4
        for n in set(gc) | set(ge):
            p = dict(net.named_parameters())[n]
            x, y = gc.get(n, torch.zeros_like(p)), ge.get(n, torch.zeros_like(p))
            assert torch.isfinite(x).all(), n
            assert float((x - y).abs().max()) < 1e-4, (n, float((x - y).abs().max()))
        counts.append(cnt.frame_count)
    assert len(set(counts[2:])) == 1, counts


# ================================================================ 7. 跨架构老师 KL（旧架构老师 + 新架构学生，同一批）

def _teacher_blob(seed=15, with_ema=True, **kw):
    mc = ModelConfig(d=32, layers=1, heads=2, **kw)
    torch.manual_seed(seed)
    t = PolicyValueNet(mc)
    randomize_zero(t, seed)
    state = {k: v.clone() for k, v in t.state_dict().items()}
    blob = {"state": state, "config": {"model": {**mc.__dict__, "some_removed_field": 1}}, "version": 7,
            "content_names": list(t.content_names)}
    if with_ema:
        blob["ema"] = {k: v.float() + 0.01 for k, v in state.items() if torch.is_floating_point(v) and k != "hl_beta"}
    return blob


@pytest.mark.integration
def test_build_teacher_uses_own_config_and_ema():
    blob = _teacher_blob(**FULL)
    student_cfg = ModelConfig(d=32, layers=1, heads=2, **FULL, **UC, **ARCH2)
    sentinel = object()
    saved = Fe.ATTEND
    try:
        Fe.ATTEND = sentinel
        t = T.build_teacher(blob, student_cfg, torch.device("cpu"))
        assert Fe.ATTEND is sentinel                                    # 建老师没有改全局 ATTEND
    finally:
        Fe.ATTEND = saved
    assert not t.cfg.unified_cand and not t.cfg.cand_attn and t.cfg.recycle         # 按老师自己的配置
    assert not any(k.startswith(("uc_", "ca_")) for k in t.state_dict())
    sd = t.state_dict()
    for k, v in blob["ema"].items():                                    # 权重取滑动平均
        assert torch.equal(sd[k].float(), v), k
    assert torch.equal(sd["hl_beta"], blob["state"]["hl_beta"])         # 滑动平均里没有的取 state
    assert not t.training
    # 没有滑动平均时取 state；检查点里没有配置时退回学生的配置
    b2 = _teacher_blob(with_ema=False)
    t2 = T.build_teacher(b2, ModelConfig(d=32, layers=1, heads=2, **UC), torch.device("cpu"))
    assert all(torch.equal(t2.state_dict()[k], v) for k, v in b2["state"].items())
    assert T.teacher_model_config({"state": {}}, student_cfg) is student_cfg
    assert T.teacher_model_config({"state": {}, "config": {}}, student_cfg) is student_cfg


@pytest.mark.integration
def test_build_teacher_macro_attend_mismatch():
    blob = _teacher_blob(macro_attend=True)
    with pytest.raises(SystemExit):
        T.build_teacher(blob, ModelConfig(d=32, layers=1, heads=2, **UC), torch.device("cpu"))


@pytest.mark.integration
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_cross_arch_teacher_kl(packed, dedup):
    """旧架构老师（unified_cand、cand_attn 都关）与新架构学生（unified_cand + cand_attn + cand_edge_bias + cand_zero_sum）吃同一批
    （train.minibatches 组的：pk_* + upk_* + ca_groups）：KL(老师 ‖ 学生) 有限，反向只到学生、梯度有限，老师没有梯度。"""
    blob = _teacher_blob(**NOREC)
    s_cfg = ModelConfig(d=32, layers=1, heads=2, **NOREC, **UC, **ARCH2)
    saved = Fe.ATTEND
    try:
        teacher = T.build_teacher(blob, s_cfg, torch.device("cpu"))
    finally:
        Fe.ATTEND = saved
    for q in teacher.parameters():
        q.requires_grad_(False)
    torch.manual_seed(16)
    student = PolicyValueNet(s_cfg).train()
    load_state(student, blob["state"])          # 学生从老师的权重热启动（uc_、ca_ 各层新建）
    randomize_zero(student, 16, only="ca_")
    if packed:
        packed_cpu(teacher); packed_cpu(student)
    obs, modes = big_obs()
    data = Ragged.from_obs(obs * 2, np.tile(modes, 2))
    perm = np.arange(len(data))
    old = Fe.DEDUP
    try:
        Fe.set_dedup(dedup)
        batches = [b for _, b in T.minibatches(data, perm, 16, torch.device("cpu"), packed=True, cand_attn=True, unified_cand=True)]
    finally:
        Fe.set_dedup(old)
    assert batches
    for b in batches:
        assert "pk_offsets" in b and "upk_offsets" in b and "ca_groups" in b
        assert isinstance(b["upk_T"], int)
        with torch.no_grad():
            t_lg = teacher(b)[0]
        lg, v, phi, ex = student.forward_all(b)
        assert torch.equal(torch.isfinite(t_lg), torch.isfinite(lg))
        tl, sl = torch.log_softmax(t_lg.float(), -1), torch.log_softmax(lg.float(), -1)
        kl = (tl.exp() * (tl - sl)).nan_to_num(0.0, 0.0, 0.0).sum(-1)
        cm = (~b["macro"]).float()
        loss = (kl * cm).sum() / cm.sum().clamp(min=1) + v.pow(2).mean()
        assert torch.isfinite(loss) and float(loss) >= 0
        student.zero_grad(set_to_none=True)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None)
        assert float(student.uc_in.weight.grad.abs().sum()) > 0
        assert all(q.grad is None for q in teacher.parameters())


@pytest.mark.integration
def test_minibatches_upk_attached():
    """train.minibatches：packed 且 unified_cand 时附上 upk_*（与直接算的相同），pk_* 照常；不打包或关时没有 upk_*。"""
    obs, modes = big_obs()
    data = Ragged.from_obs(obs, modes)
    perm = np.arange(len(data))
    dev = torch.device("cpu")
    on = [b for _, b in T.minibatches(data, perm, 8, dev, packed=True, unified_cand=True)]
    off = [b for _, b in T.minibatches(data, perm, 8, dev, packed=True)]
    nopk = [b for _, b in T.minibatches(data, perm, 8, dev, packed=False, unified_cand=True)]
    assert all("upk_offsets" not in b and "pk_offsets" in b for b in off)
    assert all("upk_offsets" not in b and "pk_offsets" not in b for b in nopk)
    for b in on:
        ref = M.unified_packed_meta(_np(b["core_idx"]), _np(b["core_mask"]), _np(b["cand_step"]))
        for k, v in ref.items():
            assert (torch.equal(b[k], torch.from_numpy(v)) if isinstance(v, np.ndarray) else b[k] == v), k
        assert "pk_offsets" in b


@pytest.mark.unit
def test_search_kl_signature():
    import inspect
    from sts2rl.search_kl import SearchKL
    assert "unified_cand" in inspect.signature(SearchKL.__init__).parameters


# ================================================================ 8. 载入与向后兼容

@pytest.mark.integration
def test_default_flags_off_and_no_new_params():
    cfg = ModelConfig()
    assert (cfg.unified_cand, cfg.cand_edge_bias, cfg.cand_zero_sum) == (False, False, False)
    for kw in ({}, {"cand_attn": True}, FULL):
        net = make_net(**kw)
        assert not any(k.startswith(("uc_", "ca_edge_")) for k in net.state_dict())
    # cand_edge_bias 没开 cand_attn 时不建
    assert not any(k.startswith("ca_") for k in make_net(cand_edge_bias=True).state_dict())


@pytest.mark.integration
@pytest.mark.parametrize("extra", [UC, {"cand_attn": True, "cand_edge_bias": True}, {**UC, **ARCH2}])
def test_new_modules_registered_last(extra):
    """新层放在最后注册：同一种子建网时，原有参数的随机初值逐位相同（旧配置的随机数序列不变），去掉新层后的名字顺序也不变。
    （uc_type_emb / uc_mult_emb 是根模块直接的参数，state_dict 里排在根模块的其它直接参数之后、子模块之前；按名字载入、建组，不影响。）"""
    base_kw = {**FULL, "cand_attn": bool(extra.get("cand_attn"))}
    torch.manual_seed(0); a = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, **base_kw))
    torch.manual_seed(0); b = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, **{**base_kw, **extra}))
    sa, sb = a.state_dict(), b.state_dict()
    assert [k for k in sb if k in sa] == list(sa)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert all(k.startswith(("uc_", "ca_edge_")) for k in sb if k not in sa) and len(sb) > len(sa)


@pytest.mark.integration
def test_zero_sum_default_off_bitwise():
    """只开 cand_zero_sum 不建任何层；关时（默认）对数几率与改动前的写法逐位相同（同一组权重，cand_zero_sum 开关只在打分之后起作用）。"""
    a = make_net(seed=17, randomize=True, **FULL)
    b = make_net(seed=17, randomize=True, **FULL, cand_zero_sum=True)
    assert list(a.state_dict()) == list(b.state_dict())


@pytest.mark.integration
def test_load_state_compat():
    # 旧检查点（没有 uc_ / ca_edge_）载入新网络：缺的层保持初值，不报错
    old = make_net(seed=18, cand_attn=True)
    new = make_net(seed=19, **UC, **ARCH2)
    load_state(new, old.state_dict())
    assert float(new.uc_mult_emb.abs().sum()) == 0 and float(new.ca_edge_mlp[2].weight.abs().sum()) == 0
    # 新检查点载入关掉的网络：丢掉 uc_ / ca_edge_（只关成对偏置时只丢 ca_edge_，其余 ca_ 照常载入）
    src = make_net(seed=20, randomize=True, **UC, **ARCH2)
    for kw, gone in (({"cand_attn": True}, ("uc_", "ca_edge_")), ({**UC, "cand_attn": True}, ("ca_edge_",)), ({}, ("uc_", "ca_"))):
        dst = make_net(seed=21, **kw)
        load_state(dst, src.state_dict())
        sd = dst.state_dict()
        assert not any(k.startswith(gone) for k in sd)
        for k, v in sd.items():
            if k in src.state_dict() and not k.startswith(gone):
                assert torch.equal(v, src.state_dict()[k]), k
    # 默认配置的网络互相载入：输出逐位相同
    a = make_net(seed=22, randomize=True, **FULL)
    c = make_net(seed=23, **FULL)
    load_state(c, a.state_dict())
    obs, modes = big_obs()
    b = batch_of(obs, modes, "all")
    for fn in ("forward_all", "forward_infer"):
        (l0, v0), (l1, v1) = run(a, b, fn), run(c, b, fn)
        assert torch.equal(l0, l1) and torch.equal(v0, v1)


@pytest.mark.integration
def test_optimizer_groups_and_muon():
    """学习端的参数组（照 train.main 的源码执行）：uc_ 各层单独成可开关组（排在 ca 之后，SWITCH_GROUPS 的 "uc"），ca_edge_mlp 在 ca 组；
    Muon 管 uc_in.weight（二维），不管 uc_type_emb / uc_mult_emb（一维）与 ca_edge_mlp。"""
    mc = ModelConfig(d=64, layers=1, heads=2, **FULL, **UC, **ARCH2)
    net = PolicyValueNet(mc)
    ns = _train_groups(net, mc)
    groups, ca, uc = ns["groups"], ns["ca_params"], ns["uc_params"]
    names = {id(p): n for n, p in net.named_parameters()}
    assert {names[id(p)] for p in uc} == {"uc_in.weight", "uc_in.bias", "uc_type_emb", "uc_mult_emb"}
    assert {"ca_edge_mlp.0.weight", "ca_edge_mlp.2.bias"} <= {names[id(p)] for p in ca}
    assert groups[-1] is uc and groups[-2] is ca
    allp = [id(p) for g in groups for p in g]
    assert len(allp) == len(set(allp)) and set(allp) | {id(p) for p in ns["fh_params"]} == {id(p) for p in net.parameters()}
    mu = [n for n, _, _ in muon_select(net)]
    assert "uc_in.weight" in mu and not any(n.startswith(("ca_", "uc_type", "uc_mult")) for n in mu)
    assert T.switch_groups_of(mc.__dict__)[-2:] == ["ca", "uc"]
    # 关掉时与原来相同（没有 uc 组）
    mc0 = ModelConfig(d=64, layers=1, heads=2, **FULL, cand_attn=True)
    ns0 = _train_groups(PolicyValueNet(mc0), mc0)
    assert ns0["uc_params"] == [] and len(ns0["groups"]) == len(groups) - 1


@pytest.mark.integration
def test_resume_turning_on_unified_cand_aligns_optimizer():
    """续训时新开 unified_cand（+ cand_attn）：Adam 状态按可开关组对齐，原有参数的状态逐位接上，ca、uc 两组从零开始。"""
    mc_old = ModelConfig(d=64, layers=1, heads=2, **NOREC)
    torch.manual_seed(0)
    old = PolicyValueNet(mc_old).train()
    g_old = _train_groups(old, mc_old)["groups"]
    opt = torch.optim.Adam([{"params": g} for g in g_old], lr=1e-3)
    obs, modes = big_obs()
    b = batch_of(obs, modes)
    for _ in range(2):
        opt.zero_grad(); lg, v, _, _ = old.forward_all(b)
        (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward(); opt.step()
    sd_old = copy.deepcopy(opt.state_dict())
    mc_new = ModelConfig(**{**mc_old.__dict__, **UC, **ARCH2})
    net = PolicyValueNet(mc_new).train()
    load_state(net, old.state_dict())
    ns = _train_groups(net, mc_new)
    groups = ns["groups"]
    opt2 = torch.optim.Adam([{"params": g} for g in groups], lr=1e-3)
    opt2.load_state_dict(T.align_opt_groups(sd_old, T.switch_groups_of(mc_old.__dict__), T.switch_groups_of(mc_new.__dict__), [len(g) for g in groups]))
    on = dict(old.named_parameters())
    for n, p in net.named_parameters():
        st = opt2.state.get(p)
        if n.startswith(("uc_", "ca_")):
            assert not st, n
        elif n in on and opt.state.get(on[n]):
            for k, v in opt.state[on[n]].items():
                assert torch.equal(v, st[k]), (n, k)
    opt2.zero_grad(); lg, v, _, _ = net.forward_all(b)
    (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward(); opt2.step()
    assert all(torch.isfinite(p).all() for p in net.parameters())


def _baseline_model_path():
    p = os.environ.get("STS2_BASELINE_MODEL", "")
    return Path(p) if p and Path(p).exists() else None


@pytest.mark.integration
@pytest.mark.skipif(_baseline_model_path() is None, reason="没给 STS2_BASELINE_MODEL（改动前的 model.py）")
@pytest.mark.parametrize("kw", [{}, FULL])
def test_default_off_bitwise_vs_baseline(kw):
    """默认关（unified_cand、cand_edge_bias、cand_zero_sum、cand_attn 都关）：与改动前的 model.py 参数集合、随机初值、输出逐位相同，
    分组与打包两条路径都比（打包时也带上 upk_*，默认关的网络不读它）。"""
    import importlib.util
    name = "sts2rl._model_baseline_uc"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _baseline_model_path())
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    base = sys.modules[name]
    torch.manual_seed(0); nb = base.PolicyValueNet(base.ModelConfig(d=32, layers=1, heads=2, **kw)).eval()
    torch.manual_seed(0); nn_ = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, **kw)).eval()
    sb, sn = nb.state_dict(), nn_.state_dict()
    assert list(sb) == list(sn) and all(torch.equal(sb[k], sn[k]) for k in sb)
    randomize_zero(nb); randomize_zero(nn_)
    obs, modes = big_obs()
    for dedup in ("off", "all"):
        b = batch_of(obs, modes, dedup)
        for fn in ("forward_all", "forward_infer"):
            ob, on = run(nb, b, fn), run(nn_, b, fn)
            assert torch.equal(ob[0], on[0]) and torch.equal(ob[1], on[1]), (dedup, fn)
        with torch.no_grad():
            assert torch.equal(nb.deck_score(b), nn_.deck_score(b))


# ================================================================ 9. run8_v2 剖析第 2 / 3 优先级（2026-12-03）：pk_* 按需、cross=False 的候选桶、
#                                                                    单组快路径（_attend_single_uc）、不分桶候选头的宽度压缩（_ca_dense）

from test_cand_attn import SPECS_ALL, _amax, _ca_fwd_bwd, _ca_inputs, synth_batch  # noqa: E402


def edge_batch(specs, gaps=False, mult=False, seed=0, width=None, n_ctx=200):
    """synth_batch 再加架构 2 成对偏置要的逐候选输入（cand_a / cand_b / cand_ints / cand_feats，取值小、故意有相同的）。
    width 给出时：cand_slot 在 [0, width) 里随机取（每步第 0 个候选的槽位为 0、某一步占到 width − 1），像去重之前很宽、去重后只剩几个的批。"""
    b = dict(synth_batch(specs, gaps=gaps, mult=mult, seed=seed, n_ctx=n_ctx))
    rng = np.random.default_rng(100 + seed)
    C = b["cand_step"].shape[0]
    if width is not None:
        sl = []
        for nc, _ in specs:
            if nc:
                s = np.sort(rng.choice(np.arange(1, width), nc - 1, replace=False)) if nc > 1 else np.zeros(0, np.int64)
                sl.append(np.concatenate([[0], s]).astype(np.int64))
        sl = np.concatenate(sl) if sl else np.zeros(0, np.int64)
        multi = [i for i, (nc, _) in enumerate(specs) if nc >= 2]
        if multi:       # 第一个有 ≥ 2 个候选的步：最后一个候选（槽位最大）挪到 width − 1
            i = multi[0]
            sl[int(sum(nc for nc, _ in specs[:i + 1])) - 1] = width - 1
        b["cand_slot"] = torch.from_numpy(sl)
        b["width"] = int(width)
    b["cand_a"] = torch.from_numpy(rng.integers(-1, 6, C).astype(np.int64))
    b["cand_b"] = torch.from_numpy(rng.integers(-1, 6, C).astype(np.int64))
    ci = np.zeros((C, 4), np.int64); ci[:, 0] = rng.integers(0, 4, C); ci[:, 3] = rng.integers(0, 5, C)
    b["cand_ints"] = torch.from_numpy(ci)
    b["cand_feats"] = torch.from_numpy(rng.uniform(0, 3, (C, 9)).astype(np.float32))
    return b


def _meta(b, cross=True):
    meta = M.cand_attn_meta(*(_np(b[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")), int(b["width"]), cross=cross)
    out = dict(b)
    out["ca_groups"] = M.batch_to("ca_groups", meta["ca_groups"], lambda a: torch.from_numpy(np.ascontiguousarray(a)))
    return out


def _grads_close(g0, g1, tol=1e-5):
    for k, a in g0.items():
        c = g1[k]
        if a is None or c is None:
            assert (a is None or float(a.abs().sum()) == 0) and (c is None or float(c.abs().sum()) == 0), k
            continue
        assert torch.isfinite(c).all(), k
        assert _amax(a - c) < tol, (k, _amax(a - c))


def ca_edge_net(seed=0, cross=True, **kw):
    net = make_net(seed=seed, randomize=True, cand_attn=True, cand_attn_cross=cross, cand_edge_bias=True, **kw).train()
    randomize_zero(net, seed, only="ca_")
    return net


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


@pytest.mark.integration
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("mult", [False, True])
@pytest.mark.parametrize("edge", [False, True])
def test_meta_nocross_parity(gaps, mult, edge):
    """cand_attn_cross=False 的网络：cross=False 的桶与整批铺满（ca_groups=None）、与 cross=True 的桶的输出、梯度在 fp32 下差 < 1e-5。"""
    net = make_net(seed=31, randomize=True, cand_attn=True, cand_attn_cross=False, cand_edge_bias=edge).train()
    randomize_zero(net, 31, only="ca_")
    b = edge_batch(SPECS_ALL, gaps=gaps, mult=mult, seed=3)
    zc, ctx, cmac, w = _ca_inputs(net, b, 5)
    r0, g0 = _ca_fwd_bwd(net, b, zc, ctx, cmac, w)
    bn = _meta(b, cross=False)
    assert all(g["core_idx"] is None for g in bn["ca_groups"])
    r1, g1 = _ca_fwd_bwd(net, bn, zc, ctx, cmac, w)
    r2, g2 = _ca_fwd_bwd(net, _meta(b, cross=True), zc, ctx, cmac, w)
    assert torch.isfinite(r1).all() and _amax(r0 - r1) < 1e-5 and _amax(r2 - r1) < 1e-5
    _grads_close(g0, g1); _grads_close(g2, g1)
    assert g1["ctx"] is None or float(g1["ctx"].abs().sum()) == 0          # 没有交叉注意力：ctx 没有梯度


@pytest.mark.integration
def test_meta_nocross_on_cross_net_raises():
    """cand_attn_cross=True 的网络拿到 cross=False 的桶（没有 core_idx）：明确报错，不悄悄算错。"""
    net = ca_edge_net(seed=32, cross=True)
    b = edge_batch([(3, 4), (2, 5)], seed=1)
    zc, ctx, cmac, _ = _ca_inputs(net, b)
    with pytest.raises(RuntimeError, match="cand_attn_cross"):
        net._cand_attn(_meta(b, cross=False), zc, ctx, cmac)


@pytest.mark.integration
def test_minibatches_nocross_ca_groups():
    """train.minibatches(cand_attn_cross=False)：桶与直接算的相同、不带 core_idx / core_mask；默认（True）与改动前相同。"""
    obs, modes = big_obs()
    data = Ragged.from_obs(obs * 2, np.tile(modes, 2))
    perm = np.arange(len(data))
    dev = torch.device("cpu")
    for _, b in T.minibatches(data, perm, 16, dev, cand_attn=True, cand_attn_cross=False):
        ref = M.cand_attn_meta(*(_np(b[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")), int(b["width"]), cross=False)["ca_groups"]
        assert len(b["ca_groups"]) == len(ref) >= 1
        for g, r in zip(b["ca_groups"], ref):
            assert g["core_idx"] is None and g["core_mask"] is None and g["K"] == 0 and type(g) is type(r)
            assert torch.equal(g["c_idx"], torch.from_numpy(r["c_idx"])) and torch.equal(g["flat"], torch.from_numpy(r["flat"]))
    for _, b in T.minibatches(data, perm, 16, dev, cand_attn=True):
        assert all(torch.is_tensor(g["core_idx"]) for g in b["ca_groups"])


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


@pytest.mark.integration
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_minibatches_need_pk_false(dedup):
    """minibatches(unified_cand=True, need_pk=False)：不附 pk_*、照附 upk_*（与直接算的相同）；架构 1 学生（打包路径）的输出、梯度逐位相同。
    need_pk 不给时与改动前相同（pk_* 照附）；need_upk=False 时不附 upk_*。"""
    obs, modes = big_obs()
    data = Ragged.from_obs(obs * 2, np.tile(modes, 2))
    perm = np.arange(len(data))
    dev = torch.device("cpu")
    net = packed_cpu(uc_net(seed=33, **ARCH2, cand_attn_cross=False).train())
    old = Fe.DEDUP
    try:
        Fe.set_dedup(dedup)
        kw = dict(packed=True, cand_attn=True, unified_cand=True, cand_attn_cross=False)
        full = [b for _, b in T.minibatches(data, perm, 16, dev, **kw)]
        lean = [b for _, b in T.minibatches(data, perm, 16, dev, need_pk=False, **kw)]
        no_upk = [b for _, b in T.minibatches(data, perm, 16, dev, packed=True, need_upk=False)]
    finally:
        Fe.set_dedup(old)
    assert full and len(full) == len(lean)
    assert all(not any(k.startswith("upk_") for k in b) and "pk_offsets" in b for b in no_upk)
    for bf, bl in zip(full, lean):
        assert any(k.startswith("pk_") for k in bf)
        assert not any(k.startswith("pk_") for k in bl)
        ref = M.unified_packed_meta(_np(bl["core_idx"]), _np(bl["core_mask"]), _np(bl["cand_step"]))
        for k, v in ref.items():
            assert (torch.equal(bl[k], torch.from_numpy(v)) if isinstance(v, np.ndarray) else bl[k] == v), k
        assert set(bf) - set(bl) == {k for k in bf if k.startswith("pk_")}
        l0, v0, p0, g0 = fwd_bwd(net, bf)
        l1, v1, p1, g1 = fwd_bwd(net, bl)
        assert torch.equal(l0, l1) and torch.equal(v0, v1) and torch.equal(p0, p1)
        assert grad_maxdiff(g0, g1) == 0.0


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


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, UC], ids=["legacy", "uc"])
def test_dense_width_compaction_forward_all(kw):
    """整个网络（真实组批，去重留下空槽位）：不分桶的 forward_all 与分桶的对数几率、价值、梯度一致，forward_infer 与 forward_all 逐位相同。"""
    net = ca_edge_net(seed=39, **NOREC, **kw)
    obs = [varied_frame(5, 0), select_frame(), no_cand_frame(), strikes_frame(12, 12), varied_frame(3, 1), deck_only_frame(),
           deck_view(varied_frame(4, 2)), strikes_frame(4, 4), varied_frame(9, 5)]
    modes = [MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN]
    b = batch_of(obs, modes, "all")
    assert int(b["width"]) > int(np.bincount(_np(b["cand_step"])).max())        # 去重后的最大候选数 < 原宽度：确实压缩了
    l0, v0, p0, g0 = fwd_bwd(net, b)
    l1, v1, p1, g1 = fwd_bwd(net, with_ca(b))
    assert maxdiff(l0, l1) < 1e-5 and float((v0 - v1).abs().max()) < 1e-5 and grad_maxdiff(g0, g1) < 1e-5
    net.eval()
    (la, va), (li, vi) = run(net, b, "forward_all"), run(net, b, "forward_infer")
    assert torch.equal(la, li) and torch.equal(va, vi)


@pytest.mark.integration
@pytest.mark.parametrize("mask", [[], [False]*5, [True]*5, [True, False, False, True, False]],
                         ids=["empty", "combat", "macro", "mixed"])
@pytest.mark.parametrize("k", [0, 128])
def test_split_indexed_parity(mask, k):
    macro = torch.tensor(mask, dtype=torch.bool)
    heads = torch.nn.ModuleList([torch.nn.Linear(8, k or 1) for _ in range(2)])
    ref_heads = copy.deepcopy(heads)
    x = torch.randn(len(mask), 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    head_rows = []

    def retain_rows(module, args, output):
        output.retain_grad()
        head_rows.append(output)

    for head in heads:
        head.register_forward_hook(retain_rows)
    actual = M._split(*heads, x, macro, k)
    expected = x.new_empty(len(mask), k or 1)
    for head, selected in zip(ref_heads, (~macro, macro)):
        idx = selected.nonzero().flatten()
        expected = expected.index_copy(0, idx, head(ref_x[idx]))
    if not k:
        expected = expected.squeeze(-1)
    torch.testing.assert_close(actual, expected, atol=9.99e-6, rtol=0)
    upstream = torch.randn_like(actual)
    actual.backward(upstream)
    expected.backward(upstream)
    for left, right in zip([x, *heads.parameters()], [ref_x, *ref_heads.parameters()]):
        torch.testing.assert_close(left.grad, right.grad, atol=9.99e-6, rtol=0)
    for rows, unused in zip(head_rows, (macro, ~macro)):
        assert torch.count_nonzero(rows.grad[unused]) == 0


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("k", [0, 128])
def test_split_autocast_dtype(device, k):
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA bf16 장치 필요")
    heads = [torch.nn.Linear(8, k or 1).to(device) for _ in range(2)]
    x = torch.randn(2, 8, device=device)
    macro = torch.tensor([True, False], device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        result = M._split(*heads, x, macro, k)
        assert result.dtype == heads[0](x).dtype == heads[1](x).dtype == torch.bfloat16


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(SKIP_COMPILE, reason="STS2_CA_SKIP_COMPILE=1")
def test_forward_all_compiles_split(monkeypatch):
    # 다른 경로의 그래프 분리는 허용하되, _split 내부에서 발생하면 실패한다.
    torch._dynamo.reset()
    monkeypatch.setattr(M, "_split", torch._dynamo.error_on_graph_break(True)(M._split))
    net = uc_net(**ARCH2, cand_attn_cross=False, value_hl=True)
    net.fast = True
    b = with_ca(batch_of(*mixed_obs()))
    expected = net.forward_all(b)
    actual = torch.compile(net.forward_all, dynamic=True, backend="eager")(b)
    for output, reference in zip(actual[:3], expected[:3]):
        torch.testing.assert_close(output, reference)
    torch.testing.assert_close(actual[3]["hl_logits"], expected[3]["hl_logits"])


@pytest.mark.integration
def test_precomputed_dense_indices_and_edge_bias():
    obs, modes = big_obs()
    net = uc_net(**ARCH2, cand_attn_cross=False)
    b = batch_of(obs, modes, dedup="all")
    ref = dict(b)
    del ref["ca_dense_W"], ref["ca_dense_flat"]
    with torch.no_grad():
        expected = net.forward_all(ref)
        actual = net.forward_all(b)
    for got, want in zip(actual[:3], expected[:3]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    # Scattering edge columns must be independent of candidate storage order.
    edge = net._ca_edge_inputs(b)
    flat = b["ca_dense_flat"]
    B, W = len(obs), b["ca_dense_W"]
    valid = torch.zeros(B * W, dtype=torch.bool).index_fill_(0, flat, True).view(B, W)
    perm = torch.arange(len(flat) - 1, -1, -1)
    original = net._ca_edge_bias(edge, flat, B, W, valid, torch.float32)
    shuffled = net._ca_edge_bias(tuple(v[perm] for v in edge), flat[perm], B, W, valid, torch.float32)
    torch.testing.assert_close(original, shuffled, rtol=0, atol=0)


@pytest.mark.integration
@pytest.mark.slow
def test_packed_forward_dynamic_bucket_layout():
    from torch._dynamo.testing import CompileCounter

    def cpu_sdpa(qkv, offsets, T, d):
        # Equivalent block-diagonal attention, with dynamic T and B on CPU.
        segment = torch.searchsorted(offsets[1:], torch.arange(T), right=True)
        q, k, v = (qkv[:, i].transpose(0, 1) for i in range(3))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, segment[:, None] == segment)
        return out.transpose(0, 1).reshape(T, d)

    net = packed_cpu(uc_net(**ARCH2, cand_attn_cross=False))
    net._attend_packed.__globals__["_packed_sdpa_cpu"] = cpu_sdpa
    counter = CompileCounter()
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(recompile_limit=6, fail_on_recompile_limit_hit=True), torch.no_grad():
            forward = torch.compile(net.forward_all, backend=counter, dynamic=True)
            counts = []
            for i in range(12):
                ng = i % 3 + 1
                sizes = [3] * (3 + i % 4) + ([9] * 3 if i % 4 != 2 else []) + ([20, 21] if i % 2 else [])
                obs = [varied_frame(n, j) for j, n in enumerate(sizes)]
                b = with_meta(batch_of(obs, [MODE_COMBAT] * len(obs)), pk=False)
                meta = M.cand_attn_meta(*(_np(b[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")),
                                        b["width"], cross=False)
                b.update(to_t(meta))
                b["groups"] = [(idx, b["core_idx"].shape[1]) for idx in torch.arange(len(obs)).tensor_split(ng)]
                del b["ca_dense_W"], b["ca_dense_flat"]
                M.packed_learner_layout(b, False)
                assert "groups" not in b and len(b["ca_groups"]) == 2
                ref = net.forward_all(b)
                got = forward(b)
                torch.testing.assert_close(got[0], ref[0])
                counts.append(counter.frame_count)
            assert counts[0] > 0 and counts[-1] == counts[3], counts
    finally:
        torch._dynamo.reset()


def _compile_stress_batch(i):
    """고정 버킷 행 수, 꼬리, 패킹 길이와 원래 행동 폭을 독립적으로 변화시킨다."""
    from test_action_dedup import END, card, make_obs, play

    B = (1371, 519)[i - 48] if i >= 48 else 2048
    wide = 18 + 176 * i // 49
    tail_rows = 1 + i % 4 if i % 3 != 1 or i == 49 else 0
    middle = 30 + i * 5
    # 같은 카드를 참조해도 후보의 특징이 다르면 별개 행동이다.
    def frame(cards, unique, width):
        actions = [play(0, 111, cf={0: float(j + 1)}) for j in range(unique - 1)]
        return make_obs([card(111)] * cards, actions + [actions[0]] * (width - unique) + [END])

    narrow = frame(2, 4, 4)
    medium = frame(3, 10, 10)
    unique = (wide if i else 17) if tail_rows else 10
    max_len = 35 + 175 * i // 49
    widest = frame(max_len - N_POOLS - 3 - unique, unique, wide)
    obs = [narrow] * (B - middle - tail_rows) + [medium] * middle
    if tail_rows:
        obs.extend([widest] * tail_rows)
    else:
        obs[-1] = widest
    b = batch_of(obs, [MODE_COMBAT] * B, dedup="all")
    b = with_meta(b, pk=False)
    meta = M.cand_attn_meta(*(_np(b[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")),
                            b["width"], cross=False)
    b.update(to_t(meta))
    encounters = i % 2 if i % 7 == 5 else 50 + i
    rolls = i % 2 if i % 7 == 6 else 70 + 2 * i
    b["priv_enc"] = b["priv_enc"][:encounters].clone()
    b["priv_enc_step"] = b["priv_enc_step"][:encounters].clone()
    b["roll_tok"] = b["glob_tok"][100:100 + rolls].clone()
    b["roll_step"] = b["priv_enc_step"].new_tensor(range(100, 100 + rolls))
    del b["ca_dense_flat"], b["ca_dense_W"]
    return b


def _cpu_stress_net(net):
    # CPU에는 학습기가 쓰는 jagged Flash SDPA가 없다. 각 길이별로 같은 SDPA를 계산한다.
    @torch.library.custom_op("sts2_compile_test::segmented_sdpa", mutates_args=())
    def segmented_sdpa(qkv: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        lengths = offsets.diff()
        result = qkv.new_empty((qkv.shape[0], qkv.shape[2], qkv.shape[3]))
        for length in lengths.unique().tolist():
            indices = offsets[:-1][lengths == length][:, None] + torch.arange(length)
            q, k, v = qkv[indices].unbind(2)
            out = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            result[indices] = out.transpose(1, 2)
        return result

    @segmented_sdpa.register_fake
    def _(qkv, offsets):
        return qkv.new_empty((qkv.shape[0], qkv.shape[2], qkv.shape[3]))

    net = packed_cpu(net)
    net._attend_packed.__globals__["_packed_sdpa_cpu"] = (
        lambda qkv, offsets, T, d: segmented_sdpa(qkv, offsets).reshape(T, d))
    return net


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA SDPA 필요"))])
def test_run8_packed_compile_stability(device):
    from torch._dynamo.utils import counters

    net = uc_net(**ARCH2, cand_attn_cross=False, future_head=True, combat_aux=True,
                 value_hl=True, obs_v27=True).train().to(device)
    net.fast = True
    if device == "cpu":
        net = _cpu_stress_net(net)
    torch._dynamo.reset()
    counts = []
    dimensions = []
    start = counters["stats"]["unique_graphs"]
    try:
        cpu_backend = os.environ.get("STS2_RUN8_CPU_BACKEND", "eager")
        options = {"backend": cpu_backend} if device == "cpu" else {}
        forward = torch.compile(net.forward_all, dynamic=True, fullgraph=True, **options)
        for i in range(50):
            batch = _compile_stress_batch(i)
            fixed = [g["B"] for g in batch["ca_groups"] if not isinstance(g, M.CaTail)]
            dimensions.append((batch["upk_T"], batch["upk_max"], batch["width"], *fixed))
            def to_device(b):
                return {k: M.batch_to(k, v, lambda t: t.to(device), torch.Tensor) for k, v in b.items()}

            with torch.set_grad_enabled(device != "cpu" or cpu_backend == "eager"), torch.autocast(
                    device, dtype=torch.bfloat16, enabled=device == "cuda"):
                ref = net.forward_all(to_device(batch))
                M.packed_learner_layout(batch, False)
                got = forward(to_device(batch))
            torch.testing.assert_close(got, ref, atol=9.99e-7, rtol=0)
            counts.append(counters["stats"]["unique_graphs"] - start)
            del got, ref
        assert [len(set(col)) for col in zip(*dimensions)] == [50] * 5
        assert 0 < counts[-1] <= 3 and counts[-1] == counts[2], counts
    finally:
        torch._dynamo.reset()


@pytest.mark.integration
@pytest.mark.parametrize("sizes", [[0], [3, 9, 17], [4, 6]])
def test_packed_scratch_rows_gradients(sizes):
    net = packed_cpu(uc_net(**ARCH2, cand_attn_cross=False))
    obs = [varied_frame(n, j) for j, n in enumerate(sizes)]
    raw = with_meta(batch_of(obs, [MODE_COMBAT] * len(obs)), pk=False)
    raw.update(to_t(M.cand_attn_meta(*(_np(raw[k]) for k in ("core_idx", "core_mask", "cand_step", "cand_slot")),
                                     raw["width"], cross=False)))
    prepared = dict(raw)
    M.packed_learner_layout(prepared, False)
    original = fwd_bwd(net, raw)
    actual = fwd_bwd(net, prepared)
    for got, ref in zip(actual[:3], original[:3]):
        torch.testing.assert_close(got, ref, atol=9.99e-7, rtol=0)
    _grads_close(actual[3], original[3])
