"""架构 1+2 的测试（2026-12-03）：

  架构 1  ModelConfig.unified_cand    候选作为记录进主干编码器（核心记录 + N_POOLS 个汇总槽 + 候选），g 对三者一起平均
  架构 2  ModelConfig.cand_edge_bias  候选注意力头（cand_attn）自注意力的成对关系偏置 E_ij（ca_edge_mlp，最后一层清零）
          ModelConfig.cand_zero_sum   每步有效候选打分减去本步平均（零和）
  跨架构老师 KL                        train.build_teacher：老师按自己检查点的配置建网（旧架构老师 + 新架构学生共用同一批）

  python -m pytest -q python/tests/integration/test_unified_cand.py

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
    to_t,
    uc_net,
    with_meta,
)


from sts2rl import features as Fe  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import N_POOLS, Ragged, deck_view  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402
from sts2rl.muon import select as muon_select  # noqa: E402
from tests.support.frames import select_frame, strikes_frame  # noqa: E402
from tests.support.models import (FULL, MODE_COMBAT, MODE_RUN, NOREC, _np, _train_groups, batch_of, deck_only_frame, make_net,  # noqa: E402
                            maxdiff, mixed_obs, no_cand_frame, packed_cpu, randomize_zero, run, run7b_like,
                            varied_frame, with_ca)
ARCH2 = dict(cand_attn=True, cand_edge_bias=True, cand_zero_sum=True)
SKIP_COMPILE = os.environ.get("STS2_CA_SKIP_COMPILE") == "1"


def _run7b_meta_inputs():
    nc, nk = run7b_like(4096, seed=2)
    rng = np.random.default_rng(2)
    B, K = len(nc), int(nk.max())
    core_mask = np.arange(K)[None] < nk[:, None]
    core_idx = np.where(core_mask, rng.integers(0, 10 ** 5, (B, K)), 0)
    cs = np.repeat(np.arange(B), nc)
    return core_idx, core_mask, cs


@pytest.mark.integration
def test_unified_packed_meta_run7b():
    core_idx, core_mask, cs = _run7b_meta_inputs()
    unified = M.unified_packed_meta(core_idx, core_mask, cs)
    packed = M.packed_meta(core_idx, core_mask)
    np.testing.assert_array_equal(unified["upk_core_tok"], packed["pk_core_tok"])
    np.testing.assert_array_equal(unified["upk_len"], packed["pk_len"] + np.bincount(cs, minlength=len(core_idx)))
    assert unified["upk_T"] == packed["pk_T"] + len(cs)


@pytest.mark.integration
@pytest.mark.perf
def test_unified_packed_meta_cost(capsys):
    """组批线程里的开销（仿 run7b 分布 4096 步）：打印实测，断言放宽到 5 ms（只防退化成逐步 Python 循环）。"""
    core_idx, core_mask, cs = _run7b_meta_inputs()
    B = len(core_idx)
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

from tests.support.models import SPECS_ALL, _amax, _ca_fwd_bwd, _ca_inputs  # noqa: E402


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
    from tests.support.frames import END, card, make_obs, play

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
