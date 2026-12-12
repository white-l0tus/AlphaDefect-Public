"""候选之间的注意力头（ModelConfig.cand_attn，Candidate-to-Candidate Transformer Head）的测试。

  python -m pytest -q python/tests/test_cand_attn.py

合成帧（不需要引擎；帧的造法借 test_action_dedup.py）覆盖全部断言。可选：
  STS2_BASELINE_MODEL=<改动前的 model.py>   与它逐位对照默认关（cand_attn=False）的输出
  STS2_CA_CKPT=<检查点>                    真实检查点的清零初始化逐位相同（默认 weights/files_v5/fool_ema_v24181.pt，没有就跳过）
  STS2_CA_BENCH=1                          打印前向+反向的耗时对照（默认也跑，只是规模小）
"""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import inspect
import os
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_PRIV  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402
from sts2rl.muon import Muon, select as muon_select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
from test_action_dedup import END, card, make_obs, play, select_frame, strikes_frame  # noqa: E402

MODE_COMBAT, MODE_RUN = 0, 1
FULL = dict(obs_v16=True, obs_v17=True, obs_v18=True, obs_v19=True, obs_v26=True, obs_v27=True, obs_v29=True,
            future_head=True, recycle=True, value_hl=True, combat_aux=True)
# 回灌（recycle）把第一遍整步的分布统计（熵、候选数等）加回编码器：本身就让同一步的候选互相影响、且随去重改变，候选交互与去重不变性的测试不开它
NOREC = {k: v for k, v in FULL.items() if k != "recycle"}


# ---------------------------------------------------------------- 帧与网络

def no_cand_frame():
    """已结束的对局：有记录、没有候选（has_cand 为假）。"""
    return make_obs([card()], [])


def one_cand_frame():
    return make_obs([card()], [END])


def deck_only_frame():
    """没有核心记录的步：只有牌组里的牌（进汇总槽，不进注意力）、没有候选。"""
    from sts2env.protocol import TOK_INTS
    ti = np.array([[TokenKind.CARD, 101, Zone.DECK, -1, 0]] * 2, np.int32)
    tf = np.zeros((2, TOK_FEATS), np.float32)
    h = np.zeros(HEADER_INTS, np.int32)
    h[0] = 29; h[1] = int(DecisionKind.COMBAT); h[2] = 2; h[3] = 0; h[11] = 1
    return Obs(h, ti, tf, np.zeros((2, TOK_PRIV), np.float32), np.zeros((0, CAND_INTS), np.int32), np.zeros((0, CAND_FEATS), np.float32))


def varied_frame(n=5, seed=0):
    """n 个各不相同的出牌候选 + 结束回合，候选特征随机（伤害、格挡等列）。"""
    rng = np.random.default_rng(seed)
    cards = [card(101 + i % 3, f5=float(i + 1)) for i in range(n)]
    cands = [play(i, 101 + i % 3, None, {c: float(rng.uniform(0, 3)) for c in range(8)}) for i in range(n)] + [END]
    return make_obs(cards, cands)


def mixed_obs():
    obs = [varied_frame(5, 0), select_frame(), no_cand_frame(), one_cand_frame(), strikes_frame(), varied_frame(3, 1)]
    modes = np.array([MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_RUN])
    return obs, modes


def batch_of(obs, modes, dedup="off", attend=False):
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), attend=attend, dedup=dedup).to("cpu")


def make_net(seed=0, randomize=False, **kw) -> PolicyValueNet:
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(**{"d": 32, "layers": 1, "heads": 2, **kw})).eval()
    if randomize:
        randomize_zero(net, seed)
    return net


@torch.no_grad()
def randomize_zero(net, seed=0, only=None):
    """清零初始化的层（rcy_、cand_v29、ca_out 等）也给随机值，覆盖到这些通路。only：只改名字以它开头的参数。"""
    g = torch.Generator().manual_seed(1000 + seed)
    for n, p in net.named_parameters():
        if only and not n.startswith(only):
            continue
        if float(p.abs().sum()) == 0 or (only and p.dim() >= 1):
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)


def copy_into(dst, src):
    """src 的参数逐个拷到 dst（dst 多出的 ca_ 各层保持原样）。"""
    load_state(dst, src.state_dict())


def run(net, b, fn="forward_all", bf16=False):
    ctx = torch.autocast("cpu", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    with torch.no_grad(), ctx:
        if fn == "forward_all":
            lg, v, phi, ex = net.forward_all(b)
        else:
            lg, v = net.forward_infer(b)
    return lg.float(), v.float()


def packed_cpu(net):
    """让 _encode 在 CPU 上也走打包注意力（_attend_packed，学习端 fast=True 时在显卡上走的路径）：把 _encode 源码里的
    “self.fast and e.is_cuda”换成“self.fast”后绑定到这个网络。只在测试里用，代码本身不动。"""
    src = textwrap.dedent(inspect.getsource(PolicyValueNet._encode)).replace("if self.fast and e.is_cuda:", "if self.fast:")
    assert "if self.fast:" in src
    # 嵌套张量的 SDPA 在 CPU 上没有可用的实现：这一行换成逐样本的稠密注意力（数学相同），_attend_packed 其余部分照原样
    line = "o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).values().reshape(T, d)"
    src2 = textwrap.dedent(inspect.getsource(PolicyValueNet._attend_packed))
    assert line in src2
    src2 = src2.replace(line, "o = _packed_sdpa_cpu(qkv, offsets, T, d)")
    ns = {}
    g = {**M.__dict__, "_packed_sdpa_cpu": _packed_sdpa_cpu}
    exec(src, g, ns); exec(src2, g, ns)
    net._encode = ns["_encode"].__get__(net)
    net._attend_packed = ns["_attend_packed"].__get__(net)
    net.fast = True
    return net


def _packed_sdpa_cpu(qkv, offsets, T, d):
    outs = []
    for i in range(offsets.shape[0] - 1):
        a, z = int(offsets[i]), int(offsets[i + 1])
        q, k, v = (qkv[a:z, j].transpose(0, 1) for j in range(3))        # [H, L, dh]
        outs.append(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(z - a, d))
    return torch.cat(outs, 0)


def maxdiff(a, b):
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    assert torch.equal(fa, fb)
    return float((a[fa] - b[fb]).abs().max()) if fa.any() else 0.0


# ================================================================ 1. 默认关：与改动前逐位相同

def _baseline_model_path():
    p = os.environ.get("STS2_BASELINE_MODEL", "")
    return Path(p) if p and Path(p).exists() else None


@pytest.mark.integration
@pytest.mark.skipif(_baseline_model_path() is None, reason="没给 STS2_BASELINE_MODEL（改动前的 model.py）")
@pytest.mark.parametrize("kw", [{}, FULL])
def test_default_off_bitwise_vs_baseline(kw):
    name = "sts2rl._model_baseline"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _baseline_model_path())
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    base = sys.modules[name]
    assert not hasattr(base.ModelConfig(), "cand_attn")
    torch.manual_seed(0); nb = base.PolicyValueNet(base.ModelConfig(d=32, layers=1, heads=2, **kw)).eval()
    torch.manual_seed(0); nn_ = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, **kw)).eval()
    sb, sn = nb.state_dict(), nn_.state_dict()
    assert list(sb) == list(sn)                                     # 参数集合与顺序不变
    assert all(torch.equal(sb[k], sn[k]) for k in sb)               # 同一种子建网的随机初值逐位相同
    randomize_zero(nb); randomize_zero(nn_)
    obs, modes = mixed_obs()
    for dedup in ("off", "all"):
        b = batch_of(obs, modes, dedup)
        for fn in ("forward_all", "forward_infer"):
            ob, on = run(nb, b, fn), run(nn_, b, fn)
            assert torch.equal(ob[0], on[0]) and torch.equal(ob[1], on[1]), (dedup, fn)


@pytest.mark.integration
def test_default_off_has_no_ca_params():
    net = make_net()
    assert not any(n.startswith("ca_") for n in net.state_dict())
    assert net.cfg.cand_attn is False


# ================================================================ 2. 清零初始化：打开后输出逐位相同

@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, FULL, {**FULL, "cand_attn_cross": False}, {**FULL, "cand_attn_layers": 1, "cand_attn_heads": 1}])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_zero_init_identity_synthetic(kw, fast, bf16):
    base = make_net(randomize=True, **{k: v for k, v in kw.items() if not k.startswith("cand_attn")})
    ca = PolicyValueNet(ModelConfig(**{**base.cfg.__dict__, **kw, "cand_attn": True})).eval()
    load_state(ca, base.state_dict())
    if fast:
        packed_cpu(base); packed_cpu(ca)
    obs, modes = mixed_obs()
    for dedup in ("off", "all"):
        b = batch_of(obs, modes, dedup)
        for fn in ("forward_all", "forward_infer"):
            (l0, v0), (l1, v1) = run(base, b, fn, bf16), run(ca, b, fn, bf16)
            assert torch.equal(l0, l1) and torch.equal(v0, v1), (dedup, fn, maxdiff(l0, l1))


def _real_ckpt():
    p = Path(os.environ.get("STS2_CA_CKPT", ROOT / "weights/files_v5/fool_ema_v24181.pt"))
    return p if p.exists() else None


@pytest.mark.e2e
@pytest.mark.skipif(_real_ckpt() is None, reason="没有真实检查点")
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_zero_init_identity_real_ckpt(fast, bf16):
    blob = torch.load(_real_ckpt(), map_location="cpu", weights_only=False)
    mc = blob["config"]["model"]
    base = PolicyValueNet(ModelConfig(**mc)).eval(); load_state(base, blob["state"], blob.get("content_names"))
    ca = PolicyValueNet(ModelConfig(**{**mc, "cand_attn": True})).eval(); load_state(ca, blob["state"], blob.get("content_names"))
    assert any(n.startswith("ca_") for n in ca.state_dict())
    if fast:
        packed_cpu(base); packed_cpu(ca)
    obs, modes = mixed_obs()
    obs = obs + [varied_frame(8, 3), strikes_frame(3, 4)]
    modes = np.concatenate([modes, [MODE_RUN, MODE_COMBAT]])
    for dedup in ("off", "all"):
        b = batch_of(obs, modes, dedup)
        for fn in ("forward_all", "forward_infer"):
            (l0, v0), (l1, v1) = run(base, b, fn, bf16), run(ca, b, fn, bf16)
            assert maxdiff(l0, l1) == 0.0 and maxdiff(v0, v1) == 0.0
            assert torch.equal(l0, l1) and torch.equal(v0, v1)


# ================================================================ 3. 梯度能流进来、清零的输出层第一步就离开 0

def _loss(net, b):
    lg, v, phi, ex = net.forward_all(b)
    lp = torch.log_softmax(lg.float(), -1)[:, 0]        # 第 0 个候选总是有效
    return -(lp.sum()) + (v.float() ** 2).sum()


@pytest.mark.integration
@pytest.mark.parametrize("cross", [True, False])
def test_gradient_flow(cross):
    net = make_net(**FULL, cand_attn=True, cand_attn_cross=cross).train()
    obs, modes = mixed_obs()
    b = batch_of(obs, modes)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    named = dict(net.named_parameters())
    ca_out = ["ca_out.weight", "ca_out.bias", "ca_out_m.weight", "ca_out_m.bias"]
    body = [n for n in named if n.startswith(("ca_in", "ca_blocks", "ca_norm"))]
    assert all(float(named[n].abs().sum()) == 0 for n in ca_out)

    opt.zero_grad(); _loss(net, b).backward()
    for n in ca_out:
        assert named[n].grad is not None and torch.isfinite(named[n].grad).all() and float(named[n].grad.abs().sum()) > 0, n
    for n in body:      # 输出层为 0：第一步主体拿不到梯度（恰为 0）
        assert named[n].grad is None or float(named[n].grad.abs().sum()) == 0, n
    opt.step()
    assert all(float(named[n].detach().abs().sum()) > 0 for n in ca_out)

    opt.zero_grad(); _loss(net, b).backward()
    for n in body:
        if not cross and (".n2." in n or ".q2." in n or ".kv2." in n or ".o2." in n):
            continue
        g = named[n].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0, n
    # 交叉注意力的梯度也传回编码器（ctx）
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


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


# ================================================================ 5. 边界情况：没有 NaN / Inf

@pytest.mark.integration
@pytest.mark.parametrize("kw", [dict(), dict(FULL), {**FULL, "cand_attn_cross": False}, {**FULL, "macro_attend": True}])
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_edge_cases_finite(kw, dedup):
    net = make_net(seed=2, randomize=True, **kw, cand_attn=True).train()
    randomize_zero(net, 2, only="ca_")
    obs, modes = mixed_obs()
    obs = obs + [deck_only_frame(), no_cand_frame(), one_cand_frame()]
    modes = np.concatenate([modes, [MODE_COMBAT, MODE_RUN, MODE_COMBAT]])
    b = batch_of(obs, modes, dedup, attend=net.cfg.macro_attend)
    assert not bool(b["has_cand"].all()) and bool((b["macro"]).any()) and bool((~b["macro"]).any())
    assert bool((~b["core_mask"].any(1)).any())         # 有一步没有核心记录
    lg, v, phi, ex = net.forward_all(b)
    for t in (v, phi):
        assert torch.isfinite(t).all()
    fin = torch.isfinite(lg)
    assert not torch.isnan(lg).any()
    assert fin.any(1).all()                              # 每行至少一个有限值（没有候选的行有占位）
    loss = -(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()
    loss.backward()
    for n, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), n
    if dedup == "all":
        assert b["cand_mult"] is not None and float(b["cand_mult"].max()) > 1
        # 去重后 cand_slot 不连续
        assert any(int(b["cand_slot"][(b["cand_step"] == s)].max()) + 1 > int((b["cand_step"] == s).sum())
                   for s in range(len(obs)) if bool(b["has_cand"][s]))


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


@pytest.mark.integration
def test_dedup_invariance():
    """去重时代表候选的键加 ln(等价类大小)：代表候选的对数几率与不去重时相同（数值误差内）。"""
    net = make_net(seed=4, randomize=True, **NOREC, cand_attn=True)
    randomize_zero(net, 4, only="ca_")
    obs = [strikes_frame(4, 4), strikes_frame(3, 4), select_frame(), varied_frame(4, 2)]
    modes = [MODE_COMBAT, MODE_RUN, MODE_RUN, MODE_COMBAT]
    l_off, v_off = run(net, batch_of(obs, modes, "off"))
    b_on = batch_of(obs, modes, "all")
    l_on, v_on = run(net, b_on)
    rep = torch.isfinite(l_on)
    assert (~rep & torch.isfinite(l_off)).any()             # 确实去掉了重复候选
    assert float((l_on[rep] - l_off[rep]).abs().max()) < 1e-5
    # 没有 ln(大小) 偏置时就不相同（证明偏置是必要的）
    b_nm = dict(b_on); b_nm["cand_mult"] = None
    l_nm, _ = run(net, b_nm)
    assert float((l_nm[rep] - l_off[rep]).abs().max()) > 1e-4


@pytest.mark.integration
def test_load_state_drops_ca_when_off():
    on = make_net(seed=5, cand_attn=True)
    off = make_net(seed=5)
    load_state(off, on.state_dict())      # 不报错，丢掉 ca_
    assert not any(k.startswith("ca_") for k in off.state_dict())


@pytest.mark.integration
def test_muon_excludes_ca():
    net = make_net(d=64, cand_attn=True)
    names = [n for n, _, _ in muon_select(net)]
    assert names and not any(n.startswith("ca_") for n in names)
    base = make_net(d=64)
    assert names == [n for n, _, _ in muon_select(base)]


# ================================================================ 6. 优化器状态：续训打开 cand_attn 时原有参数的状态原样接上

def _train_groups(net, mcfg, head_own_clip=False):
    """照 train.main 建参数组的同一个所有权计划（optim_setup.plan_ownership，설계서 4.5절），得到与学习端完全相同的参数组。"""
    import dataclasses
    from sts2rl import optim_setup as O
    from sts2rl.config import TrainConfig
    plan = O.plan_ownership(net, dataclasses.replace(TrainConfig(), model=mcfg, head_own_clip=head_own_clip), 0)
    groups = plan.param_groups(net)
    at = dict(zip(plan.group_names(), groups))      # ca_params / uc_params 与原来一样就是 groups 里的那个列表对象（调用方用 is 比较）
    return {"groups": groups, "fh_params": plan.params(net, O.FH), "ca_params": at.get("ca", []), "uc_params": at.get("uc", []),
            "own_clip": plan.clip_groups(net)}


def _fake_steps(net, opt, muon=None, fh_opt=None, fh_params=(), n=2):
    obs, modes = mixed_obs()
    b = batch_of(obs, modes)
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        if fh_opt is not None:
            fh_opt.zero_grad(set_to_none=True)
        lg, v, phi, ex = net.forward_all(b)
        loss = -(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum() + phi.pow(2).sum()
        if "fh" in ex:
            loss = loss + ex["fh"].pow(2).sum()
        if "hl_logits" in ex:
            loss = loss + ex["hl_logits"].pow(2).mean()
        if "aux" in ex:
            loss = loss + ex["aux"].pow(2).mean()
        loss.backward()
        bad = torch.zeros(())
        if muon is not None:
            muon.step(1.0 - bad)
            for p in muon.params:
                p.grad = None
        T.skip_step(opt, bad)
        if fh_opt is not None:
            T.skip_step(fh_opt, bad)


def _old_run(sf: bool, use_muon: bool, seed=7):
    """造一个“旧检查点”：FULL 配置（future_head、recycle、obs_v29、value_hl …）、cand_attn 关，走过几步 Adam（或免调度 Adam）+ Muon + fh_opt。"""
    mc = ModelConfig(d=64, layers=1, heads=2, **FULL)
    torch.manual_seed(seed)
    net = PolicyValueNet(mc).train()
    randomize_zero(net, seed)
    ns = _train_groups(net, mc)
    groups, fh_params = ns["groups"], ns["fh_params"]
    opt = torch.optim.Adam([{"params": g} for g in groups], lr=1e-3, eps=1e-5)
    fh_opt = torch.optim.Adam(fh_params, lr=1e-3)
    _fake_steps(net, opt, fh_opt=fh_opt, fh_params=fh_params, n=2)
    muon = None
    if sf:
        opt, _ = AdamScheduleFree.from_adam(opt, lr=1e-3, warmup_steps=3, exclude={id(p) for _, p, _ in muon_select(net)} if use_muon else None)
    if use_muon:
        muon = Muon(muon_select(net), 1e-3, sf=sf, sf_warmup=3)
        muon.init_from_adam(opt) if not sf else None
        opt.muon = muon
    _fake_steps(net, opt, muon=muon, fh_opt=fh_opt, fh_params=fh_params, n=3)
    ema = {k: v.detach().float().clone() + 0.01 for k, v in net.state_dict().items() if torch.is_floating_point(v) and k != "hl_beta"}
    blob = {"state": {k: v.clone() for k, v in net.state_dict().items()},
            "opt": opt.adam_state_dict() if hasattr(opt, "adam_state_dict") else copy.deepcopy(opt.state_dict()),
            "config": {"model": dict(mc.__dict__)}, "ema": ema, "fh_opt": copy.deepcopy(fh_opt.state_dict())}
    if sf:
        blob["opt_sf"] = copy.deepcopy(opt.state_dict())
    if muon is not None:
        blob["muon"] = muon.state_dict()
    return net, opt, muon, fh_opt, blob


def _resume(blob, sf: bool, use_muon: bool, cand_attn=True):
    """照 train.py 的续训顺序：load_state → 建参数组 → Adam 载入（align_opt_groups）→ 免调度（同样对齐）→ Muon → fh_opt → 滑动平均。"""
    mc = ModelConfig(**{**blob["config"]["model"], "cand_attn": cand_attn})
    torch.manual_seed(123)
    net = PolicyValueNet(mc).train()
    load_state(net, blob["state"])
    ns = _train_groups(net, mc)
    groups = ns["groups"]
    opt = torch.optim.Adam([{"params": g} for g in groups], lr=1e-3, eps=1e-5)
    old_x, new_x = T.switch_groups_of(blob["config"]["model"]), T.switch_groups_of(mc.__dict__)
    opt.load_state_dict(T.align_opt_groups(blob["opt"], old_x, new_x, [len(g) for g in groups]))
    if sf:
        sfs = T.align_opt_groups(blob["opt_sf"], old_x, new_x, [len(g) for g in groups], fresh={"k": 0, "weight_sum": 0.0, "lr_max": -1.0})
        opt, msg = AdamScheduleFree.from_adam(opt, lr=1e-3, warmup_steps=3, sf_state=sfs,
                                              exclude={id(p) for _, p, _ in muon_select(net)} if use_muon else None)
    muon = n_ok = None
    if use_muon:
        muon = Muon(muon_select(net), 1e-3, sf=sf, sf_warmup=3)
        n_ok = muon.load_state_dict(blob["muon"])
        opt.muon = muon
    fh_opt = torch.optim.Adam(ns["fh_params"], lr=1e-3)
    fh_opt.load_state_dict(blob["fh_opt"])
    ema_loaded = blob["ema"]
    ema = {k: (ema_loaded[k].float() if k in ema_loaded and ema_loaded[k].shape == v.shape else v.detach().float().clone())
           for k, v in net.state_dict().items() if torch.is_floating_point(v) and k != "hl_beta"}
    return net, opt, muon, n_ok, fh_opt, ema, ns


def _state_by_name(net, opt):
    out = {}
    for n, p in net.named_parameters():
        st = opt.state.get(p)
        if st:
            out[n] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    return out


@pytest.mark.integration
@pytest.mark.parametrize("sf,use_muon", [(False, False), (False, True), (True, False), (True, True)])
def test_optimizer_state_inherited(sf, use_muon):
    old_net, old_opt, old_muon, old_fh, blob = _old_run(sf, use_muon)
    old_state = _state_by_name(old_net, old_opt)
    assert old_state, "旧优化器应该有状态"
    net, opt, muon, n_ok, fh_opt, ema, ns = _resume(blob, sf, use_muon)
    ca_names = {n for n, _ in net.named_parameters() if n.startswith("ca_")}
    assert ca_names and {id(p) for p in ns["ca_params"]} == {id(p) for n, p in net.named_parameters() if n in ca_names}
    # 参数组：前面各组与旧的一一对应，ca 组在最后
    assert len(opt.param_groups) == len(blob["opt_sf" if sf else "opt"]["param_groups"]) + 1
    assert {id(p) for p in opt.param_groups[-1]["params"]} == {id(p) for p in ns["ca_params"]}
    # 原有参数：优化器状态逐位接上
    new_state = _state_by_name(net, opt)
    assert set(old_state) <= set(new_state)
    for n, st in old_state.items():
        for k, v in st.items():
            w = new_state[n][k]
            assert (torch.equal(v, w) if torch.is_tensor(v) else v == w), (n, k)
    assert not any(n in new_state for n in ca_names)        # ca_ 从零开始
    if sf:      # 免调度：原有各组的步数、平均权重照旧，新组从 0 起
        for go, gn in zip(blob["opt_sf"]["param_groups"], opt.param_groups[:-1]):
            assert (go["k"], go["weight_sum"], go["lr_max"]) == (gn["k"], gn["weight_sum"], gn["lr_max"]) and go["k"] > 0
        assert (opt.param_groups[-1]["k"], opt.param_groups[-1]["weight_sum"]) == (0, 0.0)
    if use_muon:
        assert [n for n, _, _ in muon.items] == [n for n, _, _ in old_muon.items]      # Muon 管的参数集合不变
        assert n_ok == len(old_muon.items)
        for n in muon.buf:
            assert torch.equal(muon.buf[n], old_muon.buf[n].cpu())
        if sf:
            assert muon.sf_k == old_muon.sf_k and all(torch.equal(muon.z[n], old_muon.z[n]) for n in muon.z)
    # fh_opt、滑动平均
    for i, st in old_fh.state_dict()["state"].items():
        for k, v in st.items():
            assert torch.equal(v, fh_opt.state_dict()["state"][i][k])
    for k, v in blob["ema"].items():
        assert torch.equal(ema[k], v)
    for k in ema:
        if k.startswith("ca_"):
            assert torch.equal(ema[k], net.state_dict()[k].float())
    # 接着走两步：不报错、原有参数接着动、ca_out 离开 0
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    _fake_steps(net, opt, muon=muon, fh_opt=fh_opt, fh_params=ns["fh_params"], n=2)
    named = dict(net.named_parameters())
    assert float(named["ca_out.weight"].abs().sum()) > 0
    assert not torch.equal(before["cand_mlp.0.weight"], named["cand_mlp.0.weight"])
    for p in net.parameters():
        assert torch.isfinite(p).all()


@pytest.mark.integration
def test_sf_state_unaligned_would_crash():
    """对照：免调度的状态不按组对齐就载入，打开 cand_attn 续训会因参数组数不同报错（这次补上的对齐就是为此）。"""
    _, _, _, _, blob = _old_run(True, False)
    mc = ModelConfig(**{**blob["config"]["model"], "cand_attn": True})
    net = PolicyValueNet(mc)
    load_state(net, blob["state"])
    groups = _train_groups(net, mc)["groups"]
    adam = torch.optim.Adam([{"params": g} for g in groups], lr=1e-3)
    with pytest.raises(ValueError):
        AdamScheduleFree.from_adam(adam, lr=1e-3, sf_state=blob["opt_sf"])


@pytest.mark.integration
def test_resume_without_change_is_identity():
    """开关没变（cand_attn 关→关）时 align_opt_groups 不改任何东西。"""
    _, _, _, _, blob = _old_run(False, False)
    net, opt, *_ = _resume(blob, False, False, cand_attn=False)
    sd = opt.state_dict()
    assert len(sd["param_groups"]) == len(blob["opt"]["param_groups"])
    for i, st in blob["opt"]["state"].items():
        for k, v in st.items():
            assert torch.equal(v, sd["state"][i][k])


@pytest.mark.integration
def test_skip_step_unfused_groups_falls_back():
    """融合 Adam 载入了 fused=None 的组（免调度存的 adam_state_dict）时：found_inf 不起作用，改为同步判断，bad 时确实跳过。"""
    p = torch.nn.Parameter(torch.ones(3))
    opt = torch.optim.Adam([p], lr=0.1)
    opt.defaults["fused"] = True          # 模拟 fused=True 建、组里被覆盖成 None
    opt.param_groups[0]["fused"] = None
    p.grad = torch.ones(3)
    T.skip_step(opt, torch.ones(()))
    assert torch.equal(p.detach(), torch.ones(3))
    T.skip_step(opt, torch.zeros(()))
    assert not torch.equal(p.detach(), torch.ones(3))


# ================================================================ 7. torch.compile(dynamic=True) 与耗时

def _shape_batches():
    out = []
    for k, n in ((2, 3), (5, 6), (9, 2)):
        obs = [varied_frame(n + (i % 3), i) for i in range(k)] + [select_frame(), no_cand_frame()]
        out.append((obs, [MODE_COMBAT] * k + [MODE_RUN, MODE_COMBAT]))
    return out


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("STS2_CA_SKIP_COMPILE") == "1", reason="STS2_CA_SKIP_COMPILE=1")
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_compile_dynamic(dedup):
    torch._dynamo.reset()
    net = make_net(seed=6, randomize=True, **FULL, cand_attn=True).train()
    randomize_zero(net, 6, only="ca_")
    fwd = torch.compile(net.forward_all, dynamic=True)
    for obs, modes in _shape_batches():
        b = batch_of(obs, modes, dedup)
        net.zero_grad(set_to_none=True)
        lg, v, phi, ex = fwd(b)
        le, ve, _, _ = net.forward_all(b)
        assert maxdiff(lg.detach(), le.detach()) < 1e-4 and float((v - ve).abs().max()) < 1e-4
        loss = -(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()
        loss.backward()
        for n, p in net.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), n
        assert net.ca_out.weight.grad is not None and float(net.ca_out.weight.grad.abs().sum()) > 0


def _bench(net, b, reps):
    for _ in range(2):
        net.zero_grad(set_to_none=True); lg, v, *_ = net.forward_all(b); (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward()
    t = time.perf_counter()
    for _ in range(reps):
        net.zero_grad(set_to_none=True); lg, v, *_ = net.forward_all(b); (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward()
    return (time.perf_counter() - t) / reps


@pytest.mark.integration
@pytest.mark.perf
def test_overhead_benchmark(capsys):
    big = os.environ.get("STS2_CA_BENCH") == "1"
    d, layers, n_steps = (256, 6, 256) if big else (64, 2, 64)
    torch.set_num_threads(int(os.environ.get("STS2_CA_THREADS", "4")))
    obs = [varied_frame(4 + i % 8, i) for i in range(n_steps)]
    modes = [MODE_COMBAT] * n_steps
    b = batch_of(obs, modes)
    res = {}
    for name, kw in (("off", {}), ("on", {"cand_attn": True}), ("on_nocross", {"cand_attn": True, "cand_attn_cross": False})):
        torch.manual_seed(0)
        net = PolicyValueNet(ModelConfig(d=d, layers=layers, heads=4, ff_mult=4 if big else 2, **FULL, **kw)).train()
        res[name] = (_bench(net, b, 3 if big else 5), sum(p.numel() for p in net.parameters()))
    with capsys.disabled():
        print(f"\n[cand_attn bench] d={d} layers={layers} steps={n_steps} cands={b['cand_step'].shape[0]} width={b['width']} threads={torch.get_num_threads()}")
        for k, (t, n) in res.items():
            print(f"  {k:11s} fwd+bwd {t * 1000:8.1f} ms  ({t / res['off'][0]:.2f}x)  params {n:,} (+{n - res['off'][1]:,})")
    assert res["on"][0] > 0


# ================================================================ 8. 分桶（model.cand_attn_meta → 组批的 "ca_groups"）：与整批铺满逐位相近

def _np(t):
    return t.numpy() if torch.is_tensor(t) else np.asarray(t)


def with_ca(b):
    """给组好的（CPU 张量）批附上 cand_attn_meta 的分桶下标，与学习端组批线程相同（train.minibatches 的 cand_attn=True）。"""
    meta = M.cand_attn_meta(_np(b["core_idx"]), _np(b["core_mask"]), _np(b["cand_step"]), _np(b["cand_slot"]), int(b["width"]))
    out = dict(b)
    out["ca_groups"] = M.batch_to("ca_groups", meta["ca_groups"], lambda a: torch.from_numpy(np.ascontiguousarray(a)))
    return out


def synth_batch(specs, gaps=False, mult=False, seed=0, n_ctx=200):
    """直接造 _cand_attn 要的几项：specs 为每步的 (候选数, 核心记录数)。gaps：cand_slot 有空位（像动作去重留下的原下标）；
    mult：附上等价类大小 cand_mult。返回 (批, zc, ctx, cmac)。"""
    rng = np.random.default_rng(seed)
    B = len(specs)
    K = max([k for _, k in specs], default=0)
    core_idx = np.zeros((B, K), np.int64); core_mask = np.zeros((B, K), bool)
    cs, sl = [], []
    for i, (nc, nk) in enumerate(specs):
        core_idx[i, :nk] = rng.integers(0, n_ctx, nk); core_mask[i, :nk] = True
        slots = np.sort(rng.choice(max(3 * nc, 1), nc, replace=False)) if gaps else np.arange(nc)
        if gaps and nc:
            slots[0] = 0
        cs.append(np.full(nc, i, np.int64)); sl.append(slots.astype(np.int64))
    cs = np.concatenate(cs) if cs else np.zeros(0, np.int64); sl = np.concatenate(sl) if sl else np.zeros(0, np.int64)
    width = max(int(sl.max()) + 1 if len(sl) else 1, 1)
    b = {"core_idx": torch.from_numpy(core_idx), "core_mask": torch.from_numpy(core_mask), "cand_step": torch.from_numpy(cs),
         "cand_slot": torch.from_numpy(sl), "width": width,
         "cand_mult": torch.from_numpy(rng.integers(1, 4, len(cs)).astype(np.float32)) if mult else None}
    return b


def _ca_inputs(net, b, seed=0, n_ctx=200):
    g = torch.Generator().manual_seed(seed)
    C, d = b["cand_step"].shape[0], net.cfg.d
    zc = torch.randn(C, net.ca_in.in_features, generator=g)
    ctx = torch.randn(n_ctx, d, generator=g)
    cmac = torch.rand(C, generator=g) < 0.5
    w = torch.randn(C, generator=g)
    return zc, ctx, cmac, w


def _ca_fwd_bwd(net, b, zc, ctx, cmac, w, fn=None):
    """_cand_attn 的输出与（zc、ctx、ca_ 各参数）的梯度。"""
    net.zero_grad(set_to_none=True)
    zc = zc.clone().requires_grad_(True); ctx = ctx.clone().requires_grad_(True)
    r = (fn or net._cand_attn)(b, zc, ctx, cmac)
    (r * w).sum().backward()
    grads = {"zc": zc.grad, "ctx": ctx.grad}
    grads.update({n: p.grad for n, p in net.named_parameters() if n.startswith("ca_")})
    return r.detach(), grads


def _amax(t):
    return float(t.abs().max()) if t.numel() else 0.0


def _assert_parity(net, b, seed=0, tol=1e-5):
    zc, ctx, cmac, w = _ca_inputs(net, b, seed)
    r0, g0 = _ca_fwd_bwd(net, b, zc, ctx, cmac, w)
    bb = with_ca(b)
    r1, g1 = _ca_fwd_bwd(net, bb, zc, ctx, cmac, w)
    assert r0.shape == r1.shape and torch.isfinite(r1).all()
    assert _amax(r0 - r1) < tol
    for k, a in g0.items():
        c = g1[k]
        if a is None or c is None:
            assert (a is None or float(a.abs().sum()) == 0) and (c is None or float(c.abs().sum()) == 0), k
            continue
        assert torch.isfinite(c).all(), k
        assert _amax(a - c) < tol, (k, _amax(a - c))
    return bb


def ca_net(seed=0, **kw):
    net = make_net(seed=seed, randomize=True, cand_attn=True, **kw).train()
    randomize_zero(net, seed, only="ca_")
    return net


# 四个桶（(8, 16)、(16, 24)、(8, 80)、即时执行的尾桶）都有，且含 has_cand 为假（0 个候选）、has_core 为假（0 个核心记录）、
# 各桶的边界（(8, 16)、(16, 24)、(8, 80) 正好装满）、W > 64、K > 96 的步
SPECS_ALL = [(3, 5), (16, 24), (0, 7), (5, 0), (17, 10), (32, 32), (2, 30), (70, 12), (4, 100), (9, 9), (0, 0), (1, 1),
             (8, 16), (2, 20), (1, 65), (8, 80)]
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


@pytest.mark.integration
def test_catail_lazy_dynamo_and_pickle():
    """导入 model 不导入 torch._dynamo（采集、组批进程不付这 ≈ 1 秒）；建出 CaTail 后才装上即时执行的尾桶路径（另起进程检查）。
    CaTail 经 pickle 往返仍是 CaTail、内容不变（__reduce__ 走 __init__）。"""
    import pickle
    import subprocess
    code = textwrap.dedent("""
        import sys, numpy as np
        import sts2rl.model as M
        assert "torch._dynamo" not in sys.modules
        f0 = M.PolicyValueNet._ca_stack_eager
        cs = np.zeros(20, np.int64); sl = np.arange(20, dtype=np.int64)
        gs = M.cand_attn_meta(np.zeros((1, 2), np.int64), np.ones((1, 2), bool), cs, sl, 20)["ca_groups"]
        assert type(gs[-1]) is M.CaTail and gs[-1]["eager"]
        assert "torch._dynamo" in sys.modules and M.PolicyValueNet._ca_stack_eager is not f0
        f1 = M.PolicyValueNet._ca_stack_eager
        M.CaTail({"a": 1})
        assert M.PolicyValueNet._ca_stack_eager is f1         # 只装一次
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT / "python"), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
    t = M.CaTail({"c_idx": np.arange(3), "W": 20, "eager": True})
    u = pickle.loads(pickle.dumps(t))
    assert type(u) is M.CaTail and u["W"] == 20 and u["eager"] is True and np.array_equal(u["c_idx"], np.arange(3))
    assert set(u) == {"c_idx", "W", "eager"} and len(u) == 3


@pytest.mark.unit
def test_meta_empty():
    assert M.cand_attn_meta(np.zeros((0, 3), np.int64), np.zeros((0, 3), bool), np.zeros(0, np.int64), np.zeros(0, np.int64), 1) == {"ca_groups": []}
    # 有步、没有候选（全部 has_cand 为假）
    assert M.cand_attn_meta(np.zeros((3, 2), np.int64), np.ones((3, 2), bool), np.zeros(0, np.int64), np.zeros(0, np.int64), 1) == {"ca_groups": []}


@pytest.mark.integration
@pytest.mark.parametrize("cross", [True, False])
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("mult", [False, True])
def test_bucket_parity_all_buckets(cross, gaps, mult):
    """四个桶（含即时执行的尾桶）+ 各种边界步：分桶与整批铺满的输出、梯度（zc、ctx、ca_ 各参数）在 fp32 下相差 < 1e-5。"""
    net = ca_net(seed=11, cand_attn_cross=cross)
    b = synth_batch(SPECS_ALL, gaps=gaps, mult=mult, seed=3)
    bb = _assert_parity(net, b, seed=5)
    assert [(g["W"], g["K"], g["eager"]) for g in bb["ca_groups"]] == LAYOUT_ALL


@pytest.mark.integration
@pytest.mark.parametrize("specs", [
    [(3, 4), (5, 0), (1, 1)],                       # 只有第 0 桶 (8, 16)
    [(12, 20), (14, 3), (3, 24)],                   # 只有第 1 桶 (16, 24)
    [(2, 70), (7, 25), (1, 80)],                    # 只有地图桶 (8, 80)
    [(90, 4), (2, 130)],                            # 只有尾桶（W > 64、K > 96）
    [(30, 0), (25, 0)],                             # 只有尾桶、都没有核心记录（K = 1）
    [(4, 4), (0, 3), (0, 0)],                       # 有没有候选的步
    [(0, 3), (0, 0)],                               # 一个候选都没有
])
@pytest.mark.parametrize("mult", [False, True])
def test_bucket_parity_single_bucket_and_edges(specs, mult):
    net = ca_net(seed=12)
    b = synth_batch(specs, gaps=True, mult=mult, seed=4)
    bb = _assert_parity(net, b, seed=6)
    n_steps = sum(1 for nc, _ in specs if nc)
    assert (len(bb["ca_groups"]) == 1) if n_steps else (bb["ca_groups"] == [])


@pytest.mark.integration
@pytest.mark.parametrize("mult", [False, True])
def test_bucket_parity_general_layout(mult):
    """组批以外的布局（核心记录不在前缀、候选行不按步排序）走 cand_attn_meta 的一般路径，结果同样一致。"""
    net = ca_net(seed=18)
    b = synth_batch(SPECS_ALL, gaps=True, mult=mult, seed=8)
    g = torch.Generator().manual_seed(0)
    b = dict(b)
    b["core_idx"], b["core_mask"] = b["core_idx"].flip(1), b["core_mask"].flip(1)        # 核心记录挪到后缀
    perm = torch.randperm(b["cand_step"].shape[0], generator=g)
    b["cand_step"], b["cand_slot"] = b["cand_step"][perm], b["cand_slot"][perm]
    if mult:
        b["cand_mult"] = b["cand_mult"][perm]
    assert not bool((b["cand_step"][1:] >= b["cand_step"][:-1]).all())
    bb = _assert_parity(net, b, seed=9)
    assert [(g["W"], g["K"], g["eager"]) for g in bb["ca_groups"]] == LAYOUT_ALL


@pytest.mark.integration
def test_bucket_parity_empty_batch():
    net = ca_net(seed=13)
    b = synth_batch([])
    zc, ctx, cmac, _ = _ca_inputs(net, b)
    r = net._cand_attn(with_ca(b), zc, ctx, cmac)
    assert r.shape == (0,)


@pytest.mark.integration
@pytest.mark.parametrize("dedup", ["off", "all"])
@pytest.mark.parametrize("no_mult", [False, True])
def test_bucket_parity_forward_all(dedup, no_mult):
    """整个网络（真实组批，含去重的 cand_mult 与有空位的 cand_slot）：forward_all 的对数几率、价值与全部参数的梯度一致。"""
    net = ca_net(seed=14, **FULL)
    obs, modes = mixed_obs()
    obs = obs + [deck_only_frame(), no_cand_frame(), strikes_frame(4, 4), varied_frame(20, 3), varied_frame(40, 4)]
    modes = np.concatenate([modes, [MODE_COMBAT, MODE_RUN, MODE_COMBAT, MODE_COMBAT, MODE_RUN]])
    b = batch_of(obs, modes, dedup)
    if dedup == "all":
        assert b["cand_mult"] is not None and float(b["cand_mult"].max()) > 1
    if no_mult:
        b = dict(b); b["cand_mult"] = None
    bb = with_ca(b)
    assert len(bb["ca_groups"]) >= 2

    def fb(batch):
        net.zero_grad(set_to_none=True)
        lg, v, phi, ex = net.forward_all(batch)
        (-(torch.log_softmax(lg, -1) * torch.isfinite(lg)).nan_to_num(0.0).sum() + v.pow(2).sum()).backward()
        return lg.detach(), v.detach(), {n: (p.grad.clone() if p.grad is not None else None) for n, p in net.named_parameters()}

    l0, v0, g0 = fb(b)
    l1, v1, g1 = fb(bb)
    assert maxdiff(l0, l1) < 1e-5 and float((v0 - v1).abs().max()) < 1e-5
    for n, a in g0.items():
        c = g1[n]
        if a is None:
            assert c is None or float(c.abs().sum()) == 0, n
            continue
        assert float((a - c).abs().max()) < 1e-5, (n, float((a - c).abs().max()))
    assert float(g1["ca_out.weight"].abs().sum()) > 0


@pytest.mark.integration
def test_bucket_bf16_autocast_close():
    """bf16 自动混合精度下分桶的输出类型与不分桶相同（ca_norm 之后拼回的 f 不被降成半精度）。"""
    net = ca_net(seed=15).eval()
    b = synth_batch(SPECS_ALL, gaps=True, mult=True, seed=7)
    zc, ctx, cmac, _ = _ca_inputs(net, b)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        r0 = net._cand_attn(b, zc, ctx, cmac)
        r1 = net._cand_attn(with_ca(b), zc, ctx, cmac)
    assert r0.dtype == r1.dtype
    assert float((r0.float() - r1.float()).abs().max()) < 5e-2


@pytest.mark.integration
def test_minibatches_attach_ca_groups():
    """train.minibatches(cand_attn=True)：组批线程附上 ca_groups（张量、整数原样），与直接算的相同；关时没有这一项。"""
    obs, modes = mixed_obs()
    data = Ragged.from_obs(obs * 3, np.tile(modes, 3))
    perm = np.arange(len(data))
    dev = torch.device("cpu")
    on = [b for _, b in T.minibatches(data, perm, 8, dev, packed=True, cand_attn=True)]
    off = [b for _, b in T.minibatches(data, perm, 8, dev, packed=True)]
    assert all("ca_groups" not in b for b in off)
    for b in on:
        ref = with_ca(b)["ca_groups"]
        assert len(b["ca_groups"]) == len(ref) >= 1
        for g, r in zip(b["ca_groups"], ref):
            assert set(g) == {"c_idx", "flat", "core_idx", "core_mask", "B", "W", "K", "eager"}
            assert type(g["eager"]) is bool        # Python bool 原样穿过 batch_to（不变成张量）
            assert type(g) is (M.CaTail if g["eager"] else dict)        # 尾桶的容器类型穿过 batch_to
            for k in g:
                assert (torch.equal(g[k], r[k]) if torch.is_tensor(g[k]) else g[k] == r[k] and isinstance(g[k], int)), k
        assert len(list(M.batch_tensors(b["ca_groups"]))) == 4 * len(b["ca_groups"])
        # search_kl 的第二跳（锁页内存里的张量 → 显卡）：kind=torch.Tensor 时 ca_groups 里的张量同样换过去、整数原样
        moved = {k: M.batch_to(k, v, lambda t: t.clone(), torch.Tensor) for k, v in b.items()}
        for g, h in zip(b["ca_groups"], moved["ca_groups"]):
            assert type(h) is type(g)
            for k in g:
                assert (h[k] is not g[k] and torch.equal(h[k], g[k])) if torch.is_tensor(g[k]) else h[k] == g[k], k


def run7b_like(B, seed=0):
    """仿 run7b 实测（batch_dump.pkl，action_dedup=all）的每步 (n_cand, n_core)：n_cand p50 5 / p90 10 / p99 16、最大 194，
    n_core p50 10 / p95 16、地图步（n_cand 1–2、n_core ≈ 60–80）≈ 3.4%，尾部（n_cand 17–40，偶有 194）≈ 0.8%。"""
    rng = np.random.default_rng(seed)
    u = rng.random(B)
    nc = np.clip(rng.poisson(4.6, B) + 1, 1, 8); nk = np.clip(rng.normal(10, 3, B).round(), 0, 16).astype(np.int64)
    m1 = u < 0.163                                    # (16, 24)：候选 9–16 或核心记录 17–24
    nc[m1] = rng.integers(6, 17, m1.sum()); nk[m1] = rng.integers(10, 25, m1.sum())
    m2 = (u >= 0.163) & (u < 0.197)                   # 地图步
    nc[m2] = rng.integers(1, 3, m2.sum()); nk[m2] = rng.integers(60, 81, m2.sum())
    m3 = (u >= 0.197) & (u < 0.205)                   # 尾部
    nc[m3] = rng.integers(17, 41, m3.sum()); nk[m3] = rng.integers(8, 31, m3.sum())
    nc[np.flatnonzero(m3)[:1]] = 194
    nc[rng.random(B) < 0.01] = 0                      # 已结束的对局
    return nc.astype(np.int64), nk.astype(np.int64)


def _meta_inputs(nc, nk, seed=0):
    rng = np.random.default_rng(seed)
    B, K = len(nc), max(int(nk.max()), 1)
    core_mask = np.arange(K)[None] < nk[:, None]; core_idx = np.where(core_mask, rng.integers(0, 10 ** 5, (B, K)), 0)
    cs = np.repeat(np.arange(B), nc); sl = np.concatenate([np.arange(n) for n in nc])
    return core_idx, core_mask, cs, sl, max(int(nc.max()), 1)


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


@pytest.mark.integration
@pytest.mark.perf
def test_meta_cost():
    """组批线程里的开销：仿 run7b 分布的 4096 步一次 < 0.8 ms 为目标（打印实测）；断言放宽到 5 ms，只防退化成逐步 Python 循环。"""
    nc, nk = run7b_like(4096, seed=1)
    args = _meta_inputs(nc, nk, seed=1)
    M.cand_attn_meta(*args)
    ts = []
    for _ in range(30):
        t = time.perf_counter()
        M.cand_attn_meta(*args)
        ts.append(time.perf_counter() - t)
    dt = float(np.median(ts))
    print(f"\n[cand_attn_meta] B={len(nc)} C={len(args[2])} median {dt * 1e3:.3f} ms")
    assert dt < 5e-3


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("STS2_CA_SKIP_COMPILE") == "1", reason="STS2_CA_SKIP_COMPILE=1")
def test_compile_dynamic_bucketed_direct():
    """torch.compile(dynamic=True) 下分桶的 _cand_attn：前向与反向（zc、ctx、ca_ 各参数的梯度）与即时执行一致、有限。"""
    torch._dynamo.reset()
    net = ca_net(seed=16)
    fn = torch.compile(net._cand_attn, dynamic=True)
    for seed, specs in enumerate([SPECS_ALL, SPECS_ALL[::-1] + [(40, 3)], [(3, 4), (60, 2), (20, 20)]]):
        b = with_ca(synth_batch(specs, gaps=True, mult=seed != 1, seed=seed))
        zc, ctx, cmac, w = _ca_inputs(net, b, seed)
        r0, g0 = _ca_fwd_bwd(net, b, zc, ctx, cmac, w)
        r1, g1 = _ca_fwd_bwd(net, b, zc, ctx, cmac, w, fn=fn)
        assert torch.isfinite(r1).all() and float((r0 - r1).abs().max()) < 1e-4
        for k, a in g0.items():
            c = g1[k]
            if a is None:
                continue
            assert c is not None and torch.isfinite(c).all(), k
            assert float((a - c).abs().max()) < 1e-4, (k, float((a - c).abs().max()))


TAIL_SHAPES = [(20, 12), (48, 80), (112, 20), (160, 80), (194, 15), (208, 80)]      # 尾桶 (W, K)：每批都不同
# 再加几种更刁的：尾桶只有 1 步 / 多步交替（0/1 特化）、K = 1（尾桶的步都没有核心记录）、K = 16 与固定桶的 16 相同（duck sizing）
TAIL_EXTRA = [[(24, 0)], [(17, 16)], [(30, 3), (19, 9), (40, 1)], [(64, 24)]]


def _tail_batch(i, tail_specs, seed=0):
    """三个固定桶各 ≥ 2 步（避开动态形状对 0/1 的特化）+ 没有候选的步 + 给定的尾桶步。"""
    rng = np.random.default_rng(100 + i + 1000 * seed)
    specs = [(int(rng.integers(1, 9)), int(rng.integers(0, 17))) for _ in range(5 + i % 3)]
    specs += [(int(rng.integers(9, 17)), int(rng.integers(0, 25))) for _ in range(3)]
    specs += [(int(rng.integers(1, 3)), int(rng.integers(60, 81))) for _ in range(2 + i % 2)]
    specs += [(0, 4)] + list(tail_specs)
    return with_ca(synth_batch(specs, gaps=True, mult=True, seed=200 + i + 1000 * seed))


def _fixed_sizes_distinct(b, n_ctx=200, d=32):
    """固定桶的动态尺寸（各桶步数 B、候选行数）与整批候选行数 C 两两不同、也不等于常数维度：
    torch.compile 的 duck sizing 会把热身时恰好相等的尺寸绑成同一个符号，下一批不再相等就重新编译一次（之后的通用图不再有这条守卫）。
    这与尾桶无关（改动前的固定桶同样如此），热身批避开这种巧合，才能干净地检验"尾桶形状不触发重新编译"。"""
    gs = [g for g in b["ca_groups"] if not g["eager"]]
    sizes = [g["B"] for g in gs] + [int(g["c_idx"].shape[0]) for g in gs] + [int(b["cand_step"].shape[0])]
    consts = {1, n_ctx, d} | {w for w, _ in M.CA_BUCKETS} | {k for _, k in M.CA_BUCKETS}
    return len(set(sizes)) == len(sizes) and not (set(sizes) & consts)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("STS2_CA_SKIP_COMPILE") == "1", reason="STS2_CA_SKIP_COMPILE=1")
def test_compile_tail_shapes_no_recompile():
    """尾桶（eager=True，CaTail）走 _ca_stack_eager（torch.compiler.disable）：热身一批后，6 批各不相同的尾桶 (W, K)
    （含 n_cand = 194、K = 80）再加 TAIL_EXTRA（尾桶步数 1 / 2 / 3 交替、K = 1、K = 16 与固定桶同值）不触发任何重新编译
    （Inductor 编译次数不变），前向、反向与即时执行一致（< 1e-5）、有限。"""
    from torch._dynamo.testing import CompileCounterWithBackend
    torch._dynamo.reset()
    net = ca_net(seed=19)
    cnt = CompileCounterWithBackend("inductor")
    fn = torch.compile(net._cand_attn, dynamic=True, backend=cnt)
    seen = []
    for i, tail in enumerate([[(30, 5)]] + [[s] if j % 2 else [s, (17, 3)] for j, s in enumerate(TAIL_SHAPES)] + TAIL_EXTRA):
        b = _tail_batch(i, tail)
        if i == 0:      # 热身批：固定桶的尺寸两两不同（见 _fixed_sizes_distinct），编出的是通用图
            b = next(bb for bb in (_tail_batch(0, tail, seed) for seed in range(50)) if _fixed_sizes_distinct(bb))
        gs = b["ca_groups"]
        assert [(g["W"], g["K"]) for g in gs[:3]] == list(M.CA_BUCKETS) and gs[-1]["eager"] and isinstance(gs[-1], M.CaTail)
        assert gs[-1]["B"] == len(tail)
        zc, ctx, cmac, w = _ca_inputs(net, b, i)
        r0, g0 = _ca_fwd_bwd(net, b, zc, ctx, cmac, w)
        r1, g1 = _ca_fwd_bwd(net, b, zc, ctx, cmac, w, fn=fn)
        assert torch.isfinite(r1).all() and float((r0 - r1).abs().max()) < 1e-5
        for k, a in g0.items():
            if a is None:
                continue
            assert g1[k] is not None and torch.isfinite(g1[k]).all(), k
            assert float((a - g1[k]).abs().max()) < 1e-5, (k, float((a - g1[k]).abs().max()))
        if i == 0:
            warm = cnt.frame_count
            assert warm >= 1
        else:
            seen.append((gs[-1]["W"], gs[-1]["K"]))
        assert cnt.frame_count == (warm if i else cnt.frame_count), (i, gs[-1]["W"], gs[-1]["K"], cnt.frame_count, warm)
    assert seen == TAIL_SHAPES + [(24, 1), (17, 16), (40, 9), (64, 24)]


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("STS2_CA_SKIP_COMPILE") == "1", reason="STS2_CA_SKIP_COMPILE=1")
def test_compile_forward_all_tail_shapes_no_recompile():
    """学习端的用法（torch.compile(net.forward_all, dynamic=True)、真实组批、去重）：尾桶的形状每批都变，热身两批后编译次数不变。
    热身两批：第二批起才稳定是改动前就有的（_split_v* 按 grad_mode 再编一次，与候选注意力无关）。"""
    from torch._dynamo.testing import CompileCounterWithBackend
    torch._dynamo.reset()
    net = ca_net(seed=20, **FULL)
    cnt = CompileCounterWithBackend("inductor")
    fwd = torch.compile(net.forward_all, dynamic=True, backend=cnt)
    counts = []
    for i, tn in enumerate([25, 33, 19, 47, 111, 60, 193, 70]):
        obs = [varied_frame(3 + j % 4, j) for j in range(4)] + [varied_frame(10 + j, 10 + j) for j in range(2)]
        obs += [select_frame(), no_cand_frame(), varied_frame(tn, 100 + i)]
        b = with_ca(batch_of(obs, [MODE_COMBAT] * 6 + [MODE_RUN, MODE_COMBAT, MODE_COMBAT], "all"))
        assert b["ca_groups"][-1]["eager"] and b["ca_groups"][-1]["W"] == tn + 1

        def fb(f):
            net.zero_grad(set_to_none=True)
            lg, v, phi, ex = f(b)
            (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward()
            return lg.detach(), v.detach(), {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

        le, ve, ge = fb(net.forward_all)
        lc, vc, gc = fb(fwd)
        assert maxdiff(lc, le) < 1e-4 and float((vc - ve).abs().max()) < 1e-4
        for n in gc:
            assert torch.isfinite(gc[n]).all(), n
            assert float((gc[n] - ge.get(n, torch.zeros_like(gc[n]))).abs().max()) < 1e-4, n
        counts.append(cnt.frame_count)
    assert len(set(counts[1:])) == 1, counts


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("STS2_CA_SKIP_COMPILE") == "1", reason="STS2_CA_SKIP_COMPILE=1")
@pytest.mark.parametrize("dedup", ["off", "all"])
def test_compile_dynamic_bucketed_forward_all(dedup):
    """学习端的用法：torch.compile(net.forward_all, dynamic=True) 吃带 ca_groups 的批，前向、反向与即时执行一致。"""
    torch._dynamo.reset()
    net = ca_net(seed=17, **FULL)
    fwd = torch.compile(net.forward_all, dynamic=True)
    for obs, modes in _shape_batches():
        b = with_ca(batch_of(obs, modes, dedup))

        def fb(f):
            net.zero_grad(set_to_none=True)
            lg, v, phi, ex = f(b)
            (-(torch.log_softmax(lg, -1)[:, 0]).sum() + v.pow(2).sum()).backward()
            return lg.detach(), v.detach(), {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

        le, ve, ge = fb(net.forward_all)
        lc, vc, gc = fb(fwd)
        assert maxdiff(lc, le) < 1e-4 and float((vc - ve).abs().max()) < 1e-4
        # 编译后的反向会给损失没用到的参数（phi_mlp、fh_pred 等）填全 0 的梯度，即时执行留 None：没有的按 0 比
        for n in set(gc) | set(ge):
            p = dict(net.named_parameters())[n]
            x, y = gc.get(n, torch.zeros_like(p)), ge.get(n, torch.zeros_like(p))
            assert torch.isfinite(x).all(), n
            assert float((x - y).abs().max()) < 1e-4, (n, float((x - y).abs().max()))
        assert float(gc["ca_out.weight"].abs().sum()) > 0
