"""cand_attn 공용 테스트 도구."""
from __future__ import annotations

import contextlib
import inspect
import textwrap

import numpy as np
import torch


from sts2env.protocol import DecisionKind, Obs, TokenKind, Zone, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_PRIV  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from tests.support.frames import END, card, make_obs, play, select_frame, strikes_frame  # noqa: F401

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


# 四个桶（(8, 16)、(16, 24)、(8, 80)、即时执行的尾桶）都有，且含 has_cand 为假（0 个候选）、has_core 为假（0 个核心记录）、
# 各桶的边界（(8, 16)、(16, 24)、(8, 80) 正好装满）、W > 64、K > 96 的步
SPECS_ALL = [(3, 5), (16, 24), (0, 7), (5, 0), (17, 10), (32, 32), (2, 30), (70, 12), (4, 100), (9, 9), (0, 0), (1, 1),
             (8, 16), (2, 20), (1, 65), (8, 80)]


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
