"""unified_cand 공용 테스트 도구."""
from __future__ import annotations

import numpy as np
import torch

from sts2rl import model as M  # noqa: E402
from sts2rl.features import deck_view  # noqa: E402
from tests.support.frames import select_frame, strikes_frame  # noqa: E402
from tests.support.models import (MODE_COMBAT, MODE_RUN, _np, deck_only_frame, make_net,  # noqa: E402
                            no_cand_frame, one_cand_frame, randomize_zero, varied_frame, with_ca)

UC = dict(unified_cand=True)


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


# ================================================================ 9. run8_v2 剖析第 2 / 3 优先级（2026-12-03）：pk_* 按需、cross=False 的候选桶、
#                                                                    单组快路径（_attend_single_uc）、不分桶候选头的宽度压缩（_ca_dense）

from tests.support.models import _amax, synth_batch  # noqa: E402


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
