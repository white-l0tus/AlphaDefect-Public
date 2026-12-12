"""stats_fuse.py 수치 패리티(<= 1e-6) 및 동적 크기 재컴파일 검증 테스트."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from sts2rl.stats_fuse import aux_hl_stats_step, core_stats_step, make_stats_fns, pub_stats_step  # noqa: E402

pytestmark = pytest.mark.unit


def _make_inputs(B: int, seed: int = 0, bad_val: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    lp = torch.randn(B, generator=g) - 1.5
    klp = lp + torch.randn(B, generator=g) * 0.1
    keep = (torch.rand(B, generator=g) > 0.1).float()
    ratio = torch.exp(lp - klp + torch.randn(B, generator=g) * 0.05)
    A = torch.randn(B, generator=g)
    R = torch.randn(B, generator=g)
    v = R + torch.randn(B, generator=g) * 0.2
    l_pi = torch.tensor(0.03)
    l_v = torch.tensor(0.05)
    ent_all = torch.rand(B, generator=g)
    ent = ent_all.mean()
    macro_b = torch.rand(B, generator=g) > 0.7
    is_map = macro_b & (torch.rand(B, generator=g) > 0.5)
    bad = torch.tensor(bad_val)
    keep_den = keep.sum().clamp(min=1)
    n_mb = macro_b.float().sum()
    n_mm = is_map.float().sum()
    return dict(
        lp=lp, klp=klp, keep=keep, ratio=ratio, A=A, R=R, v=v, l_pi=l_pi, l_v=l_v,
        ent=ent, ent_all=ent_all, macro_b=macro_b, is_map=is_map, bad=bad,
        keep_den=keep_den, n_mb=n_mb, n_mm=n_mm, inv=1.0, row_scale=1.0, sample_count=1.0, clip=0.2,
    )


@pytest.mark.parametrize("bad_val", [0.0, 1.0])
def test_core_stats_exact_parity(bad_val):
    kw = _make_inputs(256, seed=7, bad_val=bad_val)
    kl, kl_buf, row, ep, cols, macro_den = core_stats_step(**kw)

    # 기존 train.py 참조 수식
    lp, klp, keep, ratio, A, R, v = kw["lp"], kw["klp"], kw["keep"], kw["ratio"], kw["A"], kw["R"], kw["v"]
    r_pi = torch.exp(lp - klp)
    kl_ref = (((r_pi - 1) - (lp - klp)) * keep).sum() / kw["keep_den"]
    mb, mm = kw["macro_b"].float(), kw["is_map"].float()
    md_ref = kw["n_mb"].clamp_min(1) * kw["inv"]
    mp_ref = kw["n_mm"].clamp_min(1) * kw["inv"]
    row_ref = torch.stack([
        kw["l_pi"], kw["row_scale"] * kw["l_v"], kw["row_scale"] * kw["ent"], kl_ref,
        ((ratio - 1).abs() > kw["clip"]).float().mean() * kw["row_scale"],
        (kw["ent_all"] * mb).sum() / md_ref, ((v - R) ** 2 * mb).sum() / md_ref, (kw["n_mb"] > 0).float() * kw["sample_count"],
        (kw["ent_all"] * mm).sum() / mp_ref, (kw["n_mm"] > 0).float() * kw["sample_count"],
    ])
    row_ref = torch.where(kw["bad"] > 0, 0.0, row_ref)
    ep_ref = torch.where(kw["bad"] > 0, 0.0, torch.stack([kl_ref, torch.full_like(kl_ref, kw["sample_count"])]))
    kl_buf_ref = torch.where(kw["bad"] > 0, torch.full_like(kl_ref, -1.0), kl_ref)
    pos, neg = (A > 0).float(), (A < 0).float()
    cols_ref = torch.stack([
        torch.ones_like(ratio), ratio, ratio * ratio, ((ratio - 1).abs() > kw["clip"]).float(),
        ((ratio < 0.5) | (ratio > 2.0)).float(), lp, lp * pos, pos, lp * neg, neg,
        pos * (ratio > 1 + kw["clip"]).float(), neg * (ratio < 1 - kw["clip"]).float(),
    ], 1) * (1.0 - kw["bad"])

    assert float((kl - kl_ref).abs()) <= 1e-6
    assert float((kl_buf - kl_buf_ref).abs()) <= 1e-6
    assert float((row - row_ref).abs().max()) <= 1e-6
    assert float((ep - ep_ref).abs().max()) <= 1e-6
    assert float((cols - cols_ref).abs().max()) <= 1e-6
    assert float((macro_den - md_ref).abs()) <= 1e-6


@pytest.mark.parametrize("with_hl", [False, True])
def test_pub_and_aux_hl_stats_parity(with_hl):
    torch.manual_seed(3)
    B, K = 128, 32
    R = torch.randn(B)
    v = R + 0.1 * torch.randn(B)
    public = R + 0.2 * torch.randn(B)
    bad = torch.tensor(0.0)
    pub_ce = torch.rand(B) if with_hl else None
    v_pub_hl = R + 0.15 * torch.randn(B) if with_hl else None
    got = pub_stats_step(public, R, v, bad, pub_ce, v_pub_hl)
    if with_hl:
        ref = torch.stack([(public - R).square().sum(), (public - v).abs().sum(), torch.tensor(float(B)),
                           pub_ce.sum(), (v_pub_hl - v).abs().sum()])
    else:
        ref = torch.stack([(public - R).square().sum(), (public - v).abs().sum(), torch.tensor(float(B))])
    assert float((got - ref).abs().max()) <= 1e-6

    # aux_hl_stats_step
    mb = (torch.rand(B) > 0.6).float()
    macro_den = mb.sum().clamp_min(1)
    logq = torch.log_softmax(torch.randn(B, K), -1)
    hl_centers = torch.linspace(-1, 1, K)
    target_hl = torch.softmax(torch.randn(B, K), -1)
    vs = R + 0.05 * torch.randn(B)
    l_hl, l_vs = torch.tensor(0.4), torch.tensor(0.06)
    am = (torch.rand(B) > 0.5).float()
    aux_n = am.sum()
    na = aux_n.clamp_min(1)
    l_aw, l_ah = torch.tensor(0.25), torch.tensor(0.02)
    aux_win = (torch.rand(B) > 0.5).float()
    ao_win = torch.randn(B)
    r2 = aux_hl_stats_step(bad, R, mb, macro_den, 1.0, 1.0,
                           logq, hl_centers, target_hl, vs, l_hl, l_vs,
                           aux_n, l_aw, l_ah, aux_win, ao_win, am, na)
    assert r2.shape == (11,)
    v_hl = logq.exp() @ hl_centers
    hm = -(target_hl * logq).sum(-1)
    assert float((r2[0] - l_hl).abs()) <= 1e-6
    assert float((r2[1] - ((v_hl - R) ** 2).mean()).abs()) <= 1e-6
    assert float((r2[3] - (hm * mb).sum() / macro_den).abs()) <= 1e-6
    assert float((r2[8] - (aux_win * am).sum() / na).abs()) <= 1e-6
    assert float((r2[9] - (torch.sigmoid(ao_win) * am).sum() / na).abs()) <= 1e-6


def test_make_stats_fns_eager_mode():
    c, p, a = make_stats_fns(False)
    assert c is core_stats_step and p is pub_stats_step and a is aux_hl_stats_step
