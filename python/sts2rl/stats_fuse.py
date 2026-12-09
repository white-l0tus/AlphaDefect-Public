"""PPO 미니배치 통계 누적(with torch.no_grad())의 퓨전 헬퍼.

기존 train.py의 약 40~50개 eager 소형 커널(특히 r2[0..10] 개별 인덱스 대입과 12열 diag stack)을
단일 컴파일 그래프로 합쳐 CPU 디스패치 오버헤드를 제거한다.
학습 손실·기울기·옵티마이저 스텝과 완전히 독립이며, learner_compile=False일 때는 eager로 동작한다.
"""
from __future__ import annotations

import torch


def core_stats_step(
    lp: torch.Tensor,
    klp: torch.Tensor,
    keep: torch.Tensor,
    ratio: torch.Tensor,
    A: torch.Tensor,
    R: torch.Tensor,
    v: torch.Tensor,
    l_pi: torch.Tensor,
    l_v: torch.Tensor,
    ent: torch.Tensor,
    ent_all: torch.Tensor,
    macro_b: torch.Tensor,
    is_map: torch.Tensor,
    bad: torch.Tensor,
    keep_den: torch.Tensor,
    n_mb: torch.Tensor,
    n_mm: torch.Tensor,
    inv: float,
    row_scale: float,
    sample_count: float,
    clip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(kl, kl_buf_val, row_masked, ep_masked, cols_masked, mb, mm) -> 반환: (kl, kl_buf_val, row_masked, ep_masked, cols_masked, macro_den)."""
    ok = 1.0 - bad
    diff = lp - klp
    r_pi = torch.exp(diff)
    kl = (((r_pi - 1.0) - diff) * keep).sum() / keep_den
    mb = macro_b.float()
    mm = is_map.float()
    macro_den = n_mb.clamp_min(1) * inv
    map_den = n_mm.clamp_min(1) * inv
    clipped = ((ratio - 1.0).abs() > clip).float()
    row = torch.stack([
        l_pi,
        row_scale * l_v,
        row_scale * ent,
        kl,
        clipped.mean() * row_scale,
        (ent_all * mb).sum() / macro_den,
        ((v - R).square() * mb).sum() / macro_den,
        (n_mb > 0).float() * sample_count,
        (ent_all * mm).sum() / map_den,
        (n_mm > 0).float() * sample_count,
    ])
    row_masked = torch.where(bad > 0, 0.0, row)
    ep_masked = torch.where(bad > 0, 0.0, torch.stack([kl, torch.full_like(kl, sample_count)]))
    kl_buf_val = torch.where(bad > 0, torch.full_like(kl, -1.0), kl)
    pos = (A > 0).float()
    neg = (A < 0).float()
    cols = torch.stack([
        torch.ones_like(ratio),
        ratio,
        ratio * ratio,
        clipped,
        ((ratio < 0.5) | (ratio > 2.0)).float(),
        lp,
        lp * pos,
        pos,
        lp * neg,
        neg,
        pos * (ratio > 1.0 + clip).float(),
        neg * (ratio < 1.0 - clip).float(),
    ], 1) * ok
    return kl, kl_buf_val, row_masked, ep_masked, cols, macro_den


def pub_stats_step(
    public: torch.Tensor,
    R: torch.Tensor,
    v: torch.Tensor,
    bad: torch.Tensor,
    pub_ce: torch.Tensor | None = None,
    v_pub_hl: torch.Tensor | None = None,
    w: torch.Tensor | None = None,
) -> torch.Tensor:
    """공개 가치 헤드 통계 합산 벡터(길이 3 또는 5), bad > 0이면 0. w(제안 5 K 암 ipw)가 있으면 끝에 가중 합 두 칸(Σw·(public − R)², Σw)을 덧붙인다."""
    n_el = torch.full((), float(public.numel()), dtype=public.dtype, device=public.device)
    if v_pub_hl is not None and pub_ce is not None:
        sums = torch.stack((
            (public - R).square().sum(),
            (public - v).abs().sum(),
            n_el,
            pub_ce.sum(),
            (v_pub_hl - v).abs().sum(),
        ))
    else:
        sums = torch.stack((
            (public - R).square().sum(),
            (public - v).abs().sum(),
            n_el,
        ))
    if w is not None:
        sums = torch.cat((sums, torch.stack(((w * (public - R).square()).sum(), w.sum()))))
    return torch.where(bad > 0, 0.0, sums)


def aux_hl_stats_step(
    bad: torch.Tensor,
    R: torch.Tensor,
    mb: torch.Tensor,
    macro_den: torch.Tensor,
    row_scale: float,
    sample_count: float,
    logq: torch.Tensor | None = None,
    hl_centers: torch.Tensor | None = None,
    target_hl: torch.Tensor | None = None,
    vs: torch.Tensor | None = None,
    l_hl: torch.Tensor | None = None,
    l_vs: torch.Tensor | None = None,
    aux_n: torch.Tensor | None = None,
    l_aw: torch.Tensor | None = None,
    l_ah: torch.Tensor | None = None,
    aux_win: torch.Tensor | None = None,
    ao_win: torch.Tensor | None = None,
    am: torch.Tensor | None = None,
    na: torch.Tensor | None = None,
) -> torch.Tensor:
    """value_hl / combat_aux 11원소 통계 벡터(인덱스 개별 대입 없이 단일 stack), bad > 0이면 0."""
    z = torch.zeros((), device=R.device, dtype=torch.float32)
    if logq is not None and hl_centers is not None and target_hl is not None and vs is not None and l_hl is not None and l_vs is not None:
        v_hl = logq.exp() @ hl_centers
        hm = -(target_hl * logq).sum(-1)
        r0 = row_scale * l_hl
        r1 = row_scale * (v_hl - R).square().mean()
        r2 = row_scale * l_vs
        r3 = (hm * mb).sum() / macro_den
        r4 = ((v_hl - R).square() * mb).sum() / macro_den
        r5 = ((vs - R).square() * mb).sum() / macro_den
    else:
        r0 = r1 = r2 = r3 = r4 = r5 = z
    if aux_n is not None and l_aw is not None and l_ah is not None and aux_win is not None and ao_win is not None and am is not None and na is not None:
        has = (aux_n > 0).float()
        r6 = l_aw * has
        r7 = l_ah * has
        r8 = (aux_win * am).sum() / na * has
        r9 = (torch.sigmoid(ao_win) * am).sum() / na * has
        r10 = has * sample_count
    else:
        r6 = r7 = r8 = r9 = r10 = z
    return torch.where(bad > 0, 0.0, torch.stack([r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10]))


def make_stats_fns(compile_enabled: bool):
    """learner_compile=True일 때 dynamic=True로 컴파일된 (core, pub, aux_hl) 반환."""
    if not compile_enabled:
        return core_stats_step, pub_stats_step, aux_hl_stats_step
    return (
        torch.compile(core_stats_step, mode="default", dynamic=True),
        torch.compile(pub_stats_step, mode="default", dynamic=True),
        torch.compile(aux_hl_stats_step, mode="default", dynamic=True),
    )
