"""PPO 미니배치 도우미: HL-Gauss 타깃, 후보 행 색인, 미래 판독 표준편차. train.py 에서 옮긴 함수(본문 불변)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import decode_hp_dist


def hl_consts(edges: torch.Tensor) -> tuple[float, float, float]:
    """hl_target 要的三个主机常数 (下端, 上端, 桶宽)。edges 是建网时定好、训练中不变的缓冲（model.hl_edges）：
    学习端开训前读一次（只在这里等一次显卡），之后每小批把它们传给 hl_target，不再每次 float(edges[…]) 同步（L1-a，2026-12-07）。"""
    e = edges.detach().cpu()
    return float(e[0]), float(e[-1]), float(e[1] - e[0])


def hl_target(r: torch.Tensor, edges: torch.Tensor, sigma: float, consts: tuple[float, float, float] | None = None) -> torch.Tensor:
    """HL-Gauss 软标签（决策记录 261）：以回报为中心、标准差 sigma × 桶宽的正态分布落在各桶里的概率，范围外的回报先截到两端，再按桶内总概率归一。
    consts：hl_consts(edges) 的结果（主机上的 Python 数）；不给时照原来从 edges 现读（等显卡），数值完全相同。"""
    lo, hi, width = consts if consts is not None else (float(edges[0]), float(edges[-1]), float(edges[1] - edges[0]))
    s = sigma * width * 2 ** 0.5
    cdf = torch.special.erf((edges[None, :] - r.clamp(lo, hi)[:, None]) / s)
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / p.sum(-1, keepdim=True).clamp(min=1e-12)


def chosen_cand_rows(cand_step: torch.Tensor, a: torch.Tensor, n_steps: int, cand_slot: torch.Tensor | None = None,
                     width: int | None = None) -> torch.Tensor:
    """每步所选动作 a 在候选行（cand_step / cand_slot 的行序）里的下标，没有这个候选时为 −1。
    候选按步连续、步内序号 0..n−1（collate_ragged 的 step_c / loc_c），所以 = 本步第一行 + a：
    与先铺 [步数, 宽度] 的行号表再按 a 取值相同，少一张整表的填充、写入与取值，也不同步主机。
    动作去重（组批的 dedup 不是 "off"）时重复候选不在候选行里、步内序号不连续，要给 cand_slot 与 width：改用行号表。"""
    if cand_slot is not None:
        W = int(width) if width is not None else int(cand_slot.max().item()) + 1 if cand_slot.numel() else 1
        tbl = torch.full((n_steps, max(W, 1)), -1, dtype=torch.long, device=a.device)
        tbl = tbl.index_put((cand_step, cand_slot), torch.arange(cand_step.shape[0], device=a.device))
        ok = (a >= 0) & (a < tbl.shape[1])
        return torch.where(ok, tbl[torch.arange(n_steps, device=a.device), a.clamp(0, tbl.shape[1] - 1)], -1)
    n_c = torch.zeros(n_steps, dtype=torch.long, device=a.device).index_add_(0, cand_step, torch.ones_like(cand_step))
    first = torch.cumsum(n_c, 0) - n_c
    return torch.where(a < n_c, first + a, -1)


@torch.no_grad()
def future_label_stats(labels, mask, reduce):
    # FP64 accumulation keeps small label spreads accurate across shards.
    values = labels.double()
    weights = mask.double()[:, None]
    n = weights.sum()
    mean = (values * weights).sum(0) / n.clamp_min(1)
    m2 = ((values - mean).square() * weights).sum(0)
    if reduce:
        from torch import distributed as dist
        local = torch.cat((n.view(1), mean, m2))
        rows = local.new_zeros(dist.get_world_size(), local.numel())
        rows[dist.get_rank()].copy_(local)
        dist.all_reduce(rows)
        n = rows[0, 0]
        mean, m2 = rows[0, 1:].chunk(2)
        for row in rows[1:]:
            other_n = row[0]
            other_mean, other_m2 = row[1:].chunk(2)
            total = n + other_n
            m2 = m2 + other_m2 + (other_mean - mean).square() * n * other_n / total.clamp_min(1)
            mean = (mean * n + other_mean * other_n) / total.clamp_min(1)
            n = total
    return n.float(), (m2 / n.clamp_min(1)).clamp_min(0).sqrt().float().clamp_min(1e-3)


@torch.no_grad()
def update_future_scale(fh_sd, labels, mask, distributed):
    count, sd = future_label_stats(labels, mask, distributed)
    weight = 0.01 * (count > 16).float()
    fh_sd.mul_(1.0 - weight).add_(weight * sd)
    return count


def risk_loss(pred, labels, normalizer=None):
    """선택한 행만 사용한다. 빈 샤드에서도 그래디언트 연결은 유지한다."""
    mask = (labels[:, 0] > 0).float()
    hp = labels[:, 2]
    delta = hp - pred[:, 1 if pred.size(1) == 2 else 2]
    loss = torch.maximum(0.9 * delta, -0.1 * delta)
    loss = loss + F.binary_cross_entropy_with_logits(pred[:, 0], labels[:, 1], reduction="none")
    if pred.size(1) == 4:
        loss = loss + F.smooth_l1_loss(pred[:, 1], hp, beta=0.05, reduction="none")
        loss = loss + F.binary_cross_entropy_with_logits(pred[:, 3], labels[:, 3], reduction="none")
    return (loss * mask).sum() / (mask.sum().clamp_min(1) if normalizer is None else normalizer)


def hp_dist_target(y, bins: int = 256, sigma: float = 1.0):
    """전투 종료 HP 라벨 → 범주 분포 [..., bins].

    y == 0(사망)은 0번 칸의 원-핫이다. y ≥ 1(생존)은 1..bins−1번 칸 안에서만 절단한 HL-Gauss(경계 0.5, 1.5, …)이고 sigma ≤ 0이면 원-핫이다.
    두 사건은 서로의 칸에 질량을 주지 않는다. y < 0(라벨 없음)인 행은 전부 0이다."""
    y = y.long().clamp(max=bins - 1)
    hard = F.one_hot(y.clamp_min(0), bins).float()
    if sigma <= 0:
        return hard * (y >= 0)[..., None]
    edges = torch.arange(bins, device=y.device, dtype=torch.float32) + 0.5
    cdf = torch.erf((edges - y[..., None].float()) / (sigma * 2 ** 0.5))
    mass = cdf[..., 1:] - cdf[..., :-1]
    soft = F.pad(mass / mass.sum(-1, keepdim=True).clamp_min(1e-12), (1, 0))
    return torch.where((y >= 1)[..., None], soft, hard * (y == 0)[..., None])


def hp_dist_loss(logits, y, denom=None, sigma: float = 1.0):
    """라벨이 있는 행(y ≥ 0)의 교차 엔트로피 합 / denom. denom은 risk_loss의 normalizer와 같다: 분산 학습은 전역 라벨 수 / 랭크 수,
    None이면 이 배치의 라벨 수. 라벨이 하나도 없는 샤드에서도 그래디언트 연결은 유지한다."""
    ce = -(hp_dist_target(y, logits.size(-1), sigma) * F.log_softmax(logits.float(), dim=-1)).sum(-1)
    m = (y >= 0).float()
    return (ce * m).sum() / (m.sum().clamp_min(1) if denom is None else denom)


@torch.no_grad()
def hp_dist_stats(logits, y, loss_sum):
    """기록용 합계 [라벨 행 수, 교차 엔트로피 합, 생존 행 수, 생존 HP 절대 오차 합, 예측 사망 확률 합, 실제 사망 수]."""
    p_die, hp, _ = decode_hp_dist(logits)
    m, alive = (y >= 0).float(), (y >= 1).float()
    return torch.stack((m.sum(), loss_sum, alive.sum(), ((hp - y).abs() * alive).sum(), (p_die * m).sum(), (y == 0).float().sum()))


def room_predictions(pred, b, actions, *, selected_rows=None):
    """PPO에서는 모델이 이미 선택한 B행을 받고, 전체 후보 출력도 계속 지원한다."""
    rows = selected_rows
    if rows is None:
        rows = chosen_cand_rows(b["cand_step"], actions, len(actions), b["cand_slot"], b["width"])
        pred = pred[rows.clamp_min(0)] if len(pred) else pred.sum(0).expand(len(rows), -1)
    return pred, b["room_y"] * (rows >= 0)[:, None]


class TeacherLogitCache:
    """한 버전의 use 행만 원래 후보 수만큼 저장한다. 패딩·중복 후보는 복원 시 -inf다."""

    def __init__(self, cand_off, use, device):
        import numpy as np

        lengths = cand_off[use + 1] - cand_off[use]
        ends = lengths.cumsum(dtype=np.int64)
        self.offsets = np.zeros(len(cand_off) - 1, dtype=np.int64)
        self.offsets[use] = ends - lengths
        self.values = torch.zeros(int(ends[-1]) if len(use) else 0, device=device, dtype=torch.float32)

    @torch.no_grad()
    def logits(self, teacher, batch, offsets, epoch, like):
        step, slot = batch["cand_step"], batch["cand_slot"]
        pos = offsets[step] + slot
        if epoch == 0:
            logits = teacher(batch)[0]
            self.values[pos] = logits[step, slot].float()
            return logits
        logits = torch.full_like(like, -torch.inf, dtype=torch.float32)
        logits[step, slot] = self.values[pos]
        # PolicyValueNet은 후보가 없는 종료 행의 0번에 자리표시자를 둔다.
        logits[:, 0].masked_fill_(~batch["has_cand"], 0)
        return logits


def anchor_loss(logits, teacher_logits, mask, inv=1.0, global_count=None):
    """교사가 있는 대상 행만 전역 평균한다. 빈 미니배치의 손실과 통계 기여는 0이다."""
    t_lp = torch.log_softmax(teacher_logits.float(), -1)
    s_lp = torch.log_softmax(logits, -1)
    cm = mask.float()
    count = cm.sum() if global_count is None else global_count
    denom = count.clamp_min(1) * inv
    kl = torch.where(t_lp > -1e30, t_lp.exp() * (t_lp - s_lp), torch.zeros_like(t_lp)).nan_to_num(0.0).sum(-1)
    agree = ((teacher_logits.argmax(-1) == logits.argmax(-1)).float() * cm).sum() / denom
    return (kl * cm).sum() / denom, agree, count
