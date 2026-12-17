"""보조 갱신 단계: PPG 보조 단계, 덱 점수 헤드, 생존 곡선 헤드. train.py 에서 옮긴 함수(본문 불변).
Wave 2C: main() 의 보조 단계 호출부(M12)를 aux_steps 로 옮겼다(본문 불변, 지역 이름 → 같은 이름의 키워드 인자)."""
from __future__ import annotations

import time
from collections import deque
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from .ddp_learner import public_hl_loss
from .features import Ragged, collate_ragged, macro_rows
from .model import SURV_MILESTONES
from .ppo_step import hl_target
from .prep import pack_hazard
from .minibatch import batch_needs, minibatches
# guarded_step 은 함수 속성 last_bad_host 를 읽으므로 갱신하는 쪽(optim_step)과 같은 객체여야 한다
from .optim_step import guarded_step
from . import winprob_online as wpo


def ppg_aux_phase(net, fwd, opt, buf: list[dict], cfg, device, own_clip, hl_coef_cur: float, w_scalar: float) -> dict:
    """阶段式策略梯度的辅助阶段（决策记录 266）：buf 为最近几版存下的 {"data", "ret", 辅助头标签}。先按固定分块记下当时的策略对数概率，
    再训 cfg.ppg_epochs 遍：价值损失（与 PPO 里相同：数值头均方误差 × w_scalar、分类头交叉熵 × hl_coef_cur、辅助头）× vf_coef
    + ppg_beta_clone × KL(当时的策略 ‖ 现在的策略)。梯度累积、裁剪、跳过非有限梯度都与 PPO 相同。返回统计。"""
    t0 = time.time()
    data = Ragged.concat([x["data"] for x in buf]); n = len(data)
    per = {"ppo_ret": np.concatenate([x["ret"] for x in buf])}
    if cfg.model.combat_aux:
        for k in ("aux_m", "aux_win", "aux_hp"):
            per[k] = np.concatenate([x[k] for x in buf])
    size = cfg.minibatch
    perm = np.concatenate([np.sort(c) for c in np.array_split(np.random.permutation(n), max(1, -(-n // size)))])
    needs = batch_needs(cfg.model)      # 辅助阶段只有学生读这些小批
    old = []
    net.eval()
    with torch.no_grad():
        for _, b in minibatches(data, perm, size, device, None, per, packed=net.fast,
                                workers=cfg.collate_workers, cand_attn=cfg.model.cand_attn, unified_cand=cfg.model.unified_cand, **needs):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                lg = fwd(b)[0]
            old.append(F.log_softmax(lg.float(), -1).cpu())
    net.train()
    acc_n = max(1, int(cfg.grad_accum)); n_mb = len(old)
    sums = torch.zeros(3, device=device); cnt = 0; skipped = 0
    for _ in range(cfg.ppg_epochs):
        k_mb = 0
        for j, (_, b) in enumerate(minibatches(data, perm, size, device, None, per, packed=net.fast,
                                workers=cfg.collate_workers, cand_attn=cfg.model.cand_attn, unified_cand=cfg.model.unified_cand, **needs)):
            R = b["ppo_ret"]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                logits, v, _phi, ex = fwd(b)
            lp = F.log_softmax(logits.float(), -1); olp = old[j].to(device)
            kl = (olp.exp() * (olp - lp)).nan_to_num(0.0, 0.0, 0.0).sum(-1).mean()
            v = v.float()
            if cfg.model.value_hl:
                target_hl = hl_target(R, net.hl_edges, cfg.hl_sigma)
                l_v = w_scalar * F.mse_loss(ex["v_scalar"].float(), R) + hl_coef_cur * (-(target_hl * F.log_softmax(ex["hl_logits"].float(), -1)).sum(-1).mean())
            else:
                l_v = F.mse_loss(v, R)
            loss = cfg.vf_coef * l_v + cfg.ppg_beta_clone * kl
            if "v_pub_hl_logits" in ex:
                loss = loss + cfg.pub_val_hl_coef * public_hl_loss(ex["v_pub_hl_logits"], target_hl).mean()
            if cfg.model.combat_aux:
                am = b["aux_m"]; na = am.sum().clamp(min=1); ao = ex["aux"].float()
                loss = loss + cfg.aux_coef * ((F.binary_cross_entropy_with_logits(ao[:, 0], b["aux_win"], reduction="none") * am).sum() / na
                                              + cfg.aux_hp_w * (((ao[:, 1] - b["aux_hp"]) ** 2) * am).sum() / na)
            if k_mb % acc_n == 0:
                opt.zero_grad(set_to_none=True); g_size = min(acc_n, n_mb - k_mb)
            (loss / g_size).backward(); k_mb += 1
            if k_mb % acc_n == 0 or k_mb >= n_mb:
                bad = guarded_step(net, opt, cfg.max_grad_norm, own_clip)
                skipped += int(guarded_step.last_bad_host if guarded_step.last_bad_host is not None else bad.item())
            with torch.no_grad():
                sums += torch.stack([F.mse_loss(v, R), kl, loss.detach()]); cnt += 1
    net.eval()
    s = (sums / max(cnt, 1)).tolist()
    return {"ppg_steps": n, "ppg_loss_v": round(s[0], 5), "ppg_kl": round(s[1], 6), "ppg_loss": round(s[2], 5), "ppg_skipped": skipped,
            "ppg_seconds": round(time.time() - t0, 1)}


PHI_BINS = 20


def phi_update(net, opt, items: list[dict], cfg, device):
    """牌组打分头训练一步，返回 (对数几率, 标签, 损失, 是否跳过)。
    cfg.phi_detach 为假时（原来的做法）：梯度经共享编码器回传，与 PPO 共用同一个 Adam，会改动策略与价值网络的表示，
    也会动用 Adam 里 PPO 留下的一阶动量（约九成），相当于每次更新末尾多走一步。
    为真时（决策记录 179）：编码器不求梯度，只更新打分头（opt 应为只含打分头参数的独立优化器），主干和主优化器都不动。"""
    vb = collate_ragged(Ragged.concat([x["view"] for x in items])).to(device)
    y = torch.tensor([x["y"] for x in items], dtype=torch.float32, device=device)
    if cfg.phi_detach:
        with torch.no_grad():
            h = net._encode(vb)[2]
        z = net.phi_mlp(h).squeeze(-1).float()
        model = net.phi_mlp
    else:
        z = net.deck_score(vb).float()
        model = net
    l_phi = F.binary_cross_entropy_with_logits(z, y)
    opt.zero_grad(set_to_none=True); (cfg.phi_coef * l_phi).backward()
    bad = guarded_step(model, opt, cfg.max_grad_norm)
    skip = int(guarded_step.last_bad_host if guarded_step.last_bad_host is not None else bad.item())
    return z, y, l_phi, skip


class _SurvClipTarget:
    """surv_head와 선택적 surv_head_m 파라미터를 함께 클리핑하기 위한 경량 래퍼."""
    def __init__(self, net):
        self._params = list(net.surv_head.parameters()) + (
            list(net.surv_head_m.parameters()) if hasattr(net, "surv_head_m") else []
        )

    def parameters(self):
        return self._params


def surv_update(net, opt_surv, buf: deque | list | dict, cfg, device, steps: int = 2, runs_per_step: int = 32) -> dict:
    """V4-E 생존 곡선 보조 헤드 전용 업데이트(rank 0, g.detach() + 전용 AdamW).
    softmax는 최근 완료 런을 추출하고 hazard는 현재 배치의 완료 런만 사용한다."""
    if cfg.model.survival_mode == "hazard":
        was_fast = net.fast
        net.fast = cfg.learner_fast and device.type == "cuda"
        try:
            return hazard_update(net, opt_surv, buf, cfg, device)
        finally:
            net.fast = was_fast
    if len(buf) < 8:
        return {}
    n_runs = min(len(buf), runs_per_step)
    ms_sum, fl_sum, total_n, skipped = 0.0, 0.0, 0, 0
    was_fast = net.fast
    net.fast = False
    clip_target = _SurvClipTarget(net)
    try:
        for _ in range(steps):
            pick = np.random.choice(len(buf), n_runs, replace=False)
            items = [buf[j] for j in pick]
            rag = Ragged.concat([x[0] for x in items])
            vb = collate_ragged(rag).to(device)
            sy = torch.tensor(np.concatenate([np.broadcast_to(x[1], (len(x[0]), SURV_MILESTONES)) for x in items]).copy(),
                              dtype=torch.float32, device=device)
            sc = torch.tensor(np.concatenate([np.full(len(x[0]), x[2], np.int64) for x in items]),
                              dtype=torch.long, device=device)
            has_w = any(len(x) > 3 for x in items)
            sw = (torch.tensor(np.concatenate([np.full(len(x[0]), float(x[3]) if len(x) > 3 else 1.0, np.float32) for x in items]),
                               dtype=torch.float32, device=device)
                  if has_w else None)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                g = net.forward_all(vb)[3]["g"]
            so = net.surv_logits(g.detach().float(), vb["macro"])
            if sw is None:
                l_sb = F.binary_cross_entropy_with_logits(so[:, :SURV_MILESTONES], sy)
                l_sc = F.cross_entropy(so[:, SURV_MILESTONES:], sc)
            else:
                w_norm = sw / sw.sum().clamp_min(1e-6)
                l_sb = (F.binary_cross_entropy_with_logits(so[:, :SURV_MILESTONES], sy, reduction="none").mean(-1) * w_norm).sum()
                l_sc = (F.cross_entropy(so[:, SURV_MILESTONES:], sc, reduction="none") * w_norm).sum()
            opt_surv.zero_grad(set_to_none=True)
            (l_sb + l_sc).backward()
            bad = guarded_step(clip_target, opt_surv, cfg.max_grad_norm)
            skip = int(guarded_step.last_bad_host if guarded_step.last_bad_host is not None else bad.item())
            skipped += skip
            if not skip:
                ms_sum += float(l_sb.detach())
                fl_sum += float(l_sc.detach())
                total_n += len(rag)
    finally:
        net.fast = was_fast
    if total_n == 0:
        return {}
    ok = max(steps - skipped, 1)
    return {"loss_surv_ms": ms_sum / ok, "loss_surv_floor": fl_sum / ok, "surv_n": total_n, "surv_buf": len(buf)}


@torch.no_grad()
def phi_holdout(net, items: list[dict], device) -> list[list]:
    """新到的打分标签在进入训练之前的成绩，按幕：[样本数, 平方误差和, 实际成绩和, 实际成绩平方和, 打赢局的预测分档计数, 打输局的预测分档计数]。
    看板合计多次更新后算区分能力（赢、输两组预测的 AUC）和误差比“只报这一幕平均成绩”降低多少；预测按 0.05 一档。"""
    vb = collate_ragged(Ragged.concat([x["view"] for x in items])).to(device)
    pred = torch.sigmoid(net.deck_score(vb).float()).cpu().numpy()
    out = []
    for a in range(3):
        idx = [j for j, x in enumerate(items) if x["act"] == a]
        y = np.array([items[j]["y"] for j in idx], np.float64); p = pred[idx].astype(np.float64)
        bins = np.minimum((p * PHI_BINS).astype(int), PHI_BINS - 1)
        win = y >= 1.0
        out.append([len(idx), round(float(((p - y) ** 2).sum()), 4), round(float(y.sum()), 4), round(float((y ** 2).sum()), 4),
                    np.bincount(bins[win], minlength=PHI_BINS).tolist(), np.bincount(bins[~win], minlength=PHI_BINS).tolist()])
    return out


class AuxResult(NamedTuple):
    """aux_steps 의 결과. 필드 이름은 main() 이 받아 쓰는 지역 이름 그대로이고, main 은 이 순서대로 풀어 받는다."""
    ppg_stats: object
    ppg_buf: object
    phi_stats: object
    phi_steps: object
    wp_steps: object
    wp_loss: object
    wp_rounds: object
    surv_stats: object
    distill_stats: object


def aux_steps(cfg, *,
              net, fwd, opt, opt_phi, opt_surv, own_clip, device, version, data, ret, per_step, use, ppg_buf, hl_coef_cur, w_scalar, phi_fresh,
              phi_buf, phi_steps, wp_net, wp_opt, wp_buf, wp_steps, wp_loss, wp_rounds, surv_buf, stats, distill) -> AuxResult:
    """M12 보조 단계 호출부(설계서 5.3절 Wave 2C): PPG 보관·보조 단계 → 덱 점수 헤드 → 승률 퍼텐셜 망 → 생존 헤드 → 탐색 증류.
    본문은 옛 train.main() 구간(PPO 통계 마감 뒤, net.eval() 앞) 그대로이고 인자 이름은 main() 의 지역 이름 그대로다(호출하는 쪽이 같은 이름으로 넘긴다).
    전역 np.random 소비 순서(부록 D.1: PPG 보관 추출 → PPG 순열 → 덱 점수 추출 → 승률 추출 → 생존 추출)가 옛 순서와 같다.
    main() 이 다시 대입하는 값(ppg_buf, phi_steps, wp_steps, wp_loss, wp_rounds)은 결과로 돌려주고, stats 는 제자리로 갱신한다(생존 헤드 통계)."""
    # ---- 阶段式策略梯度（决策记录 266）：存下这一版抽样的局面，每 ppg_every 版做一次辅助阶段
    ppg_stats = {}
    if cfg.ppg_every > 0:
        keep = use if cfg.ppg_keep >= 1 else np.sort(np.random.choice(use, max(1, int(len(use) * cfg.ppg_keep)), replace=False))
        item = {"data": data.select(keep), "ret": ret[keep].astype(np.float32)}
        if cfg.model.combat_aux:
            item.update({k: per_step[k][keep] for k in ("aux_m", "aux_win", "aux_hp")})
        ppg_buf.append(item); ppg_buf = ppg_buf[-cfg.ppg_every:]
        if (version + 1) % cfg.ppg_every == 0 and len(ppg_buf) >= cfg.ppg_every:
            ppg_stats = ppg_aux_phase(net, fwd, opt, ppg_buf, cfg, device, own_clip,
                                      hl_coef_cur if cfg.model.value_hl else 0.0, w_scalar if cfg.model.value_hl else 1.0)
            ppg_buf = []
    # ---- 牌组打分头：每次更新从最近的标签里抽一批训练一步
    phi_stats = {}
    if phi_fresh and cfg.phi_holdout:
        phi_stats["phi_fresh"] = phi_holdout(net, phi_fresh, device)
    if cfg.phi_coef > 0 and len(phi_buf) >= cfg.phi_batch:
        pick = np.random.choice(len(phi_buf), cfg.phi_batch, replace=False)
        items = [phi_buf[j] for j in pick]
        z, y, l_phi, phi_skip = phi_update(net, opt_phi if opt_phi is not None else opt, items, cfg, device)
        phi_stats["phi_skipped"] = phi_skip
        phi_steps += 1 - phi_skip
        with torch.no_grad():
            pred = torch.sigmoid(z).cpu().numpy(); acts_ = np.array([x["act"] for x in items]); yy = y.cpu().numpy()
            # 各幕：[样本数, 平均预测, 平均实际]（看板上看校准）
            phi_stats |= {"phi_loss": round(l_phi.item(), 4),
                         "phi_calib": [[int((acts_ == a).sum()), round(float(pred[acts_ == a].mean()), 4) if (acts_ == a).any() else None,
                                        round(float(yy[acts_ == a].mean()), 4) if (acts_ == a).any() else None] for a in range(3)]}
    # ---- 胜率势能的模型：每次更新从最近的整局样本里抽一批训练一步（约 5 万参数，几毫秒）
    if wp_net is not None and len(wp_buf) >= cfg.wp_batch:
        for _ in range(cfg.wp_iters):
            pick = np.random.choice(len(wp_buf), cfg.wp_batch, replace=False)
            rows = [wp_buf[j] for j in pick]
            l = wpo.train_step(wp_net, wp_opt, [(r[0], r[1]) for r in rows], np.array([r[2] for r in rows], np.float32),
                               np.array([r[3] for r in rows], np.float32), device)
            wp_steps += 1; wp_loss = l if wp_loss is None else 0.98 * wp_loss + 0.02 * l
        wp_rounds += 1
    # ---- V4-E 생존 곡선 보조 헤드: 완료된 정규 런 전체 균등 샘플로 rank 0 전용 업데이트
    surv_stats = {}
    if opt_surv is not None and len(surv_buf) >= (1 if cfg.model.survival_mode == "hazard" else 8):
        surv_stats = surv_update(net, opt_surv, surv_buf, cfg, device)
        if surv_stats:
            stats |= surv_stats
    # ---- 搜索蒸馏：收新标签（先记一致率），再抽一批训练一步
    distill_stats = {}
    if distill is not None:
        distill.poll(net, version, device, cfg.learner_bf16)
        distill_stats = distill.step(net, opt, device, cfg.learner_bf16) | distill.stats()
    return AuxResult(ppg_stats, ppg_buf, phi_stats, phi_steps, wp_steps, wp_loss, wp_rounds, surv_stats, distill_stats)


def hazard_loss(logits, floor, last, died, weight=None):
    """승리하면 이후 모든 층의 사망률은 0이다. 마지막 열은 승리 조건부 클리어 층을 예측한다.
    weight가 주어지면 런 길이 역확률(IPS, w = L / k_s) 가중 평균으로 단명 패배런 과다 추출 편향을 제거한다."""
    x = logits[:, SURV_MILESTONES:-1].float()
    t = torch.arange(x.size(1), device=x.device)
    died_b = died[:, None].bool()
    mask = (t >= floor[:, None]) & (~died_b | (t <= last[:, None]))
    target = (t == last[:, None]) & died_b
    loss = F.binary_cross_entropy_with_logits(x, target.float(), reduction="none")
    win_m = ~died.bool()
    y_cf = ((last.float() - 49.0) / 5.0).clamp(0.0, 1.0)
    cf = F.binary_cross_entropy_with_logits(logits[:, -1].float(), y_cf, reduction="none")
    if weight is None:
        cf_loss = (cf * win_m).sum() / win_m.sum().clamp_min(1)
        return (loss * mask).sum() / mask.sum().clamp_min(1) + 0.25 * cf_loss
    w = weight.to(device=x.device, dtype=torch.float32)
    wm = mask.float() * w[:, None]
    ww = win_m.float() * w
    cf_loss = (cf * ww).sum() / ww.sum().clamp_min(1e-6)
    return (loss * wm).sum() / wm.sum().clamp_min(1e-6) + 0.25 * cf_loss


@torch.no_grad()
def _hazard_features(net, rag, cfg, device, max_frames, indices):
    """PPO 갱신 후의 가중치로 이전 구간·비활성 행까지 인코딩한다. 헤드만 갱신하므로 g는 고정된다."""
    # CPU 밀집 어텐션은 큰 패딩 텐서가 캐시를 넘고 256행부터 추가 그룹 분할이 발생한다.
    if device.type == "cpu":
        max_frames = min(max_frames, 192)
    encoded = []
    for _, vb in minibatches(rag, indices, max_frames, device, packed=net.fast,
                             workers=min(2, cfg.collate_workers), cand_attn=net.cfg.recycle and net.cfg.cand_attn,
                             **batch_needs(net.cfg)):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
            rec = net._recycle(vb) if net.cfg.recycle else None
            act = net._cand_act(vb, None if rec is None else rec["cand"]) if net.cfg.unified_cand else None
            encoded.append(net._encode(vb, rec, act)[2])
    return torch.cat(encoded).float()


@torch.no_grad()
def distributed_hazard_features(net, buf, cfg, device, rank, world_size, max_frames=2048):
    """모든 랭크가 PPO를 마친 뒤 원래 프레임 순서로 수집한다. 중간에 인코더가 바뀔 수 있으면 로컬로 처리한다.
    랭크 0은 buf["rag"]의 특징을 돌려준다. surv_det_coef > 0이고 buf에 쌍 프레임(det_rag)이 있으면 그것도 이어서 따로 수집해
    {"features", "det_features"}로 돌려준다. 수집 여부는 모든 랭크가 똑같이 받는 buf와 cfg로만 정하므로 집합 통신 횟수가 랭크 간에 같고,
    쌍 프레임이 랭크 수보다 적어 몫이 0인 랭크도 0 행으로 참여한다."""
    if not isinstance(buf, dict) or cfg.ppg_every > 0 or cfg.phi_coef > 0:
        return None
    rag = buf["rag"]
    if len(rag) < world_size:
        return None
    features = _gather_frames(net, rag, cfg, device, rank, world_size, max_frames)
    det_rag = buf.get("det_rag")
    if det_rag is None or getattr(cfg, "surv_det_coef", 0.0) <= 0:
        return features
    det_features = _gather_frames(net, det_rag, cfg, device, rank, world_size, max_frames)
    return {"features": features, "det_features": det_features} if rank == 0 else None


@torch.no_grad()
def _gather_frames(net, rag, cfg, device, rank, world_size, max_frames):
    n = len(rag)
    # 연속 구간을 배분하고 마지막 조각만 패딩한다. 패딩은 인코더와 손실에 들어가지 않는다.
    width = (n + world_size - 1) // world_size
    start = rank * width
    local = torch.zeros((width, net.cfg.d), device=device, dtype=torch.float32)
    if start < n:
        idx = np.arange(start, min(start + width, n))
        local[:len(idx)] = _hazard_features(net, rag, cfg, device, max_frames, idx)
    gathered = local.new_empty(world_size * width, net.cfg.d)
    torch.distributed.all_gather_into_tensor(gathered, local)
    return gathered[:n] if rank == 0 else None


SURV_DET_HUBER_DELTA = 0.5      # 파일럿 M3(experiments/det_bellman/train_eval.py)의 값
SURV_DET_EMA_DECAY = 0.95


class _DetConsistency:
    """결정론적 체인 Bellman 일관성 손실(파일럿 M3): Huber_δ=0.5(z(s_t) − sg(z_ema(s_end))), 쌍(와 z4면 열)에 대한 평균.

    z_ema는 surv_head(와 surv_head_m)의 EMA로, 옵티마이저 스텝이 실제로 일어날 때마다 따라간다. 모듈에 등록하지 않고 opt_surv 객체에 매달아
    버전 사이에 유지하므로 모델 파라미터·state_dict·체크포인트 형식은 그대로다. 저장하지 않는다: 재개하면 복원된 헤드의 복사본에서 다시 시작한다."""

    def __init__(self, net, opt, buf, cfg, device, max_frames):
        self.net = net
        self.cols = slice(3, 4) if cfg.surv_det_target == "z3" else slice(0, SURV_MILESTONES)
        self.heads = [net.surv_head] + ([net.surv_head_m] if net.cfg.survival_split_ooc else [])
        ema = getattr(opt, "_surv_det_ema", None)
        if ema is None:
            ema = opt._surv_det_ema = [{k: p.detach().clone() for k, p in h.named_parameters()} for h in self.heads]
        self.ema = ema
        self.pairs = None
        rag = buf.get("det_rag")
        if rag is not None:
            self.pairs = torch.as_tensor(np.array(buf["det_pairs"], np.int64), device=device)
            self.run = np.asarray(buf["det_run"])
            self.macro = torch.as_tensor(macro_rows(rag.header, rag.modes()), device=device) if net.cfg.survival_split_ooc else None
            self.features = buf.get("det_features")
            if self.features is None:
                self.features = _hazard_features(net, rag, cfg, device, max_frames, np.arange(len(rag)))
        self.sum = torch.zeros((), device=device)
        self.n = 0

    def loss(self, run0: int, run1: int):
        """런 [run0, run1)에 속한 쌍의 평균 손실과 쌍 수. 쌍이 없으면 (None, 0): 그 스텝에는 항 자체를 더하지 않는다."""
        if self.pairs is None:
            return None, 0
        lo, hi = np.searchsorted(self.run, (run0, run1)).tolist()
        if lo == hi:
            return None, 0
        src, end = self.pairs[lo:hi].unbind(1)
        m = self.macro
        z = self.net.surv_logits(self.features[src], None if m is None else m[src])[:, self.cols]
        with torch.no_grad():
            g = self.features[end]
            out = [torch.func.functional_call(h, p, (g,)) for h, p in zip(self.heads, self.ema)]
            target = (out[0] if m is None else torch.where(m[end][:, None], out[1], out[0]))[:, self.cols]
        # 확률 공간 Bernoulli KL(p_e ‖ σ(z)): 로짓 공간 Huber 의 불안정(L_det B+ 안정화)을 피한다
        p_e = torch.sigmoid(target).clamp(1e-6, 1.0 - 1e-6)
        ent_e = -(p_e * p_e.log() + (1.0 - p_e) * (1.0 - p_e).log())
        kl = F.binary_cross_entropy_with_logits(z, p_e, reduction="none") - ent_e
        return kl.clamp_min(0.0).mean(), hi - lo

    @torch.no_grad()
    def stepped(self, loss, pairs: int):
        for h, ema in zip(self.heads, self.ema):
            for k, p in h.named_parameters():
                ema[k].lerp_(p.detach(), 1.0 - SURV_DET_EMA_DECAY)
        if pairs:
            self.sum += loss.detach() * pairs
            self.n += pairs

    def stats(self) -> dict:
        out = {"surv_det_pairs": self.n}
        if self.n:      # 쌍이 없던 버전에 0을 적으면 완전히 일관적인 것처럼 보인다
            out["loss_surv_det"] = float(self.sum) / self.n
        return out


def hazard_update(net, opt, buf, cfg, device, *, max_frames=2048):
    """인코더만 큰 묶음으로 실행하고 AdamW 단계·정규화·건너뛰기는 기존 32런 단위를 유지한다."""
    if not buf:
        return {}
    if not isinstance(buf, dict):
        buf = pack_hazard(buf)
    rag, sizes = buf["rag"], buf["sizes"]
    if not len(rag):
        return {}
    targets = torch.as_tensor(buf["targets"].repeat(sizes, axis=0), device=device)
    ends = np.repeat(buf["ends"], sizes, axis=0)
    lasts, deaths = torch.as_tensor(ends, device=device).T
    floors = torch.as_tensor(rag.header[:, 7], device=device)
    raw_w = buf.get("weights")
    weights = (torch.as_tensor(np.repeat(raw_w, sizes), device=device, dtype=torch.float32)
               if raw_w is not None and not np.all(raw_w == 1.0) else None)
    macro = torch.as_tensor(macro_rows(rag.header, rag.modes()), device=device) if net.cfg.survival_split_ooc else None
    features = buf.get("features")
    if features is None:
        features = _hazard_features(net, rag, cfg, device, max_frames, np.arange(len(rag)))
    det_coef = getattr(cfg, "surv_det_coef", 0.0)
    det = _DetConsistency(net, opt, buf, cfg, device, max_frames) if det_coef > 0 else None
    clip_target = _SurvClipTarget(net)
    total = count = start = 0
    sums = torch.zeros(2, device=device)
    for chunk, n in enumerate(np.add.reduceat(sizes, np.arange(0, len(sizes), 32)).tolist()):
        sl = slice(start, start + n)
        start += n
        y = targets[sl]
        w_sl = None if weights is None else weights[sl]
        z = net.surv_logits(features[sl], None if macro is None else macro[sl])
        valid = y >= 0
        ms = F.binary_cross_entropy_with_logits(z[:, :4], y.clamp_min(0), reduction="none")
        if w_sl is None:
            ms = (ms * valid).sum() / valid.sum().clamp_min(1)
        else:
            vm = valid.float() * w_sl[:, None]
            ms = (ms * vm).sum() / vm.sum().clamp_min(1e-6)
        fl = hazard_loss(z, floors[sl], lasts[sl], deaths[sl], weight=w_sl)
        loss = ms + fl
        if det is not None:
            l_det, n_pairs = det.loss(32 * chunk, 32 * chunk + 32)
            if l_det is not None:
                loss = loss + det_coef * l_det
        opt.zero_grad(set_to_none=True)
        loss.backward()
        bad = guarded_step(clip_target, opt, cfg.max_grad_norm)
        if not int(guarded_step.last_bad_host if guarded_step.last_bad_host is not None else bad.item()):
            if det is not None:
                det.stepped(l_det, n_pairs)
            sums += torch.stack((ms.detach(), fl.detach()))
            count += 1
            total += n
    if not count:
        return {}
    ms, fl = (sums / count).tolist()
    return {"loss_surv_ms": ms, "loss_surv_floor": fl, "surv_n": total, "surv_buf": len(sizes), **(det.stats() if det is not None else {})}
