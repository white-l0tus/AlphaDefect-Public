"""보조 갱신 단계: PPG 보조 단계, 덱 점수 헤드, 생존 곡선 헤드. train.py 에서 옮긴 함수(본문 불변)."""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .ddp_learner import public_hl_loss
from .features import Ragged, collate_ragged
from .model import SURV_MILESTONES
from .ppo_step import hl_target
# 1Z: batch_needs·minibatches 는 minibatch.py, guarded_step 은 optim_step.py 로 옮겨 갈 이름이다. 전환 때 그쪽에서 임포트한다
# (guarded_step 은 함수 속성 last_bad_host 를 읽으므로 갱신하는 쪽과 같은 객체여야 한다).
from .train import batch_needs, guarded_step, minibatches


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


def surv_update(net, opt_surv, buf: deque, cfg, device, steps: int = 2, runs_per_step: int = 32) -> dict:
    """V4-E 생존 곡선 보조 헤드 전용 업데이트(rank 0, g.detach() + 전용 AdamW).
    완료된 정규 런 전체(1–3막, 전투+비전투 균등 추출)에서만 학습해 세그먼트·지연 선택 편향을 원천 제거한다."""
    if len(buf) < 8:
        return {}
    n_runs = min(len(buf), runs_per_step)
    ms_sum, fl_sum, total_n, skipped = 0.0, 0.0, 0, 0
    was_fast = net.fast
    net.fast = False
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
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                g = net.forward_all(vb)[3]["g"]
            so = net.surv_head(g.detach().float())
            l_sb = F.binary_cross_entropy_with_logits(so[:, :SURV_MILESTONES], sy)
            l_sc = F.cross_entropy(so[:, SURV_MILESTONES:], sc)
            opt_surv.zero_grad(set_to_none=True)
            (l_sb + l_sc).backward()
            bad = guarded_step(net.surv_head, opt_surv, cfg.max_grad_norm)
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
