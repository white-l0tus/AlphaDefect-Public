"""GAE, 전투 절단, 비전투 이점, 같은 시드 그룹 기준선. train.py 에서 옮긴 순수 numpy 함수(본문 불변)."""
from __future__ import annotations

import time

import numpy as np
from sts2env.protocol import DecisionKind

from .actor import MODE_RUN
from .features import Ragged
from .model import SURV_BINS


def gae(values: np.ndarray, rewards: np.ndarray, gamma: float, lam: float, cut: np.ndarray | None = None, boot: float = 0.0,
        nv: np.ndarray | None = None, luck: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """单条轨迹或整局的一段；boot 为最后一步之后那一步的价值（对局结束为 0，整局中途送出的段为下一段第一步的价值）。
    cut 为 True 的步（强制探索改过的离策略步）：前面各步的优势到这一步截断，用它的价值估计自举。
    nv（运气校正，config.luck_cv，铁甲战士决策记录第 20 条）：有限值的步，δ 里的下一步价值换成“平均运气下”的 V̄；
    luck 不为 None 时累加 [步数, Σ运气, Σ运气², Σδ², Σδ'²]（运气 = 真实下一步价值 − V̄），只统计、不影响结果。"""
    n = len(values)
    next_v = np.append(values[1:], boot)
    if nv is not None and len(nv) == n and (m := np.isfinite(nv)).any():
        if luck is not None:
            lk = next_v[m] - nv[m]
            d0 = rewards[m] + gamma * next_v[m] - values[m]
            luck[0] += int(m.sum()); luck[1] += float(lk.sum()); luck[2] += float((lk * lk).sum())
            luck[3] += float((d0 * d0).sum()); luck[4] += float(((d0 - gamma * lk) ** 2).sum())
        next_v = np.where(m, nv, next_v)
    delta = rewards + gamma * next_v - values
    adv = np.zeros(n, np.float32); acc = 0.0
    for i in range(n - 1, -1, -1):
        acc = delta[i] + gamma * lam * acc
        adv[i] = acc
        if cut is not None and cut[i]:
            acc = 0.0
    return adv, adv + values


def fight_cuts(header: np.ndarray, at_map: bool = False) -> np.ndarray:
    """每场战斗打完后的第一步为 True（决策记录 270，combat_fight_boot）：前一步在战斗中（头部 11），这一步不在战斗中，或层数（7）、
    连打的第几场（23）变了。作 gae 的 cut 用：战斗步的优势到这一步截断，最后一个战斗步用这一步（战后局面）的价值自举。
    at_map（combat_fight_boot_map，愚者决策记录第 8 条）：截断点从战后第一步往后挪到战后第一次选路（头部 1 为 MAP），
    或下一场战斗的第一步（连打第二场、事件里接着开打），以先到者为准；这一段里一直没有就不截（段末照常用 boot 自举）。
    领奖、选牌这些界面的局外估值有局部偏差（第 10,016 版 32 局：领奖界面比战斗最后一步低 0.07–0.25，领完又涨回来），
    在战后第一步自举时打完那一下吃到整个落差，拖着不打完反而优势高（小叶史莱姆的僵持）；挪到选路处，落差与随后的回升一起算，基本抵消。"""
    n = len(header)
    out = np.zeros(n, bool)
    if n > 1:
        inc = header[:, 11] != 0
        key_same = (header[1:, 7] == header[:-1, 7]) & (header[1:, 23] == header[:-1, 23])
        out[1:] = inc[:-1] & (~inc[1:] | ~key_same)
        if at_map:
            ends = np.flatnonzero(out)
            stops = np.flatnonzero((header[:, 1] == DecisionKind.MAP) | inc)    # 战后第一步若已在下一场战斗里，就停在它本身
            pos = np.searchsorted(stops, ends)
            out[:] = False
            out[stops[pos[pos < len(stops)]]] = True
    return out


def fight_spans(header: np.ndarray) -> list[tuple[int, int, int]]:
    """整局一段里每场打完、且这一段里找得到战后截断点（fight_cuts 的 at_map 规则）的战斗：(第一个战斗步, 最后一个战斗步, 幕)。
    段首就在战斗中的，第一个战斗步记为 0。"""
    n = len(header)
    if n < 2:
        return []
    inc = header[:, 11] != 0
    key_same = (header[1:, 7] == header[:-1, 7]) & (header[1:, 23] == header[:-1, 23])
    end = np.zeros(n, bool)
    end[1:] = inc[:-1] & (~inc[1:] | ~key_same)
    start = np.zeros(n, bool)
    start[0] = inc[0]
    start[1:] = inc[1:] & (~inc[:-1] | ~key_same)
    starts = np.flatnonzero(start)
    stops = np.flatnonzero((header[:, 1] == DecisionKind.MAP) | inc)
    ends = np.flatnonzero(end)
    if not len(stops):
        return []
    last = ends[ends <= stops[-1]] - 1
    first = starts[np.searchsorted(starts, last, side="right") - 1]
    return list(zip(first.tolist(), last.tolist(), header[last, 6].astype(int).tolist()))


def fight_end_center(trajs, advs, rets, cuts, gl: float, min_n: int = 32) -> dict:
    """combat_fight_center（愚者决策记录第 8 条，要 combat_fight_boot 与 combat_fight_boot_map）：这一批整局里，每场战斗最后一步的优势
    （从打完那一下一直算到战后第一次选路）按幕取平均，从这场战斗各步的优势与价值目标里减掉 平均 × (γλ)^(到最后一步的步数)。
    两个价值头一致时这个平均应为 0；不为 0 的部分是战斗价值头与局外价值头在战斗收尾处的系统落差，它随“几步之后打完”变化，
    会给“早打完 / 晚打完”加偏置（第 10,016 版：截在战后第一步时第一幕 −0.13、第一二幕 Boss −0.21～−0.26；截在选路时第二三幕 +0.05～+0.16）。
    只减平均，不增加方差；某一幕不到 min_n 场时这一幕不动。cuts 为各轨迹 gae 用的截断（这场战斗里有截断时只改截断处及之后的步）。
    返回 {幕: [场数, 平均]}（平均为减之前的值，看板与日志用）。"""
    spans = []
    for k, t in enumerate(trajs):
        if t.get("deferred") or t["mode"] != MODE_RUN:
            continue
        fights = fight_spans(t["ragged"].header)
        if fights:
            # At each fight end, use the latest cut only if it lies inside this fight.
            last_cut = np.maximum.accumulate(np.where(cuts[k], np.arange(len(cuts[k])), -1))
            spans.extend((k, max(s, int(last_cut[last])), last, act) for s, last, act in fights)
    mixed_slot = len({t.get("slot_id", 0) for t in trajs}) > 1
    mixed = len({t.get("game_mode_id", 0) for t in trajs}) > 1
    if mixed_slot:
        spans = [(k, s, last, (trajs[k].get("slot_id", 0), act)) for k, s, last, act in spans]
    elif mixed:
        spans = [(k, s, last, (trajs[k]["game_mode_id"], act)) for k, s, last, act in spans]
    by = {}
    for k, s, last, act in spans:
        by.setdefault(act, []).append(float(advs[k][last]))
    mean = {a: float(np.mean(v)) for a, v in by.items() if len(v) >= min_n}
    weights = {}
    for k, s, last, act in spans:
        m = mean.get(act)
        if m is None:
            continue
        key = act, last - s
        w = weights.get(key)
        if w is None:
            w = (gl ** np.arange(last - s, -1, -1)).astype(np.float32) * m
            weights[key] = w
        advs[k][s:last + 1] -= w
        rets[k][s:last + 1] -= w
    return {(f"{a[0]}:{a[1]}" if (mixed_slot or mixed) else int(a)): [len(v), round(float(np.mean(v)), 4)] for a, v in sorted(by.items())}


def gae_macro(values: np.ndarray, rewards: np.ndarray, macro: np.ndarray, lam: float, adv: np.ndarray, ret: np.ndarray, cut: np.ndarray | None = None,
              boot: float = 0.0) -> None:
    """整局里的非战斗决策：只沿这些决策的序列算优势（γ=1），两个决策之间所有步的奖励（爬层、过 Boss、牌组打分）
    并到前一个决策上，直接改写 adv、ret 里这些步的值。战斗步保持逐步的 GAE。
    boot 同 gae：整局分段时下一段总从选路线决策开始，它的价值也就是这一段最后一个决策之后那个决策的价值。"""
    idx = np.flatnonzero(macro)
    if not len(idx):
        return
    cs = np.concatenate([[0.0], np.cumsum(rewards, dtype=np.float64)])
    R = cs[np.append(idx[1:], len(rewards))] - cs[idx]
    v = values[idx].astype(np.float64)
    delta = R + np.append(v[1:], boot) - v
    acc = 0.0
    for j in range(len(idx) - 1, -1, -1):
        acc = delta[j] + lam * acc
        adv[idx[j]] = acc
        if cut is not None and cut[idx[j]]:
            acc = 0.0
    ret[idx] = adv[idx] + values[idx]


def macro_defer(item: dict, pending: dict, version: int, cfg) -> dict | None:
    """局外优势跨段计算（决策记录 255）：把这一段的局外决策挪进 pending（并从这一段的入训步里去掉）；这一局的最后一段到了时，
    沿整条局外决策链（γ = 1，两个决策之间的奖励并到前一个上，同 gae_macro）算 λ 优势与目标，返回一条只含局外步的“延后轨迹”，
    过旧判断用 macro_defer_lag。还没到最后一段时返回 None。"""
    idx = np.flatnonzero(item["macro"])
    gid = item["gid"]
    if len(idx):
        cs = np.concatenate([[0.0], np.cumsum(item["rewards"], dtype=np.float64)])
        mu_ok = item.get("logp_mu") is not None and len(item["logp_mu"]) == item["len"]
        forced = item["forced"] if item.get("forced") is not None and len(item["forced"]) == item["len"] else np.zeros(item["len"], bool)
        anc = item["anc"] if item.get("anc") is not None and len(item["anc"]) == item["len"] else np.zeros(item["len"], bool)
        piece = {"ragged": item["ragged"].select(idx), "actions": item["actions"][idx], "logp": item["logp"][idx],
                 "logp_mu": (item["logp_mu"] if mu_ok else item["logp"])[idx], "forced": forced[idx], "anc": anc[idx],
                 "values": item["values"][idx], "R": cs[np.append(idx[1:], item["len"])] - cs[idx], "vers": item["vers"][idx],
                 "sig": item["sig"][idx] if item.get("sig") is not None and len(item["sig"]) == item["len"] else np.zeros(len(idx), np.int64),
                 "dedup_mode": item.get("dedup_mode")}
        if cfg.macro_seg_adv:       # 按段自举（决策记录 269）：这一段的局外优势现在就按不跨段的办法算好，最后一段的 boot 为 0
            a_ = np.zeros(len(idx), np.float32); r_ = np.zeros(len(idx), np.float32)
            gae_macro(piece["values"], piece["R"].astype(np.float32), np.ones(len(idx), bool), cfg.macro_lam, a_, r_, piece["forced"],
                      float(item.get("boot", 0.0)))
            piece["adv"], piece["ret"] = a_, r_
        item["fresh"][idx] = False
    else:
        piece = None
    ent = pending.setdefault(gid, [time.time(), []])
    ent[0] = time.time()
    if "room_y" in item:
        # 앞 세그먼트 끝의 미결 선택(-1)은 이번 첫 전투가 끝나면 확정한다.
        if "first_room" in item:
            for prev in reversed(ent[1]):
                y = prev.get("room_y")
                if y is None or y[-1, 0] != -1:
                    break
                pending_rows = y[:, 0] == -1
                y[pending_rows] = item["first_room"]
                if not pending_rows.all():
                    break
        if piece is not None:
            piece["room_y"] = item["room_y"][idx]
    if piece is not None:
        ent[1].append(piece)
    if item.get("segment"):
        return None
    pieces = pending.pop(gid)[1]
    if not pieces:
        return None
    cat = lambda k: np.concatenate([p[k] for p in pieces])
    v, R, forced = cat("values"), cat("R"), cat("forced")
    n = len(v)
    if cfg.macro_seg_adv:
        adv, ret = cat("adv"), cat("ret")
    else:
        adv = np.zeros(n, np.float32); ret = np.zeros(n, np.float32)
        gae_macro(v, R.astype(np.float32), np.ones(n, bool), cfg.macro_lam, adv, ret, forced, 0.0)
    vers = cat("vers")
    # 采样时的去重模式（actor._DEDUP_MODE）：各段一致才沿用，否则（或有段没有）记 None，学习端对这条轨迹照旧跑 rep_actions
    dms = {p.get("dedup_mode") for p in pieces}
    return {**({"room_y": cat("room_y")} if all("room_y" in p for p in pieces) else {}),
            **{k: item[k] for k in ("slot_id", "game_mode_id") if k in item},
            "deferred": True, "dedup_mode": dms.pop() if len(dms) == 1 else None, "segment": True, "mode": MODE_RUN, "remote": item.get("remote", False), "len": n,
            "ragged": Ragged.concat([p["ragged"] for p in pieces]), "actions": cat("actions"), "logp": cat("logp"), "logp_mu": cat("logp_mu"),
            "forced": forced, "anc": cat("anc"), "values": v, "rewards": R.astype(np.float32), "vers": vers, "macro": np.ones(n, bool),
            "adv": adv, "ret": ret, "boot": 0.0, "sig": cat("sig"),
            "fresh": (version - vers >= 0) & (version - vers <= cfg.macro_defer_lag),
            "surv": survival_label(item)}       # 마지막 단계의 결과로 이 런의 모든 비전투 단계에 생존 라벨(V4-E)


def survival_label(item: dict) -> tuple[np.ndarray, int] | None:
    """V4-E 생존 곡선 라벨(model.ModelConfig.survival_head): 끝까지 간 정규 런(整局, 최종 단계, 卡住 아님)에서만 만든다.
    마일스톤 4개 = [1막 보스 통과, 2막 보스 통과, 3막 첫 보스 통과, 최종 클리어](幕은 0부터: 최종 幕 ≥ 1이면 1막 보스 통과),
    사망 층 범주 = 진 런은 최종 층(0..SURV_BINS−2로 자름), 이긴 런은 SURV_BINS−1. 보상과 무관한 보조 손실용이다."""
    if item.get("mode") != MODE_RUN or item.get("segment") or item.get("stuck"):
        return None
    win = bool(item.get("win"))
    fa = int(item.get("final_act", 0) or 0)
    won3 = any(str(bs[0]).startswith("2:") and bool(bs[1]) for bs in (item.get("bosses") or []))
    y = np.array([win or fa >= 1, win or fa >= 2, win or (fa >= 2 and won3), win], np.float32)
    cls = SURV_BINS - 1 if win else int(np.clip(int(item.get("floor", 0) or 0), 0, SURV_BINS - 2))
    return y, cls


def group_release(members: list, version: int, cfg, acc: dict, c: float = 1.0) -> list[dict]:
    """同种子成组采集（决策记录 267）：一组同种子整局的延后局外轨迹（macro_defer 的结果；没有局外步的局为 None）到齐后，
    每一步的优势减去 c × 同组其他局在同一局面（帧签名相同）上的原优势的平均；没有同伴的步不变。别的局怎么走与本局这一步的动作无关，
    这个基线不引入偏差：同组几局选得一样的那一步互相抵消（比不出好坏），选得不一样的那一步就是配对比较。
    c 为控制变量的系数：同伴的优势与本局的不相关时减掉它只会添噪声，所以学习端用以前各版的 Σ A·m / Σ m²（m 为同伴平均）估计、截到 [0, 1]，
    逐版滑动平均（冒烟里两版的方差比一次降一次升，见决策记录 267）。
    过旧重新按 macro_defer_lag 判断（等同组的局又过了几版）。acc 累加统计：组数、到齐的组数、局外步数、有同伴的步数、同伴数合计、
    有同伴的步上调整前后优势的平方和、Σ A·m 与 Σ m²、各局第一次没有同伴的局外步序号与层数。"""
    ms = [d for d in members if d is not None]
    acc["groups"] = acc.get("groups", 0) + 1
    acc["full"] = acc.get("full", 0) + int(len(members) >= cfg.run_group)
    if not ms:
        return []
    by_sig: dict[int, list[tuple[int, float]]] = {}
    for i, d in enumerate(ms):
        for s_, a_ in zip(d["sig"].tolist(), d["adv"].tolist()):
            if s_:
                by_sig.setdefault(s_, []).append((i, a_))
    for i, d in enumerate(ms):
        raw = d["adv"].copy(); first = None
        for j, s_ in enumerate(d["sig"].tolist()):
            peers = [a_ for k, a_ in by_sig.get(s_, ()) if k != i] if s_ else []
            if peers:
                m_ = float(np.mean(peers))
                d["adv"][j] = raw[j] - c * m_
                acc["am"] = acc.get("am", 0.0) + float(raw[j]) * m_; acc["mm"] = acc.get("mm", 0.0) + m_ * m_
                acc["peer_steps"] = acc.get("peer_steps", 0) + 1; acc["peers"] = acc.get("peers", 0) + len(peers)
                acc["sq_raw"] = acc.get("sq_raw", 0.0) + float(raw[j]) ** 2; acc["sq_adj"] = acc.get("sq_adj", 0.0) + float(d["adv"][j]) ** 2
            elif first is None:
                first = j
        acc["steps"] = acc.get("steps", 0) + len(raw)
        if first is not None and len(ms) > 1:
            acc.setdefault("div_idx", []).append(first)
            acc.setdefault("div_floor", []).append(int(d["ragged"].header[first, 7]))
        d["fresh"] = (version - d["vers"] >= 0) & (version - d["vers"] <= cfg.macro_defer_lag)
    return ms


def explained_variance(v: np.ndarray, r: np.ndarray) -> float | None:
    """1 − Var(回报 − 价值) / Var(回报)；样本太少或回报没有方差时为 None。"""
    if len(r) < 2 or float(np.var(r)) <= 0:
        return None
    return round(1.0 - float(np.var(r - v)) / float(np.var(r)), 4)
