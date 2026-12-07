from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone


def card_offer(o, a: int, vocab: list[str]) -> tuple[tuple[str, ...], str | None]:
    """选牌奖励界面（评测与训练整局都记，2026-10-29 起训练也记）：提供的牌（词表名去掉 CARD. 前缀，按候选顺序）与选中的牌（跳过等其他选项为 None）。"""
    names, picked = [], None
    for k in range(o.num_actions):
        if int(o.cand_ints[k][0]) == ActionKind.PICK_CARD_REWARD:
            n = cand_name(o, k, vocab).removeprefix("CARD.")
            names.append(n)
            if k == a:
                picked = n
    return tuple(names), picked


def ancient_offer(o, a: int, vocab: list[str]) -> tuple[tuple[str, ...], str | None] | None:
    """古神（先古）三选一遗物（2026-10-27 起记录）：事件里至少两个选项各附带一件遗物时，返回 (这些遗物，去掉 RELIC. 前缀、按候选顺序,
    选中的那件；选了不带遗物的选项为 None)；不是这种界面返回 None。涅奥与各幕开头的古神都是这样的界面。"""
    if o.decision != DecisionKind.EVENT:
        return None
    rel = {}
    for k in range(o.num_actions):
        if int(o.cand_ints[k][0]) == ActionKind.EVENT_OPTION and int(o.cand_ints[k][1]) >= 0:
            r = int(o.tok_ints[int(o.cand_ints[k][1]), 4])
            if 0 < r < len(vocab):
                rel[k] = vocab[r].removeprefix("RELIC.")
    if len(rel) < 2:
        return None
    return tuple(rel.values()), rel.get(a)


def offer_counts(offers: dict) -> dict[str, list[int]]:
    """一局的三选一记录 → {名字: [第1/2/3幕提供次数, 第1/2/3幕选中次数]}；"_SCREEN" 记各幕界面数与没选的次数。
    offers 以 (层数, 提供的东西) 为键，同一界面离开又回来再选，只按最后一次算。选牌奖励（评测的 cards）与古神遗物都用它。"""
    out: dict[str, list[int]] = {}
    for (_, names), (act, picked) in offers.items():
        if not names:
            continue
        act = min(max(act, 0), 2)
        scr = out.setdefault("_SCREEN", [0] * 6)
        scr[act] += 1
        scr[3 + act] += picked is None
        for n in names:
            out.setdefault(n, [0] * 6)[act] += 1
        if picked is not None:
            out[picked][3 + act] += 1
    return out


def merge_counts(items) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for c in items:
        for n, v in (c or {}).items():
            acc = out.setdefault(n, [0] * len(v))
            for j, x in enumerate(v):
                acc[j] += x
    return out


def frame_sig(o) -> int:
    """一帧的签名（决策记录 267）：记录、记录特征与候选三张表的 64 位摘要。引擎确定，同种子、同样的动作走到的同一局面签名相同；
    头部不算（第 12、14 项按进程累计）。0 留作“没有签名”。"""
    h = hashlib.blake2b(digest_size=8)
    for a in (o.tok_ints, o.tok_feats, o.cand_ints):
        h.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(h.digest(), "little", signed=True) or 1


def is_macro(o) -> bool:
    """整局里战斗之外的决策：选路线、抓牌、事件、商店、休息处等。"""
    return not o.in_combat and o.decision not in (DecisionKind.COMBAT, DecisionKind.GAME_OVER, DecisionKind.STUCK)


# 牌组大小分档的上界：≤15、16–20、21–25、26–30、31–35、≥36（Boss 练习胜率、评测的节点分布都按这一档）
DECK_BINS = (15, 20, 25, 30, 35)


def deck_bin(n: int) -> int:
    return int(np.searchsorted(DECK_BINS, n, side="left"))


def potions_held(o) -> int:
    return int(((o.tok_ints[:, 0] == TokenKind.POTION) & (o.tok_ints[:, 2] == Zone.ALLY)).sum())


def relics_held(o) -> int:
    return int(((o.tok_ints[:, 0] == TokenKind.RELIC) & (o.tok_ints[:, 2] == Zone.ALLY)).sum())


def choice_key(o, a: int, vocab: list[str]) -> str:
    """局外决策的选择归类成“决策:动作:对象类别”，如 REST_SITE:REST_OPTION:REST:HEAL、CARD_REWARD:CARD_REWARD_ALT:ALT:SKIP、
    MAP:MAP_MOVE:MAPNODE:Elite；卡牌、遗物、药水、事件选项只保留类别（CARD、RELIC、POTION、EVENTOPT），不展开到具体哪一张。"""
    name = cand_name(o, a, vocab)
    if name.startswith("EVENTOPT:"):
        name = "EVENTOPT"
    elif "." in name and ":" not in name:
        name = name.split(".")[0]
    return f"{o.decision.name}:{ActionKind(int(o.cand_ints[a][0])).name}:{name}"


# 无负面效果的遗物（决策记录 160、162）：名单在 engine/catalog/no_downside_relics.txt（引擎也读它，在奖励界面与宝箱里自动拿这些遗物），
# 91 件：奖励界面与宝箱能给故障机器人的 93 件遗物去掉佛珠手链、石化蟾蜍两件有取舍的。
NO_DOWNSIDE_RELICS = frozenset(
    l.strip() for l in (Path(__file__).resolve().parents[2] / "engine/catalog/no_downside_relics.txt").read_text(encoding="utf-8").splitlines()
    if l.strip() and not l.startswith("#"))


def skipped_free(o, a: int, vocab: list[str]) -> tuple[int, int]:
    """这一步主动放弃的无负面奖励（决策记录 160）：（无负面遗物件数，金币奖励份数）。奖励界面点离开时数还剩的，宝箱选跳过时数可拿的遗物；
    其他情况为 (0, 0)。"""
    d, kind = o.decision, int(o.cand_ints[a][0])
    if d == DecisionKind.REWARDS and kind == ActionKind.LEAVE:
        take = ActionKind.TAKE_REWARD
    elif d == DecisionKind.TREASURE and kind == ActionKind.SKIP_RELIC:
        take = ActionKind.PICK_RELIC
    else:
        return 0, 0
    names = [cand_name(o, k, vocab) for k in range(o.num_actions) if int(o.cand_ints[k][0]) == take]
    return (sum(n.startswith("RELIC.") and n[6:] in NO_DOWNSIDE_RELICS for n in names), sum(n == "REWARD:GoldReward" for n in names))


def relic_offer(o, a: int, vocab: list[str]) -> tuple[list[str], list[int], str | None, bool] | None:
    """跳过遗物的探针（2026-10-28，决策记录 159）：奖励界面（领奖励 TAKE_REWARD 里的遗物）和宝箱（PICK_RELIC）这一步可拿的遗物，
    返回（遗物名列表〔去掉 RELIC.〕、对应候选下标、这一步拿的是哪件〔没拿为 None〕、这一步是否主动跳过〔奖励界面点离开、宝箱选跳过〕）；
    这一步没有可拿的遗物时为 None。商店不买、事件与古神的遗物不在此列（古神另见 ancient_offer）。"""
    d = o.decision
    if d == DecisionKind.REWARDS:
        take, leave = ActionKind.TAKE_REWARD, ActionKind.LEAVE
    elif d == DecisionKind.TREASURE:
        take, leave = ActionKind.PICK_RELIC, ActionKind.SKIP_RELIC
    else:
        return None
    ks = [k for k in range(o.num_actions) if int(o.cand_ints[k][0]) == take and cand_name(o, k, vocab).startswith("RELIC.")]
    if not ks:
        return None
    names = [cand_name(o, k, vocab).removeprefix("RELIC.") for k in ks]
    return names, ks, (names[ks.index(a)] if a in ks else None), int(o.cand_ints[a][0]) == leave


def relic_skip_detail(o, a: int, vocab: list[str], names: list[str], ks: list[int], probs) -> dict:
    """主动跳过遗物时的现场：局面、可拿的遗物、模型给每件遗物和“跳过”的概率、奖励界面上同时还剩什么。"""
    ti = o.tok_ints
    others = [cand_name(o, k, vocab) for k in range(o.num_actions) if k not in ks and k != a]
    return {"dec": o.decision.name, "act": int(o.act), "floor": int(o.floor), "hp": int(o.hp), "max_hp": int(o.max_hp), "gold": o.gold,
            "relics_held": relics_held(o), "potions": potions_held(o), "deck": int(((ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.DECK)).sum()),
            "offered": names, "p_take": [round(float(probs[k]), 4) for k in ks] if probs is not None else None,
            "p_skip": round(float(probs[a]), 4) if probs is not None else None, "others": others}


def cand_name(o, a: int, vocab: list[str]) -> str:
    """候选 a 涉及对象的词表名（如 CARD.ZAP）；候选本身没有编号时取它引用的记录的编号，都没有为 "-"。"""
    ci = o.cand_ints[a]
    vid = int(ci[3])
    if vid == 0 and 0 <= ci[1] < len(o.tok_ints):
        vid = int(o.tok_ints[ci[1], 1])
    return vocab[vid] if 0 < vid < len(vocab) else "-"


def _enemy_hp(o) -> dict:
    """敌方生物按怪物分组 → [（最大生命 + 后面形态的血量, 当前生命 + 后面形态的血量）, ...]（按出场顺序）；死了的当前算 0。
    多形态的怪（战斗计数记录子类型 1，所属记录为怪物）：特征 3 为后面形态的血量合计。"""
    ti, tf = o.tok_ints, o.tok_feats
    later = {int(ti[j, 3]): float(tf[j, 3]) for j in np.flatnonzero((ti[:, 0] == TokenKind.COMBAT_STAT) & (ti[:, 2] == Zone.ENEMY) & (tf[:, 0] == 1))}
    out: dict = {}
    for j in np.flatnonzero((ti[:, 0] == TokenKind.CREATURE) & (ti[:, 2] == Zone.ENEMY)):
        f = tf[j]; rest = later.get(int(j), 0.0)
        out.setdefault(int(ti[j, 1]), []).append((float(f[1]) + rest, (float(f[0]) if f[3] else 0.0) + rest))
    return out


def _enemy_left(o) -> float:
    """活着的敌人剩余生命占最大生命的比例（同 tools/sim_pimc.enemy_left）；没有敌人记录时为 0。"""
    ti, tf = getattr(o, "tok_ints", None), getattr(o, "tok_feats", None)
    if ti is None or tf is None or not len(ti):
        return 0.0
    k = (ti[:, 0] == int(TokenKind.CREATURE)) & (tf[:, 5] == 0) & (tf[:, 3] > 0)
    hp, mx = float(tf[k, 0].sum()), float(tf[k, 1].sum())
    return hp / mx if mx > 0 else 0.0
