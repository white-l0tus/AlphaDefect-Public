from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from sts2env.protocol import TokenKind, Zone

from .actor_obs import _enemy_hp, potions_held
from .catalog import Catalog
from .config import deck_size_ref
from .value_probe import reward_event

if TYPE_CHECKING:
    from .actor import Trajectory


def settle_discards(cfg, t: "Trajectory", o, scene_over: bool) -> None:
    """白丢药水的惩罚：丢了之后药水瓶数回升（领到新药水）就抵掉一次；离开场景（下一个选路线决策或对局结束）时还没抵掉的，
    每瓶在丢药水的那一步记 −potion_discard_penalty。"""
    h = potions_held(o)
    if t.pot_held is not None and h > t.pot_held:
        del t.pot_pending[:h - t.pot_held]
    t.pot_held = h
    if scene_over and t.pot_pending:
        for k in t.pot_pending:
            t.rewards[k] -= cfg.potion_discard_penalty
            reward_event(t, "potion_discard", -cfg.potion_discard_penalty, k)
        t.pot_wasted += len(t.pot_pending)
        t.pot_pending.clear()


def hp_potential(cfg, hp: float, max_hp: float, max_hp0: float) -> float:
    """血量势能 = run_hp_shaping × (当前最大生命 / 开局最大生命) × V(血量比例)，V(x) = x + hp_concavity × x(1 − x)。
    V(0) = 0、V(1) = 1，斜率从空血时的 1 + k 降到满血时的 1 − k：同样回 1 点血，血量越低加得越多；掉血同理。"""
    x = min(1.0, max(0.0, hp / max(1.0, max_hp)))
    return cfg.run_hp_shaping * max_hp / max_hp0 * (x + cfg.hp_concavity * x * (1.0 - x))


_RARE = None


def rare_mask() -> np.ndarray:
    """词表编号 → 是否为稀有（金卡，目录里 rarity 为 Rare 的卡牌，含无色稀有）。"""
    global _RARE
    if _RARE is None:
        cat = Catalog()
        rare = {e["key"] for e in cat.of("CARD") if e.get("rarity") == "Rare"}
        _RARE = np.array([k in rare for k in cat.vocab], bool)
    return _RARE


def deck_potential(cfg, o) -> float:
    """牌组势能：超出当前层上限的牌数受罚，已升级的卡、稀有卡加分（只在战斗外算：牌组区域只在战斗外输出）。"""
    g = o.tok_ints[:, 0] == TokenKind.GLOBAL
    size = float(o.tok_feats[g, 12][0]) if g.any() else 0.0
    ref = deck_size_ref(cfg.character)
    limit = ref[min(int(o.floor), len(ref) - 1)] + cfg.deck_size_margin
    deck = (o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.DECK)
    upgraded = int((o.tok_feats[deck, 3] > 0).sum())
    ids, mask = o.tok_ints[deck, 1], rare_mask()
    rare = int(mask[ids[(ids >= 0) & (ids < len(mask))]].sum())
    return -cfg.deck_over_coef * max(0.0, size - limit) + cfg.upgrade_coef * upgraded + cfg.rare_coef * rare


def milestone_scale(cfg, version: int) -> float:
    """里程碑奖励的系数（决策记录 271）：milestone_from 为 None 时为 1；否则从那一版起 milestone_ramp 版内由 1 线性降到 0。"""
    return 1.0 if cfg.milestone_from is None else 1.0 - ramp(cfg.milestone_from, cfg.milestone_ramp, version)


def ramp(start: int | None, span: int, version: int) -> float:
    """从 start 版起、span 版内由 0 线性升到 1（start 为 None 时为 0）。"""
    if start is None or version < start:
        return 0.0
    return 1.0 if span <= 0 else min(1.0, (version - start) / span)


def boss_score(t: "Trajectory", win: bool, dmg_weight: float, first: int = 0) -> float:
    """Boss 练习的成绩：打赢为 1，打输为 dmg_weight × 打掉的敌人血量比例。
    2026-10-29 起（决策记录 182）只算开场就在的敌人：每种怪最多算开场时的只数（按出场顺序；站位会因死亡、召唤错开，不用它认），
    中途召唤的其他怪分子分母都不算；多形态的怪按“当前生命 + 后面各形态的血量”算（原来打完第一形态后，
    第二形态的血量拿去和第一形态的最大生命比，部分分会失真）。first：从第几步算起（连打练习的第二场，决策记录 187）。"""
    if win:
        return 1.0
    start, end = _enemy_hp(t.obs[first]), _enemy_hp(t.obs[-1])
    total = sum(m for v in start.values() for m, _ in v)
    left = sum(c for k, v in start.items() for _, c in end.get(k, [])[:len(v)])
    return dmg_weight * float(np.clip(1 - left / total, 0, 1)) if total > 0 else 0.0
