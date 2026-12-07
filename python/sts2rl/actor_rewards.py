from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from sts2env.protocol import TokenKind, Zone

from .actor_obs import _enemy_hp, potions_held, relics_held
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


# ---- 采集进程 receive() / _finish() 里的奖励块（Wave 2B 原样抽出，设计书 §4.4：语句顺序即数值，t.rewards[-1] 的累加顺序不变）----


def shape_hp_relic(cfg, t: "Trajectory", o) -> None:
    """① 整局非首帧：血量势能与遗物势能的变化记在导致变化的那一步（receive() 内原样抽出）。"""
    phi = hp_potential(cfg, o.hp, o.max_hp, t.max_hp)
    if phi != t.hp_last:                                          # 血量塑形：势能变化记在导致变化的那一步
        reward_event(t, "hp_potential", phi - t.hp_last)
        t.rewards[-1] += phi - t.hp_last; t.hp_shaped += phi - t.hp_last; t.hp_last = phi
    phi = cfg.relic_coef * relics_held(o)
    if phi != t.relic_phi:                                        # 遗物势能：记在拿到（失去）遗物的那一步
        reward_event(t, "relic_potential", phi - t.relic_phi)
        t.rewards[-1] += phi - t.relic_phi; t.relic_shaped += phi - t.relic_phi; t.relic_phi = phi


def boss3_first_reward(cfg, t: "Trajectory", o, act: str) -> None:
    """② Boss 战结束（已记进 t.bosses）：第三幕第一个 Boss 的里程碑奖励与中途余血奖励（receive() 内原样抽出）。act 为 t.cb_key 的幕。"""
    # 第三幕（A10 连打两个 Boss）打赢第一个、局还没结束：里程碑奖励（2026-10-26 起，默认 0）
    if act == "2" and not o.done and sum(1 for b in t.bosses if b[0].startswith("2:")) == 1:
        ms = milestone_scale(cfg, t.version); t.ms_full += cfg.act3_boss_reward
        t.rewards[-1] += ms * cfg.act3_boss_reward
        reward_event(t, "boss3_first", ms * cfg.act3_boss_reward)
        # 第三幕中途余血奖励（config.boss3_hp_coef，铁甲战士决策记录第 25 条）：按进第二个 Boss 时“不加血时还剩几成血”给
        if cfg.boss3_hp_coef:
            bh = int((getattr(t, "req", None) or {}).get("bonus_hp", 0))
            frac = min(1.0, max(0.0, (int(o.hp) - bh) / max(1, int(o.max_hp) - bh)))
            t.rewards[-1] += cfg.boss3_hp_coef * frac
            reward_event(t, "boss3_hp", cfg.boss3_hp_coef * frac)
            t.choices["BOSS3_HP:n"] += 1; t.choices["BOSS3_HP:hp"] += int(o.hp); t.choices["BOSS3_HP:frac"] += frac


def milestone_rewards(cfg, t: "Trajectory", o) -> None:
    """③ 爬层与进入下一幕的里程碑奖励，记在导致它的那一步（receive() 内原样抽出）。"""
    if o.floor > t.floor:
        ms = milestone_scale(cfg, t.version); t.ms_full += cfg.floor_reward * (o.floor - t.floor)
        t.rewards[-1] += ms * cfg.floor_reward * (o.floor - t.floor)   # 记在导致爬层的那一步
        reward_event(t, "floor", ms * cfg.floor_reward * (o.floor - t.floor))
        t.floor = o.floor
    for a in range(t.act + 1, o.act + 1):                         # 进入下一幕 = 打过了上一幕的 Boss
        r_ = {1: cfg.act1_boss_reward, 2: cfg.act2_boss_reward}.get(a, 0.0); ms = milestone_scale(cfg, t.version); t.ms_full += r_
        t.rewards[-1] += ms * r_
        reward_event(t, f"boss{a}", ms * r_)


def shape_deck(cfg, t: "Trajectory", o) -> None:
    """④ 整局战斗外有决策的帧：牌组势能的变化记在上一步（receive() 内原样抽出）。"""
    if not o.in_combat and not o.done and o.num_actions > 0:
        phi = deck_potential(cfg, o)
        if t.deck_phi is not None and t.rewards:
            reward_event(t, "deck_potential", phi - t.deck_phi)
            t.rewards[-1] += phi - t.deck_phi; t.deck_shaped += phi - t.deck_phi
        t.deck_phi = phi


def settle_terminal(cfg, t: "Trajectory", final, win: bool, run: bool) -> None:
    """⑤ 对局结束的终局结算（_finish() 内原样抽出）：整局的势能归零、通关奖励、里程碑补回；连打练习与单场战斗练习的胜负奖励。
    run 为 t.mode == MODE_RUN（MODE_RUN 留在 actor.py）。"""
    if run:
        if t.wp_last is not None:       # 胜率势能：对局结束时 Φ = 0
            reward_event(t, "winprob_potential_terminal", -t.wp_last)
            t.rewards[-1] -= t.wp_last; t.wp_shaped -= t.wp_last
        if t.pg_last is not None:       # 进度势能：对局结束时（输赢都算）Φ = 0
            reward_event(t, "progress_potential_terminal", -t.pg_last)
            t.rewards[-1] -= t.pg_last; t.pg_shaped -= t.pg_last
        if t.bv_last is not None:       # 构筑价值势能：对局结束时（输赢都算）Φ = 0
            reward_event(t, "buildvalue_potential_terminal", -t.bv_last)
            t.rewards[-1] -= t.bv_last; t.bv_shaped -= t.bv_last
        if win:
            # 打赢第三幕第二个 Boss 就是通关：通关奖励之外另加一笔里程碑（2026-10-26 起，用户决定单列；默认 0）
            t.rewards[-1] += cfg.victory_reward + cfg.act3_boss2_reward
            reward_event(t, "victory", cfg.victory_reward)
            reward_event(t, "boss3_second", cfg.act3_boss2_reward)
            # 通关余血奖励（config.victory_hp_bonus，铁甲战士决策记录第 24 条）：通关时余血大于门槛才给。
            # 终局帧的血量恒为 0（胜利后剧情“击杀”玩家，见引擎 GameShim 记胜负处的注释；评测逐局 hp_delta 全是 −0.8），
            # 所以取终局前最后一个血量大于 0 的决策帧（通关局是最后那场 Boss 战里打出致命一击之前的那一帧；之后的燃烧之血回血不算）
            if cfg.victory_hp_bonus:
                hp_end = next((int(o.hp) for o in reversed(t.obs) if int(o.hp) > 0), 0)
                ok = hp_end > cfg.victory_hp_margin
                t.choices["VICTORY_HP:ok" if ok else "VICTORY_HP:low"] += 1
                t.choices["VICTORY_HP:sum"] += hp_end
                if ok:
                    t.rewards[-1] += cfg.victory_hp_bonus
                    reward_event(t, "victory_hp", cfg.victory_hp_bonus)
            back = (1.0 - milestone_scale(cfg, t.version)) * t.ms_full     # 撤掉的里程碑在通关时补回（决策记录 271），通关局的回报不变
            if back:
                t.rewards[-1] += back
                reward_event(t, "milestone_back", back)
    elif t.spec.get("next_encounter"):
        # 连打练习（决策记录 187）：只按两场的总结果结算。两场都赢 = 这一幕打完（即通关），同 Boss 打赢；
        # 输了按进度给部分分：（打过的场数 + 输的那场打掉的血量比例）/ 2 × boss_dmg_coef，死在第二场总比死在第一场高。
        # 中途不扣血、不计药水：第一场省下的血和药水值多少，由第二场的胜负直接定价
        if t.stage2 is None and int(getattr(final, "header", [0] * 24)[23]) >= 1:
            t.stage2 = len(t.obs)       # 第二场一开打就死了（没有决策点）：算打到了第二场，部分分为 0
        if win:
            t.rewards[-1] += cfg.win_reward + cfg.boss_win_bonus
        else:
            done = 0.0 if t.stage2 is None else 1.0
            part = boss_score(t, False, 1.0, first=t.stage2) if t.stage2 is not None and t.stage2 < len(t.obs) else \
                (0.0 if t.stage2 is not None else boss_score(t, False, 1.0))
            t.rewards[-1] += cfg.lose_reward + cfg.boss_dmg_coef * (done + part) / 2
    else:
        if win and t.spec.get("slot") == "boss":
            t.rewards[-1] += cfg.boss_win_bonus
        # Boss 战用药水不扣分（2026-10-25 起，用户决定：药水一般留到 Boss 战用）；Boss 名额、真实快照与按进度抽到的 Boss 遭遇都算
        is_boss = t.spec.get("slot") == "boss" or t.spec.get("room") == "Boss" or str(t.spec.get("encounter", "")).lower() == "boss"
        is_elite = t.spec.get("room") == "Elite" or str(t.spec.get("encounter", "")).lower() == "elite"
        # 打输的 Boss 战按打掉的敌人血量比例给部分分（见 boss_score），让输局之间也分得出好坏
        if is_boss and not win and cfg.boss_dmg_coef > 0:
            t.rewards[-1] += cfg.boss_dmg_coef * boss_score(t, False, 1.0)
        t.rewards[-1] += (cfg.win_reward if win else cfg.lose_reward) + cfg.hp_coef * (final.hp - t.hp_start) / t.max_hp \
            - (0.0 if is_boss or (cfg.elite_potion_free and is_elite) else cfg.potion_coef * t.potions)
