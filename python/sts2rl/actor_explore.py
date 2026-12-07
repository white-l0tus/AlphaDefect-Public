from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

from .actor_obs import ancient_offer

if TYPE_CHECKING:
    from .actor import Trajectory


EXPLORE_KINDS = {DecisionKind.CARD_REWARD: "card_reward", DecisionKind.SHOP: "shop", DecisionKind.REST_SITE: "rest",
                 DecisionKind.EVENT: "event", DecisionKind.CARD_SELECT: "card_select", DecisionKind.MAP: "map"}


def explore_spec(o, vocab: list[str], probs: dict, temper: dict | None = None) -> tuple | None:
    """这个界面的强制探索规则：(类别, 改选概率, 古神三选一时带遗物的选项掩码否则 None, 温度改选参数 (T, ε) 否则 None)；不会改选时返回 None。
    古神三选一（ancient_offer）只在带遗物的其他选项里选；其余类别在除抽中动作以外的全部合法选项里选。
    temper（config.explore_temper，决策记录 202）里有这个类别时，替代项按 swap_dist 抽，否则均匀抽。"""
    if o.num_actions < 2:
        return None
    if ancient_offer(o, 0, vocab) is not None:
        kind = "ancient"
        rel = np.array([int(o.cand_ints[k][0]) == ActionKind.EVENT_OPTION and int(o.cand_ints[k][1]) >= 0
                        and 0 < int(o.tok_ints[int(o.cand_ints[k][1]), 4]) < len(vocab) for k in range(o.num_actions)])
    else:
        kind, rel = EXPLORE_KINDS.get(o.decision), None
    p = probs.get(kind, 0.0) if kind else 0.0
    tp = (temper or {}).get(kind)
    return (kind, p, rel, None if tp is None else (float(tp[0]), float(tp[1]))) if p > 0 else None


def swap_dist(pi: np.ndarray, pool: list[int], tp: tuple[float, float]) -> np.ndarray:
    """温度改选（决策记录 202）：替代项 pool 上的抽取概率 = (1 − ε)·π^(1/T) 归一 + ε / |pool|。π 在 pool 上全为 0 时退为均匀。"""
    t, eps = tp
    w = np.power(np.maximum(pi[pool], 0.0), 1.0 / t)
    s = w.sum()
    base = w / s if s > 0 else np.full(len(pool), 1.0 / len(pool))
    return (1 - eps) * base + eps / len(pool)


def _with_valid(rel: np.ndarray | None, valid: np.ndarray | None) -> np.ndarray | None:
    """动作去重（config.action_dedup）：可改选的选项再限定在代表候选上（valid 为 features.dedup_valid 的结果；None 为不限定）。"""
    if valid is None:
        return rel
    return np.asarray(valid, bool) if rel is None else (np.asarray(rel, bool) & np.asarray(valid, bool))


def explore_choice(o, a: int, vocab: list[str], probs: dict, rng, spec=None, pi: np.ndarray | None = None,
                   valid: np.ndarray | None = None) -> tuple[str, int] | None:
    """强制探索（config.explore_probs）：这一步要改选时返回 (类别, 改选的动作)，否则 None。spec 为 explore_spec 的结果（不给就现算，
    这时不用温度改选）。温度改选的类别要给 pi（策略在全部合法动作上的概率，与 explore_logmu 用的同一份）。
    valid：动作去重打开且这一帧有重复候选时为代表候选的掩码，改选只在代表候选里选（重复候选的对数几率是 −inf，选了学习端的比率会是 0 / NaN）。"""
    spec = spec if spec is not None else explore_spec(o, vocab, probs)
    if spec is None:
        return None
    kind, p, rel, tp = spec
    rel = _with_valid(rel, valid)
    pool = [k for k in range(o.num_actions) if k != a and (rel is None or rel[k])]
    if not pool or rng.random() >= p:
        return None
    if tp is None:
        return kind, int(pool[int(rng.integers(len(pool)))])
    return kind, int(pool[int(rng.choice(len(pool), p=swap_dist(np.asarray(pi, np.float64), pool, tp)))])


def explore_logmu(pi: np.ndarray, b: int, spec, valid: np.ndarray | None = None) -> float:
    """强制探索下动作 b 实际被选的概率（行为分布 μ）的对数（决策记录 197）。pi 为策略在全部合法动作上的概率。
    策略抽中 a 后以概率 p 换成 pool(a) 里按 q_a 抽的一个：μ(b) = Σ_a π(a)·[(1−p)·1(b = a) + p·q_a(b)]。
    均匀改选 q_a = 1 / |pool(a)|：一般类别 pool(a) 为 a 以外的全部选项，μ(b) = (1−p)π(b) + p(1−π(b))/(n−1)；古神三选一 pool(a) 为 a 以外带遗物的选项。
    温度改选（决策记录 202）q_a 为 swap_dist(π, pool(a))，逐个 a 加总（局外界面选项少，n² 的开销可以忽略）。
    valid（动作去重，同 explore_choice）：pool(a) 再限定在代表候选上；重复候选的 π 为 0，按 rel 的公式算。"""
    _, p, rel, tp = spec
    rel = _with_valid(rel, valid)
    n = len(pi)
    if tp is not None:
        mu = 0.0
        for a in range(n):
            pool = [k for k in range(n) if k != a and (rel is None or rel[k])]
            if not pool:
                mu += pi[a] * (a == b)
                continue
            mu += pi[a] * (1 - p) * (a == b)
            if b in pool:
                mu += pi[a] * p * swap_dist(pi, pool, tp)[pool.index(b)]
    elif rel is None:
        mu = (1 - p) * pi[b] + p * (1 - pi[b]) / (n - 1)
    else:
        size = rel.sum() - rel.astype(np.int64)         # 抽中 a 时可换的选项数
        share = np.where(size > 0, pi / np.maximum(size, 1), 0.0)
        stay = np.where(size > 0, 1 - p, 1.0)            # 没得换的（理论上不会有）原样保留
        mu = stay[b] * pi[b] + (p * (share.sum() - share[b]) if rel[b] else 0.0)
    return float(np.log(max(mu, 1e-12)))


def combat_explore_spec(o, t: "Trajectory", vocab: list[str], table: dict, room: str | None, gate: dict) -> tuple | None:
    """战斗定向探索（config.combat_explore，决策记录 238）这一步的规则：(名单牌名, 各自的出牌候选, 各自的举手概率)；不抽签时返回 None。
    名单牌按 table[牌][room] 取概率，只收只有一个出牌候选的（有目标的牌、手里同名的有两张都不收）。这一回合第一次有名单牌可打时记下
    t.cx_key（层数、第几场 header[23]、回合），同一回合后面的决策不再抽签；门关（现在结束回合预计掉血不低于当前生命的 loss_frac，或本回合能杀光
    全部敌人）时这一回合也算抽过、不改，返回 None。"""
    if not table or room is None or not o.in_combat or o.decision != DecisionKind.COMBAT:
        return None
    g = np.flatnonzero(o.tok_ints[:, 0] == TokenKind.GLOBAL)
    key = (int(o.floor), int(o.header[23]), int(o.tok_feats[g[0], 9]) if len(g) else -1)     # 回合数是全局记录的特征 9（回放里的 g[7]）
    if t.cx_key == key:
        return None
    cand: dict[str, list[int]] = {}
    for k in range(o.num_actions):
        if int(o.cand_ints[k, 0]) != ActionKind.PLAY_CARD:
            continue
        tok = int(o.cand_ints[k, 1])
        vid = int(o.tok_ints[tok, 1]) if tok >= 0 else 0
        name = vocab[vid] if 0 < vid < len(vocab) else None
        if name is not None and float((table.get(name) or {}).get(room, 0.0)) > 0:
            cand.setdefault(name, []).append(k)
    picks = [(n, ks[0]) for n, ks in cand.items() if len(ks) == 1]
    if not picks:
        return None
    t.cx_key = key
    kind, tf = o.tok_ints[:, 0], o.tok_feats
    cre = np.flatnonzero(kind == TokenKind.CREATURE)
    me = [j for j in cre if tf[j, 5]]
    if me and gate.get("loss_frac") is not None and tf[me[0], 17] >= float(gate["loss_frac"]) * tf[me[0], 0]:
        return None
    foes = [j for j in cre if int(o.tok_ints[j, 2]) == Zone.ENEMY and tf[j, 3]]
    if gate.get("kill") and foes and all(tf[j, 19] >= 1 for j in foes):
        return None
    names = [n for n, _ in picks]
    return names, np.array([k for _, k in picks], np.int64), np.array([float(table[n][room]) for n in names], np.float64)


def combat_explore_valid(spec, valid: np.ndarray | None):
    """动作去重时去掉 spec 里不是代表候选的名单牌（名单牌只收只有一个出牌候选的，所以按理都是代表；这里只是保险）；都去掉了返回 None。"""
    if valid is None:
        return spec
    names, ks, ps = spec
    m = np.asarray(valid, bool)[ks]
    if m.all():
        return spec
    if not m.any():
        return None
    return [n for n, ok in zip(names, m) if ok], ks[m], ps[m]


def combat_explore_q(ps: np.ndarray) -> tuple[np.ndarray, float]:
    """举手抽签：每张牌独立以 ps[i] 举手，有人举手就在举手的牌里均匀选一张。返回 (q：最后选到各张牌的概率, q_any：有人举手的概率)。
    对举手集合 S 枚举：q_c = Σ_{S∋c} Π_{i∈S} p_i · Π_{i∉S} (1 − p_i) / |S|。名单牌只有几张，2^n 可以忽略。"""
    n = len(ps)
    q = np.zeros(n)
    for m in range(1, 1 << n):
        s = [i for i in range(n) if m >> i & 1]
        w = float(np.prod([ps[i] if m >> i & 1 else 1 - ps[i] for i in range(n)]))
        q[s] += w / len(s)
    return q, float(1 - np.prod(1 - ps))


def combat_explore_choice(a: int, spec, rng) -> tuple[str, int] | None:
    """战斗定向探索：要改选时返回 (牌名, 改选的动作)，否则 None。策略抽中的 a 已经是名单牌时不改（也不抽签）。"""
    names, ks, ps = spec
    if a in ks:
        return None
    up = np.flatnonzero(rng.random(len(ps)) < ps)
    if not len(up):
        return None
    j = int(up[int(rng.integers(len(up)))])
    return names[j], int(ks[j])


def combat_explore_logmu(pi: np.ndarray, b: int, spec) -> float:
    """战斗定向探索下动作 b 的行为概率 μ 的对数。π(P) 为名单牌候选的策略概率之和，q、q_any 见 combat_explore_q：
    b 在 P 里时 μ(b) = π(b) + (1 − π(P))·q_b，否则 μ(b) = π(b)·(1 − q_any)。"""
    _, ks, ps = spec
    q, q_any = combat_explore_q(ps)
    pp = float(pi[ks].sum())
    hit = np.flatnonzero(ks == b)
    mu = pi[b] + (1 - pp) * q[hit[0]] if len(hit) else pi[b] * (1 - q_any)
    return float(np.log(max(mu, 1e-12)))
