"""按等价动作合并的贪心（第十二份外部评审，决策记录 205）。

策略给每个候选一个概率。手里有两张一模一样的牌时，“打这张牌”被拆成两个候选、各占一份概率：
两张启动流程各 31.7%、结束回合 36.7%，逐候选取最大会选结束回合，而“打一张启动流程”合计 63.4%。
训练按分布采样，同类候选被抽中的总机会就是合计概率，不受影响；只有贪心出手（评测、复测、双 Boss 卷、直播）会偏。

这里把观测上完全分不出的候选并成一类：候选的类型、动作键、保留列、特征都相同；候选引用的对象 A（牌、药水等）按内容比较
——记录类型、词表 ID、区域、所属记录、附加编号、全部记录特征，以及挂在它上面的全部附加记录（附魔失效、苦痛、费用有效期、重放、副本等，
各自的 ID 与特征）；对象 B（目标生物、地图节点等）必须是同一条记录，不按内容合并（两只一样的怪站位不同，打谁不一样）。
合计概率最大的一类里，执行下标最小的那个候选。

动作去重（Action Deduplication，TrainConfig.action_dedup，默认关）用的是同一个等价键：同一类里只留下标最小的代表候选进网络打分，
其余候选的对数几率为 −inf（概率 0），见 features.collate_ragged。equivalence_classes（逐帧）是等价键的定义；
equivalence_classes_ragged（整批向量化）必须与它逐个候选给出相同的类，python/tests/test_action_dedup.py 在真实帧与合成帧上核对。
"""
from __future__ import annotations

import numpy as np
import torch


def greedy_index(logits):
    """First finite candidate within 1e-4 of the row maximum, along the last axis."""
    scores = torch.as_tensor(logits).to(torch.float64)
    valid = scores.isfinite()
    if not valid.any(dim=-1).all():
        raise ValueError("greedy evaluation requires a finite candidate")
    best = scores.masked_fill(~valid, -torch.inf).amax(dim=-1, keepdim=True)
    return (valid & (best - scores <= 1e-4)).to(torch.uint8).argmax(dim=-1)


def _content(o, j: int, kids: dict[int, list[int]]) -> tuple:
    """记录 j 的内容键：类型、ID、区域、所属记录、附加编号、全部特征，加上挂在它上面的附加记录（按内容排序）。"""
    ti, tf = o.tok_ints, o.tok_feats
    att = tuple(sorted((int(ti[k, 0]), int(ti[k, 1]), tf[k].tobytes()) for k in kids.get(j, ())))
    return (int(ti[j, 0]), int(ti[j, 1]), int(ti[j, 2]), int(ti[j, 3]), int(ti[j, 4]), tf[j].tobytes(), att)


def equivalence_classes(o) -> list[int]:
    """每个候选所属的类（类号为这一类里下标最小的候选）。"""
    n = o.num_actions
    ti = o.tok_ints
    kids: dict[int, list[int]] = {}
    for k in np.flatnonzero(ti[:, 3] >= 0):
        kids.setdefault(int(ti[k, 3]), []).append(int(k))
    ci, cf = o.cand_ints, o.cand_feats
    first: dict[tuple, int] = {}
    cls = []
    for c in range(n):
        a, b = int(ci[c, 1]), int(ci[c, 2])
        key = (int(ci[c, 0]), int(ci[c, 3]), int(ci[c, 4]), cf[c].tobytes(), _content(o, a, kids) if a >= 0 else None, b)
        cls.append(first.setdefault(key, c))
    return cls


def merged_argmax(o, probs: np.ndarray) -> int:
    """按类合计概率取最大的一类，返回这一类里下标最小的候选；没有重复候选时与逐候选 argmax 相同。
    动作去重打开时（TrainConfig.action_dedup）重复候选的概率已是 0、代表候选拿到这一类的全部概率，这里等同逐候选 argmax（空操作）。"""
    n = o.num_actions
    p = np.asarray(probs[:n], dtype=np.float64)
    cls = equivalence_classes(o)
    if len(set(cls)) == n:
        with np.errstate(divide="ignore"):
            return int(greedy_index(np.log(p)))
    tot = np.zeros(n)
    np.add.at(tot, np.asarray(cls), p)
    with np.errstate(divide="ignore"):
        return int(greedy_index(np.log(tot)))


# ---------------------------------------------------------------- 整批向量化（动作去重的组批用）

def _row_ids(*cols: np.ndarray) -> np.ndarray:
    """各列按行拼成字节串后的编号：两行字节完全相同 ⇔ 编号相同（np.unique 的反查下标，单射）。"""
    n = len(cols[0])
    if n == 0:
        return np.zeros(0, np.int64)
    parts = [np.ascontiguousarray(np.asarray(c).reshape(n, -1)).view(np.uint8).reshape(n, -1) for c in cols]
    w = sum(p.shape[1] for p in parts)
    if n >= _HASH_MIN_ROWS:
        # 先按 64 位散列分组，再逐字节核对（2026-12-12）：按字节串排序的 np.unique 在几千行 × 一百多字节时占动作去重的大半。
        # 每行散列相同的归一组，组内每行都与本组第一行逐字节相同才算数（单射照旧成立）；有一行对不上（散列碰撞）就退回按字节串排序。
        # 编号的大小顺序与按字节串排序的不同，但调用方只用“相同 ⇔ 编号相同”（equivalence_classes_ragged 的结果与编号怎么排无关）
        m = np.zeros((n, -(-w // 8) * 8), np.uint8)
        np.concatenate(parts, 1, out=m[:, :w])
        q = m.view(np.uint64)
        h = q @ _hash_mult(q.shape[1])       # 无符号 64 位回绕的乘加
        _, first, inv = np.unique(h, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        if bool((q == q[first[inv]]).all()):
            return inv.astype(np.int64)
        m = np.ascontiguousarray(m[:, :w])
    else:
        m = np.ascontiguousarray(np.concatenate(parts, 1))
    v = m.view(np.dtype((np.void, m.shape[1]))).ravel()
    return np.unique(v, return_inverse=True)[1].reshape(-1).astype(np.int64)


_HASH_MIN_ROWS = 64     # _row_ids 走散列分组的最少行数（更少时按字节串排序本来就快）
_HASH_MULT: list = [np.zeros(0, np.uint64)]


def _hash_mult(k: int) -> np.ndarray:
    """_row_ids 的散列系数：k 个固定的 64 位奇数（固定种子，进程间一致；只影响分组的快慢，不影响结果）。"""
    if len(_HASH_MULT[0]) < k:
        _HASH_MULT[0] = np.random.default_rng(0x5EED).integers(0, 1 << 63, size=max(k, 64), dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    return _HASH_MULT[0][:k]


def equivalence_classes_ragged(r, on: np.ndarray | None = None) -> np.ndarray:
    """整批（features.Ragged）的等价类，与逐帧的 equivalence_classes 逐个候选相同：返回 [ΣM]，每个候选所属类的代表候选在整批里的下标
    （代表 = 本步同一类里下标最小的候选）。on[N] 为假的步不合并（每个候选自成一类）。全向量化，没有逐步的 Python 循环：
    记录、附加记录、候选都按字节内容经 np.unique 编号（单射，所以与按 tobytes 比较完全一致，不是哈希）；
    挂在同一记录上的附加记录（多重集合）按编号排序后逐位折叠成一个编号，再与附加记录数一起进内容键。"""
    N = len(r.header)
    n_cand = np.diff(r.cand_off); n_tok = np.diff(r.tok_off)
    C = len(r.cand_ints)
    out = np.arange(C, dtype=np.int64)
    step_c = np.repeat(np.arange(N), n_cand)
    use = n_cand[step_c] > 1
    if on is not None:
        use &= np.asarray(on, bool)[step_c]
    sel = np.flatnonzero(use)
    if not len(sel):
        return out
    ci, cf, st = r.cand_ints[sel].astype(np.int64), r.cand_feats[sel], step_c[sel]
    ti, tf = r.tok_ints, r.tok_feats
    a_loc = ci[:, 1]
    a_ok = (a_loc >= 0) & (a_loc < n_tok[st])
    a_glob = np.where(a_ok, r.tok_off[st] + a_loc, -1)
    refd = np.unique(a_glob[a_ok])                       # 被候选引用为对象 A 的记录（整批下标）
    # 挂在这些记录上的附加记录：所属记录（本步内下标）换成整批下标
    own = ti[:, 3].astype(np.int64)
    kid = np.flatnonzero(own >= 0)
    if len(kid) and len(refd):
        step_t = np.searchsorted(r.tok_off, kid, side="right") - 1
        par = r.tok_off[step_t] + own[kid]
        ok = (own[kid] < n_tok[step_t]) & np.isin(par, refd)
        kid, par = kid[ok], par[ok]
    else:
        kid = par = np.zeros(0, np.int64)
    # 附加记录的多重集合 → (个数, 折叠编号)：按 (所属, 内容编号) 排序，第 r 位的编号 = (前 r 位的编号, 第 r 个内容编号) 的编号
    n_kids = np.zeros(len(refd), np.int64); sig = np.zeros(len(refd), np.int64)
    if len(kid):
        kid_id = _row_ids(ti[kid][:, :2].astype(np.int64), tf[kid])
        pi = np.searchsorted(refd, par)
        order = np.lexsort((kid_id, pi))
        pi, kid_id = pi[order], kid_id[order]
        start = np.r_[True, pi[1:] != pi[:-1]]
        grp_first = np.flatnonzero(start)
        rank = np.arange(len(pi)) - grp_first[np.cumsum(start) - 1]
        np.add.at(n_kids, pi, 1)
        for k in range(int(rank.max()) + 1):
            m = rank == k
            g = pi[m]
            sig[g] = _row_ids(np.stack([sig[g], kid_id[m]], 1)) + 1
    # 对象 A 的内容编号：类型、ID、区域、所属记录、附加编号、全部特征、附加记录多重集合
    a_cid = np.full(len(sel), -1, np.int64)
    if len(refd):
        rc = _row_ids(ti[refd].astype(np.int64), tf[refd], np.stack([n_kids, sig], 1))
        a_cid[a_ok] = rc[np.searchsorted(refd, a_glob[a_ok])]
    # 引用越界的 A（正常的帧不会有）：按原始下标区分，不与任何别的候选合并
    a_raw = np.where(a_ok | (a_loc < 0), -1, a_loc)
    key = _row_ids(np.stack([st, ci[:, 0], ci[:, 3], ci[:, 4], a_cid, a_raw, ci[:, 2]], 1), cf)
    _, first = np.unique(key, return_index=True)        # 每类第一次出现（候选按步、步内下标排列，所以是下标最小的）
    rep_of_key = np.empty(int(key.max()) + 1, np.int64)
    rep_of_key[key[first]] = sel[first]
    out[sel] = rep_of_key[key]
    return out


def rep_actions(r, actions: np.ndarray, on: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """把每步的动作换成其等价类的代表候选（本步内下标）；返回 (新动作, 改了几步)。动作越界（没有这个候选）的步不改。"""
    a = np.asarray(actions, np.int64).copy()
    cls = equivalence_classes_ragged(r, on)
    n_cand = np.diff(r.cand_off)
    ok = (a >= 0) & (a < n_cand)
    g = r.cand_off[:-1][ok] + a[ok]
    new = cls[g] - r.cand_off[:-1][ok]
    changed = int((new != a[ok]).sum())
    a[ok] = new
    return a, changed
