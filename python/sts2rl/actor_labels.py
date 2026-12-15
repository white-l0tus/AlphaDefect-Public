from __future__ import annotations

from collections import Counter

import numpy as np

from .actor_obs import _enemy_left
from .model import CO_POT_SLOTS, HP_DIST_BINS, held_potion_ids


def combat_aux_labels(obs: list, after) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """战斗短程辅助头的标签（决策记录 261）：逐步 [有没有标签, 本场战斗打赢没有, 从这一步到本场结束还要掉的血 / 这一步的最大生命]。
    一场战斗 = 连续的战斗中的步（头部 11），层数（7）或连打的第几场（23）变了另算一场；这场之后的下一步（没有就是 after：
    整局分段送出时为这一段之后的选路线帧，对局结束时为终局帧）已结束且没赢就是打输，结束血量记 0，否则取下一步的血量。
    整局每段都从选路线开始、在选路线之前送出，一场战斗不会跨段；下一步不明（卡住、缺血量）的那场不给标签。"""
    n = len(obs)
    m = np.zeros(n, bool); win = np.zeros(n, np.float32); hp = np.zeros(n, np.float32)

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None:
            done = bool(getattr(nxt, "done", False))
            vic = bool(getattr(nxt, "victory", False))
            lost = done and not vic
            # 승리(3막 2보스 격파) 시 엔진 종국 프레임의 hp는 연출상 0이므로 전투 마지막 결정 프레임의 hp를 사용
            end = 0 if lost else (int(obs[j].hp) if done and vic else int(nxt.hp))
            for k in range(i, j + 1):
                m[k] = True; win[k] = 0.0 if lost else 1.0
                hp[k] = float(np.clip((int(obs[k].hp) - end) / max(int(obs[k].max_hp), 1), -1.0, 1.0))
        i = j + 1
    return m, win, hp


def future_labels(obs: list, values, rewards, boot: float, after, H: int) -> tuple[np.ndarray, np.ndarray]:
    """候选未来读数头的标签（愚者决策记录第 25 条）：逐步 [有没有标签]、[走这一步之后 H 步的读数]。只给战斗步（头部 11），
    一场战斗的划分同 combat_aux_labels。第 t 步的窗口为 t … e，e = min(t + H − 1, 这场最后一步)：
      0 窗口优势：rewards[t..e] 之和 + 末端价值 − values[t]（末端价值：窗口没到这场结束取 values[e+1]；这场在窗口内结束时取这场之后下一步的价值，
        对局已结束为 0、下一步不在这一段里取 boot——同战斗收尾用战后价值自举）；
      1 血量变化 / 这一步的最大生命；2 敌人剩余生命比例的变化（这场在窗口内打赢时末端为 0、输掉时取这场最后一步的）；3 其间打赢；4 其间输掉。
    这场之后的下一步不明（卡住、缺血量）时这场不给标签。"""
    n = len(obs)
    m = np.zeros(n, bool); y = np.zeros((n, 5), np.float32)
    if not n or H <= 0:
        return m, y

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    cum = np.concatenate([[0.0], np.cumsum(np.asarray(rewards, np.float64))])
    left = [None] * n
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        if nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None:
            done = bool(getattr(nxt, "done", False))
            vic = bool(getattr(nxt, "victory", False))
            lost = done and not vic
            v_end = 0.0 if done else (float(values[j + 1]) if j + 1 < n else float(boot))
            for k in range(i, j + 1):
                if left[k] is None:
                    left[k] = _enemy_left(obs[k])
            for t in range(i, j + 1):
                e = min(t + H - 1, j)
                mx = max(int(obs[t].max_hp), 1)
                if e < j:
                    o2 = obs[e + 1]
                    y[t] = (cum[e + 1] - cum[t] + float(values[e + 1]) - float(values[t]), (int(o2.hp) - int(obs[t].hp)) / mx,
                            left[e + 1] - left[t], 0.0, 0.0)
                else:
                    hp_end = 0 if lost else (int(obs[j].hp) if done and vic else int(nxt.hp))
                    l_end = left[j] if lost else 0.0
                    y[t] = (cum[j + 1] - cum[t] + v_end - float(values[t]), (hp_end - int(obs[t].hp)) / mx, l_end - left[t],
                            0.0 if lost else 1.0, 1.0 if lost else 0.0)
                m[t] = True
        i = j + 1
    return m, y


def co_labels(obs: list, after) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """跳过稳赢战斗的结果头（model.CombatOutcomeHeads）的标签：每场赢下的整局战斗，在开战第一帧上记
    [有没有标签, 战后血量 / 开战时最大生命（截到 0–1）, 开战时的药水词表 ID（按帧里的先后，补 0 到 CO_POT_SLOTS）, 每瓶打完后用掉没有（1 / 0，不明为 −1）]。
    一场战斗的划分同 combat_aux_labels；战后那一帧是这场之后的下一步（没有就是 after），输了、卡住、缺血量的不给标签，
    整局结束的终局帧不看药水（药水标签记为不明）。"""
    n = len(obs)
    m = np.zeros(n, bool); hp = np.zeros(n, np.float32)
    vid = np.zeros((n, CO_POT_SLOTS), np.int64); y = np.full((n, CO_POT_SLOTS), -1.0, np.float32)

    def h(o, i: int) -> int:
        hd = getattr(o, "header", None)
        return int(hd[i]) if hd is not None and len(hd) > i else 0
    i = 0
    while i < n:
        if not h(obs[i], 11):
            i += 1; continue
        key = (h(obs[i], 7), h(obs[i], 23)); j = i
        while j + 1 < n and h(obs[j + 1], 11) and (h(obs[j + 1], 7), h(obs[j + 1], 23)) == key:
            j += 1
        nxt = obs[j + 1] if j + 1 < n else after
        done = bool(getattr(nxt, "done", False)) if nxt is not None else False
        vic = bool(getattr(nxt, "victory", False)) if nxt is not None else False
        if (nxt is not None and not getattr(nxt, "stuck", False) and getattr(nxt, "hp", None) is not None
                and not (done and not vic)):
            m[i] = True
            end_hp = int(obs[j].hp) if done and vic else int(nxt.hp)
            hp[i] = float(np.clip(end_hp / max(int(obs[i].max_hp), 1), 0.0, 1.0))
            vid[i] = held_potion_ids(obs[i])
            if not bool(getattr(nxt, "done", False)) and getattr(nxt, "tok_ints", None) is not None:
                end = Counter(int(x) for x in held_potion_ids(nxt) if x > 0)
                for s_, v in enumerate(vid[i]):
                    if v <= 0:
                        continue
                    kept = end.get(int(v), 0) > 0
                    if kept:
                        end[int(v)] -= 1
                    y[i, s_] = 0.0 if kept else 1.0
        i = j + 1
    return m, hp, vid, y


def risk_labels(obs, after, combat=True, room=True):
    """risk_y = 유효·포션·손실, room_y = 유효·사망·손실·포션. 미결 비전투 행은 -1."""
    from sts2env.protocol import TokenKind

    def pots(o):
        return np.count_nonzero(o.tok_ints[:, 0] == TokenKind.POTION)

    n = len(obs)
    out = {}
    if combat:
        risk = out["risk_y"] = np.zeros((n, 3), np.float32)
    if room:
        rooms = out["room_y"] = np.zeros((n, 4), np.float32)
    start = i = 0
    while i < n:
        if not obs[i].header[11]:
            i += 1
            continue
        key = obs[i].header[7], obs[i].header[23]
        j = i + 1
        while j < n and obs[j].header[11] and (obs[j].header[7], obs[j].header[23]) == key:
            j += 1
        end = obs[j] if j < n else after
        result = np.zeros(4, np.float32)
        if (end is not None and not end.stuck and end.hp is not None
                and (end.done or not end.header[11] or (end.header[7], end.header[23]) != key)):
            death = end.done and not end.victory
            hp = 0 if death else (obs[j - 1].hp if end.done else end.hp)
            left = pots(end)
            for k in range(i, j if combat else i + 1):
                loss = (obs[k].hp - hp) / max(1, obs[k].max_hp)
                used = pots(obs[k]) > left
                if combat:
                    risk[k] = 1, used, loss
                if k == i:
                    result[:] = 1, death, loss, used
        if room:
            rooms[start:i] = result
            out.setdefault("first_room", result)
        start = i = j
    if room:
        rooms[start:, 0] = -1
    return out


def hp_dist_labels(obs, after) -> np.ndarray:
    """전투 종료 HP 분포 헤드(model.combat_hp_dist)의 스텝별 라벨 hp_end_y(int16, 스텝당 2바이트).
    -1 라벨 없음(비전투, 막힘, 끝을 모르는 전투), 0 전투 사망, 1–255 전투가 끝났을 때의 HP(255 이상은 255).
    전투 경계와 유효 조건은 risk_labels와 같다."""
    n = len(obs)
    y = np.full(n, -1, np.int16)
    i = 0
    while i < n:
        if not obs[i].header[11]:
            i += 1
            continue
        key = obs[i].header[7], obs[i].header[23]
        j = i + 1
        while j < n and obs[j].header[11] and (obs[j].header[7], obs[j].header[23]) == key:
            j += 1
        end = obs[j] if j < n else after
        if (end is not None and not end.stuck and end.hp is not None
                and (end.done or not end.header[11] or (end.header[7], end.header[23]) != key)):
            if end.done and not end.victory:
                y[i:j] = 0
            else:       # 최종 승리 프레임의 hp는 연출상 0이라 마지막 결정 프레임의 hp를 쓴다
                hp = obs[j - 1].hp if end.done else end.hp
                y[i:j] = min(HP_DIST_BINS - 1, max(1, int(hp)))
        i = j
    return y
