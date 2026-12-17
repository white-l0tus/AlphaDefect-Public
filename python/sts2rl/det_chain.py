"""결정론적 전이 체인 분류와 생존 헤드 Bellman 일관성 손실(L_det)용 쌍 추출. numpy 전용(torch 없음).

파일럿 experiments/det_bellman/classify.py 의 분류 규칙을 공개 관측 배열 위로 옮긴 것이다. 연속한 두 결정 프레임 t → t+1 을 넷으로 나눈다.
  OOC_NOOP             비전투, 상태 지문(HP·최대 HP·골드·유물·포션·덱) 불변, 새 제안 없음, 이벤트 페이지 전환·미니게임 아님
  OOC_DET_SUBSTANTIVE  비전투, 새 제안 없음: 카드 픽, 제거, 강화·마법부여, 상점 구매, 휴식 회복
  COMBAT_DET_CHAIN     같은 턴, 뽑을 더미 장수 불변, 새 카드·적·의도·포션·제안 없음
  STOCHASTIC           나머지 전부(방 이동, 전투 시작·종료, 턴 종료, 드로우, 공개, 런 종료 등)
STOCHASTIC 이 아닌 전이를 최대로 이은 것이 체인이고, 체인 안의 프레임 t 의 짝은 그 체인의 마지막 프레임 end(t) 이다.
scope "ooc" 는 앞의 두 종류만, "all" 은 전투 체인까지 결정론으로 본다(전투 여부가 바뀌는 전이는 STOCHASTIC 이라 두 종류는 한 체인에 섞이지 않는다).

프레임은 런의 결정 순서 그대로여야 한다(빠진 프레임이 있는 표본 추출 결과에는 쓸 수 없다). 입력은 Obs 리스트 또는 Ragged.
분류는 지연 계산하고 메모한다: 전체 분류는 O(T), sample_pairs 는 뽑는 데 필요한 전이만 본다.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

SCOPES = ("ooc", "all")
OOC_NOOP, OOC_DET_SUBSTANTIVE, COMBAT_DET_CHAIN, STOCHASTIC = 0, 1, 2, 3
NAMES = ("OOC_NOOP", "OOC_DET_SUBSTANTIVE", "COMBAT_DET_CHAIN", "STOCHASTIC")

_D = DecisionKind
_COMBAT = int(_D.COMBAT)
_GAME_OVER, _CARD_SELECT, _CARD_REWARD, _REWARDS = int(_D.GAME_OVER), int(_D.CARD_SELECT), int(_D.CARD_REWARD), int(_D.REWARDS)
_EVENT, _REST, _SHOP, _MINIGAME, _MAP = int(_D.EVENT), int(_D.REST_SITE), int(_D.SHOP), int(_D.MINIGAME), int(_D.MAP)
_END_TURN, _PICK, _REST_OPTION, _BUY = int(ActionKind.END_TURN), int(ActionKind.PICK_CARD_REWARD), int(ActionKind.REST_OPTION), int(ActionKind.BUY)
_CARD, _RELIC, _POTION = int(TokenKind.CARD), int(TokenKind.RELIC), int(TokenKind.POTION)
_CREATURE, _MOVE, _GLOBAL = int(TokenKind.CREATURE), int(TokenKind.MOVE), int(TokenKind.GLOBAL)
_ALLY, _ENEMY, _HAND, _DECK = int(Zone.ALLY), int(Zone.ENEMY), int(Zone.HAND), int(Zone.DECK)
# 헤더 열(sts2env.protocol.Obs 와 같다)
_H_DEC, _H_ACT, _H_FLOOR, _H_HP, _H_MAX_HP, _H_GOLD, _H_COMBAT, _H_WON = 1, 6, 7, 8, 9, 10, 11, 12
_DECK_KEY, _RELIC_KEY, _POTION_KEY = _CARD * 256 + _DECK, _RELIC * 256 + _ALLY, _POTION * 256 + _ALLY


def _lut(values) -> np.ndarray:
    out = np.zeros(256, bool)
    out[[int(v) for v in values]] = True
    return out


_OFFER_ZONE = _lut((Zone.OFFER, Zone.PACK1, Zone.PACK2, Zone.REWARD_GROUP1, Zone.REWARD_GROUP2, Zone.REWARD_GROUP3))
_OFFER_KIND = _lut((TokenKind.CARD, TokenKind.RELIC, TokenKind.POTION))
_DRAW_ZONE = _lut((Zone.DRAW, Zone.DRAW_TOP1, Zone.DRAW_TOP2, Zone.DRAW_TOP3))
_PILE_ZONE = _lut((Zone.HAND, Zone.DRAW, Zone.DISCARD, Zone.EXHAUST, Zone.PLAY, Zone.DRAW_TOP1, Zone.DRAW_TOP2, Zone.DRAW_TOP3))


def _offers_in(ti: np.ndarray) -> list:
    z = _OFFER_ZONE[ti[:, 2]]
    if not np.count_nonzero(z):
        return []
    return ti[z & _OFFER_KIND[ti[:, 0]], 1].tolist()


def _sub(a: list, b: list) -> bool:
    """다중집합 a ⊆ b."""
    if len(a) > len(b):
        return False
    rest = iter(sorted(b))
    return all(x in rest for x in sorted(a))


class RunChains:
    """한 런의 전이 분류기. frames: Obs 리스트 또는 Ragged, actions[t]: 프레임 t 에서 고른 후보 번호."""

    def __init__(self, frames, actions: Sequence[int], scope: str = "ooc"):
        if scope not in SCOPES:
            raise ValueError(f"scope는 {SCOPES} 중 하나여야 한다: {scope!r}")
        ragged = hasattr(frames, "tok_off")
        self.n = len(frames)
        if len(actions) < self.n - 1:
            raise ValueError(f"전이 {self.n - 1}개에 행동이 {len(actions)}개뿐이다")
        self.frames, self.actions, self.combat_ok = frames, actions, scope == "all"
        self._ragged = ragged
        self._head: list = [None] * self.n
        self._cls: dict[int, int] = {}
        self._end: dict[int, int] = {}
        self._offers: dict[int, list] = {}
        self._fp: dict[int, tuple] = {}             # 프레임 → 유물·포션·덱 기록의 원시 바이트
        self._deck_col: dict[int, np.ndarray] = {}  # 프레임 → 덱 카드 ID 열

    # ---- 프레임 접근
    def _h(self, t: int) -> list:
        h = self._head[t]
        if h is None:
            row = self.frames.header[t] if self._ragged else self.frames[t].header
            h = self._head[t] = row[:13].tolist()
        return h

    def _ints(self, t: int) -> np.ndarray:
        if self._ragged:
            r = self.frames
            return r.tok_ints[r.tok_off[t]:r.tok_off[t + 1]]
        return self.frames[t].tok_ints

    def _feats(self, t: int) -> np.ndarray:
        if self._ragged:
            r = self.frames
            return r.tok_feats[r.tok_off[t]:r.tok_off[t + 1]]
        return self.frames[t].tok_feats

    def _action_kind(self, t: int) -> int:
        a = int(self.actions[t])
        if self._ragged:
            return int(self.frames.cand_ints[int(self.frames.cand_off[t]) + a, 0])
        return int(self.frames[t].cand_ints[a, 0])

    # ---- 제안 공개
    def _offer_ids(self, t: int) -> list:
        ids = self._offers.get(t)
        if ids is None:
            ids = self._offers[t] = _offers_in(self._ints(t))
        return ids

    def _earlier_screens(self, t: int) -> list:
        """프레임 t 앞의, 같은 (막, 층)에 속하고 제안이 있을 수 있는 프레임 번호.

        일반 전투 결정(DecisionKind.COMBAT)에는 제안 기록이 없으므로 헤더만 보고 뺀다(전투 중 선택 화면 CARD_SELECT 는 남는다).
        긴 전투 뒤의 보상 공개에서 수십 프레임의 토큰을 읽지 않기 위한 것이다."""
        h = self._h(t)
        act, floor, out = h[_H_ACT], h[_H_FLOOR], []
        head = self.frames.header if self._ragged else None
        for s in range(t - 1, -1, -1):
            p = head[s] if head is not None else self.frames[s].header
            if p.item(_H_FLOOR) != floor or p.item(_H_ACT) != act:
                break
            if p.item(_H_DEC) != _COMBAT:
                out.append(s)
        return out

    def _new_offers(self, t: int) -> bool:
        """프레임 t+1 에, 이 층에서 t 까지 한 번도 보이지 않은 제안 ID 가 있는가. 호출하는 쪽이 t 와 t+1 이 같은 층임을 확인한다."""
        nxt = self._offer_ids(t + 1)
        if not nxt:
            return False
        missing = set(nxt).difference(self._offer_ids(t))
        if not missing:
            return False
        earlier = self._earlier_screens(t)
        if not earlier:
            return True
        return not missing.issubset(_offers_in(np.concatenate([self._ints(s) for s in earlier])))

    # ---- 분류
    def _ids(self, t: int, kind: int, zone: int) -> list:
        ti = self._ints(t)
        return sorted(ti[(ti[:, 0] == kind) & (ti[:, 2] == zone), 1].tolist())

    def _fingerprint(self, t: int) -> tuple:
        """덱 기록과 유물·포션 ID 를 기록 순서 그대로 뽑은 원시 바이트. 같으면 세 다중집합도 같다(다르면 정렬해서 다시 본다)."""
        fp = self._fp.get(t)
        if fp is None:
            ti = self._ints(t)
            key = ti[:, 0] * 256 + ti[:, 2]
            deck = (key == _DECK_KEY).nonzero()[0]
            held = ti[(key == _RELIC_KEY) | (key == _POTION_KEY), :2]
            rows = ti.take(deck, 0)
            self._deck_col[t] = rows[:, 1]
            fp = self._fp[t] = (rows.tobytes(), self._feats(t).take(deck, 0).tobytes(), held.tobytes())
        return fp

    def _deck(self, t: int) -> list:
        ti = self._ints(t)
        m = (ti[:, 0] == _CARD) & (ti[:, 2] == _DECK)
        ci, cf = ti[m], self._feats(t)[m]
        return sorted(zip(ci[:, 1].tolist(), cf[:, 3].astype(np.int64).tolist(), ci[:, 4].tolist(),
                          cf[:, 13].astype(np.int64).tolist(), cf[:, 14].astype(np.int64).tolist()))

    def _deck_ids(self, t: int) -> list:
        """_deck 의 ID 열만(_fingerprint(t) 뒤에 부른다): 장수가 다른 두 덱에는 강화·마법부여 열을 볼 일이 없다."""
        return [(i,) for i in sorted(self._deck_col[t].tolist())]

    def _ooc(self, t: int, ha: list, hb: list) -> int:
        da, db = ha[_H_DEC], hb[_H_DEC]
        if db == _GAME_OVER:
            return STOCHASTIC
        u, ak = t + 1, self._action_kind(t)
        same_stats = ha[_H_HP] == hb[_H_HP] and ha[_H_MAX_HP] == hb[_H_MAX_HP] and ha[_H_GOLD] == hb[_H_GOLD]
        pick = da == _CARD_REWARD and db in (_REWARDS, _MAP) and ak == _PICK
        select = da == _CARD_SELECT and db in (_REST, _SHOP, _EVENT, _MAP, _REWARDS)
        buy = da == _SHOP and db == _SHOP and ak == _BUY and hb[_H_GOLD] < ha[_H_GOLD]
        heal = da == _REST and db in (_MAP, _REST) and ak == _REST_OPTION and hb[_H_HP] > ha[_H_HP]
        if not (same_stats or pick or select or buy or heal):
            return STOCHASTIC               # 지문이 변했고 맞는 규칙이 없다: 토큰을 읽지 않는다
        if self._new_offers(t):             # 새 제안이 공개되면 어느 규칙에서든 STOCHASTIC 이다: 지문보다 먼저 본다
            return STOCHASTIC
        fa, fb = self._fingerprint(t), self._fingerprint(u)
        if fa == fb:                        # 흔한 경우: 기록이 바이트까지 같다
            same_items = rest_same = True
            relics_a = relics_b = potions_a = potions_b = deck_a = deck_b = None
        else:
            if fa[2] == fb[2]:      # 유물·포션은 그대로: 구매가 아니면 ID 목록이 필요 없다
                rest_same = True
                relics_a = relics_b = potions_a = potions_b = []
            else:
                relics_a, relics_b = self._ids(t, _RELIC, _ALLY), self._ids(u, _RELIC, _ALLY)
                potions_a, potions_b = self._ids(t, _POTION, _ALLY), self._ids(u, _POTION, _ALLY)
                rest_same = relics_a == relics_b and potions_a == potions_b
            if len(fa[0]) != len(fb[0]):    # 덱 장수가 변했다: 두 덱은 다르고, 규칙은 ID 만 본다
                deck_a, deck_b = self._deck_ids(t), self._deck_ids(u)
                same_items = False
            else:
                deck_a, deck_b = self._deck(t), self._deck(u)
                same_items = rest_same and deck_a == deck_b
        if same_stats and same_items:
            return STOCHASTIC if (da == _EVENT and db == _EVENT) or da == _MINIGAME else OOC_NOOP
        if deck_a is None:
            return OOC_DET_SUBSTANTIVE if heal else STOCHASTIC      # 덱·유물·포션이 그대로면 픽·제거·강화·구매는 성립하지 않는다
        ids_a, ids_b = [c[0] for c in deck_a], [c[0] for c in deck_b]
        det = False
        if pick:
            det = len(ids_b) == len(ids_a) + 1 and _sub(ids_a, ids_b)
        elif select:
            det = rest_same and ((len(ids_b) == len(ids_a) - 1 and _sub(ids_b, ids_a)) or (ids_a == ids_b and deck_a != deck_b))
        elif buy:
            gained = list((Counter(ids_b) - Counter(ids_a)).elements()) + list((Counter(relics_b) - Counter(relics_a)).elements()) \
                + list((Counter(potions_b) - Counter(potions_a)).elements())
            det = _sub(ids_a, ids_b) and _sub(gained, self._offer_ids(t))
        elif heal:
            det = ids_a == ids_b
        return OOC_DET_SUBSTANTIVE if det else STOCHASTIC

    def _turn(self, t: int) -> int:
        g = np.flatnonzero(self._ints(t)[:, 0] == _GLOBAL)
        return int(self._feats(t)[g[0], 9]) if len(g) else 0

    def _combat(self, t: int, ha: list, hb: list) -> int:
        u = t + 1
        if ha[_H_WON] != hb[_H_WON] or self._action_kind(t) == _END_TURN or self._turn(t) != self._turn(u):
            return STOCHASTIC
        a, b = self._ints(t), self._ints(u)
        ca, cb = a[:, 0] == _CARD, b[:, 0] == _CARD
        za, zb = a[:, 2], b[:, 2]
        if np.count_nonzero(ca & _DRAW_ZONE[za]) != np.count_nonzero(cb & _DRAW_ZONE[zb]):
            return STOCHASTIC
        if not _sub(b[cb & (zb == _HAND), 1].tolist(), a[ca & (za == _HAND), 1].tolist()):
            return STOCHASTIC
        if not _sub(b[cb & _PILE_ZONE[zb], 1].tolist(), a[ca & _PILE_ZONE[za], 1].tolist()):
            return STOCHASTIC
        if self._ids(t, _CREATURE, _ENEMY) != self._ids(u, _CREATURE, _ENEMY):
            return STOCHASTIC
        if self._intents(t) != self._intents(u):
            return STOCHASTIC
        if not _sub(self._ids(u, _POTION, _ALLY), self._ids(t, _POTION, _ALLY)) or self._new_offers(t):
            return STOCHASTIC
        return COMBAT_DET_CHAIN

    def _intents(self, t: int) -> list:
        ti = self._ints(t)
        m = ti[:, 0] == _MOVE
        if not m.any():
            return []
        st = self._feats(t)[m, 0]
        return sorted(ti[m, 1][st == st.min()].tolist())

    def transition(self, t: int) -> int:
        """t → t+1 의 종류. scope "ooc" 에서는 전투 안 전이를 계산하지 않고 STOCHASTIC 으로 돌려준다."""
        c = self._cls.get(t)
        if c is None:
            ha, hb = self._h(t), self._h(t + 1)
            ic = bool(ha[_H_COMBAT])
            if ic != bool(hb[_H_COMBAT]) or ha[_H_FLOOR] != hb[_H_FLOOR] or ha[_H_ACT] != hb[_H_ACT] or (ic and not self.combat_ok):
                c = STOCHASTIC
            else:
                c = self._combat(t, ha, hb) if ic else self._ooc(t, ha, hb)
            self._cls[t] = c
        return c

    def chain_end(self, t: int) -> int:
        """프레임 t 가 속한 최대 결정론 체인의 마지막 프레임(t 에서 나가는 전이가 STOCHASTIC 이면 t 자신)."""
        walk = []
        while t not in self._end:
            if t >= self.n - 1 or self.transition(t) == STOCHASTIC:
                self._end[t] = t
                break
            walk.append(t)
            t += 1
        e = self._end[t]
        for x in walk:
            self._end[x] = e
        return e


def classify_run(frames, actions, scope: str = "all") -> np.ndarray:
    """모든 전이의 종류 int8[T-1]."""
    rc = RunChains(frames, actions, scope)
    return np.array([rc.transition(t) for t in range(rc.n - 1)], np.int8)


def chain_pairs(frames, actions, scope: str = "ooc") -> tuple[np.ndarray, np.ndarray]:
    """체인 안의 모든 (src, end) 쌍. src < end, end 는 그 체인의 마지막 프레임. src 오름차순."""
    cls = classify_run(frames, actions, scope)
    end = np.arange(len(cls) + 1)
    for t in range(len(cls) - 1, -1, -1):
        if cls[t] != STOCHASTIC:
            end[t] = end[t + 1]
    src = np.flatnonzero(cls != STOCHASTIC)
    return src, end[src]


def sample_pairs(frames, actions, k: int, rng: np.random.Generator, scope: str = "ooc") -> tuple[np.ndarray, np.ndarray]:
    """chain_pairs 의 쌍 가운데 최대 k 개를 균등 비복원 추출한다(무작위 순서로 전이를 보다가 결정론 전이 k 개를 찾으면 멈춘다)."""
    rc = RunChains(frames, actions, scope)
    src: list[int] = []
    if rc.n > 1 and k > 0:
        order = rng.permutation(rc.n - 1)
        if rc.combat_ok:
            todo = order.tolist()
        elif rc._ragged:                # 전투 프레임이 낀 전이는 헤더 한 칸만 보고 넘긴다
            ic = frames.header[:, _H_COMBAT] != 0
            todo = order[~(ic[order] | ic[order + 1])].tolist()
        else:
            todo = (t for t in order.tolist() if not (frames[t].header.item(_H_COMBAT) or frames[t + 1].header.item(_H_COMBAT)))
        for t in todo:
            if rc.transition(t) != STOCHASTIC:
                src.append(t)
                if len(src) == k:
                    break
    src.sort()
    return np.array(src, np.int64), np.array([rc.chain_end(t) for t in src], np.int64)


def run_payload(obs: Sequence, actions: Sequence[int], k: int, scope: str, seed: int):
    """수집 프로세스가 완료된 런에 붙이는 쌍 묶음. 쌍이 없으면 None.

    {"rag": 쌍에 쓰이는 프레임만(중복 없이, 런 순서), "src": int64[P], "end": int64[P]}이며 src·end 는 rag 안의 행 번호다.
    난수는 seed 로 만든 전용 생성기만 쓴다(행동 표본화·생존 프레임 추출이 쓰는 전역 난수를 소비하지 않는다)."""
    src, end = sample_pairs(obs, actions, k, np.random.default_rng(seed), scope)
    if not len(src):
        return None
    from .features import Ragged
    s, e = src.tolist(), end.tolist()
    frames = sorted({*s, *e})
    row = {t: i for i, t in enumerate(frames)}
    return {"rag": Ragged.from_obs([obs[i] for i in frames], np.ones(len(frames), np.int64)),
            "src": np.array([row[t] for t in s], np.int64), "end": np.array([row[t] for t in e], np.int64)}
