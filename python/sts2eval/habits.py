"""평가 전용 습관 개입 훅(제안 6 `design_proposal6_habit_sweep_20261209.md` 3절·5.3절).

동결 체크포인트의 그리디 행동 `a*`(로짓 argmax) 위에 단일 규칙 하나를 강제했을 때의 효과를 재기 위한 `EvalHook` 구현이다.
`sts2eval` 코어는 건드리지 않는다. 훅은 `choose`가 `a*`와 다른 행동을 돌려줄 때만 개입하고(같으면 None), 가중치·보상·그래디언트와 무관하다.

- 10개 습관 17개 암(`ARMS`). 모듈 수준 별칭(`heal_late_65` 등)이 인자 없는 호출 가능 객체라 명세의 `hooks = ["sts2eval.habits:heal_late_65"]`로 쓴다.
- `HabitShadowHook`(별칭 `shadow`): 17개 암의 술어를 평가만 하고 항상 None을 돌려준다(훅 없는 실행과 궤적이 같다). 암별 첫 가상 개입의
  스텝·맥락·접두 궤적 해시를 기록한다. 개입 암은 이 기록으로 영향 시드만 다시 돌린다(`tools/habit_sweep.py`).
- 가드레일 2: `sts2rl`은 이 모듈을 임포트하지 않는다(테스트가 고정). 개입 런 기록은 학습 입력으로 쓰지 않는다. 특권 열 `tok_priv`는 읽지 않는다.

Format 27 좌표(2026-12-09 실프레임 확인, 테스트 T-F2·F8·F9): 전역 기록 `f[14]` 방 종류 1 일반·2 엘리트·3 보스·7 휴식, `f[9]` 턴(1부터),
`f[11]` 포션 칸, `f[12]` 덱 장수. 헤더 `h[24]`·`h[25]` 이번 막에서 이긴 보스·남은 보스(3막 1보스 (0, 2), 2보스 (1, 1)).
"""
from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache, partial
from typing import Any, NamedTuple

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

from .contract import EpisodeKind
from .hooks import Hook
from .sink import fingerprint, trace_hash

# ---------------------------------------------------------------- Format 27 상수(실프레임으로 고정, 어휘 ID는 이름으로 찾는다)

ROOM_MONSTER, ROOM_ELITE, ROOM_BOSS, ROOM_REST = 1, 2, 3, 7
ROOM_NAMES = {0: "Unassigned", 1: "Monster", 2: "Elite", 3: "Boss", 4: "Treasure", 5: "Shop", 6: "Event", 7: "RestSite", 8: "Map"}
G_TURN, G_SLOTS, G_DECK, G_ROOM = 9, 11, 12, 14             # 전역 기록 특징
H_ACT, H_FLOOR, H_HP, H_MHP, H_WON, H_LEFT = 6, 7, 8, 9, 24, 25     # 헤더
C_KILL, C_BLOCK, C_LOSS, C_LEFT, C_ENERGY, C_HAND = 7, 8, 10, 11, 12, 13     # 전투 후보 특징
K_END, K_CARD, K_POTION, K_DISCARD, K_PICK, K_ALT, K_REST, K_MAP = (int(ActionKind.END_TURN), int(ActionKind.PLAY_CARD),
    int(ActionKind.USE_POTION), int(ActionKind.DISCARD_POTION), int(ActionKind.PICK_CARD_REWARD), int(ActionKind.CARD_REWARD_ALT),
    int(ActionKind.REST_OPTION), int(ActionKind.MAP_MOVE))
OOC_LOOP_CAP, COMBAT_LOOP_CAP = 4, 8                       # 3.1절 규칙 5
FINAL_ACT = 2                                              # 3막(0부터)
SAFETY_HABITS = frozenset({"survive_eot", "lethal_now", "lethal_potion_save"})      # 1.4절: 엄격 지배·안전 규칙
DEATH_CLASSES = ("act1", "act2", "act3_pre", "act3_b1", "act3_b2")


@lru_cache(maxsize=1)
def _vocab() -> tuple[tuple[str, ...], dict[str, int]]:
    from sts2rl.catalog import Catalog
    names = tuple(Catalog().vocab)
    return names, {n: i for i, n in enumerate(names)}


def vocab_id(name: str) -> int:
    ids = _vocab()[1]
    if name not in ids:
        raise KeyError(f"어휘에 {name!r}가 없다")
    return ids[name]


@lru_cache(maxsize=4)
def card_types(version: str | None = None) -> dict[int, str]:
    """공개 카탈로그(`engine/catalog/<버전>/catalog.json`)의 카드 어휘 ID → 유형(Attack, Skill, Power, Curse, Status, ...). 특권 정보가 아니다."""
    from sts2env.gamever import catalog_path
    doc = json.loads(catalog_path(version).read_text(encoding="utf-8"))
    return {int(e["id"]): str(e.get("type")) for e in doc["entities"] if e.get("category") == "CARD" and int(e.get("id", -1)) > 0}


# ---------------------------------------------------------------- 프레임 헬퍼(Obs만 받는 순수 함수)

def tok_name(obs, j: int) -> str:
    vid = int(obs.tok_ints[j, 1])
    names = _vocab()[0]
    return names[vid] if 0 < vid < len(names) else "-"


def cand_label(obs, k: int) -> str:
    """후보 k가 가리키는 대상의 어휘 이름(`sts2rl.actor.cand_name`과 같은 규칙: 후보 자신의 ID, 없으면 기록 A의 ID)."""
    ci = obs.cand_ints[k]
    vid = int(ci[3])
    if vid == 0 and 0 <= ci[1] < len(obs.tok_ints):
        vid = int(obs.tok_ints[ci[1], 1])
    names = _vocab()[0]
    return names[vid] if 0 < vid < len(names) else "-"


def glob(obs) -> np.ndarray:
    """전역 기록의 특징 행. 없으면 0 행."""
    g = np.flatnonzero(obs.tok_ints[:, 0] == int(TokenKind.GLOBAL))
    return obs.tok_feats[g[0]] if len(g) else np.zeros(obs.tok_feats.shape[1], np.float32)


def hp_frac(obs) -> float:
    return float(obs.header[H_HP]) / max(1, int(obs.header[H_MHP]))


def deck_size(obs) -> int:
    return int(glob(obs)[G_DECK])


def room_type(obs) -> int:
    return int(glob(obs)[G_ROOM])


def turn_no(obs) -> int:
    return int(glob(obs)[G_TURN])


def cand_kind(obs, k: int) -> int:
    return int(obs.cand_ints[k, 0])


def cands_of_kind(obs, *kinds: int) -> list[int]:
    return np.flatnonzero(np.isin(obs.cand_ints[:obs.num_actions, 0], kinds)).tolist()


def option_feats(obs, k: int) -> np.ndarray:
    """후보 k의 대상 기록 A(휴식 선택지·지도 노드·카드 등)의 특징 행."""
    return obs.tok_feats[int(obs.cand_ints[k, 1])]


def rest_options(obs, name: str) -> list[int]:
    """휴식 선택지 후보(종류 13) 중 어휘 이름이 `name`(예: REST:HEAL)인 것."""
    return [k for k in cands_of_kind(obs, K_REST) if cand_label(obs, k) == name]


def potions_held(obs) -> int:
    ti = obs.tok_ints
    return int(((ti[:, 0] == int(TokenKind.POTION)) & (ti[:, 2] == int(Zone.ALLY))).sum())


def potion_cands(obs) -> list[int]:
    return cands_of_kind(obs, K_POTION)


def alive_enemies(obs) -> list[int]:
    ti, tf = obs.tok_ints, obs.tok_feats
    return np.flatnonzero((ti[:, 0] == int(TokenKind.CREATURE)) & (ti[:, 2] == int(Zone.ENEMY)) & (tf[:, 3] > 0)).tolist()


def enemy_power(obs, j: int, power: str) -> float:
    """적 생물 j가 가진 능력(어휘 이름)의 층수 합."""
    pid = vocab_id(power)
    ti, tf = obs.tok_ints, obs.tok_feats
    m = (ti[:, 0] == int(TokenKind.POWER)) & (ti[:, 1] == pid) & (ti[:, 3] == j)
    return float(tf[m, 0].sum())


def phases_left(obs, j: int) -> int | None:
    """다형태 적 j의 남은 형태 수(`COMBAT_STAT` 하위 유형 1의 `f[2]`). 기록이 없으면 None."""
    ti, tf = obs.tok_ints, obs.tok_feats
    m = np.flatnonzero((ti[:, 0] == int(TokenKind.COMBAT_STAT)) & (ti[:, 3] == j) & (tf[:, 0] == 1))
    return int(tf[m[0], 2]) if len(m) else None


def card_type(obs, A: int) -> str:
    """카드 기록 A의 유형. 이 카드 인스턴스에 `TINKER:TYPE.*` 능력 기록이 붙어 있으면 그것이 우선, 아니면 공개 카탈로그를 어휘 ID로 조회."""
    ti = obs.tok_ints
    if not 0 <= A < len(ti):
        return "Unknown"
    for p in np.flatnonzero((ti[:, 0] == int(TokenKind.POWER)) & (ti[:, 3] == A)):
        n = tok_name(obs, int(p))
        if n.startswith("TINKER:TYPE."):
            return n.rsplit(".", 1)[1].capitalize()
    return card_types().get(int(ti[A, 1]), "Unknown")


def map_boss_row(obs) -> int | None:
    """지도 프레임의 보스 노드 행. 지도 노드 기록이 없거나 보스 노드가 없으면 None."""
    ti, tf = obs.tok_ints, obs.tok_feats
    bid = vocab_id("MAPNODE:Boss")
    m = (ti[:, 0] == int(TokenKind.MAP_NODE)) & (ti[:, 1] == bid)
    return int(tf[m, 0].max()) if m.any() else None


def survive_bound(obs) -> float | None:
    """H6의 `survive_bound = 체력 − (턴 종료 후보의 f10) + Σ_{손패 카드 A} max_k c[k].f8`(에너지 제약 없이 방어를 전부 쓴 상한). 턴 종료 후보가 없으면 None."""
    ends = cands_of_kind(obs, K_END)
    if not ends:
        return None
    best: dict[int, float] = {}
    for k in cands_of_kind(obs, K_CARD):
        a = int(obs.cand_ints[k, 1])
        best[a] = max(best.get(a, 0.0), float(obs.cand_feats[k, C_BLOCK]))
    return float(obs.header[H_HP]) - float(obs.cand_feats[ends[0], C_LOSS]) + sum(best.values())


def finite_argmax(logits: np.ndarray, n: int) -> int | None:
    """`PolicyRunner.act`의 그리디(`logits.argmax(-1)`)와 같은 행동(동점이면 가장 작은 번호). 유한한 로짓이 없으면 None."""
    x = np.asarray(logits[:n], np.float64)
    if not np.isfinite(x).any():
        return None
    return int(np.argmax(np.where(np.isfinite(x), x, -np.inf)))


def best_of(logits: np.ndarray, ks) -> int | None:
    """후보 집합 중 로짓이 유한한 것들의 argmax. 동점이면 가장 작은 후보 번호(3.1절 `best`)."""
    best, bv = None, -math.inf
    for k in sorted(ks):
        v = float(logits[k])
        if math.isfinite(v) and (best is None or v > bv):
            best, bv = int(k), v
    return best


def p_of(logits: np.ndarray, n: int, k: int) -> float:
    """소프트맥스 확률(무효 후보 제외). 추가 정책 출력 없이 로짓에서 직접 계산한다."""
    x = np.asarray(logits[:n], np.float64)
    f = np.isfinite(x)
    if not f.any() or not f[k]:
        return 0.0
    e = np.exp(np.where(f, x, -np.inf) - x[f].max())
    return float(e[k] / e.sum())


# ---------------------------------------------------------------- 추적 상태(모든 훅이 공유하는 3.1절 `st`)

class Track:
    """`on_step`에서 최종 행동으로 갱신하는 추적 상태: 마지막 지도 이동(`room`, `pre_boss`)과 마지막 전투 프레임(사망 분류용)."""

    def __init__(self):
        self.room: str | None = None
        self.pre_boss = False
        self.cmb: dict | None = None
        self.in_combat = False

    def update(self, obs, action: int) -> None:
        self.in_combat = bool(obs.in_combat)
        if obs.in_combat:
            h = obs.header
            self.cmb = {"room": room_type(obs), "won": int(h[H_WON]), "left": int(h[H_LEFT]), "act": int(h[H_ACT]),
                        "floor": int(h[H_FLOOR]), "potions": potions_held(obs)}
        if obs.decision == DecisionKind.MAP and 0 <= action < obs.num_actions and cand_kind(obs, action) == K_MAP:
            node = int(obs.cand_ints[action, 1])
            boss = map_boss_row(obs)
            self.room = tok_name(obs, node)
            self.pre_boss = boss is not None and int(obs.tok_feats[node, 0]) + 1 == boss

    def death(self, final, result: dict) -> dict | None:
        """승리면 None. 마지막 전투 프레임의 방·보스 좌표로 3막 사망을 보스 전 / 1보스 / 2보스로 가른다."""
        if result.get("win"):
            return None
        c = self.cmb or {}
        act = int(final.act) if final is not None else int(result.get("act", 0))
        room = ROOM_NAMES.get(c.get("room", -1))
        cls = "act1" if act == 0 else "act2" if act == 1 else "act3_pre"
        if act >= FINAL_ACT and c.get("room") == ROOM_BOSS and c.get("act") == act:
            cls = "act3_b1" if c.get("left") == 2 else "act3_b2" if c.get("won") == 1 else "act3_pre"
        return {"act": act, "floor": int(final.floor) if final is not None else int(result.get("floor", 0)),
                "in_combat": bool(self.in_combat), "room": room, "boss_won": c.get("won"), "boss_left": c.get("left"),
                "potions_left": c.get("potions"), "cls": cls}


# ---------------------------------------------------------------- 습관

class Hit(NamedTuple):
    """술어가 참일 때의 결과. `target`이 None이면 대체 후보가 없다(no_target). `strata`는 층화용 맥락."""
    target: int | None
    strata: dict = {}


class Habit:
    """단일 요인 규칙. `evaluate`는 `(추적 상태, 관측, 그리디 행동, 로짓)`만 읽는 순수 함수다."""
    habit_id: str
    param: str | None = None        # 암의 매개변수 이름(표기용)
    version = 1

    def __init__(self, arg=None):
        self.arg = arg

    @property
    def label(self) -> str:
        return self.habit_id if self.arg is None else f"{self.habit_id}@{self.arg}"

    def combat_cap(self, obs) -> int:
        return COMBAT_LOOP_CAP

    def evaluate(self, tr: Track, obs, astar: int, logits: np.ndarray) -> Hit | None:
        raise NotImplementedError


class HealLate(Habit):
    """H1: 보스 직전 휴식에서 체력 비율이 θ 미만이면 회복을 강제한다."""
    habit_id = "heal_late"

    def evaluate(self, tr, obs, astar, logits):
        if obs.decision != DecisionKind.REST_SITE or not tr.pre_boss or hp_frac(obs) >= self.arg:
            return None
        ks = [k for k in rest_options(obs, "REST:HEAL") if option_feats(obs, k)[2] > 0]
        t = best_of(logits, ks)
        if t is None:
            return Hit(None)
        f = option_feats(obs, t)
        return Hit(t, {"heal_gain": round(float(f[2]), 3), "heal_extra": round(float(f[13]), 3)})


class SmithEarly(Habit):
    """H2: 1–2막 체력 비율 ≥ θ에서 정책이 회복을 고르면 강화로 바꾼다."""
    habit_id = "smith_early"

    def evaluate(self, tr, obs, astar, logits):
        if (obs.decision != DecisionKind.REST_SITE or int(obs.header[H_ACT]) > 1 or hp_frac(obs) < self.arg
                or cand_kind(obs, astar) != K_REST or cand_label(obs, astar) != "REST:HEAL"):
            return None
        t = best_of(logits, [k for k in rest_options(obs, "REST:SMITH") if option_feats(obs, k)[2] > 0])
        if t is None:
            return None         # 3.3절 H2 술어에 "강화할 수 있는 SMITH 후보가 있다"가 들어 있다: 없으면 발동이 아니다
        return Hit(t, {"pre_boss": bool(tr.pre_boss)})


class NoEliteA1(Habit):
    """H3: 1막 체력 비율 < θ에서 정책이 엘리트 노드로 가면 엘리트가 아닌 노드로 바꾼다."""
    habit_id = "no_elite_a1_lowhp"

    def evaluate(self, tr, obs, astar, logits):
        if (obs.decision != DecisionKind.MAP or int(obs.header[H_ACT]) != 0 or hp_frac(obs) >= self.arg
                or cand_kind(obs, astar) != K_MAP or cand_label(obs, astar) != "MAPNODE:Elite"):
            return None
        t = best_of(logits, [k for k in cands_of_kind(obs, K_MAP) if cand_label(obs, k) != "MAPNODE:Elite"])
        if t is None:
            return Hit(None)
        strata = {}
        b = int(obs.cand_ints[t, 2])
        if b >= 0 and int(obs.tok_ints[b, 0]) == int(TokenKind.ROUTE_SUMMARY):      # route_summary 계약일 때만(꺼져 있으면 층화 없음)
            strata = {"elites_to_boss": int(obs.tok_feats[b, 8]), "elites_before_rest": int(obs.tok_feats[b, 18])}
        return Hit(t, strata)


class PotionReserveB2(Habit):
    """H4: 3막 1보스 전투에서 포션이 R개 이하이고 비치명이면 포션 사용 대신 카드·턴 종료로 바꾼다."""
    habit_id = "potion_reserve_b2"

    def evaluate(self, tr, obs, astar, logits):
        h = obs.header
        if (obs.decision != DecisionKind.COMBAT or int(h[H_ACT]) != FINAL_ACT or int(h[H_WON]) != 0 or int(h[H_LEFT]) != 2
                or room_type(obs) != ROOM_BOSS or cand_kind(obs, astar) != K_POTION or potions_held(obs) > self.arg):
            return None
        ks = cands_of_kind(obs, K_END, K_CARD)
        if not any(obs.cand_feats[k, C_LEFT] > 0 for k in ks):          # 치명 상황이면 포션을 허용한다
            return None
        return Hit(best_of(logits, ks), {"potions": potions_held(obs)})


class PotionDumpFinal(Habit):
    """H5: 최종 보스의 초반(턴 ≤ T)에 포션 사용 후보가 있는데 정책이 쓰지 않으면 포션을 쓰게 한다."""
    habit_id = "potion_dump_final"

    def evaluate(self, tr, obs, astar, logits):
        h = obs.header
        if (obs.decision != DecisionKind.COMBAT or int(h[H_ACT]) != FINAL_ACT or int(h[H_LEFT]) != 1 or room_type(obs) != ROOM_BOSS
                or turn_no(obs) > self.arg or cand_kind(obs, astar) == K_POTION):
            return None
        pc = potion_cands(obs)
        if not pc:
            return None         # H5 술어에 "포션 사용 후보가 하나 이상 있다"가 들어 있다
        return Hit(best_of(logits, pc), {"potions": potions_held(obs)})

    def combat_cap(self, obs) -> int:
        return max(1, int(glob(obs)[G_SLOTS]))      # 같은 턴 개입은 포션 칸 수를 넘지 않는다


class LethalPotionSave(Habit):
    """H6: 방어를 전부 써도 이번 턴을 못 넘기는 상황에서 포션이 있는데 안 쓰면 포션을 쓰게 한다."""
    habit_id = "lethal_potion_save"

    def evaluate(self, tr, obs, astar, logits):
        if obs.decision != DecisionKind.COMBAT or cand_kind(obs, astar) == K_POTION:
            return None
        pc = potion_cands(obs)
        if not pc:
            return None
        if cand_kind(obs, astar) == K_CARD and obs.cand_feats[astar, C_KILL] == 1 and obs.cand_feats[astar, C_LEFT] > 0:
            return None         # 처치로 그 공격이 사라지고 살아남는 수
        sb = survive_bound(obs)
        if sb is None or sb > 0:
            return None
        t = best_of(logits, [k for k in pc if obs.cand_feats[k, C_LEFT] > 0])
        return Hit(t if t is not None else best_of(logits, pc), {"bound": round(sb, 1)})


class DeckCap(Habit):
    """H7: 덱이 C장 이상이면 카드 보상 선택 대신 건너뛰기."""
    habit_id = "deck_cap"

    def evaluate(self, tr, obs, astar, logits):
        if obs.decision != DecisionKind.CARD_REWARD or deck_size(obs) < self.arg or cand_kind(obs, astar) != K_PICK:
            return None
        return Hit(best_of(logits, [k for k in cands_of_kind(obs, K_ALT) if cand_label(obs, k) == "ALT:SKIP"]), {"deck": deck_size(obs)})


class EnrageDiscipline(Habit):
    """H8: **격분** 적이 있는 전투에서 정책이 방어·처치가 아닌 스킬을 내려 하면 다른 행동(턴 종료, 포션, 허용 카드)으로 바꾼다."""
    habit_id = "enrage_discipline"

    def _allowed(self, obs, k: int) -> bool:
        f = obs.cand_feats[k]
        if card_type(obs, int(obs.cand_ints[k, 1])) != "Skill" or f[C_BLOCK] > 0 or f[C_KILL] == 1:
            return True
        return self.arg == "setup_ok" and (f[C_ENERGY] > 0 or f[C_HAND] > 0)

    def evaluate(self, tr, obs, astar, logits):
        if obs.decision != DecisionKind.COMBAT or cand_kind(obs, astar) != K_CARD or self._allowed(obs, astar):
            return None
        if not any(enemy_power(obs, j, "POWER.ENRAGE_POWER") > 0 for j in alive_enemies(obs)):
            return None
        ks = cands_of_kind(obs, K_END, K_POTION) + [k for k in cands_of_kind(obs, K_CARD) if self._allowed(obs, k)]
        return Hit(best_of(logits, ks))


class LethalNow(Habit):
    """H9: 적이 하나뿐이고(남은 형태 없음) 처치 후보가 있는데 정책이 다른 행동이면 처치하게 한다."""
    habit_id = "lethal_now"

    def evaluate(self, tr, obs, astar, logits):
        if obs.decision != DecisionKind.COMBAT:
            return None
        en = alive_enemies(obs)
        if len(en) != 1 or (phases_left(obs, en[0]) or 0) > 0:
            return None
        kills = [k for k in cands_of_kind(obs, K_CARD) if obs.cand_feats[k, C_KILL] == 1]
        if not kills or astar in kills:
            return None
        return Hit(best_of(logits, kills))


class SurviveEot(Habit):
    """H10: 지금 턴을 끝내면 죽는데 살 수 있는 행동이 있으면 그것을 고른다."""
    habit_id = "survive_eot"

    def evaluate(self, tr, obs, astar, logits):
        if (obs.decision != DecisionKind.COMBAT or cand_kind(obs, astar) != K_END
                or obs.cand_feats[astar, C_LOSS] < obs.header[H_HP]):
            return None
        ks = [k for k in cands_of_kind(obs, K_CARD) if obs.cand_feats[k, C_LEFT] > 0]
        return Hit(best_of(logits, ks)) if ks else None         # H10 술어에 "살 수 있는 카드 후보가 하나 이상 있다"가 들어 있다


# 암 표(3.2절): 17개. 키는 모듈 수준 별칭 이름이자 명세의 `sts2eval.habits:<키>`
ARM_DEFS: dict[str, tuple[type[Habit], Any]] = {
    "heal_late_65": (HealLate, 0.65), "heal_late_80": (HealLate, 0.80), "heal_late_90": (HealLate, 0.90),
    "smith_early_75": (SmithEarly, 0.75),
    "no_elite_a1_lowhp_50": (NoEliteA1, 0.50), "no_elite_a1_lowhp_70": (NoEliteA1, 0.70),
    "potion_reserve_b2_1": (PotionReserveB2, 1), "potion_reserve_b2_2": (PotionReserveB2, 2),
    "potion_dump_final_2": (PotionDumpFinal, 2),
    "lethal_potion_save": (LethalPotionSave, None),
    "deck_cap_25": (DeckCap, 25), "deck_cap_30": (DeckCap, 30), "deck_cap_35": (DeckCap, 35),
    "enrage_discipline_strict": (EnrageDiscipline, "strict"), "enrage_discipline_setup_ok": (EnrageDiscipline, "setup_ok"),
    "lethal_now": (LethalNow, None),
    "survive_eot": (SurviveEot, None),
}
assert len(ARM_DEFS) == 17 and len({c.habit_id for c, _ in ARM_DEFS.values()}) == 10


def make_habit(key: str) -> Habit:
    cls, arg = ARM_DEFS[key]
    return cls(arg)


def arm_label(key: str) -> str:
    return make_habit(key).label


# ---------------------------------------------------------------- 훅

def _describe(run, obs, tr: Track, astar: int, target: int, logits: np.ndarray, strata: dict) -> dict:
    """첫 (가상) 개입의 맥락(4.5절 `first`). 접두 해시는 이 스텝 직전까지의 행동 열이라 그림자 통과와 개입 암이 같다."""
    h = obs.header

    def lab(k: int) -> str:
        n = cand_label(obs, k)
        return n if n != "-" else ActionKind(cand_kind(obs, k)).name
    return {"step": len(run.actions), "act": int(h[H_ACT]), "floor": int(h[H_FLOOR]), "hp": int(h[H_HP]), "max_hp": int(h[H_MHP]),
            "decision": obs.decision.name, "policy": lab(astar), "forced": lab(target), "p_habit": round(p_of(logits, obs.num_actions, target), 6),
            "logit_gap": round(float(logits[astar]) - float(logits[target]), 6), "prefix_hash": trace_hash(run.actions),
            "pre_boss": bool(tr.pre_boss), "strata": dict(strata)}


class HabitHook(Hook):
    """개입 암 하나. `choose`가 `a*`와 다른 목표를 돌려줄 때만 개입한다(3.1절 규칙 1–5)."""
    version = 1

    def __init__(self, key: str):
        self.key = key
        self.habit = make_habit(key)
        self.name = f"habit.{self.habit.label}"

    def on_run_start(self, run):
        run.state[self.name] = {"track": Track(), "trigger": 0, "override": 0, "no_target": 0, "loop_guard": 0, "first": None,
                                "by_act": [0, 0, 0], "guard": Counter(), "astar": None, "pending": None, "mismatch": 0}

    def choose(self, run, obs, out):
        if int(run.kind) != int(EpisodeKind.RUN):
            return None
        st = run.state[self.name]
        st["astar"], st["pending"] = None, None
        n = obs.num_actions
        astar = finite_argmax(out.logits, n)
        if astar is None:
            return None
        st["astar"] = astar
        hit = self.habit.evaluate(st["track"], obs, astar, out.logits)
        if hit is None:
            return None
        st["trigger"] += 1
        if hit.target is None:
            st["no_target"] += 1
            return None
        t = int(hit.target)
        if t == astar:
            return None
        h = obs.header
        key, cap = (("c", int(h[H_ACT]), int(h[H_FLOOR]), turn_no(obs)), self.habit.combat_cap(obs)) if obs.in_combat \
            else (("o", int(h[H_ACT]), int(h[H_FLOOR])), OOC_LOOP_CAP)
        if st["guard"][key] >= cap:
            st["loop_guard"] += 1
            return None
        st["guard"][key] += 1
        st["override"] += 1
        st["by_act"][min(max(int(h[H_ACT]), 0), 2)] += 1
        if st["first"] is None:
            st["first"] = _describe(run, obs, st["track"], astar, t, out.logits, hit.strata)
        st["pending"] = t
        return t

    def on_step(self, run, obs, out, action):
        if int(run.kind) != int(EpisodeKind.RUN):
            return
        st = run.state[self.name]
        if st["astar"] is not None and st["pending"] is None and action != st["astar"]:
            st["mismatch"] += 1         # 훅이 개입하지 않았는데 드라이버의 행동이 로짓 argmax와 다르다(가정 위반 감시)
        st["track"].update(obs, int(action))

    def on_run_end(self, run, final, result):
        st = run.state[self.name]
        return {"habit": self.habit.label, "trigger_steps": st["trigger"], "override_steps": st["override"], "no_target": st["no_target"],
                "loop_guard": st["loop_guard"], "first": st["first"], "by_act": st["by_act"], "astar_mismatch": st["mismatch"],
                "death": st["track"].death(final, result)}


def shadow_digest() -> str:
    """카탈로그 다이제스트: 암 목록과 습관 버전. 습관 정의를 바꾸면 훅 버전을 올려 기존 결과와 섞이지 않게 한다."""
    return fingerprint({"arms": {k: [c.habit_id, a, c.version] for k, (c, a) in sorted(ARM_DEFS.items())}})[:8]


class HabitShadowHook(Hook):
    """그림자 통과: 17개 암의 술어를 평가만 하고 항상 None을 돌려준다(행동을 바꾸지 않는다). 암별 첫 가상 개입 이후에는 그 암의 평가를 멈춘다."""
    version = 1

    def __init__(self, arms: tuple[str, ...] | None = None):
        self.arm_keys = tuple(arms) if arms is not None else tuple(ARM_DEFS)
        self.habits = {k: make_habit(k) for k in self.arm_keys}
        self.name = "habit_shadow@" + shadow_digest()

    def on_run_start(self, run):
        run.state[self.name] = {"track": Track(), "arms": {k: {"trigger": 0, "no_target": 0, "first": None} for k in self.arm_keys},
                                "astar": None, "mismatch": 0}

    def choose(self, run, obs, out):
        if int(run.kind) != int(EpisodeKind.RUN):
            return None
        st = run.state[self.name]
        st["astar"] = None
        astar = finite_argmax(out.logits, obs.num_actions)
        if astar is None:
            return None
        st["astar"] = astar
        for k, a in st["arms"].items():
            if a["first"] is not None:
                continue
            hit = self.habits[k].evaluate(st["track"], obs, astar, out.logits)
            if hit is None:
                continue
            a["trigger"] += 1
            if hit.target is None:
                a["no_target"] += 1
            elif hit.target != astar:
                a["first"] = _describe(run, obs, st["track"], astar, int(hit.target), out.logits, hit.strata)
        return None

    def on_step(self, run, obs, out, action):
        if int(run.kind) != int(EpisodeKind.RUN):
            return
        st = run.state[self.name]
        if st["astar"] is not None and action != st["astar"]:
            st["mismatch"] += 1
        st["track"].update(obs, int(action))

    def on_run_end(self, run, final, result):
        st = run.state[self.name]
        return {"arms": {k: {"trigger_steps": a["trigger"], "no_target": a["no_target"], "first": a["first"]} for k, a in st["arms"].items()},
                "death": st["track"].death(final, result), "astar_mismatch": st["mismatch"]}


def _make(key: str) -> HabitHook:
    return HabitHook(key)


# 명세에서 "sts2eval.habits:heal_late_65"로 지정하는 인자 없는 호출 가능 객체
ARMS = {k: partial(_make, k) for k in ARM_DEFS}
globals().update(ARMS)
shadow = habit_shadow = HabitShadowHook
