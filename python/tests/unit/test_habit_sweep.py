"""제안 6 습관 개입 스위프(`design_proposal6_habit_sweep_20261209.md` 5.5절 체크리스트).

- 합성 Format-27 프레임: 습관 10종 17개 암의 술어 진리표·목표·대체 경로·순환 방지(T-F1·F4–F7), 추적 상태, 사망 분류
- 가짜 게임(PyDriver 위): 그림자 통과 동일성·무발동 동일성·`t == a*` 무개입·결정성·그림자-암 정합(T-I1–I5)
- 통계: `bh_fdr`·`holm`·`mcnemar_z`·단측 McNemar, 집계·처분·보고서 린트(T-S1–S4)
- 지문: 습관을 쓰지 않는 명세·계약의 지문 불변(T-I6), 훅 이름 분리와 재개 거부(T-I7), 가드레일(T-G1·G2)
- 실프레임·종단(엔진 필요, 없으면 건너뜀): 방 종류 상수·보스 직전 추적·3막 보스 좌표·격분 기록(T-F2·F3·F8·F9), 건너뛰기 재진입(T-F10),
  그림자 통과 = 훅 없는 실행(T-E1), 오케스트레이터 종단 실행

엔진 테스트는 `STS2_HEADLESS_DLL`·`STS2_BIN_DIR`로 본 체크아웃의 빌드를 가리키고, 공포 모드 체크포인트는 `STS2_TEST_DREAD_CKPT`(기본
`~/v5000_export/ckpt/dread_v6000_ema.pt`), 표준 모드는 `STS2_TEST_CKPT`(기본 `weights/files_v5/fool_ema_v24181.pt`)로 지정한다.
"""
from __future__ import annotations

import math
import random
import re
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env.protocol import DecisionKind as D
from sts2env.protocol import TokenKind as T
from sts2env.protocol import Zone as Z
from sts2eval import habits as H
from sts2eval.contract import EpisodeKind
from sts2eval.driver_py import RunCtx, StepOut
from sts2eval.stats import bh_fdr, holm, mcnemar_exact, mcnemar_one_sided, mcnemar_z
from tests.support.habits import (
    ATTACK,
    CARD,
    END,
    HS,
    POWER,
    ROOT,
    SKILL,
    arm_rec,
    cand,
    card_reward,
    frame,
    make_sweep,
    map_frame,
    play,
    rest,
    tok,
)

# ================================================================ 합성 프레임 ====


NEG = -np.inf


class Rig:
    """훅 하나를 실제 `RunCtx` 위에서 한 스텝씩 구동한다(드라이버의 호출 순서와 같다: choose → on_step)."""

    def __init__(self, key: str):
        self.hook = H.ARMS[key]()
        self.run = RunCtx({}, EpisodeKind.RUN, None, 0, 0.0)
        self.hook.on_run_start(self.run)

    @property
    def st(self):
        return self.run.state[self.hook.name]

    def step(self, obs, logits):
        out = StepOut(np.array(logits, np.float32), 0.0, {})
        c = self.hook.choose(self.run, obs, out)
        a = int(c) if c is not None else int(np.argmax(out.logits))
        self.hook.on_step(self.run, obs, out, a)
        self.run.actions.append(a)
        return c

    def counts(self):
        s = self.st
        return {k: s[k] for k in ("trigger", "override", "no_target", "loop_guard")}


def pre_boss(rig: Rig, v: bool = True) -> Rig:
    rig.st["track"].pre_boss = v
    return rig


# ---------------------------------------------------------------- T-F1 헬퍼별 좌표

@pytest.mark.unit
def test_f1_helper_coordinates():
    hp = tok(T.POTION, "POTION.FIRE_POTION", Z.ALLY, f={0: 0, 1: 1})
    gone = tok(T.POTION, "POTION.FIRE_POTION", Z.OFFER, f={0: -1})
    en = tok(T.CREATURE, None, Z.ENEMY, f={0: 30, 1: 40, 3: 1})
    dead = tok(T.CREATURE, None, Z.ENEMY, f={0: 0, 1: 40, 3: 0})
    pw = tok(T.POWER, "POWER.ENRAGE_POWER", Z.ENEMY, owner=3, f={0: 4})
    pw_dead = tok(T.POWER, "POWER.ENRAGE_POWER", Z.ENEMY, owner=4, f={0: 9})
    cs = tok(T.COMBAT_STAT, None, Z.ENEMY, owner=3, f={0: 1, 1: 2, 2: 1})
    cs0 = tok(T.COMBAT_STAT, None, Z.ENEMY, owner=3, f={0: 0, 2: 7})
    o = frame(D.COMBAT, hp=35, mhp=70, turn=4, slots=3, deck=21, room=3, toks=[hp, gone, en, dead, pw, pw_dead, cs, cs0],
              cands=[cand(1), cand(3, a=1)])
    assert H.hp_frac(o) == 0.5 and H.deck_size(o) == 21 and H.room_type(o) == 3 and H.turn_no(o) == 4
    assert H.potions_held(o) == 1 and H.potion_cands(o) == [1]
    assert H.alive_enemies(o) == [3]
    assert H.enemy_power(o, 3, "POWER.ENRAGE_POWER") == 4.0 and H.enemy_power(o, 4, "POWER.ENRAGE_POWER") == 9.0
    assert H.phases_left(o, 3) == 1 and H.phases_left(o, 4) is None
    assert H.cands_of_kind(o, 1, 3) == [0, 1]
    # 보스 행, 휴식 선택지, 카드 유형
    rest = tok(T.OPTION, "REST:HEAL", f={2: 0.2})
    node = tok(T.MAP_NODE, "MAPNODE:Boss", f={0: 16})
    m = frame(D.REST_SITE, toks=[rest, node], cands=[cand(13, a=1)])
    assert H.rest_options(m, "REST:HEAL") == [0] and H.rest_options(m, "REST:SMITH") == []
    assert H.map_boss_row(m) == 16 and H.map_boss_row(frame(D.COMBAT)) is None
    card = tok(T.CARD, SKILL, Z.HAND)
    c2 = frame(D.COMBAT, toks=[card])
    assert H.card_type(c2, 1) == "Skill"
    # TINKER:TYPE(카드 인스턴스의 유형)가 카탈로그보다 우선
    c3 = frame(D.COMBAT, toks=[card, tok(T.POWER, "TINKER:TYPE.ATTACK", Z.HAND, owner=1)])
    assert H.card_type(c3, 1) == "Attack"
    assert H.card_type(frame(D.COMBAT, toks=[tok(T.CARD, ATTACK, Z.HAND)]), 1) == "Attack"
    assert H.card_type(frame(D.COMBAT, toks=[tok(T.CARD, POWER, Z.HAND)]), 1) == "Power"


@pytest.mark.unit
def test_f1_vocab_ids_by_name():
    names, ids = H._vocab()
    assert names[ids["POWER.ENRAGE_POWER"]] == "POWER.ENRAGE_POWER" and ids["POWER.ENRAGE_POWER"] == 1344
    assert {"REST:HEAL", "REST:SMITH", "ALT:SKIP", "MAPNODE:Elite", "MAPNODE:Boss"} <= set(ids)
    assert len(H.ARM_DEFS) == 17 and set(H.ARMS) == set(H.ARM_DEFS)
    assert len({c.habit_id for c, _ in H.ARM_DEFS.values()}) == 10
    labels = [H.arm_label(k) for k in H.ARM_DEFS]
    assert len(set(labels)) == 17 and "heal_late@0.65" in labels and "lethal_now" in labels and "enrage_discipline@setup_ok" in labels


# ---------------------------------------------------------------- 휴식 프레임


@pytest.mark.unit
def test_f4_heal_late():
    rig = pre_boss(Rig("heal_late_65"))
    # 정책이 강화(1)를 고른다 → 회복(0)으로 바꾼다
    assert rig.step(rest(hp=50), [0.0, 5.0]) == 0
    assert rig.counts() == {"trigger": 1, "override": 1, "no_target": 0, "loop_guard": 0}
    f = rig.st["first"]
    assert (f["policy"], f["forced"], f["decision"], f["pre_boss"]) == ("REST:SMITH", "REST:HEAL", "REST_SITE", True)
    assert f["strata"] == {"heal_gain": 0.2, "heal_extra": 0.2} and 0 < f["p_habit"] < 0.01 and f["logit_gap"] == 5.0
    # T-I3: 정책이 이미 회복이면 None이고 trigger만 오른다
    assert rig.step(rest(hp=50), [5.0, 0.0]) is None and rig.counts()["trigger"] == 2 and rig.counts()["override"] == 1
    # 조건을 하나씩 깬 비발동 프레임
    assert pre_boss(Rig("heal_late_65"), False).step(rest(hp=50), [0, 5]) is None                    # 보스 직전이 아니다
    r2 = pre_boss(Rig("heal_late_65"))
    assert r2.step(rest(hp=65), [0, 5]) is None and r2.step(rest(hp=90), [0, 5]) is None and r2.counts()["trigger"] == 0     # 문턱 경계는 미만
    assert pre_boss(Rig("heal_late_80")).step(rest(hp=70), [0, 5]) == 0 and pre_boss(Rig("heal_late_90")).step(rest(hp=85), [0, 5]) == 0
    assert pre_boss(Rig("heal_late_80")).step(rest(hp=85), [0, 5]) is None                               # 용량-반응: 암마다 문턱이 다르다
    r3 = pre_boss(Rig("heal_late_65"))
    assert r3.step(frame(D.COMBAT, hp=10, mhp=100, cands=[cand(1)]), [0.0]) is None and r3.counts()["trigger"] == 0
    # T-F5: 회복 후보가 없거나 회복량이 0이거나 로짓이 -inf면 no_target
    for obs, lg in ((rest(hp=50, with_heal=False), [5.0]), (rest(hp=50, heal=0.0), [0.0, 5.0]), (rest(hp=50), [NEG, 5.0])):
        r = pre_boss(Rig("heal_late_65"))
        assert r.step(obs, lg) is None and r.counts() == {"trigger": 1, "override": 0, "no_target": 1, "loop_guard": 0}, obs.cand_ints
    # 동점이면 가장 작은 후보 번호, -inf 후보 제외
    two = frame(D.REST_SITE, hp=50, mhp=100, toks=[tok(T.OPTION, "REST:HEAL", f={2: 0.2}), tok(T.OPTION, "REST:HEAL", f={2: 0.2}),
                                                 tok(T.OPTION, "REST:SMITH", f={2: 0.9})],
                cands=[cand(13, a=1), cand(13, a=2), cand(13, a=3)])
    assert pre_boss(Rig("heal_late_65")).step(two, [1.0, 1.0, 9.0]) == 0
    assert pre_boss(Rig("heal_late_65")).step(two, [NEG, 1.0, 9.0]) == 1


@pytest.mark.unit
def test_f4_smith_early():
    k = "smith_early_75"
    assert Rig(k).step(rest(hp=80), [5.0, 0.0]) == 1                                                  # 강화로 바꾼다
    assert Rig(k).step(rest(hp=80, act=1), [5.0, 0.0]) == 1
    for obs, lg in ((rest(hp=80, act=2), [5, 0]), (rest(hp=74), [5, 0]), (rest(hp=80), [0, 5]),     # 3막, 저체력, 이미 강화
                    (rest(hp=80, with_smith=False), [5.0]), (rest(hp=80, smith=0.0), [5, 0])):          # 강화 후보 없음·강화할 카드 없음
        r = Rig(k)
        assert r.step(obs, lg) is None and r.counts()["override"] == 0 and r.counts()["no_target"] == 0
    # 다른 선택지(예: 파기)를 고르면 건드리지 않는다
    o = rest(hp=80, extra=["REST:DIG"])
    r = Rig(k)
    assert r.step(o, [0, 0, 5.0]) is None and r.counts()["trigger"] == 0
    r = pre_boss(Rig(k))
    r.step(rest(hp=80), [5.0, 0.0])
    assert r.st["first"]["strata"] == {"pre_boss": True}                                              # H1과의 교차 확인용 층화


# ---------------------------------------------------------------- 지도 프레임


@pytest.mark.unit
def test_f4_no_elite_a1_lowhp():
    k = "no_elite_a1_lowhp_50"
    r = Rig(k)
    assert r.step(map_frame(hp=30), [9.0, 1.0, 2.0]) == 2                                             # 엘리트 제외 최고 로짓(미지)
    assert r.st["first"]["policy"] == "MAPNODE:Elite" and r.st["first"]["forced"] == "MAPNODE:Unknown" and r.st["first"]["strata"] == {}
    assert Rig(k).step(map_frame(hp=30), [9.0, 1.0, 1.0]) == 1                                        # 동점이면 작은 번호
    assert Rig(k).step(map_frame(hp=30), [9.0, NEG, 1.0]) == 2                                        # -inf 제외
    for obs, lg in ((map_frame(hp=50), [9, 1, 2]), (map_frame(hp=30, act=1), [9, 1, 2]), (map_frame(hp=30), [1, 9, 2])):
        rr = Rig(k)
        assert rr.step(obs, lg) is None and rr.counts()["trigger"] == 0 and rr.counts()["override"] == 0
    assert Rig("no_elite_a1_lowhp_70").step(map_frame(hp=60), [9, 1, 2]) == 2 and Rig(k).step(map_frame(hp=60), [9, 1, 2]) is None
    # T-F5: 모든 이동 후보가 엘리트
    rr = Rig(k)
    assert rr.step(map_frame(hp=30, kinds=("MAPNODE:Elite", "MAPNODE:Elite")), [9.0, 1.0]) is None
    assert rr.counts() == {"trigger": 1, "override": 0, "no_target": 1, "loop_guard": 0}
    # 경로 요약 계약일 때만 층화(대체 경로의 보스까지 최소 엘리트, 다음 휴식 전 최소 엘리트)
    rr = Rig(k)
    rr.step(map_frame(hp=30, route=True), [9.0, 1.0, 2.0])
    assert rr.st["first"]["strata"] == {"elites_to_boss": 4, "elites_before_rest": 3}


# ---------------------------------------------------------------- 전투 프레임

def potion_tok(slot=0):
    return tok(T.POTION, "POTION.FIRE_POTION", Z.ALLY, f={0: slot, 1: 1})


def boss_combat(cands, *, potions=1, act=2, left=2, won=0, room=3, turn=1, hp=50, slots=3, extra_toks=()):
    return frame(D.COMBAT, act=act, left=left, won=won, room=room, turn=turn, hp=hp, mhp=80, slots=slots,
                 toks=[potion_tok(i) for i in range(potions)] + list(extra_toks), cands=cands)


POT = lambda left=45: cand(3, a=1, f={10: 5, 11: left})                                                # noqa: E731


@pytest.mark.unit
def test_f4_potion_reserve_b2():
    k = "potion_reserve_b2_1"
    cs = [END(), CARD(), POT(), cand(4, a=1)]
    assert Rig(k).step(boss_combat(cs), [1.0, 2.0, 9.0, 8.0]) == 1                                    # 포션 사용 → 카드(턴 종료·카드 중 최고)
    r = Rig(k)
    assert r.step(boss_combat(cs), [3.0, 2.0, 9.0, 8.0]) == 0 and r.st["first"]["strata"] == {"potions": 1}
    assert Rig(k).step(boss_combat(cs), [NEG, 2.0, 9.0, 8.0]) == 1
    # 포션 버리기는 목표에서 빠진다: 로짓이 가장 높아도 고르지 않는다(턴 종료가 목표)
    assert Rig(k).step(boss_combat([END(), POT(), cand(4, a=1)]), [1.0, 9.0, 0.0]) == 0
    for obs in (boss_combat(cs, left=1), boss_combat(cs, room=1), boss_combat(cs, act=1), boss_combat(cs, won=1, left=1),
                boss_combat(cs, potions=2)):
        rr = Rig(k)
        assert rr.step(obs, [1.0, 2.0, 9.0, 8.0]) is None and rr.counts()["trigger"] == 0 and rr.counts()["override"] == 0
    assert Rig("potion_reserve_b2_2").step(boss_combat(cs, potions=2), [1.0, 2.0, 9.0, 8.0]) == 1      # @2는 @1의 발동 집합을 포함한다
    # 치명 상황(비치명 조건 거짓)이면 포션을 허용한다
    rr = Rig(k)
    assert rr.step(boss_combat([END(left=-3), CARD(left=0), POT()]), [1.0, 2.0, 9.0]) is None and rr.counts()["trigger"] == 0
    assert Rig(k).step(boss_combat(cs), [1.0, 2.0, 0.0, 0.0]) is None                                  # 정책이 포션이 아니면 무관


@pytest.mark.unit
def test_f4_potion_dump_final():
    k = "potion_dump_final_2"
    cs = [END(), CARD(), POT(), POT()]
    assert Rig(k).step(boss_combat(cs, left=1, turn=2), [9.0, 2.0, 1.0, 3.0]) == 3                  # 포션 후보 중 로짓 최고
    assert Rig(k).step(boss_combat(cs, left=1, turn=2), [9.0, 2.0, NEG, 3.0]) == 3
    assert Rig(k).step(boss_combat([END(), POT(), POT()], left=1), [9.0, 2.0, 2.0]) == 1              # 동점이면 작은 번호
    for obs, lg in ((boss_combat(cs, left=1, turn=3), [9, 2, 1, 3]), (boss_combat(cs, left=2), [9, 2, 1, 3]),       # 턴 초과, 최종 보스 아님
                    (boss_combat(cs, left=1, room=2), [9, 2, 1, 3]), (boss_combat(cs, left=1), [1, 2, 9, 3])):     # 엘리트, 이미 포션
        rr = Rig(k)
        assert rr.step(obs, lg) is None and rr.counts()["override"] == 0
    rr = Rig(k)
    assert rr.step(boss_combat([END(), CARD()], left=1), [9.0, 1.0]) is None and rr.counts()["trigger"] == 0      # 포션 후보 없음
    # 같은 턴 개입은 포션 칸 수를 넘지 않는다(칸 1개: 두 번째는 막고 loop_guard)
    rr = Rig(k)
    o = boss_combat(cs, left=1, turn=1, slots=1)
    assert rr.step(o, [9.0, 2.0, 1.0, 3.0]) == 3 and rr.step(o, [9.0, 2.0, 1.0, 3.0]) is None
    assert rr.counts() == {"trigger": 2, "override": 1, "no_target": 0, "loop_guard": 1}


@pytest.mark.unit
def test_f4_lethal_potion_save_and_f7_bound():
    k = "lethal_potion_save"
    # 방어를 전부 써도 못 산다: 체력 20, 턴 종료 시 피해 30, 방어 카드 없음 → bound = -10
    cs = [END(loss=30, left=-10), CARD(blk=0, left=-10), POT(left=-5), POT(left=7)]
    o = frame(D.COMBAT, hp=20, mhp=80, toks=[potion_tok(0), potion_tok(1)], cands=cs)
    assert H.survive_bound(o) == -10.0
    r = Rig(k)
    assert r.step(o, [9.0, 5.0, 8.0, 1.0]) == 3 and r.st["first"]["strata"] == {"bound": -10.0}           # 생존(f11 > 0) 포션 우선
    # 생존 포션이 없으면 포션 후보 전체의 best
    o2 = frame(D.COMBAT, hp=20, mhp=80, toks=[potion_tok(0)], cands=[END(loss=30, left=-10), POT(left=-5), POT(left=-9)])
    assert Rig(k).step(o2, [9.0, 1.0, 2.0]) == 2
    # T-F7: 방어 카드 두 장을 합치면 사는 프레임에서는 발동하지 않는다(체력 20, 피해 30, 방어 6 + 6 → bound 2 > 0)
    two = frame(D.COMBAT, hp=20, mhp=80, toks=[potion_tok(0), tok(T.CARD, SKILL, Z.HAND), tok(T.CARD, SKILL, Z.HAND)],
                cands=[END(loss=30, left=-10), CARD(a=2, blk=6, left=-4), CARD(a=3, blk=6, left=-4), POT(left=-5)])
    assert H.survive_bound(two) == 2.0
    rr = Rig(k)
    assert rr.step(two, [9.0, 1.0, 1.0, 2.0]) is None and rr.counts()["trigger"] == 0
    # 같은 카드의 대상만 다른 후보 둘은 한 장으로 센다(최댓값)
    dup = frame(D.COMBAT, hp=20, mhp=80, toks=[potion_tok(0), tok(T.CARD, SKILL, Z.HAND)],
                cands=[END(loss=30, left=-10), CARD(a=2, blk=6), CARD(a=2, blk=9), POT(left=-5)])
    assert H.survive_bound(dup) == 20 - 30 + 9
    # 예외: 정책이 처치 후보이고 그 후보 뒤에 산다 → 발동하지 않는다
    ex = frame(D.COMBAT, hp=20, mhp=80, toks=[potion_tok(0)], cands=[END(loss=30, left=-10), CARD(kill=1, left=5), POT(left=1)])
    rr = Rig(k)
    assert rr.step(ex, [1.0, 9.0, 2.0]) is None and rr.counts()["trigger"] == 0
    # 정책이 이미 포션 / 포션 후보 없음
    assert Rig(k).step(o, [1.0, 1.0, 9.0, 1.0]) is None
    assert Rig(k).step(frame(D.COMBAT, hp=20, mhp=80, cands=[END(loss=30, left=-10), CARD(left=-1)]), [9.0, 1.0]) is None


@pytest.mark.unit
def test_f4_deck_cap_and_f5_f6():
    k = "deck_cap_30"
    r = Rig(k)
    o = card_reward(deck=30)
    assert r.step(o, [5.0, 1.0]) == 1 and r.st["first"]["forced"] == "ALT:SKIP" and r.st["first"]["strata"] == {"deck": 30}
    assert Rig("deck_cap_25").step(card_reward(deck=26), [5.0, 1.0]) == 1 and Rig(k).step(card_reward(deck=26), [5.0, 1.0]) is None
    assert Rig("deck_cap_35").step(card_reward(deck=34), [5.0, 1.0]) is None and Rig("deck_cap_35").step(card_reward(deck=35), [5.0, 1.0]) == 1
    assert Rig(k).step(o, [1.0, 5.0]) is None                                                           # 정책이 이미 건너뜀
    rr = Rig(k)
    assert rr.step(card_reward(deck=29), [5.0, 1.0]) is None and rr.counts()["trigger"] == 0
    # T-F5: 건너뛰기 후보가 없으면 no_target
    rr = Rig(k)
    assert rr.step(card_reward(deck=30, skip=False), [5.0]) is None
    assert rr.counts() == {"trigger": 1, "override": 0, "no_target": 1, "loop_guard": 0}
    rr = Rig(k)
    assert rr.step(o, [5.0, NEG]) is None and rr.counts()["no_target"] == 1                             # -inf 건너뛰기는 목표가 아니다
    # T-F6: 같은 (막, 층)에서 5번째 발동은 개입하지 않고 loop_guard
    rr = Rig(k)
    res = [rr.step(o, [5.0, 1.0]) for _ in range(6)]
    assert res == [1, 1, 1, 1, None, None] and rr.counts() == {"trigger": 6, "override": 4, "no_target": 0, "loop_guard": 2}
    assert rr.step(frame(D.CARD_REWARD, floor=6, deck=30, toks=[tok(T.CARD, ATTACK, Z.OFFER)], cands=[cand(7, a=1), cand(8, name="ALT:SKIP")]),
                   [5.0, 1.0]) == 1                                                                      # 다른 층은 다시 허용
    assert rr.st["by_act"] == [5, 0, 0]


def enrage_combat(cands, *, enrage=True, alive=True, cards=None, extra=()):
    en = tok(T.CREATURE, None, Z.ENEMY, f={0: 30 if alive else 0, 1: 90, 3: 1 if alive else 0})
    toks = [en] + ([tok(T.POWER, "POWER.ENRAGE_POWER", Z.ENEMY, owner=1, f={0: 3})] if enrage else [])
    toks += cards if cards is not None else [tok(T.CARD, SKILL, Z.HAND), tok(T.CARD, ATTACK, Z.HAND)]
    return frame(D.COMBAT, toks=toks + list(extra), cands=cands)


@pytest.mark.unit
def test_f4_enrage_discipline():
    # 카드 기록: 인덱스 1 = 적, 2 = 격분 능력, 3 = 스킬, 4 = 공격
    cs = [END(), cand(2, a=3, f={8: 0, 7: 0, 10: 5, 11: 45}), cand(2, a=4, f={8: 0, 7: 0}), POT()]
    base = enrage_combat(cs)
    r = Rig("enrage_discipline_strict")
    assert r.step(base, [1.0, 9.0, 3.0, 0.5]) == 2                                                    # 허용 집합 {턴 종료, 포션, 공격}의 best
    assert Rig("enrage_discipline_strict").step(base, [1.0, 9.0, 0.5, 3.0]) == 3
    assert Rig("enrage_discipline_strict").step(base, [1.0, 9.0, NEG, NEG]) == 0                      # 유한한 허용 후보는 턴 종료뿐
    for obs, lg in ((enrage_combat(cs, enrage=False), [1, 9, 3, 0]), (enrage_combat(cs, alive=False), [1, 9, 3, 0]),   # 격분 없음·죽은 적
                    (base, [1, 3, 9, 0])):                                                              # 정책이 이미 공격
        rr = Rig("enrage_discipline_strict")
        assert rr.step(obs, lg) is None and rr.counts()["override"] == 0
    # 방어 스킬(f8 > 0)·처치(f7 == 1) 스킬은 허용
    for f in ({8: 6}, {7: 1}):
        o = enrage_combat([END(), cand(2, a=3, f=f), cand(2, a=4)])
        assert Rig("enrage_discipline_strict").step(o, [1.0, 9.0, 3.0]) is None
    # strict와 setup_ok의 차이: 에너지·손패를 주는 준비 스킬
    setup = enrage_combat([END(), cand(2, a=3, f={12: 1}), cand(2, a=4)])
    assert Rig("enrage_discipline_strict").step(setup, [1.0, 9.0, 3.0]) == 2
    assert Rig("enrage_discipline_setup_ok").step(setup, [1.0, 9.0, 3.0]) is None
    setup2 = enrage_combat([END(), cand(2, a=3, f={13: 2}), cand(2, a=4)])
    assert Rig("enrage_discipline_setup_ok").step(setup2, [1.0, 9.0, 3.0]) is None
    # setup_ok에서는 준비 스킬이 허용 후보이기도 하다(다른 순수 스킬 → 준비 스킬)
    two = enrage_combat([END(), cand(2, a=3, f={}), cand(2, a=5, f={13: 2})], cards=[tok(T.CARD, SKILL, Z.HAND), tok(T.CARD, SKILL, Z.HAND),
                                                                                    tok(T.CARD, SKILL, Z.HAND)])
    assert Rig("enrage_discipline_setup_ok").step(two, [0.0, 9.0, 3.0]) == 2
    assert Rig("enrage_discipline_strict").step(two, [0.0, 9.0, 3.0]) == 0
    # 카드 인스턴스의 유형(TINKER:TYPE.ATTACK)이 카탈로그의 스킬보다 우선: 공격으로 보면 개입하지 않는다
    tinker = enrage_combat(cs, extra=[tok(T.POWER, "TINKER:TYPE.ATTACK", Z.HAND, owner=3)])
    assert Rig("enrage_discipline_strict").step(tinker, [1.0, 9.0, 3.0, 0.5]) is None
    # 카드 후보가 아닌 정책 행동(턴 종료)은 건드리지 않는다
    assert Rig("enrage_discipline_strict").step(base, [9.0, 1.0, 3.0, 0.5]) is None


@pytest.mark.unit
def test_f4_lethal_now():
    en = tok(T.CREATURE, None, Z.ENEMY, f={0: 10, 1: 90, 3: 1})
    cs = [END(), CARD(a=2, kill=1), CARD(a=2, kill=1), CARD(a=2, kill=0)]
    o = frame(D.COMBAT, toks=[en, tok(T.CARD, ATTACK, Z.HAND)], cands=cs)
    r = Rig("lethal_now")
    assert r.step(o, [9.0, 1.0, 1.0, 5.0]) == 1                                                       # 처치 후보 중 best(동점이면 작은 번호)
    assert Rig("lethal_now").step(o, [9.0, 1.0, 2.0, 5.0]) == 2
    assert Rig("lethal_now").step(o, [1.0, 5.0, 9.0, 1.0]) is None                                    # 정책이 이미 처치
    en2 = tok(T.CREATURE, None, Z.ENEMY, f={0: 10, 1: 90, 3: 1})
    two = frame(D.COMBAT, toks=[en, en2, tok(T.CARD, ATTACK, Z.HAND)], cands=cs)
    rr = Rig("lethal_now")
    assert rr.step(two, [9.0, 1.0, 1.0, 5.0]) is None and rr.counts()["trigger"] == 0                  # 적이 둘
    phase = tok(T.COMBAT_STAT, None, Z.ENEMY, owner=1, f={0: 1, 1: 2, 2: 1})
    assert Rig("lethal_now").step(frame(D.COMBAT, toks=[en, phase, tok(T.CARD, ATTACK, Z.HAND)], cands=cs), [9.0, 1.0, 1.0, 5.0]) is None
    phase0 = tok(T.COMBAT_STAT, None, Z.ENEMY, owner=1, f={0: 1, 1: 2, 2: 0})
    assert Rig("lethal_now").step(frame(D.COMBAT, toks=[en, phase0, tok(T.CARD, ATTACK, Z.HAND)], cands=cs), [9.0, 1.0, 1.0, 5.0]) == 1
    nokill = frame(D.COMBAT, toks=[en], cands=[END(), CARD(a=2, kill=0)])
    assert Rig("lethal_now").step(nokill, [9.0, 1.0]) is None
    assert Rig("lethal_now").step(o, [9.0, NEG, NEG, 5.0]) is None                                      # 유한한 처치 후보가 없으면 목표가 없다(개입 없음)


@pytest.mark.unit
def test_f4_survive_eot():
    k = "survive_eot"
    cs = [END(loss=60, left=-10), CARD(left=3), CARD(left=9), CARD(left=-4)]
    o = frame(D.COMBAT, hp=50, mhp=80, cands=cs)
    assert Rig(k).step(o, [9.0, 1.0, 2.0, 5.0]) == 2                                                  # 살 수 있는 카드 중 best
    assert Rig(k).step(o, [9.0, 2.0, 2.0, 5.0]) == 1                                                  # 동점이면 작은 번호
    assert Rig(k).step(o, [9.0, 1.0, NEG, 5.0]) == 1
    for obs, lg in ((frame(D.COMBAT, hp=50, mhp=80, cands=[END(loss=49, left=1), CARD(left=3)]), [9, 1]),       # 끝내도 산다
                    (o, [1, 1, 9, 1]),                                                                  # 정책이 턴 종료가 아니다
                    (frame(D.COMBAT, hp=50, mhp=80, cands=[END(loss=60, left=-10), CARD(left=-3)]), [9, 1])):    # 살 행동이 없다
        rr = Rig(k)
        assert rr.step(obs, lg) is None and rr.counts()["override"] == 0
    assert Rig(k).step(frame(D.COMBAT, hp=50, mhp=80, cands=[END(loss=50, left=0), CARD(left=3)]), [9, 1]) == 1       # 피해 == 체력도 죽는다


@pytest.mark.unit
def test_f6_combat_turn_cap():
    k = "survive_eot"
    rr = Rig(k)
    o = frame(D.COMBAT, hp=50, mhp=80, turn=2, cands=[END(loss=60, left=-10), CARD(left=3)])
    res = [rr.step(o, [9.0, 1.0]) for _ in range(10)]
    assert res == [1] * 8 + [None, None] and rr.counts()["loop_guard"] == 2
    o3 = frame(D.COMBAT, hp=50, mhp=80, turn=3, cands=[END(loss=60, left=-10), CARD(left=3)])
    assert rr.step(o3, [9.0, 1.0]) == 1                                                                 # 다음 턴은 다시 허용


@pytest.mark.unit
def test_noop_when_non_run_or_no_finite():
    rig = Rig("survive_eot")
    rig.run.kind = EpisodeKind.COMBAT
    o = frame(D.COMBAT, hp=50, mhp=80, cands=[END(loss=60, left=-10), CARD(left=3)])
    assert rig.hook.choose(rig.run, o, StepOut(np.array([9.0, 1.0], np.float32), 0.0, {})) is None
    rig2 = Rig("survive_eot")
    assert rig2.step(o, [NEG, NEG]) is None and rig2.counts()["trigger"] == 0


# ---------------------------------------------------------------- 추적 상태·사망 분류

@pytest.mark.unit
def test_pre_boss_tracking_and_room():
    tr = H.Track()
    m = map_frame(kinds=("MAPNODE:RestSite", "MAPNODE:Monster"), row=15, boss_row=16)
    tr.update(m, 0)
    assert tr.pre_boss and tr.room == "MAPNODE:RestSite"
    tr.update(map_frame(kinds=("MAPNODE:Monster",), row=14, boss_row=16), 0)
    assert not tr.pre_boss
    tr.update(map_frame(kinds=("MAPNODE:Boss",), row=16, boss_row=16), 0)
    assert not tr.pre_boss and tr.room == "MAPNODE:Boss"
    # 보스 노드가 없는 지도 프레임은 보스 직전으로 보지 않는다
    nb = frame(D.MAP, toks=[tok(T.MAP_NODE, "MAPNODE:Monster", f={0: 15})], cands=[cand(15, a=1)])
    tr.update(nb, 0)
    assert not tr.pre_boss
    # 지도 이동이 아닌 행동은 추적 상태를 바꾸지 않는다
    tr2 = H.Track()
    tr2.update(m, 0)
    tr2.update(rest(hp=50), 0)
    assert tr2.pre_boss
    # 훅 단위: 지도 프레임 → 휴식 프레임에서 H1이 발동한다
    rig = Rig("heal_late_90")
    rig.step(map_frame(kinds=("MAPNODE:RestSite",), row=15), [1.0])
    assert rig.st["track"].pre_boss and rig.step(rest(hp=50), [0.0, 5.0]) == 0


@pytest.mark.unit
def test_death_classification():
    def death(act, room, left, won, win=False, final_act=None):
        tr = H.Track()
        tr.update(frame(D.COMBAT, act=act, left=left, won=won, room=room, floor=40, toks=[potion_tok(0), potion_tok(1)], cands=[END()]), 0)
        fin = SimpleNamespace(act=act if final_act is None else final_act, floor=40)
        return tr.death(fin, {"win": win, "act": act, "floor": 40})
    assert death(0, 3, 1, 0)["cls"] == "act1" and death(1, 3, 1, 0)["cls"] == "act2"
    assert death(2, 1, 2, 0)["cls"] == "act3_pre" and death(2, 2, 2, 0)["cls"] == "act3_pre"
    assert death(2, 3, 2, 0)["cls"] == "act3_b1" and death(2, 3, 1, 1)["cls"] == "act3_b2"
    d = death(2, 3, 2, 0)
    assert (d["room"], d["boss_won"], d["boss_left"], d["potions_left"], d["in_combat"]) == ("Boss", 0, 2, 2, True)
    assert death(2, 3, 2, 0, win=True) is None
    assert H.Track().death(None, {"win": False, "act": 1, "floor": 9})["cls"] == "act2"        # 전투 프레임 없이 죽음(이벤트 등)


# ================================================================ 가짜 게임(PyDriver 위) ====


@pytest.mark.unit
def test_i3_same_target_is_not_an_override():
    """목표가 정책 행동과 같으면 choose는 None이고 overrides는 오르지 않는다(드라이버 계수 정합)."""
    rig = pre_boss(Rig("heal_late_90"))
    o = rest(hp=50)
    for _ in range(3):
        assert rig.step(o, [5.0, 0.0]) is None
    assert rig.counts() == {"trigger": 3, "override": 0, "no_target": 0, "loop_guard": 0} and not rig.run.overrides
    recs = play([H.ARMS["heal_late_90"]()])
    for r in recs.values():
        hk = r["hooks"]["habit.heal_late@0.9"]
        assert r.get("overrides", {}).get("habit.heal_late@0.9", 0) == hk["override_steps"]
        assert hk["trigger_steps"] >= hk["override_steps"]


# ================================================================ 통계·집계·보고 ====

@pytest.mark.unit
def test_s1_bh_fdr_holm_mcnemar():
    p = [0.01, 0.04, 0.03, 0.005]
    q = bh_fdr(p)
    assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])
    # 기준 구현(손으로 쓴 정의)과 같고, 입력 순서를 섞어도 같은 q, 단조, 1로 잘림
    def ref(ps):
        m = len(ps)
        order = sorted(range(m), key=lambda i: ps[i])
        out, best = [0.0] * m, 1.0
        for r in range(m, 0, -1):
            i = order[r - 1]
            best = min(best, ps[i] * m / r)
            out[i] = best
        return out
    rng = random.Random(7)
    for _ in range(50):
        ps = [rng.random() ** 3 for _ in range(17)]
        qs = bh_fdr(ps)
        assert qs == pytest.approx(ref(ps)) and all(0 <= x <= 1 for x in qs)
        perm = list(range(17))
        rng.shuffle(perm)
        assert [bh_fdr([ps[i] for i in perm])[j] for j in range(17)] == pytest.approx([qs[i] for i in perm])
        srt = [qs[i] for i in sorted(range(17), key=lambda i: ps[i])]
        assert all(x <= y + 1e-12 for x, y in zip(srt, srt[1:]))                                          # p가 클수록 q도 크거나 같다
        assert all(qs[i] >= ps[i] - 1e-12 for i in range(17))
    assert bh_fdr([]) == [] and bh_fdr([0.5]) == [0.5] and bh_fdr([1.0, 1.0]) == [1.0, 1.0]
    assert bh_fdr([0.9, 0.001, 0.8])[1] == pytest.approx(0.003)
    with pytest.raises(ValueError):
        bh_fdr([0.1, float("nan")])
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06]) and holm([0.5]) == [0.5] and holm([0.4, 0.4]) == [0.8, 0.8]
    assert holm([0.001, 0.9]) == pytest.approx([0.002, 0.9])
    # McNemar z와 단측 p
    assert mcnemar_z(10, 4) == pytest.approx(6 / math.sqrt(14)) and mcnemar_z(0, 0) == 0.0 and mcnemar_z(3, 7) == pytest.approx(-4 / math.sqrt(10))
    assert mcnemar_one_sided(8, 2, +1) == pytest.approx(56 / 1024) and mcnemar_one_sided(2, 8, -1) == pytest.approx(56 / 1024)
    assert mcnemar_one_sided(8, 2, +1) * 2 == pytest.approx(mcnemar_exact(8, 2)) and mcnemar_one_sided(0, 0) == 1.0
    assert mcnemar_one_sided(2, 8, +1) == pytest.approx(1 - 11 / 1024) and mcnemar_one_sided(8, 2, -1) == pytest.approx(1 - 11 / 1024)


@pytest.mark.unit
def test_s2_s3_aggregation_exact():
    key, order, base, arm = make_sweep()
    s = HS.analyze_arm(key, base, arm, order)
    assert (s["n"], s["override_runs"], s["trigger_runs"]) == (10, 4, 4) and s["override_frac"] == 0.4
    assert s["table"] == {"both": 1, "b": 2, "c": 1, "neither": 0} and (s["wins_base"], s["wins_arm"]) == (2, 3)
    assert s["delta_wr"] == pytest.approx(1 / 10) and s["late"] == pytest.approx(1 / 4)
    assert s["mcnemar_z"] == pytest.approx(1 / math.sqrt(3)) and s["p_raw"] == pytest.approx(mcnemar_exact(2, 1)) == pytest.approx(1.0)
    se = math.sqrt((3 / 10 - 0.1 ** 2) / 10)
    assert s["delta_ci95"] == pytest.approx([0.1 - 1.959963984540054 * se, 0.1 + 1.959963984540054 * se])
    assert s["late_ci95"][0] < 0.25 < s["late_ci95"][1]
    # 사망 이동: 기준선 사망 s1(act1), s2(act3_b1) → 개입 사망 s3(act2)
    assert s["death_base"] == {"act1": 1, "act2": 0, "act3_pre": 0, "act3_b1": 1, "act3_b2": 0}
    assert s["death_shift"] == {"act1": -1, "act2": 1, "act3_pre": 0, "act3_b1": -1, "act3_b2": 0} and s["act_shift"] == {"A1": -1, "A2": 1, "A3": -1}
    assert [x["seed"] for x in s["seeds_gain"]] == ["s1", "s2"] and [x["seed"] for x in s["seeds_harm"]] == ["s3"]
    assert s["seeds_gain"][0]["step"] == 11 and s["seeds_gain"][0]["forced"] == "REST:HEAL"
    assert s["p_habit_median"] == 0.05 and s["logit_gap_median"] == 2.0 and s["override_steps_mean"] == 1.0
    assert s["strata"]["heal_gain"] == {"0.2+": [2, 1, 0], "0.3+": [2, 1, 1]} and s["strata"]["pre_boss"] == {"True": [4, 2, 1]}
    # T-S3: 감사 표본: 개입이 없는데 궤적이 갈린 s9만 noise_rate로 들어간다(ΔWR·표에는 들어가지 않는다)
    assert s["audit_n"] == 2 and s["noise_rate"] == 0.5 and s["rerun_strict"] is True
    assert s["prefix_mismatch"] == 0 and s["unrealized_runs"] == 0
    # 영향 없는 시드가 암 디렉터리에 없어도 집계는 0으로 처리한다(감사 표본 없음)
    s2 = HS.analyze_arm(key, base, {k: v for k, v in arm.items() if k in ("s0", "s1", "s2", "s3")}, order)
    assert s2["delta_wr"] == s["delta_wr"] and s2["noise_rate"] is None and s2["audit_n"] == 0 and not s2["rerun_strict"]
    # 접두 해시 불일치·개입 미실현·누락
    bad = dict(arm)
    bad["s1"] = arm_rec("s1", True, key, ph="WRONG")
    bad["s2"] = arm_rec("s2", True, key, ov=0, first_=None)
    del bad["s0"]
    s3 = HS.analyze_arm(key, base, bad, order)
    assert (s3["prefix_mismatch"], s3["unrealized_runs"], s3["missing"]) == (1, 1, 1) and s3["rerun_strict"]
    # 영향 시드가 0인 암
    s4 = HS.analyze_arm("survive_eot", base, {}, order)
    assert s4["override_runs"] == 0 and s4["late"] is None and s4["delta_wr"] == 0.0 and s4["p_raw"] == 1.0 and s4["mcnemar_z"] == 0.0


@pytest.mark.unit
def test_audit_sample_deterministic():
    seeds = [f"x{i}" for i in range(1000)]
    a = HS.audit_sample(seeds, 1000)
    assert a == HS.audit_sample(list(reversed(seeds)), 1000) and len(a) == 50 and len(set(a)) == 50
    assert len(HS.audit_sample(seeds, 5000)) == 100 and len(HS.audit_sample(seeds[:7], 1000)) == 7 and HS.audit_sample([], 10) == []


@pytest.mark.unit
def test_stage_a_promotion_and_classification():
    def S(arm, b, c, m, N=3000, habit=None, p_habit=0.05, **kw):
        habit = habit or H.ARM_DEFS[arm][0].habit_id
        d = (b - c) / N
        return {"arm": arm, "habit": habit, "n": N, "override_runs": m, "override_frac": m / N, "table": {"b": b, "c": c, "both": 0, "neither": 0},
                "delta_wr": d, "delta_ci95": [d - 0.01, d + 0.01], "late": (b - c) / m if m else None, "p_raw": mcnemar_exact(b, c),
                "p_habit_median": p_habit, **kw}
    stats = [S("heal_late_65", 60, 20, 300), S("heal_late_80", 5, 5, 200), S("survive_eot", 40, 10, 120), S("deck_cap_25", 10, 40, 250),
             S("smith_early_75", 14, 3, 150), S("lethal_now", 30, 28, 400)] + [S("potion_reserve_b2_1", 1, 1, 30)]
    HS.promote_a(stats)
    by = {s["arm"]: s for s in stats}
    assert by["heal_late_65"]["promoted"] and by["survive_eot"]["promoted"] and by["deck_cap_25"]["promoted"]          # 방향은 묻지 않는다
    assert by["deck_cap_25"]["direction"] == -1 and not by["heal_late_80"]["promoted"] and not by["lethal_now"]["promoted"]
    assert all(0 <= s["q_bh"] <= 1 for s in stats)
    # 탐색적 후보: q > 0.10이어도 m ≥ 100 ∧ |LATE| ≥ 5%p ∧ p ≤ 0.05
    e = [S("smith_early_75", 14, 2, 150), *[S(k, 1, 1, 10) for k in list(H.ARM_DEFS)[:16] if k != "smith_early_75"]]
    HS.promote_a(e)
    assert e[0]["promoted"] and e[0]["late"] >= 0.05
    for s in stats:
        s.setdefault("confirmed", False)
        s["disposition"] = HS.classify(s, stage="A")
    d = {k: v["disposition"] for k, v in by.items()}
    assert d["survive_eot"]["disposition"] == "guard" and d["survive_eot"]["provisional"]
    assert d["heal_late_65"]["disposition"] == "rust_feature"                       # p_habit 0.05 < 0.10 ∧ 파생량(보스 직전) 의존
    assert d["deck_cap_25"]["disposition"] == "refuted" and d["potion_reserve_b2_1"]["disposition"] == "pending"
    assert HS.classify({**by["smith_early_75"], "p_habit_median": 0.5}, stage="A")["disposition"] == "hard_case"
    assert HS.classify({**by["heal_late_65"], "p_habit_median": 0.5}, stage="A")["disposition"] == "hard_case"          # 경합 중이면 신용 할당
    assert HS.classify(by["smith_early_75"], stage="A")["disposition"] == "hard_case"                                    # 입력이 관측에 전부 있다
    nul = S("lethal_now", 30, 28, 400, N=3000, delta_ci95=[-0.005, 0.005], q_bh=0.9, direction=0, promoted=False, confirmed=False)
    assert HS.classify(nul, stage="A")["disposition"] == "null"
    assert HS.classify({**nul, "delta_ci95": [-0.02, 0.02]}, stage="A")["disposition"] == "neutral"


@pytest.mark.unit
def test_stage_b_confirmation():
    def S(arm, b, c, m, N=7000):
        d = (b - c) / N
        return {"arm": arm, "habit": H.ARM_DEFS[arm][0].habit_id, "n": N, "override_runs": m, "override_frac": m / N,
                "table": {"b": b, "c": c, "both": 0, "neither": 0}, "delta_wr": d, "late": (b - c) / m, "delta_ci95": [d - 0.01, d + 0.01],
                "p_raw": mcnemar_exact(b, c), "p_habit_median": 0.3}
    stats = [S("heal_late_65", 140, 60, 900), S("survive_eot", 12, 1, 40), S("deck_cap_25", 20, 90, 800), S("smith_early_75", 20, 18, 500)]
    HS.confirm_b(stats, {"heal_late_65": 1, "survive_eot": 1, "deck_cap_25": -1, "smith_early_75": 1}, "dread")
    by = {s["arm"]: s for s in stats}
    assert by["heal_late_65"]["confirmed"] and by["heal_late_65"]["p_holm"] <= 0.05 and by["heal_late_65"]["delta_wr"] >= 0.010
    assert by["deck_cap_25"]["direction"] == -1 and by["deck_cap_25"]["p_holm"] <= 0.05 and by["deck_cap_25"]["confirmed"]      # 음의 방향도 확증
    assert not by["smith_early_75"]["confirmed"] and by["smith_early_75"]["p_holm"] > 0.05
    # 영향 비율이 작은 암(survive_eot 40/7000)은 |ΔWR|이 작아도 LATE ≥ 5%p면 확정(대체 기준)
    assert by["survive_eot"]["delta_wr"] < 0.010 and by["survive_eot"]["late"] >= 0.05 and by["survive_eot"]["p_holm"] <= 0.05
    assert by["survive_eot"]["confirmed"]
    for s in stats:
        s["q_bh"] = None
        s["promoted"] = False
        s["disposition"] = HS.classify(s, stage="B")
    assert by["survive_eot"]["disposition"]["disposition"] == "guard" and not by["survive_eot"]["disposition"]["provisional"]
    assert by["deck_cap_25"]["disposition"]["disposition"] == "refuted"
    # 방향이 반대로 나온 암은 단측 p가 크다
    wrong = [S("heal_late_65", 20, 90, 800)]
    HS.confirm_b(wrong, {"heal_late_65": 1}, "dread")
    assert wrong[0]["p_one_sided"] > 0.99 and not wrong[0]["confirmed"]


@pytest.mark.unit
def test_g1_g2_guardrails():
    for p in (ROOT / "python" / "sts2rl").rglob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert not re.search(r"sts2eval\.habits|from\s+(\.|sts2eval)\s*import\s+habits|sts2eval\s+import\s+habits", src), p      # T-G1
    src = (ROOT / "python" / "sts2eval" / "habits.py").read_text(encoding="utf-8")
    code = "\n".join(re.sub(r'""".*?"""', "", src, flags=re.S).splitlines())
    assert not re.search(r"tok_priv|privileged", "\n".join(ln.split("#")[0] for ln in code.splitlines()))                    # T-G2
    for n in ("tools/habit_sweep.py",):
        t = (ROOT / n).read_text(encoding="utf-8")
        assert "sts2rl" not in re.sub(r'""".*?"""', "", t, flags=re.S)                                                       # 학습 코드와 무관
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:                                                                                       # pragma: no cover
    HAVE_TORCH = False
