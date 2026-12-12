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

import importlib.util
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env.protocol import CAND_INTS, HEADER_INTS, TOK_INTS, TOK_PRIV, DecisionKind as D, Obs, TokenKind as T, Zone as Z
from sts2eval import habits as H
from sts2eval.contract import EpisodeKind, EvalContract, Limits, ResetSpec
from sts2eval.driver_py import PyDriver, RunCtx, StepOut, run_identity
from sts2eval.envpool import Frame
from sts2eval.report import lint_markdown
from sts2eval.sink import ResumeMismatch, ShardSink, read_runs
from sts2eval.spec import load_spec, parse_spec
from sts2eval.stats import bh_fdr, holm, mcnemar_exact, mcnemar_one_sided, mcnemar_z

ROOT = Path(__file__).resolve().parents[2]
spec_ = importlib.util.spec_from_file_location("habit_sweep", ROOT / "tools" / "habit_sweep.py")
HS = importlib.util.module_from_spec(spec_)
sys.modules["habit_sweep"] = HS
spec_.loader.exec_module(HS)


# ================================================================ 합성 프레임 ====

def tok(kind, name=None, zone=0, owner=-1, f=None):
    return {"kind": kind, "name": name, "zone": zone, "owner": owner, "f": f or {}}


def cand(kind, a=-1, b=-1, name=None, f=None):
    return {"kind": kind, "a": a, "b": b, "name": name, "f": f or {}}


def frame(decision, *, act=0, floor=5, hp=50, mhp=70, combat=None, won=0, left=1, room=1, turn=1, slots=3, deck=12, toks=(), cands=(),
          done=False, victory=False):
    """합성 Format-27 관측. 전역 기록이 기록 0번이다(`toks`는 1번부터). 후보가 없으면 num_actions는 0."""
    in_combat = decision == D.COMBAT if combat is None else combat
    g = tok(T.GLOBAL, None, f={9: turn, 11: slots, 12: deck, 14: room})
    allt = [g, *toks]
    h = np.zeros(HEADER_INTS, np.int32)
    h[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 24, 25]] = [27, int(decision), len(allt), len(cands), done, victory, act, floor, hp, mhp,
                                                    in_combat, won, left]
    ti = np.zeros((len(allt), TOK_INTS), np.int32)
    tf = np.zeros((len(allt), 30), np.float32)
    for i, t in enumerate(allt):
        ti[i] = [int(t["kind"]), H.vocab_id(t["name"]) if t["name"] else 0, int(t["zone"]), t["owner"], 0]
        for j, v in t["f"].items():
            tf[i, j] = v
    ci = np.zeros((len(cands), CAND_INTS), np.int32)
    cf = np.zeros((len(cands), 20), np.float32)
    for k, c in enumerate(cands):
        ci[k] = [int(c["kind"]), c["a"], c["b"], H.vocab_id(c["name"]) if c["name"] else 0, 0]
        for j, v in c["f"].items():
            cf[k, j] = v
    return Obs(h, ti, tf, np.zeros((len(allt), TOK_PRIV), np.float32), ci, cf)


def first_card(kind: str) -> str:
    """카탈로그에서 유형이 `kind`인 카드 어휘 이름 하나(결정적)."""
    for vid, t in sorted(H.card_types().items()):
        if t == kind and H._vocab()[0][vid].startswith("CARD."):
            return H._vocab()[0][vid]
    raise AssertionError(kind)


ATTACK, SKILL, POWER = first_card("Attack"), first_card("Skill"), first_card("Power")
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

def rest(hp=40, act=0, heal=0.2, smith=0.9, with_heal=True, with_smith=True, extra=()):
    toks, cands = [], []
    if with_heal:
        toks.append(tok(T.OPTION, "REST:HEAL", f={2: heal, 13: heal}))
        cands.append(cand(13, a=len(toks)))
    if with_smith:
        toks.append(tok(T.OPTION, "REST:SMITH", f={2: smith}))
        cands.append(cand(13, a=len(toks)))
    for n in extra:
        toks.append(tok(T.OPTION, n))
        cands.append(cand(13, a=len(toks)))
    return frame(D.REST_SITE, act=act, hp=hp, mhp=100, toks=toks, cands=cands)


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

def map_frame(hp=30, act=0, kinds=("MAPNODE:Elite", "MAPNODE:Monster", "MAPNODE:Unknown"), route=False, boss_row=16, row=4):
    toks = [tok(T.MAP_NODE, n, f={0: row, 3: 1}) for n in kinds] + [tok(T.MAP_NODE, "MAPNODE:Boss", f={0: boss_row})]
    cands = [cand(15, a=1 + i, b=-1) for i in range(len(kinds))]
    if route:
        for i in range(len(kinds)):
            toks.append(tok(T.ROUTE_SUMMARY, kinds[i], f={0: 5, 8: 2 + i, 18: 1 + i}))
            cands[i]["b"] = len(kinds) + 1 + 1 + i - 0       # 전역(0) + 노드 + 보스 노드 다음
        for i in range(len(kinds)):
            cands[i]["b"] = 1 + len(kinds) + 1 + i
    return frame(D.MAP, act=act, hp=hp, mhp=100, toks=toks, cands=cands)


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


END = lambda loss=5, left=45: cand(1, f={10: loss, 11: left})                                          # noqa: E731
CARD = lambda a=1, left=45, kill=0, blk=0, **f: cand(2, a=a, f={7: kill, 8: blk, 10: 5, 11: left, **f})  # noqa: E731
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


def card_reward(deck=30, skip=True, extra=()):
    toks = [tok(T.CARD, ATTACK, Z.OFFER)]
    cands = [cand(7, a=1), *extra]
    if skip:
        cands.append(cand(8, name="ALT:SKIP"))
    return frame(D.CARD_REWARD, deck=deck, toks=toks, cands=cands)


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

class MiniGame:
    """결정적인 가짜 엔진: 프레임은 (시드, 위치)로 정해지고 승패는 시드와 행동 열의 해시로 정해진다(개입이 결과를 바꾼다)."""
    backend = "fake"
    caps = frozenset({"run"})
    L = 7

    def __init__(self, n=4):
        self.n, self.cur, self.acts, self.out = n, {}, {}, []

    def __len__(self):
        return self.n

    @staticmethod
    def seed_val(seed: str) -> int:
        return int(seed[1:])

    def frame_at(self, seed: str, pos: int, acts) -> Obs:
        v = self.seed_val(seed)
        if pos == 0:
            return map_frame(hp=70, kinds=("MAPNODE:RestSite", "MAPNODE:Monster"), row=15, boss_row=16)
        if pos == 1:
            return rest(hp=30 + (v * 7) % 50)
        if pos == 2:
            return card_reward(deck=30 + v % 3)
        if pos in (3, 4):
            loss = 60 if (v + pos) % 2 else 10
            return frame(D.COMBAT, hp=50, mhp=80, turn=pos, toks=[tok(T.CARD, ATTACK, Z.HAND)],
                         cands=[END(loss=loss, left=50 - loss), CARD(left=3 + v % 4), CARD(left=7)])
        if pos == 5:
            return map_frame(hp=25 + v % 40, kinds=("MAPNODE:Elite", "MAPNODE:Monster", "MAPNODE:Unknown"), row=3)
        win = hash((seed, tuple(acts))) % 2 == 0
        return frame(D.GAME_OVER, floor=pos, hp=0 if not win else 10, done=True, victory=win, cands=[])

    def _emit(self, slot):
        seed, _ = self.cur[slot]
        o = self.frame_at(seed, len(self.acts[slot]), self.acts[slot]) if len(self.acts[slot]) < self.L - 1 else \
            self.frame_at(seed, 99, self.acts[slot])
        o.header[13] = self.seed_val(seed)          # 시드마다 프레임이 달라 러너의 로짓도 달라진다(HashRunner는 헤더를 해시한다)
        self.out.append(Frame(slot, o, EpisodeKind.RUN, None))

    def reset(self, slot, spec):
        self.cur[slot] = (spec.seed, 0)
        self.acts[slot] = []
        self._emit(slot)

    def step(self, slot, a):
        self.acts[slot].append(int(a))
        self._emit(slot)

    def poll(self, timeout=None):
        out, self.out = self.out, []
        return out

    def kill(self, slot, reason):
        raise AssertionError(reason)

    def last_request(self, slot):
        return {}

    def fingerprint(self):
        return {"backend": "fake"}

    def close(self):
        pass


class HashRunner:
    """관측 내용(해시)만으로 로짓을 정하는 가짜 러너. 같은 입력이면 같은 로짓이다(결정적)."""
    contract = SimpleNamespace(character="FOOL", fingerprint=lambda: "c0ffee", obs_format=27)
    provenance = {"path": "fake"}

    def act(self, frames, kinds, select=None, want=()):
        rows = []
        for o in frames:
            rng = random.Random(hash((o.header.tobytes(), o.cand_feats.tobytes(), o.cand_ints.tobytes())))
            rows.append([rng.uniform(-3, 3) for _ in range(o.num_actions)])
        w = max((len(r) for r in rows), default=1)
        lg = np.full((len(rows), w), -np.inf, np.float32)
        for i, r in enumerate(rows):
            lg[i, :len(r)] = r
        acts = lg.argmax(-1).astype(np.int64)
        return acts, SimpleNamespace(logits=lg, value=np.zeros(len(rows), np.float32), extras={})


LIM = Limits(run_steps=100, combat_steps=None, fight_steps=None, time_s=None)
SEEDS = [f"S{i:03d}" for i in range(48)]


def play(hooks, seeds=SEEDS, *, sink=None, arm="greedy"):
    pool = MiniGame(4)
    drv = PyDriver(pool, HashRunner(), LIM, arm=arm, hooks=hooks, sink=sink, keep_actions=True)
    recs = drv.run([ResetSpec(EpisodeKind.RUN, s) for s in seeds])
    return {r["key"]["seed"]: r for r in recs}


def sig(r):
    return (r["result"]["win"], r["result"]["floor"], r["result"]["steps"], r["trace"]["hash"], tuple(r["trace"]["actions"]))


@pytest.mark.integration
def test_i1_shadow_identical_to_no_hook():
    plain = play([])
    shadow = play([H.shadow()])
    assert set(plain) == set(shadow) == set(SEEDS)
    assert all(sig(plain[s]) == sig(shadow[s]) for s in SEEDS)
    assert all("overrides" not in r for r in shadow.values())                                          # 개입 0
    name = H.shadow().name
    assert all(shadow[s]["hooks"][name]["astar_mismatch"] == 0 for s in SEEDS)
    # 17개 암 전부가 기록되고, 발동한 시드가 실제로 있다(가짜 게임이 술어를 건드린다)
    assert all(set(shadow[s]["hooks"][name]["arms"]) == set(H.ARM_DEFS) for s in SEEDS)
    fired = {k: sum(shadow[s]["hooks"][name]["arms"][k]["first"] is not None for s in SEEDS) for k in H.ARM_DEFS}
    for k in ("heal_late_90", "smith_early_75", "deck_cap_30", "survive_eot", "no_elite_a1_lowhp_70"):
        assert 0 < fired[k] < len(SEEDS), (k, fired)


@pytest.mark.integration
def test_i2_nonfiring_hook_identical_and_no_overrides_key():
    plain = play([])
    quiet = play([H.ARMS["enrage_discipline_strict"]()])
    assert all(sig(plain[s]) == sig(quiet[s]) for s in SEEDS) and all("overrides" not in r for r in quiet.values())
    quiet2 = play([H.ARMS["lethal_now"]()])
    assert all(sig(plain[s]) == sig(quiet2[s]) for s in SEEDS) and all("overrides" not in r for r in quiet2.values())


@pytest.mark.integration
@pytest.mark.parametrize("key", ["heal_late_90", "survive_eot", "deck_cap_30", "smith_early_75", "no_elite_a1_lowhp_70"])
def test_i4_i5_arm_matches_shadow_and_is_deterministic(key):
    plain = play([])
    shadow = play([H.shadow()])
    sname = H.shadow().name
    aff = HS.affected_seeds(shadow, key, SEEDS)
    assert 0 < len(aff) < len(SEEDS)
    arm1 = play([H.ARMS[key]()], aff)
    arm2 = play([H.ARMS[key]()], aff)
    hname = "habit." + H.arm_label(key)
    strip = lambda r: {**r, "result": {k: v for k, v in r["result"].items() if k != "secs"}}                # noqa: E731
    assert all(json.dumps(strip(arm1[s]), sort_keys=True) == json.dumps(strip(arm2[s]), sort_keys=True) for s in aff)       # T-I4
    for s in aff:                                                                                          # T-I5
        hk = arm1[s]["hooks"][hname]
        want = shadow[s]["hooks"][sname]["arms"][key]["first"]
        assert hk["first"] == want, (s, hk["first"], want)
        assert hk["override_steps"] >= 1 and arm1[s]["overrides"][hname] == hk["override_steps"]
        step = want["step"]
        assert arm1[s]["trace"]["actions"][:step] == plain[s]["trace"]["actions"][:step]              # 첫 개입 전까지 궤적 동일
        assert arm1[s]["trace"]["actions"][step] != plain[s]["trace"]["actions"][step]                 # 그 스텝의 행동이 갈린다
        assert hk["first"]["prefix_hash"] == HS_prefix(plain[s], step)
    # 영향 없는 시드는 같은 궤적(그림자 통과 기준 가상 개입이 없다)
    rest_ = [s for s in SEEDS if s not in set(aff)]
    arm_rest = play([H.ARMS[key]()], rest_)
    assert all(sig(arm_rest[s]) == sig(plain[s]) for s in rest_) and all("overrides" not in arm_rest[s] for s in rest_)


def HS_prefix(rec, step):
    from sts2eval.sink import trace_hash
    return trace_hash(rec["trace"]["actions"][:step])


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


@pytest.mark.integration
def test_i7_fingerprint_separation_and_resume_mismatch(tmp_path):
    a, b = H.ARMS["heal_late_65"](), H.ARMS["heal_late_80"]()
    assert a.name != b.name and a.name == "habit.heal_late@0.65"
    runner, pool = HashRunner(), MiniGame(1)
    ia, ib = run_identity(runner, pool, LIM, [a], "greedy"), run_identity(runner, pool, LIM, [b], "greedy")
    assert ia != ib and ia["hooks"] == {"habit.heal_late@0.65": 1}
    with ShardSink(tmp_path / "o", ia):
        pass
    with pytest.raises(ResumeMismatch):
        ShardSink(tmp_path / "o", ib)
    assert run_identity(runner, pool, LIM, [H.shadow()], "greedy")["hooks"] == {H.shadow().name: 1}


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


def rec(seed, win, *, arm="greedy", hooks=None, actions=(0,), floor=40, stuck=False, ov=None):
    r = {"key": {"arm": arm, "seed": seed, "asc": 10, "character": "FOOL", "parent": None, "tag": None, "kind": "run"},
         "result": {"win": win, "floor": floor, "act": 2, "stuck": stuck, "err": None, "steps": len(actions), "secs": 0.1, "hp_delta": 0.0},
         "trace": {"hash": "h" + "".join(map(str, actions)), "n": len(actions), "actions": list(actions)}, "hooks": hooks or {}}
    if ov:
        r["overrides"] = ov
    return r


def first(step=10, act=0, floor=3, pol="REST:SMITH", forced="REST:HEAL", p=0.05, gap=2.0, ph="x", pre=True, strata=None):
    return {"step": step, "act": act, "floor": floor, "hp": 30, "max_hp": 70, "decision": "REST_SITE", "policy": pol, "forced": forced,
            "p_habit": p, "logit_gap": gap, "prefix_hash": ph, "pre_boss": pre, "strata": strata or {}}


def shadow_rec(seed, win, key_firsts, death_cls=None, **kw):
    arms = {k: {"trigger_steps": 1 if f else 0, "no_target": 0, "first": f} for k, f in key_firsts.items()}
    for k in H.ARM_DEFS:
        arms.setdefault(k, {"trigger_steps": 0, "no_target": 0, "first": None})
    death = None if win else {"act": 0, "floor": 5, "in_combat": True, "room": "Boss", "boss_won": 0, "boss_left": 1, "potions_left": 2,
                              "cls": death_cls or "act1"}
    return rec(seed, win, hooks={H.shadow().name: {"arms": arms, "death": death, "astar_mismatch": 0}}, **kw)


def arm_rec(seed, win, key, *, ov=1, ph="x", death_cls=None, first_=None, actions=(1,), loop=0, nt=0):
    hk = {"habit": H.arm_label(key), "trigger_steps": ov, "override_steps": ov, "no_target": nt, "loop_guard": loop,
          "first": first_ if first_ is not None else (first(ph=ph) if ov else None), "by_act": [ov, 0, 0], "astar_mismatch": 0,
          "death": None if win else {"act": 1, "floor": 20, "in_combat": True, "room": "Elite", "boss_won": 0, "boss_left": 1, "potions_left": 0,
                                     "cls": death_cls or "act2"}}
    return rec(seed, win, arm="greedy", hooks={"habit." + H.arm_label(key): hk}, actions=actions, ov={"habit." + H.arm_label(key): ov})


def make_sweep():
    """10시드, 암 heal_late_65: 영향 4시드(s0–s3): 둘 다 승 s0, 개입만 승 s1·s2, 기준선만 승 s3. 감사 2시드(s8, s9): s9는 잡음으로 궤적이 갈린다."""
    key = "heal_late_65"
    order = [f"s{i}" for i in range(10)]
    base_win = [True, False, False, True, True, True, False, False, True, False]
    base = {}
    for i, s in enumerate(order):
        f = first(step=10 + i, ph=f"p{i}", strata={"heal_gain": 0.2 if i < 2 else 0.35}) if i < 4 else None
        base[s] = shadow_rec(s, base_win[i], {key: f}, death_cls=("act1" if i % 2 else "act3_b1"), actions=(0,))
    arm = {"s0": arm_rec("s0", True, key, ph="p0"), "s1": arm_rec("s1", True, key, ph="p1"), "s2": arm_rec("s2", True, key, ph="p2"),
           "s3": arm_rec("s3", False, key, ph="p3", death_cls="act2"),
           "s8": arm_rec("s8", True, key, ov=0, first_=None, actions=(0,)), "s9": arm_rec("s9", False, key, ov=0, first_=None, actions=(5,))}
    return key, order, base, arm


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


@pytest.mark.integration
def test_s4_report_lints_and_summary(tmp_path):
    key, order, base, arm = make_sweep()
    sm = HS.analyze_sweep(base, {key: arm}, order, stage="A", game_mode="dread", keys=[key, "survive_eot"], ref_rate=0.9)
    assert sm["baseline"]["wins"] == 5 and sm["baseline"]["gate"]["pass"] is False and set(sm["arms"]) == {key, "survive_eot"}
    text = HS.render_report(sm, {"ckpt": "x.pt", "seed_range": "[0, 10)"})
    assert lint_markdown(text) == [], lint_markdown(text)
    assert "## heal_late_65" in text and "단계 A" in text and "기준선 정합성 관문" in text and "불합격" in text
    assert "~" not in text and "$" not in text
    json.dumps(sm, default=str)
    sm_b = HS.analyze_sweep(base, {key: arm}, order, stage="B", game_mode="standard", keys=[key], directions={key: 1})
    tb = HS.render_report(sm_b, {"ckpt": "x.pt", "seed_range": "[3000, 10000)"})
    assert lint_markdown(tb) == [] and "단계 B" in tb and "Holm" in tb


@pytest.mark.integration
def test_toml_and_spec_generation(tmp_path):
    base = HS.load_base(None, "dread")
    seeds = [f"S{i}" for i in range(5)]
    spec = HS.make_spec(base, name="habit_x", seeds=seeds, hooks=["sts2eval.habits:heal_late_65"], game_mode="dread",
                        overrides={"backend": "csharp", "workers": 3, "device": None}, tripwire={"margin": 1.0})
    p = tmp_path / "s.toml"
    p.write_text(HS.to_toml(spec), encoding="utf-8")
    sp = load_spec(p)
    assert sp.name == "habit_x" and sp.backend == "csharp" and sp.workers == 3 and sp.seeds == tuple(seeds) and sp.game_mode == "dread"
    assert sp.hooks == ("sts2eval.habits:heal_late_65",) and sp.keep_actions and sp.tripwire == {"margin": 1.0} and sp.arms == ("greedy",)
    std = HS.load_base(None, "standard")
    assert load_spec(_write(tmp_path, HS.make_spec(std, name="n", seeds=seeds, hooks=[], game_mode="standard", overrides={}))).game_mode == "standard"
    pool = [f"Q{i}" for i in range(20)]
    assert HS.slice_seeds(pool, 3, 4) == pool[3:7]
    with pytest.raises(SystemExit):
        HS.slice_seeds(pool, 18, 5)


def _write(tmp_path, spec):
    p = tmp_path / f"{spec['name']}.toml"
    p.write_text(HS.to_toml(spec), encoding="utf-8")
    return p


@pytest.mark.integration
def test_cli_dry_run_writes_specs_and_rejects_bad_stage_b(tmp_path, capsys):
    ck = tmp_path / "c.pt"
    ck.write_bytes(b"x")
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"seeds": [f"S{i}" for i in range(30)]}), encoding="utf-8")
    out = tmp_path / "o"
    assert HS.main(["--ckpt", str(ck), "--out", str(out), "--seeds-file", str(pool), "--start", "2", "--count", "10", "--dry-run",
                    "--arms", "heal_late_65,deck_cap_30", "--game-mode", "dread", "--backend", "csharp"]) == 0
    sp = load_spec(out / "specs" / "shadow.toml")
    assert sp.seeds == tuple(f"S{i}" for i in range(2, 12)) and sp.hooks == ("sts2eval.habits:shadow",) and sp.backend == "csharp"
    plan = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert plan["arms"] == ["heal_late_65", "deck_cap_30"] and plan["n"] == 10
    with pytest.raises(SystemExit):
        HS.main(["--ckpt", str(ck), "--out", str(tmp_path / "b"), "--stage", "B", "--seeds-file", str(pool), "--dry-run"])    # --confirm 없음
    with pytest.raises(SystemExit):
        HS.main(["--ckpt", str(ck), "--out", str(tmp_path / "c"), "--seeds-file", str(pool), "--count", "99", "--dry-run"])
    with pytest.raises(SystemExit):
        HS.main(["--ckpt", str(ck), "--out", str(tmp_path / "d"), "--seeds-file", str(pool), "--count", "5", "--arms", "nope", "--dry-run"])


def _write_shard(d: Path, recs: list[dict]) -> None:
    (d / "runs").mkdir(parents=True, exist_ok=True)
    (d / "runs" / "w000.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs), encoding="utf-8")


def _fabricate(out: Path, n: int, *, b_big: int, c_big: int, stage_seeds: list[str], key="heal_late_65"):
    """디스크에 그림자·암 샤드를 만든다: 영향 시드 `b_big + c_big + 20`판(개입만 승 b_big, 기준선만 승 c_big, 나머지 둘 다 승)."""
    aff = stage_seeds[:b_big + c_big + 20]
    shadow, arms = [], []
    for i, s in enumerate(stage_seeds):
        in_aff = i < len(aff)
        base_win = (i >= b_big) if in_aff else (i % 3 == 0)           # 앞 b_big: 기준선 패 → 개입 승, 그다음 c_big: 기준선 승 → 개입 패
        shadow.append(shadow_rec(s, base_win, {key: first(step=5 + i % 7, ph=f"h{i}") if in_aff else None}, death_cls="act2", actions=(0,)))
        if in_aff:
            arm_win = (i < b_big) or (i >= b_big + c_big)
            arms.append(arm_rec(s, arm_win, key, ph=f"h{i}"))
    _write_shard(out / "shadow", shadow)
    _write_shard(out / "arms" / key, arms)
    return aff


@pytest.mark.integration
def test_offline_stage_a_then_b_pipeline(tmp_path):
    pool = [f"P{i:04d}" for i in range(400)]
    pf = tmp_path / "pool.json"
    pf.write_text(json.dumps({"seeds": pool}), encoding="utf-8")
    ck = tmp_path / "c.pt"
    ck.write_bytes(b"x")
    a_dir, b_dir = tmp_path / "A", tmp_path / "B"
    _fabricate(a_dir, 100, b_big=60, c_big=15, stage_seeds=pool[:100])
    argv = ["--ckpt", str(ck), "--out", str(a_dir), "--seeds-file", str(pf), "--start", "0", "--count", "100", "--stage", "A",
            "--game-mode", "dread", "--arms", "heal_late_65,survive_eot", "--phase", "report"]
    assert HS.main(argv) == 0
    sa = json.loads((a_dir / "summary.json").read_text(encoding="utf-8"))
    a = sa["arms"]["heal_late_65"]
    assert sa["stage"] == "A" and sa["n"] == 100 and a["override_runs"] == 95 and a["table"]["b"] == 60 and a["table"]["c"] == 15
    assert a["promoted"] and a["direction"] == 1 and a["delta_wr"] == pytest.approx(0.45) and a["q_bh"] < 0.10
    assert not sa["arms"]["survive_eot"]["promoted"] and sa["arms"]["survive_eot"]["override_runs"] == 0
    assert sa["seeds"] == pool[:100] and lint_markdown((a_dir / "report.md").read_text(encoding="utf-8")) == []
    assert (a_dir / "arms" / "heal_late_65").is_dir()
    # 단계 B: 겹치지 않는 구간, 단계 A에서 통과한 암만
    _fabricate(b_dir, 100, b_big=50, c_big=10, stage_seeds=pool[100:200])
    argvb = ["--ckpt", str(ck), "--out", str(b_dir), "--seeds-file", str(pf), "--start", "100", "--count", "100", "--stage", "B",
             "--confirm", str(a_dir), "--game-mode", "dread", "--phase", "report"]
    assert HS.main(argvb) == 0
    sb = json.loads((b_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(sb["arms"]) == ["heal_late_65"] and sb["stage"] == "B"
    b = sb["arms"]["heal_late_65"]
    assert b["direction"] == 1 and b["p_holm"] <= 0.05 and b["confirmed"] and b["disposition"]["provisional"] is False
    assert b["disposition"]["disposition"] == "rust_feature" and lint_markdown((b_dir / "report.md").read_text(encoding="utf-8")) == []
    # 겹치는 구간·다른 모드·단계 A가 아닌 요약은 거부
    with pytest.raises(SystemExit):
        HS.main([*argvb[:argvb.index("--start") + 1], "50", *argvb[argvb.index("--start") + 2:]])
    with pytest.raises(SystemExit):
        HS.promoted_from(a_dir, "standard", pool[100:200])
    with pytest.raises(SystemExit):
        HS.promoted_from(b_dir, "dread", pool[200:300])


@pytest.mark.integration
def test_promoted_from_reads_directions(tmp_path):
    sa = {"stage": "A", "game_mode": "dread", "seeds": ["a", "b"],
          "arms": {"heal_late_65": {"promoted": True, "direction": 1}, "survive_eot": {"promoted": False, "direction": -1},
                   "deck_cap_25": {"promoted": True, "direction": -1}}}
    (tmp_path / "summary.json").write_text(json.dumps(sa), encoding="utf-8")
    assert HS.promoted_from(tmp_path, "dread", ["c", "d"]) == {"heal_late_65": 1, "deck_cap_25": -1}
    with pytest.raises(SystemExit):
        HS.promoted_from(tmp_path, "dread", ["b", "c"])


# ================================================================ 지문 불변·가드레일 ====

# 기준 커밋 61ad98f(습관·Cap.DREAD 변경 전)에서 같은 코드로 잰 값
BASE_FP = {"val1000_csharp": "c5661a3cf6a7cbfd", "val1000_dread_csharp": "f52cc4aae3ff5a3d", "contract": "574472cbe37d88aa"}


def _blob(**cfg):
    return {"config": {"model": {}, "character": "FOOL", **cfg}, "obs_format": 27}


@pytest.mark.integration
def test_i6_fingerprints_unchanged():
    specs = ROOT / "python" / "sts2eval" / "specs"
    assert load_spec(specs / "val1000_csharp.toml").fingerprint() == BASE_FP["val1000_csharp"]
    assert load_spec(specs / "val1000_dread_csharp.toml").fingerprint() == BASE_FP["val1000_dread_csharp"]
    c = EvalContract.from_checkpoint(_blob())
    assert c.fingerprint() == BASE_FP["contract"]
    assert "domain_calc" not in c.as_dict() and "dread" not in json.dumps(c.as_dict())
    # 습관 훅을 지정하면 명세 지문은 hooks 필드만 달라진다(계약 지문은 훅과 무관)
    raw = {"name": "x", "backend": "rust-envd", "seeds": ["A", "B"], "weights": "state"}
    s0, s1 = parse_spec(raw), parse_spec({**raw, "hooks": ["sts2eval.habits:heal_late_65"]})
    d0, d1 = s0.as_dict(), s1.as_dict()
    assert {k for k in d0 if d0[k] != d1[k]} == {"hooks"} and s0.fingerprint() != s1.fingerprint()
    assert "game_mode" not in d0                                                                          # 표준 모드 명세에는 game_mode 키가 없다


@pytest.mark.e2e
def test_dread_cap_on_rust_envd():
    from sts2eval.contract import CAPS_CSHARP, CAPS_RUST_ENVD, Cap
    assert Cap.DREAD in CAPS_RUST_ENVD and CAPS_CSHARP - CAPS_RUST_ENVD == {Cap.ANY_CHARACTER, Cap.OBS_FORMAT, Cap.AUTO_GOLD_OFF, Cap.REPLAY,
                                                                              Cap.BRANCH, Cap.FIRST}
    c = EvalContract.from_checkpoint(_blob())
    req = c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_RUST_ENVD)
    assert req["game_mode"] == "dread" and req["character"] == "FOOL" and "replay" not in req
    sp = parse_spec({"name": "x", "backend": "rust-envd", "seeds": ["A"], "weights": "state", "game_mode": "dread"})
    assert sp.backend == "rust-envd" and sp.game_mode == "dread"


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


# ================================================================ 실프레임·종단(엔진 필요) ====

def _find_dread_ckpt() -> Path | None:
    for p in (os.environ.get("STS2_TEST_DREAD_CKPT"), Path.home() / "v5000_export/ckpt/dread_v6000_ema.pt"):
        if p and Path(p).is_file():
            return Path(p)
    return None


def _find_std_ckpt() -> Path | None:
    for p in (os.environ.get("STS2_TEST_CKPT"), ROOT / "weights/files_v5/fool_ema_v24181.pt", Path.home() / "sts2/AlphaDefect-Public/weights/files_v5/fool_ema_v24181.pt"):
        if p and Path(p).is_file():
            return Path(p)
    return None


def _engines() -> dict[str, bool]:
    from sts2env.runtime import RuntimeNotFound, find_dotnet, find_headless_dll, find_rust_envd
    out = {}
    for name, fs in (("csharp", (find_dotnet, find_headless_dll)), ("rust-envd", (find_rust_envd,))):
        try:
            for f in fs:
                f()
            out[name] = True
        except RuntimeNotFound:
            out[name] = False
    return out


ENG = _engines()
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:                                                                                       # pragma: no cover
    HAVE_TORCH = False


class Probe(H.Hook):
    """실프레임에서 상수·좌표를 모은다(읽기 전용). 방 종류 상수는 `지도 이동의 노드 종류 → 다음 프레임의 방 종류`로 확인한다."""
    name = "probe"

    def __init__(self):
        self.rooms = Counter()                  # (지도 노드 종류, 전투 프레임 방 종류) 등
        self.boss_coords = Counter()            # 3막 보스 전투 (h24, h25)
        self.enrage = []                        # (act, room, 층수, 적 생존)
        self.f11_bad = 0
        self.f11_n = 0
        self.pre = []                           # 보스 직전 지도 이동 이력
        self.rest_pre = []                      # (pre_boss, ROUTE_SUMMARY 행 수 목록)
        self.dread_dominion = set()

    def on_run_start(self, run):
        run.state[self.name] = {"track": H.Track(), "last_node": None, "moves": [], "after_move": None}

    def on_step(self, run, obs, out, a):
        st = run.state[self.name]
        tr = st["track"]
        h = obs.header
        g = H.glob(obs)
        if st["after_move"] is not None and obs.decision in (D.COMBAT, D.REST_SITE):
            self.rooms[(st["after_move"], int(g[H.G_ROOM]), obs.decision.name)] += 1
            st["after_move"] = None
        if obs.in_combat and int(h[H.H_ACT]) == 2 and int(g[H.G_ROOM]) == H.ROOM_BOSS:
            self.boss_coords[(int(h[H.H_WON]), int(h[H.H_LEFT]))] += 1
        if obs.in_combat:
            for j in H.alive_enemies(obs):
                e = H.enemy_power(obs, j, "POWER.ENRAGE_POWER")
                if e > 0:
                    self.enrage.append((int(h[H.H_ACT]), int(g[H.G_ROOM]), e))
            for k in H.cands_of_kind(obs, H.K_END):
                self.f11_n += 1
                self.f11_bad += abs((float(h[H.H_HP]) - float(obs.cand_feats[k, H.C_LOSS])) - float(obs.cand_feats[k, H.C_LEFT])) > 1e-3
        if obs.decision == D.REST_SITE:
            rs = [int(obs.tok_feats[j, 0]) for j in np.flatnonzero(obs.tok_ints[:, 0] == int(T.ROUTE_SUMMARY))]
            self.rest_pre.append((bool(tr.pre_boss), rs, int(h[H.H_ACT]), H.room_type(obs)))
        if obs.decision == D.MAP and H.cand_kind(obs, a) == H.K_MAP:
            node = int(obs.cand_ints[a, 1])
            st["after_move"] = H.tok_name(obs, node)
            boss = H.map_boss_row(obs)
            row = int(obs.tok_feats[node, 0])
            st["moves"].append((H.tok_name(obs, node), row, boss, int(h[H.H_ACT])))
        tr.update(obs, a)
        if obs.decision == D.MAP and H.cand_kind(obs, a) == H.K_MAP:
            st["moves"][-1] += (tr.pre_boss,)

    def on_run_end(self, run, final, result):
        self.pre.append(run.state[self.name]["moves"])
        return {}


def _run_real(backend, mode, ckpt, seeds, hooks, *, weights="state", envs=4):
    from sts2eval import PolicyRunner, load_policy, open_pool
    lp = load_policy(ckpt, weights=weights)
    runner = PolicyRunner(lp.net, lp.contract, provenance=lp.provenance)
    pool = open_pool(backend, envs, lp.contract)
    try:
        drv = PyDriver(pool, runner, lp.contract.limits, arm="greedy", hooks=hooks, keep_actions=True)
        return {r["key"]["seed"]: r for r in drv.run([ResetSpec(EpisodeKind.RUN, s, game_mode=mode) for s in seeds])}
    finally:
        pool.close()


REAL = [("rust-envd", "dread"), ("csharp", "dread"), ("rust-envd", "standard"), ("csharp", "standard")]
DREAD_SEEDS = ["DR0", "DR1", "DR2", "DR3", "DR4", "DR5", "DR6", "DR7"]
STD_SEEDS = ["W1INT0", "W1INT1", "W1INT2", "W1INT3"]


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend,mode", REAL)
def test_real_frames_constants_and_coordinates(backend, mode):
    """T-F2(방 종류 상수), T-F3(보스 직전 추적), T-F8(3막 보스 좌표), T-F9(격분 기록), f11 = 체력 − f10."""
    ck = _find_dread_ckpt() if mode == "dread" else _find_std_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")
    seeds = DREAD_SEEDS if mode == "dread" else STD_SEEDS
    pr = Probe()
    recs = _run_real(backend, mode, ck, seeds, [pr])
    assert len(recs) == len(seeds) and all(r["result"]["err"] is None for r in recs.values())
    # T-F2: 지도에서 고른 노드 종류 → 그 뒤 처음 나온 전투·휴식 프레임의 방 종류 상수
    want = {"MAPNODE:Monster": 1, "MAPNODE:Elite": 2, "MAPNODE:Boss": 3, "MAPNODE:RestSite": 7}
    seen = {n: {room for (nn, room, dec) in pr.rooms if nn == n} for n in want}
    for n, c in want.items():
        if seen[n]:
            assert seen[n] == {c}, (n, seen[n], dict(pr.rooms))
    assert H.ROOM_MONSTER == 1 and H.ROOM_ELITE == 2 and H.ROOM_BOSS == 3 and H.ROOM_REST == 7
    assert seen["MAPNODE:Monster"] and seen["MAPNODE:RestSite"] and seen["MAPNODE:Boss"], dict(pr.rooms)
    # 휴식 프레임의 방 종류는 항상 7
    assert {r[3] for r in pr.rest_pre} <= {7}
    # f11 = 체력 − f10(턴 종료 후보)
    assert pr.f11_n > 100 and pr.f11_bad == 0
    # T-F3: 보스 직전 지도 이동 다음의 이동은 보스 노드이고, 그렇지 않은 이동 다음은 보스가 아니다(보스 행은 지도 프레임의 MAPNODE:Boss 기록)
    n_pre = 0
    for moves in pr.pre:
        for cur, nxt in zip(moves, moves[1:] + [None]):
            name, row, boss, act, pre = cur
            assert boss is not None and pre == (row + 1 == boss)
            if nxt is not None and nxt[3] == act:
                assert (nxt[0] == "MAPNODE:Boss") == pre or row + 1 != boss, (cur, nxt)
                if pre:
                    assert nxt[0] == "MAPNODE:Boss"
            n_pre += pre
    assert n_pre > 0
    # 보스 직전 추적 상태가 참인 휴식 프레임이 있으면 ROUTE_SUMMARY(있다면)의 보스까지 남은 행이 0이다
    for pre, rs, act, room in pr.rest_pre:
        if pre and rs:
            assert max(rs) <= 1, (rs,)
    # T-F8: 3막 보스 좌표는 1보스 (0, 2), 2보스 (1, 1)
    assert set(pr.boss_coords) <= {(0, 2), (1, 1)}
    # T-F9: 격분(적 소유)이 3막 보스에서 보인다(실험체). 보스 좌표를 본 런이 있을 때만 요구한다
    if pr.boss_coords:
        assert (0, 2) in pr.boss_coords
    assert all(room == 3 and act == 2 for act, room, _ in pr.enrage)
    print(f"\n[{backend}/{mode}] rooms={dict(pr.rooms)} boss={dict(pr.boss_coords)} enrage_frames={len(pr.enrage)} pre_boss_moves={n_pre} "
          f"win={sum(r['result']['win'] for r in recs.values())}/{len(recs)}")
    if mode == "dread":
        assert pr.enrage, "공포 모드 시드에서 격분 기록이 한 번도 보이지 않았다"


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend", ["rust-envd", "csharp"])
def test_e1_shadow_equals_no_hook_on_real_engine(backend, monkeypatch):
    """T-E1: 실제 엔진·실제 체크포인트에서 그림자 통과의 승패·층·행동 열이 훅 없는 실행과 같다."""
    monkeypatch.setenv("STS2EVAL_LOCKSTEP", "1")      # 훅의 계산 시간이 배치 모양(로짓의 마지막 비트)을 바꾸지 않게
    ck = _find_dread_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")
    seeds = DREAD_SEEDS[:6]
    plain = _run_real(backend, "dread", ck, seeds, [])
    shadow = _run_real(backend, "dread", ck, seeds, [H.shadow()])
    for s in seeds:
        assert sig(plain[s]) == sig(shadow[s]), s
        assert "overrides" not in shadow[s]
        assert shadow[s]["hooks"][H.shadow().name]["astar_mismatch"] == 0
    # 행동을 실제로 바꾸는 개입 암은 그림자 기록의 첫 가상 개입에서 정확히 갈린다. 다만 배치 구성이 달라지면(그림자 통과는 시드 전체, 암 실행은 영향 시드만)
    # 로짓의 마지막 비트가 달라져 근접 동점 행동이 첫 개입 전에 뒤집힐 수 있다(설계서 4.1절 수치 잡음, 도구의 prefix_mismatch). 그 쌍은 잡음으로 세고 상한을 둔다
    name = H.shadow().name
    pairs = noisy = 0
    for key in H.ARM_DEFS:
        aff = [s for s in seeds if shadow[s]["hooks"][name]["arms"][key]["first"] is not None]
        if not aff:
            continue
        arm = _run_real(backend, "dread", ck, aff, [H.ARMS[key]()])
        for s in aff:
            f = shadow[s]["hooks"][name]["arms"][key]["first"]
            hk = arm[s]["hooks"]["habit." + H.arm_label(key)]
            pairs += 1
            if arm[s]["trace"]["actions"][:f["step"]] != plain[s]["trace"]["actions"][:f["step"]]:
                noisy += 1                                          # 첫 개입 전 궤적이 갈렸다: 잡음(도구가 prefix_mismatch로 센다)
                assert hk["first"] is None or hk["first"]["prefix_hash"] != f["prefix_hash"] or hk["first"]["step"] != f["step"]
                continue
            assert {k: v for k, v in hk["first"].items() if k not in ("logit_gap", "p_habit")} == \
                   {k: v for k, v in f.items() if k not in ("logit_gap", "p_habit")}
            assert hk["first"]["logit_gap"] == pytest.approx(f["logit_gap"], abs=1e-3) and hk["first"]["p_habit"] == pytest.approx(f["p_habit"], abs=1e-4)
            assert arm[s]["trace"]["actions"][f["step"]] != plain[s]["trace"]["actions"][f["step"]]
    assert pairs >= 5 and noisy <= max(1, pairs // 5), (noisy, pairs)


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend", ["rust-envd", "csharp"])
def test_f10_skip_then_reward_screen_reentry(backend):
    """T-F10: 카드 보상을 건너뛴 뒤 보상 화면에서 같은 카드 보상을 다시 열 수 있는가(H7 순환 방지 설계의 근거)."""
    ck = _find_dread_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")

    class SkipOnce(H.Hook):
        name = "skip_once"

        def __init__(self):
            self.log = []

        def on_run_start(self, run):
            run.state[self.name] = {"state": 0}

        def choose(self, run, obs, out):
            st = run.state[self.name]
            if obs.decision == D.CARD_REWARD and st["state"] == 0:
                ks = [k for k in H.cands_of_kind(obs, H.K_ALT) if H.cand_label(obs, k) == "ALT:SKIP"]
                if ks:
                    st["state"] = 1
                    self.log.append(("skip", obs.num_actions))
                    return ks[0]
            return None

        def on_step(self, run, obs, out, a):
            st = run.state[self.name]
            if st["state"] == 1 and obs.decision != D.CARD_REWARD and not self.log[-1][0] == "after":
                pass
            if st["state"] == 2 and len(self.log) < 6:
                self.log.append((obs.decision.name, [H.cand_kind(obs, k) for k in range(obs.num_actions)],
                                 [H.cand_label(obs, k) for k in range(obs.num_actions)]))
            if st["state"] == 1 and self.log and self.log[-1][0] == "skip":
                st["state"] = 2

    sk = SkipOnce()
    _run_real(backend, "dread", ck, DREAD_SEEDS[:1], [sk])
    assert sk.log and sk.log[0][0] == "skip", sk.log
    after = sk.log[1:]
    assert after, "건너뛴 뒤 프레임이 없다"
    # 건너뛴 직후 프레임은 보상 화면이다
    assert after[0][0] == "REWARDS", after[0]
    reopen = any(H.K_PICK in r[1] or "CARD" in "".join(r[2]) and 10 in r[1] for r in after[:1])
    print(f"\n[{backend}] skip 뒤 첫 프레임: {after[0]}, 재진입 후보 있음 = {reopen}")


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend", ["rust-envd", "csharp"])
def test_sweep_tool_end_to_end(tmp_path, backend):
    """오케스트레이터 종단: 그림자 통과 → 영향 시드 재실행 → 보고서. 그림자 통과의 기준선은 훅 없는 `sts2eval run`과 시드별로 같다."""
    ck = _find_dread_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"seeds": DREAD_SEEDS}), encoding="utf-8")
    out = tmp_path / "sweep"
    # LOCKSTEP: 하위 프로세스 실행끼리 궤적을 해시로 대조한다. OTHER_CORES: 이 테스트의 자원 계획이 호스트의 순간 부하에 좌우되지 않게
    env = {"AGENT_JOBS": str(tmp_path / "AGENT_JOBS.md"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1",
           "STS2EVAL_LOCKSTEP": "1", "OTHER_CORES": "0"}
    from sts2eval.pod import ResourcePlan
    if ResourcePlan.probe(other_cores=0).cpu_budget() < 2:
        pytest.skip("자원 계획에 필요한 코어(여유 4 + 워커 2)가 없는 호스트")
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        arms = "heal_late_90,smith_early_75,deck_cap_25,survive_eot,lethal_now,enrage_discipline_strict"
        code = HS.main(["--ckpt", str(ck), "--out", str(out), "--seeds-file", str(pool), "--count", str(len(DREAD_SEEDS)), "--game-mode", "dread",
                        "--backend", backend, "--workers", "1", "--envs", "4", "--arms", arms, "--no-canary", "--stage", "A"])
        assert code == 0
        sm = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert sm["n"] == 8 and set(sm["arms"]) == set(arms.split(",")) and sm["baseline"]["astar_mismatch_runs"] == 0
        assert lint_markdown((out / "report.md").read_text(encoding="utf-8")) == []
        # 그림자 통과 = 훅 없는 실행
        from sts2eval.__main__ import main as sts2eval_main  # noqa: F401
        spec = HS.make_spec(HS.load_base(None, "dread"), name="nohook", seeds=DREAD_SEEDS, hooks=[], game_mode="dread",
                            overrides={"backend": backend, "workers": 1, "envs": 4})
        sp = tmp_path / "nohook.toml"
        sp.write_text(HS.to_toml(spec), encoding="utf-8")
        assert HS.sts2eval_run(sp, str(ck), tmp_path / "nohook", workers=1, no_canary=True) == 0
        base = HS.by_seed(read_runs(out / "shadow")[0])
        plain = HS.by_seed(read_runs(tmp_path / "nohook")[0])
        for s in DREAD_SEEDS:
            assert (base[s]["result"]["win"], base[s]["result"]["floor"], base[s]["trace"]["hash"]) == \
                   (plain[s]["result"]["win"], plain[s]["result"]["floor"], plain[s]["trace"]["hash"]), s
        # 영향 시드 재실행: 암 디렉터리의 기록 시드 = 영향 시드 + 감사 표본, 그림자 접두와 일치
        for key, s in sm["arms"].items():
            aff = HS.affected_seeds(base, key, DREAD_SEEDS)
            assert s["override_runs"] == len(aff) and s["missing"] == 0
            # 암 실행은 개입한 런이 배치 내용을 바꾸므로(락스텝이어도) 근접 동점 행동이 첫 개입 전에 갈릴 수 있다: T-E1 과 같은 상한
            assert s["prefix_mismatch"] <= max(1, len(aff) // 5), (key, s["prefix_mismatch"], len(aff))
            if aff:
                got = HS.by_seed(read_runs(out / "arms" / key)[0])
                assert set(aff) <= set(got) and len(got) <= len(DREAD_SEEDS)
            else:
                assert (out / "arms" / key / "NO_AFFECTED").exists()
        assert (out / "report.md").read_text(encoding="utf-8").startswith("# 습관 개입 스위프 보고서")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
