"""sts2eval_report 공용 테스트 도구."""
from __future__ import annotations

import pytest

from sts2env.protocol import DecisionKind as D, TokenKind as T, ActionKind as A
from sts2eval.contract import EpisodeKind
from sts2eval.hooks import (HOOKS, Hook)
from sts2eval.report import KorNames
from sts2eval.sink import ShardSink, read_runs
from sts2rl.catalog import Catalog
from tests.support.driver import Spec, drive, mk

VOCAB = Catalog().vocab
VID = {k: i for i, k in enumerate(VOCAB)}
BRIDGE = "EVENTOPT:SLIPPERY_BRIDGE.pages."
HOLD0 = BRIDGE + "INITIAL.options.HOLD_ON_0"
HOLD1 = BRIDGE + "HOLD_ON_0.options.HOLD_ON_1"
OVERCOME = BRIDGE + "INITIAL.options.OVERCOME"
NEOW = "EVENTOPT:NEOW.pages.INITIAL.options."


@pytest.fixture(scope="module")
def names_root():
    try:
        return KorNames().root
    except FileNotFoundError as e:
        pytest.skip(str(e))


@pytest.fixture
def names(names_root):
    return KorNames(names_root)


# ---------------------------------------------------------------- 훅·집계 ----

def obs(decision, cands, *, toks=(), floor=1, act=0, combat=False):
    """cands: (ActionKind, 참조 레코드, 어휘 키), toks: (TokenKind, 어휘 키, 부가 어휘 키). 레코드 0은 GLOBAL."""
    toks = [(T.GLOBAL, None, None), *toks]
    o = mk(decision, len(cands), floor=floor, act=act, combat=combat, toks=[t[0] for t in toks])
    for j, (_, key, extra) in enumerate(toks):
        o.tok_ints[j, 1], o.tok_ints[j, 4] = VID.get(key, 0), VID.get(extra, 0)
    for k, (kind, ref, key) in enumerate(cands):
        o.cand_ints[k, :4] = [int(kind), ref, -1, VID.get(key, 0)]
    return o


def event(keys, **kw):
    return obs(D.EVENT, [(A.EVENT_OPTION, -1, k) for k in keys], **kw)


def ancient(relics, **kw):
    """선택지 키가 어휘에 없는(`<unk>`) 2·3막 고대 존재: 유물 ID는 선택지 레코드의 부가 ID에 있다."""
    return obs(D.EVENT, [(A.EVENT_OPTION, j + 1, None) for j in range(len(relics))],
               toks=[(T.OPTION, None, f"RELIC.{r}") for r in relics], **kw)


def neow(relics, **kw):
    return obs(D.EVENT, [(A.EVENT_OPTION, j + 1, NEOW + r) for j, r in enumerate(relics)],
               toks=[(T.OPTION, None, f"RELIC.{r}") for r in relics], **kw)


def reward(cards, **kw):
    return obs(D.CARD_REWARD, [*((A.PICK_CARD_REWARD, -1, f"CARD.{c}") for c in cards), (A.CARD_REWARD_ALT, -1, "ALT:SKIP")], **kw)


class Script(Hook):
    """각 런에서 정해 둔 행동 열을 고른다."""
    name = "script"

    def __init__(self, actions):
        self.actions = actions

    def choose(self, run, o, out):
        return self.actions[run.key["seed"]][run.steps - 1]


def collect(tmp_path, games):
    """games: 시드 → (승리 여부, [(프레임, 행동)]). 실제 PyDriver·ShardSink를 지나 JSONL에서 다시 읽는다."""
    scripts = {s: [o for o, _ in steps] + [mk(D.GAME_OVER, 0, done=True, victory=win, floor=48, act=2)]
               for s, (win, steps) in games.items()}
    hooks = [Script({s: [a for _, a in steps] for s, (_, steps) in games.items()}), *(cls() for cls in HOOKS.values())]
    with ShardSink(tmp_path, {"test": 1}) as sink:
        drive(scripts, [Spec(EpisodeKind.RUN, s) for s in games], hooks=hooks, sink=sink)
    return read_runs(tmp_path)[0]


@pytest.fixture
def records(tmp_path):
    three = ["HOBBLING_SHOT", "SCARE", "RAPID_SHOT"]
    sub = obs(D.CARD_SELECT, [(A.SELECT_CARD, -1, "CARD.HOBBLING_SHOT")], floor=5)
    sub_in_event = obs(D.EVENT, [(A.SELECT_CARD, -1, "CARD.HOBBLING_SHOT")], floor=5)
    games = {
        "S0": (True, [
            (neow(["ARCANE_SCROLL", "BOOMING_CONCH"]), 1),
            (reward(three, floor=2), 3),                    # 건너뛰었다가
            (reward(three, floor=2), 0),                    # 다시 들어와 집는다: 마지막 선택만
            (event([OVERCOME, HOLD0], floor=5), 1),
            (event([OVERCOME, HOLD1], floor=5), 0),         # 리롤 1회 뒤 헤쳐 나간다
            (sub, 0), (sub_in_event, 0),                    # 카드 선택 하위 화면
            (ancient(["AKABEKO", "ANCHOR"], floor=18, act=1), 1),
            (ancient(["ART_OF_WAR", "ASTROLABE"], floor=35, act=2), 0),
        ]),
        "S1": (False, [
            (event([OVERCOME, HOLD0], floor=7, act=0), 0),  # 리롤 0회
            (reward(three, floor=20, act=1), 3),
        ]),
    }
    return collect(tmp_path, games)
