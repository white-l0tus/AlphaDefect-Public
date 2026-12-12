"""sts2eval 절편 2H: 내장 훅·집계기, `KorNames`, 표기 린트 (설계서 4.6절·4.10절·5.4절, Fast Gate G2-g).

훅은 1C의 `PyDriver`와 대본 풀(test_sts2eval_driver) 위에서 돌려 기록 → 집계 → 리포트까지 잇는다.
명칭 테스트는 `localization_kor/`가 필요하다(없으면 건너뛴다. 위치는 `STS2_LOCALIZATION_KOR`로 지정).
"""
from __future__ import annotations

import csv
import io
import json

import pytest

from sts2env.protocol import DecisionKind as D, TokenKind as T, ActionKind as A
from sts2eval.contract import EpisodeKind
from sts2eval.hooks import (AGGREGATORS, HOOKS, AncientHook, AncientStats, CardPickHook, CardStats, EvalHook, EventChoiceHook,
                            EventStats, Hook, RouteHook, RouteStats, reroll_split)
from sts2eval.report import ALLOW_MISSING, KorNames, LintError, Report, bold, csv_bytes, lint_markdown, md_table
from sts2eval.sink import ShardSink, read_runs
from sts2rl.catalog import Catalog
from test_sts2eval_driver import Spec, drive, mk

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


# ---------------------------------------------------------------- KorNames ----

@pytest.mark.integration
@pytest.mark.parametrize("key, expect", [
    ("CARD.HOBBLING_SHOT", "발목 사격"), ("CHARACTER.FOOL", "풀"), ("ACT.GLORY", "영광"), ("EVENT.SLIPPERY_BRIDGE", "미끄러운 다리"),
    ("EVENT.TANX", "탄스"), ("EVENT.DARV", "다브"), ("ENCOUNTER.AEONGLASS_BOSS", "영겁의 모래시계"), ("MONSTER.TEST_SUBJECT", "실험체"),
    (OVERCOME, "헤쳐 나간다"), (HOLD1, "버틴다"), (NEOW + "ARCANE_SCROLL", "비전 두루마리"),
])
def test_official_names(names, key, expect):
    assert names.name(key) == expect and not names.missing


@pytest.mark.integration
def test_unresolved_is_not_guessed(names):
    assert names.name("CARD.NO_SUCH_CARD") == "CARD.NO_SUCH_CARD"
    assert names.md("CARD.NO_SUCH_CARD") == "`NO_SUCH_CARD`"
    assert names.unresolved() == ["CARD.NO_SUCH_CARD"]
    assert names.md("CARD.HOBBLING_SHOT") == "**발목 사격** (`HOBBLING_SHOT`)"


@pytest.mark.integration
def test_resolution_rate_over_vocab(names):
    """리포트에 쓰는 종류는 허용 목록 밖의 미해결이 없고, 허용 목록에 죽은 항목도 없다(G2-g)."""
    prefixes = ("CARD.", "RELIC.", "EVENTOPT:", "ENCOUNTER.", "EVENT.", "POTION.")
    keys = [k for k in VOCAB if k.startswith(prefixes)]
    cells = [[names.md(k)] for k in keys]
    assert len(keys) > 1500 and names.unresolved() == []
    assert set(names.missing) == set(ALLOW_MISSING)
    assert lint_markdown(md_table(["명칭"], cells)) == []


@pytest.mark.integration
def test_missing_data_reports_searched_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("STS2_LOCALIZATION_KOR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="names_"):
        KorNames()


# ---------------------------------------------------------------- 린트·표 ----

CLEAN = """# 제목

- **추론 시점 비관주의**(Inference-Time Pessimism)가 낫고 "**무색 포션 즉시 사용**"을 켠다. **51% 변경률**로.
- **항목**: 값 `**백틱**`은 약 3–5이고 비용은 $5 또는 $10이다.
- 여러 줄에 걸친 **굵은
  글씨**도 된다. 경로는 `~/bin`, 변수는 `$PPID`, [링크](https://x.org/~user).

***

> **인용** 첫 줄과 **둘째
> 줄**이다.

| 항목 | 값 |
| :--- | ---: |
| abs(dy) | 1 \\| 2 |

```text
a ~ b $$x$$ **(x)**은 | y
```
"""


@pytest.mark.unit
def test_lint_clean():
    assert lint_markdown(CLEAN) == []


@pytest.mark.unit
@pytest.mark.parametrize("text, code", [
    ("손실은 $$L = x$$ 이다", "latex"), ("인라인 $x^2$ 항", "latex"),
    ("범위는 3~5이다", "tilde"), ("~~취소~~", "tilde"),
    ("| 값 |\n| --- |\n| `|dy|` |", "table-pipe"), ("| a | b |\n|---|---|\n| |x| | 1 |", "table-pipe"),
    ("| abs |x| | b |\n|---|---|\n| 1 | 2 |", "table-pipe"),
    ("**추론 시점 비관주의(Inference)**가", "bold"), ('**"무색 포션"**을', "bold"), ("**51%**로", "bold"),
    ("**`code`**는", "bold"), ("값**(괄호)** 뒤", "bold"), ("짝 없는 **굵게", "bold"),
])
def test_lint_violations(text, code):
    issues = lint_markdown("머리말\n\n" + text + "\n")
    assert issues and {i.code for i in issues} == {code}, issues
    assert all(i.line >= 3 for i in issues)


@pytest.mark.unit
def test_bold_helper_keeps_punctuation_outside():
    assert bold("포션의 미래?") + "는" == "**포션의 미래**?는"
    for s in ("포션의 미래?", "(괄호)", "51%", "상?인"):
        assert lint_markdown(f"값 {bold(s)} 은") == []


@pytest.mark.integration
def test_table_csv_and_report_gate(tmp_path, names):
    with pytest.raises(ValueError):
        md_table(["a"], [["x|y"]])
    with pytest.raises(ValueError):
        md_table(["a", "b"], [["x"]])
    b = csv_bytes(["id", "name_ko"], [["HOBBLING_SHOT", "발목 사격"]])
    assert b.startswith(b"\xef\xbb\xbf") and "발목 사격" in b.decode("utf-8-sig")
    with pytest.raises(LintError):
        Report("bad", "3~5\n").save(tmp_path)
    names.name("CARD.NO_SUCH_CARD")
    with pytest.raises(LintError, match="NO_SUCH_CARD"):
        Report("r", "본문\n").save(tmp_path, names)
    assert not list(tmp_path.iterdir())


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


@pytest.mark.integration
def test_hook_records(records):
    by = {r["key"]["seed"]: r["hooks"] for r in records}
    assert by["S0"]["card_stats"] == {"_SCREEN": [1, 0, 0, 0, 0, 0], "HOBBLING_SHOT": [1, 0, 0, 1, 0, 0],
                                      "SCARE": [1, 0, 0, 0, 0, 0], "RAPID_SHOT": [1, 0, 0, 0, 0, 0]}
    assert by["S1"]["card_stats"]["_SCREEN"] == [0, 1, 0, 0, 1, 0]
    assert [(v["event"], v["act"], v["path"]) for v in by["S0"]["event_stats"]] == [
        ("NEOW", 0, [NEOW + "BOOMING_CONCH"]), ("SLIPPERY_BRIDGE", 0, [HOLD0, OVERCOME])]
    assert by["S0"]["route"] == []


@pytest.mark.unit
def test_card_stats(records, names, tmp_path):
    s = CardStats().reduce(records)
    assert (s["runs"], s["wins"]) == (2, 1) and s["counts"]["HOBBLING_SHOT"] == [1, 1, 0, 1, 0, 0]
    rep = CardStats().render(s, names)
    assert "| **발목 사격** (`HOBBLING_SHOT`) | 2 | 1 | 50.0% | 100.0% | 0.0% | – |" in rep.markdown
    # SCARE·RAPID_SHOT은 허용 목록의 미해결 키라 저장이 막히지 않는다
    paths = rep.save(tmp_path / "out", names)
    assert [p.name for p in paths] == ["card_stats.md", "card_stats.csv"]
    rows = list(csv.reader(io.StringIO(paths[1].read_bytes().decode("utf-8-sig"))))
    assert rows[1] == ["HOBBLING_SHOT", "발목 사격", "1", "1", "0", "1", "0", "0"]


@pytest.mark.unit
def test_ancient_stats_counts_neow_and_later_acts(records, names):
    s = AncientStats().reduce(records)
    assert s["counts"] == {"_SCREEN": [1, 1, 1, 0, 0, 0], "ARCANE_SCROLL": [1, 0, 0, 0, 0, 0], "BOOMING_CONCH": [1, 0, 0, 1, 0, 0],
                           "AKABEKO": [0, 1, 0, 0, 0, 0], "ANCHOR": [0, 1, 0, 0, 1, 0],
                           "ART_OF_WAR": [0, 0, 1, 0, 0, 1], "ASTROLABE": [0, 0, 1, 0, 0, 0]}
    assert not lint_markdown(AncientStats().render(s, names).markdown) and not names.missing


@pytest.mark.unit
def test_event_stats_splits_rerolls(records, names):
    assert reroll_split([HOLD0, HOLD1, OVERCOME]) == (2, (OVERCOME,))
    s = EventStats().reduce(records)
    bridge = {(r["rerolls"], tuple(r["path"])): (r["n"], r["wins"]) for r in s["rows"] if r["event"] == "SLIPPERY_BRIDGE"}
    assert bridge == {(0, (OVERCOME,)): (1, 0), (1, (OVERCOME,)): (1, 1)}
    json.dumps(s)
    rep = EventStats().render(s, names)
    assert "리롤 0회 → 헤쳐 나간다" in rep.markdown and "리롤 1회 → 헤쳐 나간다" in rep.markdown
    events, ancients = rep.markdown.split("## 고대 존재")
    assert "미끄러운 다리" in events and "니오우" in ancients and "콰광 소라" in ancients
    assert not lint_markdown(rep.markdown) and not names.unresolved()


@pytest.mark.integration
def test_route_hook(names):
    """첫 지도 결정에서 경로 요약의 최댓값을 잡고 Boss까지 간 막만 남긴다."""
    def step(node, floor):
        o = obs(D.MAP, [(A.MAP_MOVE, -1, f"MAPNODE:{node}")], toks=[(T.ROUTE_SUMMARY, None, None)], floor=floor)
        o.tok_feats[1, [3, 6, 10]] = [3, 4, 2]
        return o

    class Run:
        kind, state = EpisodeKind.RUN, {}

    hook = RouteHook()
    hook.on_run_start(Run)
    for floor, node in enumerate(["RestSite", "Elite", "Boss"]):
        hook.on_step(Run, step(node, floor), None, 0)
    rows = hook.on_run_end(Run, None, {})
    assert rows == [[0, 1, 1, 1, 3, 4, 2, 0]]
    rec = {"key": {"arm": "a", "seed": "S", "parent": None, "kind": "run"}, "result": {"win": False}, "hooks": {"route": rows}}
    s = RouteStats().reduce([rec])
    assert s["acts"] == {"0": [1, 1, 1, 1, 3, 4, 2, 0]}
    assert not lint_markdown(RouteStats().render(s, names).markdown)


@pytest.mark.unit
def test_hooks_ignore_combat_tasks_and_in_combat_frames():
    class Run:
        kind, state = EpisodeKind.COMBAT, {}

    hook = CardPickHook()
    hook.on_run_start(Run)
    hook.on_step(Run, reward(["HOBBLING_SHOT"]), None, 0)
    Run.kind = EpisodeKind.RUN
    hook.on_step(Run, reward(["HOBBLING_SHOT"], combat=True), None, 0)
    assert hook.on_run_end(Run, None, {}) == {}


@pytest.mark.integration
def test_aggregator_refuses_mixed_arms_and_missing_hook():
    def rec(arm, parent=None, hooks=None):
        return {"key": {"arm": arm, "seed": "S", "parent": parent, "kind": "run"}, "result": {"win": True},
                "hooks": {"card_stats": {}} if hooks is None else hooks}

    with pytest.raises(ValueError, match="arm"):
        CardStats().reduce([rec("a"), rec("b")])
    with pytest.raises(KeyError, match="card_stats"):
        CardStats().reduce([rec("a", hooks={})])
    assert CardStats().reduce([rec("a"), rec("b", parent="p")])["runs"] == 1      # 자식 런은 세지 않는다


@pytest.mark.integration
def test_builtin_tables():
    assert set(HOOKS) == set(AGGREGATORS) == {"card_stats", "event_stats", "ancient_stats", "route"}
    for cls in HOOKS.values():
        assert isinstance(cls(VOCAB), EvalHook) and cls.version == 1
