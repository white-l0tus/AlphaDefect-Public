"""sts2eval 절편 2H: 내장 훅·집계기, `KorNames`, 표기 린트 (설계서 4.6절·4.10절·5.4절, Fast Gate G2-g).

훅은 1C의 `PyDriver`와 대본 풀(tests.support.driver) 위에서 돌려 기록 → 집계 → 리포트까지 잇는다.
명칭 테스트는 `localization_kor/`가 필요하다(없으면 건너뛴다. 위치는 `STS2_LOCALIZATION_KOR`로 지정).
"""
from __future__ import annotations

import csv
import io
import json

import pytest
from sts2eval.contract import EpisodeKind
from sts2eval.hooks import (AncientStats, CardPickHook, CardStats, EventStats, reroll_split)
from sts2eval.report import bold, lint_markdown

from tests.support.sts2eval_report import (  # noqa: F401
    HOLD0,
    HOLD1,
    OVERCOME,
    names,
    names_root,
    records,
    reward,
)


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
