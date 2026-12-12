"""sts2eval 절편 2H: 내장 훅·집계기, `KorNames`, 표기 린트 (설계서 4.6절·4.10절·5.4절, Fast Gate G2-g).

훅은 1C의 `PyDriver`와 대본 풀(tests.support.driver) 위에서 돌려 기록 → 집계 → 리포트까지 잇는다.
명칭 테스트는 `localization_kor/`가 필요하다(없으면 건너뛴다. 위치는 `STS2_LOCALIZATION_KOR`로 지정).
"""
from __future__ import annotations

import pytest

from sts2env.protocol import DecisionKind as D, TokenKind as T, ActionKind as A
from sts2eval.contract import EpisodeKind
from sts2eval.hooks import (AGGREGATORS, HOOKS, CardStats, EvalHook, RouteHook, RouteStats)
from sts2eval.report import ALLOW_MISSING, KorNames, LintError, Report, csv_bytes, lint_markdown, md_table

from tests.support.sts2eval_report import (  # noqa: F401
    HOLD0,
    HOLD1,
    NEOW,
    OVERCOME,
    VOCAB,
    names,
    names_root,
    obs,
    records,
)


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


@pytest.mark.integration
def test_hook_records(records):
    by = {r["key"]["seed"]: r["hooks"] for r in records}
    assert by["S0"]["card_stats"] == {"_SCREEN": [1, 0, 0, 0, 0, 0], "HOBBLING_SHOT": [1, 0, 0, 1, 0, 0],
                                      "SCARE": [1, 0, 0, 0, 0, 0], "RAPID_SHOT": [1, 0, 0, 0, 0, 0]}
    assert by["S1"]["card_stats"]["_SCREEN"] == [0, 1, 0, 0, 1, 0]
    assert [(v["event"], v["act"], v["path"]) for v in by["S0"]["event_stats"]] == [
        ("NEOW", 0, [NEOW + "BOOMING_CONCH"]), ("SLIPPERY_BRIDGE", 0, [HOLD0, OVERCOME])]
    assert by["S0"]["route"] == []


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
