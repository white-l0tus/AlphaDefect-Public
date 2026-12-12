"""가져오기·내보내기 충실도(G1-3), `ooc.choices/1`·`deck.final/1`·모델 카드 왕복, 명령줄."""
from __future__ import annotations

import json

import pytest


import sts2trace as st  # noqa: E402
from sts2trace import exporter, ext  # noqa: E402


@pytest.mark.unit
def test_diff_apply_is_exact_and_type_strict():
    base = {"a": 1, "b": [1, 2, {"c": None}], "d": 1.0, "e": True, "gone": 3}
    for target in (base, {"a": 1.0, "b": [1, 2, {"c": 0}], "d": 1, "e": 1, "new": {"x": []}}, {"b": []}, [1], None, 7):
        patch = exporter.diff(base, target)
        assert exporter.same(exporter.apply(base, patch), target)
        assert exporter.same(exporter.apply(base, json.loads(json.dumps(patch))), target)


@pytest.mark.unit
@pytest.mark.parametrize("ns, value", [
    (ext.OOC_CHOICES, {"card_offers": [{"offered": ["ANGUISH"], "picked": None}]}),     # 접두 없는 ID
    (ext.OOC_CHOICES, {"events": [{"event": "탱크스"}]}),
    (ext.OOC_CHOICES, {"cards": []}),
    (ext.DECK_FINAL, {"cards": [["CARD.A", -1]]}),
    (ext.DECK_FINAL, {"relics": ["CARD.A"]}),
])
def test_standard_extensions_require_canonical_ids(tmp_path, ns, value):
    with st.Writer(tmp_path, purpose="eval") as w:
        with pytest.raises(ValueError):
            w.add(key={"arm": "a", "seed": "S", "asc": 10, "character": "FOOL"}, actions=[0], ext={ns: value})


@pytest.mark.unit
@pytest.mark.parametrize("tables", [
    {"ifaces": [{"kind": "ad_host/2"}]},                                    # engine 없음
    {"ifaces": [{"engine": 0}]},
    {"ifaces": [{"engine": 0, "kind": "ad_host/2", "loop_cut": 1}]},
    {"obs": [{"obs_format": "27"}]},
    {"producers": [{"policy": {}}]},
])
def test_tables_the_rust_reader_would_reject_are_refused(tmp_path, tables):
    with pytest.raises(ValueError):
        st.Writer(tmp_path, purpose="eval", **tables)


@pytest.mark.unit
def test_model_card_keys_are_checked(tmp_path):
    with pytest.raises(ValueError):
        st.Writer(tmp_path, purpose="eval", producers=[{"arm": "a", "model_card": {"modelid": "typo"}}])
