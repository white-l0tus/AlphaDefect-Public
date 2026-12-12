"""sts2eval 절편 3A의 Fast Gate: val1000 명세(W3-1 준비), 이중 평가 대조기(G3-a), run_search 로더 위임(W3-4).

  PYTHONPATH=python pytest -q python/tests/unit/test_sts2eval_w3_3a.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pytest

from tests.support.sts2eval_w3_3a import (
    _ability_row,
    _new_rec,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tools"), str(ROOT / "tools" / "future")]
from sts2eval import dual_eval as D  # noqa: E402
from sts2eval.driver_rust import adapt_ability_test  # noqa: E402
from sts2eval.spec import SpecError, parse_spec  # noqa: E402


@pytest.mark.unit
def test_seed_file_relative_needs_source(tmp_path):
    (tmp_path / "pool.json").write_text(json.dumps(["A", "B", "C"]))
    raw = {"name": "x", "backend": "csharp", "weights": "state", "seeds": {"file": "pool.json", "count": 2, "start": 1}}
    assert parse_spec(raw, source=str(tmp_path / "s.toml")).seeds == ("B", "C")
    with pytest.raises(SpecError):
        parse_spec(raw)


# ---------------------------------------------------------------- 이중 평가(G3-a)

SEEDS = ("S0", "S1", "S2")


def _ref(rows):
    return [adapt_ability_test(r, arm="greedy") for r in rows]


@pytest.mark.unit
def test_dual_eval_match():
    new = [_new_rec(s) for s in reversed(SEEDS)] + [_new_rec("S0", arm="merged", win=False)]
    r = D.compare(_ref([_ability_row(s) for s in SEEDS]), new, seeds=SEEDS)
    assert r["pass"] and r["n_match"] == r["n_paired"] == 3 and r["match_rate"] == 1.0
    assert r["first_divergence"] is None and r["hook_diff_seeds"] == {"card_stats": 0, "ancient_stats": 0, "route": 0}


@pytest.mark.unit
@pytest.mark.parametrize("field,value", [("win", False), ("floor", 33), ("act", 1), ("stuck", True)])
def test_dual_eval_mismatch_reports_first_seed_in_spec_order(field, value):
    ref = _ref([_ability_row(s) for s in reversed(SEEDS)])
    r = D.compare(ref, [_new_rec("S2", **{field: value}), _new_rec("S1", **{field: value}), _new_rec("S0")], seeds=SEEDS)
    assert not r["pass"] and r["n_match"] == 1 and [d["seed"] for d in r["diverged"]] == ["S1", "S2"]
    assert r["first_divergence"]["seed"] == "S1" and r["first_divergence"]["index"] == 1
    assert list(r["first_divergence"]["diff"]) == [field]
    assert "첫 분기 시드: S1" in D.render(r)


@pytest.mark.unit
def test_dual_eval_hook_difference_is_informational():
    r = D.compare(_ref([_ability_row(s) for s in SEEDS]), [_new_rec("S0", route=[1]), _new_rec("S1"), _new_rec("S2")], seeds=SEEDS)
    assert r["pass"] and r["hook_diff_seeds"]["route"] == 1


@pytest.mark.unit
def test_dual_eval_incomplete_is_rejected():
    r = D.compare(_ref([_ability_row(s) for s in SEEDS[:2]]), [_new_rec(s) for s in SEEDS[1:]], seeds=SEEDS)
    assert not r["pass"] and r["missing_ref"] == ["S2"] and r["missing_new"] == ["S0"] and r["n_paired"] == 1


@pytest.mark.unit
def test_dual_eval_refuses_uncomparable():
    with pytest.raises(D.DualEvalError):        # 같은 시드의 서로 다른 기록
        D.compare(_ref([_ability_row("S0"), _ability_row("S0", floor=3)]), [_new_rec("S0")], seeds=("S0",))
    with pytest.raises(D.DualEvalError):        # 승천 단계 불일치
        D.compare(_ref([_ability_row("S0", asc=9)]), [_new_rec("S0")], seeds=("S0",))
