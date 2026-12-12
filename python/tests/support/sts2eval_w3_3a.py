"""sts2eval_w3_3a 공용 테스트 도구."""
from __future__ import annotations
from sts2eval.driver_rust import adapt_ability_test  # noqa: E402


def _ability_row(seed, **kw):
    row = {"asc": 10, "seed": seed, "character": "FOOL", "version": 3400, "win": True, "floor": 49, "act": 2, "stuck": False,
           "pos": [2, 17, 2], "hp_delta": -0.25, "combats": [], "cards": {"_SCREEN": [1, 0, 0, 0, 0, 0]}, "ancient": {}, "route": []}
    return {**row, **kw}


def _new_rec(seed, arm="greedy", **kw):
    row = _ability_row(seed, **kw)
    rec = adapt_ability_test(row, arm=arm)
    rec["hooks"] = {"card_stats": row["cards"], "ancient_stats": row["ancient"], "route": row["route"]}
    return rec
