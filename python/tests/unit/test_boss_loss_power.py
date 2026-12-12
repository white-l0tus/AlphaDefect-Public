"""Tests for boss_loss_power weighted sampling across Act 1, Act 2, and Act 3."""
from __future__ import annotations

from collections import Counter

import pytest

from sts2rl.catalog import Catalog
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools

pytestmark = pytest.mark.unit


def _make_curriculum(seed: int = 0) -> CombatCurriculum:
    cat = Catalog()
    cur = CombatCurriculum(cat, CurriculumConfig.for_character("FOOL", 10), seed=seed)
    return cur


@pytest.mark.parametrize(
    "act,easy,hard",
    [
        (0, "ENCOUNTER.VANTOM_BOSS", "ENCOUNTER.WATERFALL_GIANT_BOSS"),
        (1, "ENCOUNTER.KNOWLEDGE_DEMON_BOSS", "ENCOUNTER.INSATIABLE_BOSS"),
        (2, "ENCOUNTER.QUEEN_BOSS", "ENCOUNTER.TEST_SUBJECT_BOSS"),
    ],
)
def test_boss_loss_power_weights_all_acts(act: int, easy: str, hard: str):
    pools = SnapshotPools(size=32)
    pools.add({"act": act, "encounter": easy, "room": "Boss"}, "snap_easy")
    pools.add({"act": act, "encounter": hard, "room": "Boss"}, "snap_hard")

    cur = _make_curriculum(seed=123)
    probs = [0.0, 0.0, 0.0]
    probs[act] = 1.0
    cur.boss_act_probs = tuple(probs)
    cur.loss_power = 2.0

    # Record high win rate on easy boss, high loss rate on hard boss.
    for _ in range(150):
        cur.record(("boss", act, easy), win=True)
        cur.record(("boss", act, hard), win=False)

    assert cur.loss[("boss", act, easy)] < 0.1
    assert cur.loss[("boss", act, hard)] > 0.9

    counts = Counter()
    for _ in range(400):
        spec = cur.sample(1.0, boss_fraction=1.0, pools=pools, real_share=1.0)
        counts[spec["encounter"]] += 1

    # With loss_power=2 and ~0.05 vs ~0.97 loss rates, hard boss should dominate (>95%).
    assert counts[hard] > counts[easy] * 10


def test_boss_loss_power_zero_is_uniform():
    pools = SnapshotPools(size=32)
    pools.add({"act": 0, "encounter": "ENCOUNTER.EASY_BOSS", "room": "Boss"}, "s1")
    pools.add({"act": 0, "encounter": "ENCOUNTER.HARD_BOSS", "room": "Boss"}, "s2")

    cur = _make_curriculum(seed=42)
    cur.boss_act_probs = (1.0, 0.0, 0.0)
    cur.loss_power = 0.0
    for _ in range(150):
        cur.record(("boss", 0, "ENCOUNTER.EASY_BOSS"), win=True)
        cur.record(("boss", 0, "ENCOUNTER.HARD_BOSS"), win=False)

    counts = Counter()
    for _ in range(400):
        spec = cur.sample(1.0, boss_fraction=1.0, pools=pools, real_share=1.0)
        counts[spec["encounter"]] += 1

    assert 150 <= counts["ENCOUNTER.HARD_BOSS"] <= 250


def test_act3_second_boss_in_boss_pool_uses_b2_key():
    pools = SnapshotPools(size=32)
    pools.add({"act": 2, "encounter": "ENCOUNTER.FIRST_BOSS", "room": "Boss"}, "s1", second=False)
    pools.add({"act": 2, "encounter": "ENCOUNTER.SECOND_BOSS", "room": "Boss"}, "s2", second=True)

    cur = _make_curriculum(seed=7)
    cur.boss_act_probs = (0.0, 0.0, 1.0)
    cur.loss_power = 2.0
    for _ in range(150):
        cur.record(("boss", 2, "ENCOUNTER.FIRST_BOSS"), win=True)
        cur.record(("b2", "ENCOUNTER.SECOND_BOSS"), win=False)

    counts = Counter()
    for _ in range(400):
        spec = cur.sample(1.0, boss_fraction=1.0, pools=pools, real_share=1.0, second_share=0.0, chain_share=0.0)
        counts[spec["encounter"]] += 1

    assert counts["ENCOUNTER.SECOND_BOSS"] > counts["ENCOUNTER.FIRST_BOSS"] * 10
