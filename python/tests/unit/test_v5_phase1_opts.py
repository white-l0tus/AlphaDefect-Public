"""Unit tests for v5 Phase 1 optimizations:
1. Relative elite_loss_power with decayed count stats (curriculum.py / config.py).
2. L1-d grad_accum >= 2 bitwise-OR _gain_mask equivalence (train.py / ddp.py).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sts2rl.config import TrainConfig
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig
from sts2rl import ddp

pytestmark = pytest.mark.unit


class _FakeCatalog:
    def card_pool(self, pool, rarities):
        return ["STRIKE_FOOL"]

    def relic_pool(self, pool, rarities):
        return ["SONG_BOW"]

    def potion_pool(self, pool, rarities=None):
        return ["FIRE_POTION"]


def _make_curriculum(seed: int = 123) -> CombatCurriculum:
    return CombatCurriculum(_FakeCatalog(), CurriculumConfig.for_character("FOOL"), seed=seed)


def test_config_elite_loss_power_default_and_cli():
    assert TrainConfig().elite_loss_power == 0.0
    cfg = TrainConfig.from_args(["--elite-loss-power", "1.0"])
    assert cfg.elite_loss_power == 1.0


def test_elite_prior_and_decay_halflife():
    cur = _make_curriculum()
    assert math.isclose(cur.elite_loss_rate(1, "ENTOMANCER_ELITE"), 0.01, rel_tol=1e-9)
    assert math.isclose(cur.ELITE_DECAY ** 2000, 0.5, rel_tol=1e-6)

    # 10 losses out of 1000 fights -> decayed rate close to 1%
    for i in range(1000):
        cur.record_elite(1, "ENTOMANCER_ELITE", win=(i % 100 != 0))
    rate = cur.elite_loss_rate(1, "ENTOMANCER_ELITE")
    assert 0.008 < rate < 0.012


def test_elite_loss_power_zero_is_bit_identical_to_uniform():
    pool = [
        {"act": 1, "encounter": "ENTOMANCER_ELITE", "room": "Elite", "snap": {}},
        {"act": 1, "encounter": "PHANTASMAL_GARDENER_ELITE", "room": "Elite", "snap": {}},
        {"act": 1, "encounter": "INFESTED_PRISM_ELITE", "room": "Elite", "snap": {}},
    ]
    c1 = _make_curriculum(seed=777)
    c2 = _make_curriculum(seed=777)
    for _ in range(100):
        c1.record_elite(1, "ENTOMANCER_ELITE", win=False)
        c1.record_elite(1, "INFESTED_PRISM_ELITE", win=True)
    # elite_loss_power defaults to 0.0 -> must match uniform _pick(pool, None) bit-for-bit
    seq1 = [c1._pick_elite(pool)["encounter"] for _ in range(50)]
    seq2 = [c2._pick(pool, None)["encounter"] for _ in range(50)]
    assert seq1 == seq2


def test_elite_relative_weighting_works_below_old_005_floor():
    cur = _make_curriculum(seed=42)
    cur.elite_loss_power = 1.0
    # Simulate Standard regime well below old 0.05 floor:
    # ENTOMANCER ~0.6% loss (12/2000), PRISM ~0.2% loss (4/2000)
    for i in range(2000):
        cur.record_elite(1, "ENTOMANCER_ELITE", win=(i % 167 != 0))  # 12 losses
        cur.record_elite(1, "INFESTED_PRISM_ELITE", win=(i % 500 != 0))  # 4 losses

    p_ent = cur.elite_loss_rate(1, "ENTOMANCER_ELITE")
    p_pri = cur.elite_loss_rate(1, "INFESTED_PRISM_ELITE")
    assert p_ent < 0.05 and p_pri < 0.05
    assert p_ent > 2.2 * p_pri

    pool = [
        {"act": 1, "encounter": "ENTOMANCER_ELITE", "room": "Elite", "snap": {}},
        {"act": 1, "encounter": "INFESTED_PRISM_ELITE", "room": "Elite", "snap": {}},
    ]
    draws = [cur._pick_elite(pool)["encounter"] for _ in range(4000)]
    frac_ent = draws.count("ENTOMANCER_ELITE") / len(draws)
    expected = p_ent / (p_ent + p_pri)
    assert abs(frac_ent - expected) < 0.03
    assert frac_ent > 0.65  # clearly prioritizes ENTOMANCER even below 5% loss


def test_elite_weight_clipping_bounds():
    cur = _make_curriculum(seed=99)
    cur.elite_loss_power = 2.0
    # Extreme 50% vs 0% loss -> ratio would exceed 4.0 / 0.25 without clipping
    for _ in range(500):
        cur.record_elite(1, "HARD_ELITE", win=False)
        cur.record_elite(1, "EASY_ELITE", win=True)
    pool = [
        {"act": 1, "encounter": "HARD_ELITE", "room": "Elite", "snap": {}},
        {"act": 1, "encounter": "EASY_ELITE", "room": "Elite", "snap": {}},
    ]
    draws = [cur._pick_elite(pool)["encounter"] for _ in range(5000)]
    frac_easy = draws.count("EASY_ELITE") / len(draws)
    # With clip [0.25, 4.0], expected easy share is 0.25 / (4.0 + 0.25) = 0.0588
    expected_easy = 0.25 / (4.0 + 0.25)
    assert abs(frac_easy - expected_easy) < 0.015


def test_fight_uses_elite_weight_only_for_elite_pool():
    cur = _make_curriculum(seed=11)
    cur.elite_loss_power = 1.0
    for _ in range(300):
        cur.record_elite(1, "ENTOMANCER_ELITE", win=False)
        cur.record_elite(1, "INFESTED_PRISM_ELITE", win=True)
    pools = SimpleNamespace(
        monster=[[], [], []],
        elite=[
            [],
            [
                {"act": 1, "encounter": "ENTOMANCER_ELITE", "room": "Elite", "snap": {}},
                {"act": 1, "encounter": "INFESTED_PRISM_ELITE", "room": "Elite", "snap": {}},
            ],
            [],
        ],
    )
    picks = [cur._fight(pools, act=1, elite_share=1.0)["encounter"] for _ in range(500)]
    assert picks.count("ENTOMANCER_ELITE") > 400


@pytest.mark.parametrize("world_size,acc_n,n_steps,mb_size", [
    (3, 1, 25, 6),
    (3, 2, 25, 6),
    (3, 2, 17, 4),   # partial tail + empty shard on some ranks
    (4, 3, 30, 5),
])
def test_l1d_gain_mask_bit_or_matches_ground_truth_across_grad_accum(world_size, acc_n, n_steps, mb_size):
    rng = np.random.default_rng(1234 + world_size * 10 + acc_n)
    gain_any = rng.random(n_steps) < 0.15
    perm = rng.permutation(n_steps)
    n_mb = -(-n_steps // mb_size)

    gm_acc = 0
    per_rank_seen = [False] * world_size
    for k in range(n_mb):
        if k % acc_n == 0:
            gm_acc = 0
            per_rank_seen = [False] * world_size
        gidx = perm[k * mb_size:(k + 1) * mb_size]
        gm_mb = ddp.gain_rank_mask(gain_any, gidx, world_size)
        gm_acc |= gm_mb
        for r in range(world_size):
            ridx = ddp.shard_indices(gidx, r, world_size)
            if len(ridx) > 0 and bool(gain_any[ridx].any()):
                per_rank_seen[r] = True
        if (k + 1) % acc_n == 0 or (k + 1) >= n_mb:
            assert bin(gm_acc).count("1") == sum(per_rank_seen)
            for r in range(world_size):
                assert bool((gm_acc >> r) & 1) == per_rank_seen[r]
