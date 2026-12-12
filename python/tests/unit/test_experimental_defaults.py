"""실험을 명시적으로 켜지 않은 학습의 기본 동작을 고정한다."""

import pytest

from sts2rl.config import TrainConfig


@pytest.mark.unit
def test_experiments_default_off():
    cfg = TrainConfig()
    assert cfg.game_mode == "standard"
    assert cfg.stage0_telemetry is False
    assert cfg.confident_keep == 1.0
    assert cfg.combat_temperature == 1.0
    assert cfg.combat_temp_ramp == 0
    assert cfg.hard_case_frac == 0.0
    assert cfg.tac_drop_p == 0.0
    assert cfg.value_probe is False
    assert cfg.grad_decomp is False
    assert cfg.actor_profile is False
    assert cfg.skip_easy is False
    assert cfg.luck_cv is False
    assert cfg.co_heads is False
    assert cfg.ppg_every == 0
    assert cfg.distill_on is False
    assert cfg.search_kl_coef == 0.0
    assert cfg.search_collect_rooms == ""
    assert cfg.combat_anchor_coef == 0.0
    assert cfg.combat_value_frac == 1.0
    assert cfg.wp_shaping == cfg.bv_shaping == cfg.deck_shaping == 0.0
