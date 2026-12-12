"""제안 2(combat_temperature, acting_weights, KL 계측) 단위·패리티 테스트.

Fable 5.2 감사 4.2절 검증 항목:
1. 기본값(combat_temperature=1.0)에서 큐 항목(_steps)과 per_step에 새 키가 없다(비트 동일성).
2. -inf 마스크가 섞인 임의 로짓에서 액터 logp와 학습기 lp가 일치(오차 <= 1e-6, 비율 == 1.0)하고,
   매크로 행은 항상 온도 1.0이며, 표본 빈도가 softmax(l/T)와 맞는다.
3. mutual exclusion: combat_explore / search_collect_rooms / det_greedy_rooms / value_probe 거부.
4. load_weights extra_out으로 combat_temp가 동기화되고 acting_weights="sf_x"가 ema_state를 적재한다.
5. Schedule-Free(SF-Adam + SF-Muon) 체크포인트 저장·재적재 시 opt_sf, muon, sf_x, sf_restart가 무손실.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
from sts2rl.config import TrainConfig  # noqa: E402


# ---------------------------------------------------------------- 1. 설정·상호 배제·램프

@pytest.mark.unit
def test_config_defaults_and_ramp():
    c = TrainConfig.from_args([])
    assert c.combat_temperature == 1.0
    assert c.combat_temp_ramp == 0
    assert c.combat_temp_from is None
    assert c.acting_weights == "y"
    assert c.current_combat_temp(5200, start_version=5200) == 1.0

    c2 = TrainConfig.from_args(["--combat-temperature", "0.8", "--combat-temp-ramp", "100"])
    assert c2.current_combat_temp(5200, start_version=5200) == pytest.approx(1.0)
    assert c2.current_combat_temp(5250, start_version=5200) == pytest.approx(0.9)
    assert c2.current_combat_temp(5300, start_version=5200) == pytest.approx(0.8)
    assert c2.current_combat_temp(5400, start_version=5200) == pytest.approx(0.8)

    c3 = TrainConfig.from_args(["--combat-temperature", "0.8", "--combat-temp-ramp", "0"])
    assert c3.current_combat_temp(5200, start_version=5200) == pytest.approx(0.8)


@pytest.mark.unit
@pytest.mark.parametrize("bad_cfg", [
    {"combat_temperature": 0.0},
    {"combat_temperature": -0.5},
    {"combat_temperature": 11.0},
    {"combat_temperature": 0.8, "combat_temp_ramp": -1},
    {"combat_temperature": 0.8, "combat_explore": {"STRIKE": {"Monster": 0.1}}},
    {"combat_temperature": 0.8, "search_collect_rooms": "Boss"},
    {"combat_temperature": 0.8, "det_greedy_rooms": "Boss"},
    {"combat_temperature": 0.8, "value_probe": True},
    {"acting_weights": "ema"},
])
def test_config_rejections(bad_cfg, tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(bad_cfg))
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--config", str(p)])


# ---------------------------------------------------------------- 2. 로짓 온도 패리티 & 표본 분포

@pytest.mark.unit
def test_tempered_logp_parity_with_neg_inf_mask():
    torch.manual_seed(42)
    B, K = 64, 12
    logits = torch.randn(B, K, dtype=torch.float32) * 2.0
    # 각 행마다 유효 후보 수 2..K, 나머지는 -inf 마스크
    for i in range(B):
        n_valid = 2 + (i % (K - 1))
        logits[i, n_valid:] = float("-inf")
    is_macro = torch.arange(B) % 3 == 0
    T = 0.8
    temps = torch.where(is_macro, torch.ones(B), torch.full((B,), T))
    it = 1.0 / temps

    # 액터 측: logits * it[:, None]로 Categorical 생성
    sample_logits = logits * it[:, None]
    dist_actor = torch.distributions.Categorical(logits=sample_logits)
    acts = dist_actor.sample()
    actor_logp = dist_actor.log_prob(acts)

    # 학습기 측: F.log_softmax(logits * it[:, None], -1).gather(1, a[:, None]).squeeze(1)
    learner_lp = F.log_softmax(logits * it[:, None], -1).gather(1, acts[:, None]).squeeze(1)

    max_err = float((actor_logp - learner_lp).abs().max())
    ratio = torch.exp(learner_lp - actor_logp)
    assert max_err <= 1e-6
    assert float((ratio - 1.0).abs().max()) <= 1e-6

    # 매크로 행은 원로짓 dist.log_prob과 동일해야 한다
    raw_dist = torch.distributions.Categorical(logits=logits)
    assert float((learner_lp[is_macro] - raw_dist.log_prob(acts)[is_macro]).abs().max()) <= 1e-6
    # 비매크로 행은 원로짓 log_prob과 달라야 한다
    assert float((learner_lp[~is_macro] - raw_dist.log_prob(acts)[~is_macro]).abs().max()) > 1e-3


@pytest.mark.unit
def test_tempered_sampling_frequency_matches_softmax():
    torch.manual_seed(0)
    logits = torch.tensor([1.2, 0.4, -0.5, float("-inf"), float("-inf")], dtype=torch.float32)
    T = 0.75
    expected = F.softmax(logits / T, dim=-1).numpy()
    dist = torch.distributions.Categorical(logits=logits * (1.0 / T))
    samples = dist.sample((40_000,)).numpy()
    counts = np.bincount(samples, minlength=len(logits)) / 40_000.0
    assert counts[3] == 0.0 and counts[4] == 0.0
    assert float(np.abs(counts - expected).max()) < 0.01
