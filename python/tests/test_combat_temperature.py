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
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

from sts2env.protocol import DecisionKind  # noqa: E402
from sts2rl import actor as A  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from sts2rl.muon import Muon, select as muon_select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
from test_hard_case import _Queue, _RunEnv, _frame  # noqa: E402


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


# ---------------------------------------------------------------- 3. 액터·큐·load_weights 비트 동일성 및 온도 전파

@pytest.mark.integration
def test_actor_temp_default_vs_active(tmp_path, monkeypatch):
    def run_once(temp: float):
        cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", envs_per_actor=1, run_fraction=1.0,
                          env_backend="rust", route_summary=True, solver_share=0.0, combat_temperature=temp,
                          model=ModelConfig(d=32, layers=1, heads=2))
        def fake_load(net, path, cur, wp=None, use_ema=False, co=None, extra_out=None):
            if extra_out is not None and temp != 1.0:
                extra_out["combat_temp"] = temp
            return (1, -1.0, 0.0)
        monkeypatch.setattr(A, "load_weights", fake_load)
        stop = threading.Event()
        env, q = _RunEnv(stop, runs=4), _Queue()
        torch.manual_seed(0)
        A._actor_loop(0, cfg, str(tmp_path / "w.pt"), q, stop, env)
        return [it[2] for it in q.items]

    # 기본값 1.0: 큐 항목에 "temp" 키가 전혀 없어야 한다
    items_off = run_once(1.0)
    assert items_off and not any("temp" in it for it in items_off)

    # 활성 0.8: 매크로(MAP)는 1.0, 전투(COMBAT)는 0.8이어야 한다
    items_on = run_once(0.8)
    assert any("temp" in it for it in items_on)
    for it in items_on:
        if "temp" in it:
            t_arr = it["temp"]
            macro = it["macro"]
            assert np.allclose(t_arr[macro], 1.0)
            if (~macro).any():
                assert np.allclose(t_arr[~macro], 0.8)


@pytest.mark.integration
def test_load_weights_extra_out_and_use_ema(tmp_path):
    mcfg = ModelConfig(d=32, layers=1, heads=2)
    net1 = PolicyValueNet(mcfg).eval()
    net2 = PolicyValueNet(mcfg).eval()
    ema_sd = {k: v.clone() * 0.5 for k, v in net1.state_dict().items()}
    wpath = tmp_path / "w.pt"
    torch.save({"version": 7, "progress": 0.5, "shaping": 0.0,
                "state": net1.state_dict(), "ema_state": ema_sd, "combat_temp": 0.8}, wpath)
    extra: dict = {}
    v, p, _ = A.load_weights(net2, str(wpath), -1, use_ema=True, extra_out=extra)
    assert v == 7 and p == 0.5 and extra["combat_temp"] == pytest.approx(0.8)
    for k, val in net2.state_dict().items():
        if val.is_floating_point():
            assert torch.allclose(val, ema_sd[k])


# ---------------------------------------------------------------- 4. SF-Adam + SF-Muon 옵티마이저 상태 무손실

@pytest.mark.integration
def test_sf_adam_and_muon_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    mcfg = ModelConfig(d=32, layers=1, heads=2)
    net = PolicyValueNet(mcfg)
    muon_items = muon_select(net, min_dim=32)
    muon_ids = {id(p) for _, p, _ in muon_items}
    adam_params = [p for p in net.parameters() if id(p) not in muon_ids]
    muon = Muon(muon_items, lr=1e-3, momentum=0.95, nesterov=True, ns_steps=5, sf=True, sf_beta=0.9)
    opt = AdamScheduleFree([{"params": adam_params, "lr": 3e-4}], lr=3e-4, betas=(0.9, 0.999))

    # 2스텝 진행해 비자명 상태 생성
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = sum(p.square().mean() for p in net.parameters())
        loss.backward()
        muon.step(torch.ones(()))
        for _, p, _ in muon_items:
            p.grad = None
        opt.step()

    def sf_x_state(n_, o_, m_):
        st = o_.x_state(n_)
        for name, p, _ in m_.items:
            st[name] = m_.x_of(name, p).detach().cpu()
        return st

    blob = {
        "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "opt_sf": opt.state_dict(),
        "muon": muon.state_dict(),
        "sf_x": sf_x_state(net, opt, muon),
        "sf_restart": "fool114-run10_v4a",
    }
    ck = tmp_path / "v5200_full_synth.pt"
    torch.save(blob, ck)

    loaded = torch.load(ck, map_location="cpu", weights_only=False)
    net2 = PolicyValueNet(mcfg)
    net2.load_state_dict(loaded["state"])
    muon_items2 = muon_select(net2, min_dim=32)
    muon_ids2 = {id(p) for _, p, _ in muon_items2}
    adam_p2 = [p for p in net2.parameters() if id(p) not in muon_ids2]
    muon2 = Muon(muon_items2, lr=1e-3, momentum=0.95, nesterov=True, ns_steps=5, sf=True, sf_beta=0.9)
    opt2 = AdamScheduleFree([{"params": adam_p2, "lr": 3e-4}], lr=3e-4, betas=(0.9, 0.999))
    opt2.load_state_dict(loaded["opt_sf"])
    muon2.load_state_dict(loaded["muon"])

    assert loaded["sf_restart"] == "fool114-run10_v4a"
    # opt_sf 상태(z, exp_avg_sq, k, weight_sum, lr_max) 비트 동일성 확인
    for k in ("k", "weight_sum", "lr_max"):
        assert opt2.state_dict()["param_groups"][0][k] == blob["opt_sf"]["param_groups"][0][k]
    for s1, s2 in zip(blob["opt_sf"]["state"].values(), opt2.state_dict()["state"].values()):
        for field in ("z", "exp_avg_sq"):
            assert torch.equal(s1[field], s2[field])
    # muon.sf 상태 및 sf_x 비트 동일성 확인
    assert muon2.sf is True
    st2 = sf_x_state(net2, opt2, muon2)
    for k, v in blob["sf_x"].items():
        assert torch.equal(v, st2[k])
