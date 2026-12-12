"""제안 5 0단계(읽기 전용 계측: pmax + OOC 유형 분산분해 + 막별 OOC V_pub EV, config.stage0_telemetry)의 테스트.

  python -m pytest -q python/tests/test_prop5_stage0.py

엔진·GPU 없이 합성 궤적으로 확인한다:
  - 액터 policy_pmax: softmax(원 로짓).max() 와 1e-6 이내, 마스크(-inf)·단일 후보·온도·뽑힌 행동과 무관, 난수 불변
  - 계측 켬/끔에서 collect_and_prep 결과(어드밴티지·리턴·use·per_step·ragged 전부)가 비트 동일하고, 전역 np.random 소비도 같음
  - 같은 배치로 실제 네트의 PPO 한 스텝(로짓·손실·그래디언트)이 비트 동일
  - pmax 없는 구 궤적과의 호환(NaN 처리), 적격 판정(OOC·forced·det·legacy·stale 제외)
  - kappa, 확신/비확신 가치 비, OOC 유형 분산분해(256 규칙·단일 선택 제외), 막별 EV 의 해석해 대조
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env.protocol import DecisionKind  # noqa: E402
from sts2rl import actor as A  # noqa: E402
from sts2rl import stage0 as S0  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.advantage import explained_variance  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from test_async_prep import PREP_KW, ListSource, make_cfg, make_items, same, same_batch  # noqa: E402
from test_cand_attn import make_net, mixed_obs  # noqa: E402

STAGE0_KEYS = ("n_combat", "n_elig", "pmax_cov", "pmax_mean", "pmax_f90", "pmax_f95", "pmax_f98", "pmax_f99",
               "kappa_t98_k25", "kappa_t99_k25", "n_conf98", "n_non98", "v_mse_conf", "v_mse_non", "rho_v",
               "ret_var_conf", "ret_var_non", "ret_var_ratio", "rho_pi", "ooc_n", "ooc_n_multi", "kind",
               "ooc_adv_var", "kind_between_var", "kind_between_ratio", "kind_between_ratio_raw",
               "ooc_ev_act", "ooc_n_act", "ooc_ret_var_act", "ooc_ev_all")


# ---------------------------------------------------------------- 액터: policy_pmax

def _softmax_max(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z); p /= p.sum(-1, keepdims=True)
    return p.max(-1)


@pytest.mark.unit
def test_policy_pmax_matches_softmax_with_masks_and_single_candidate():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(64, 12, generator=g) * 3
    n_act = torch.randint(1, 13, (64,), generator=g)
    n_act[:4] = 1                                        # 후보 하나뿐인 행: pmax = 1
    mask = torch.arange(12)[None, :] >= n_act[:, None]
    logits = logits.masked_fill(mask, float("-inf"))     # 중복 행동 제거·패딩이 만드는 -inf 마스크
    got = A.policy_pmax(logits)
    assert got.dtype == np.float32 and got.shape == (64,)
    want = _softmax_max(logits.numpy())
    assert np.abs(got - want).max() < 1e-6
    assert np.all(got[:4] == 1.0)
    assert np.all(got >= 1.0 / n_act.numpy() - 1e-6)     # 균등 분포 이하일 수 없음
    # 극단 로짓(오버플로 위험)에서도 유한
    ext = torch.tensor([[1e4, 0.0, -1e4, float("-inf")]])
    assert A.policy_pmax(ext)[0] == 1.0


@pytest.mark.unit
def test_policy_pmax_ignores_temperature_forced_action_and_rng():
    """pmax 는 T=1 원 로짓의 함수다: 표본화 온도·뽑힌/강제 행동과 무관하고, 호출 여부가 표본화 난수열을 바꾸지 않는다."""
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(32, 9, generator=g) * 2
    inv_t = torch.where(torch.arange(32) % 2 == 0, torch.tensor(1.25), torch.tensor(1.0))     # 전투 행에만 온도(combat_temperature 0.8)
    sample_logits = logits * inv_t[:, None]
    assert not torch.equal(sample_logits, logits)

    def draw(with_pmax: bool):
        torch.manual_seed(1234)
        out = []
        for _ in range(5):
            dist = torch.distributions.Categorical(logits=sample_logits)
            acts = dist.sample()
            if with_pmax:
                pm = A.policy_pmax(logits)
                assert np.array_equal(pm, A.policy_pmax(logits))
            out.append((acts.clone(), dist.log_prob(acts).clone()))
        return out
    a, b = draw(False), draw(True)
    for (x, lx), (y, ly) in zip(a, b):
        assert torch.equal(x, y) and torch.equal(lx, ly)            # 표본·logp 비트 동일
    pm = A.policy_pmax(logits)
    assert np.abs(pm - _softmax_max(logits.numpy())).max() < 1e-6    # 온도 적용 전 로짓 기준
    tempered = _softmax_max(sample_logits.numpy())
    assert np.abs(pm - tempered).max() > 1e-4                        # 온도 로짓을 썼다면 달라졌을 것
    # 강제 탐색이 acts 를 덮어써도(여기서는 아무 행동으로 교체) pmax 는 같다
    acts = torch.zeros(32, dtype=torch.long)
    assert np.array_equal(A.policy_pmax(logits), pm) and acts.sum() == 0


@pytest.mark.unit
def test_trajectory_slot_and_config_default_off():
    t = A.Trajectory(A.MODE_COMBAT, 0, {})
    assert t.pmax == [] and "pmax" in A.Trajectory.__slots__
    assert TrainConfig().stage0_telemetry is False
    assert TrainConfig.from_args(["--stage0-telemetry", "True"]).stage0_telemetry is True
    assert TrainConfig.from_args(["--stage0-telemetry", "False"]).stage0_telemetry is False
    assert "stage0_telemetry" in TrainConfig().to_dict()


# ---------------------------------------------------------------- prep: 비트 동일성

def _with_pmax(items, seed=7, frac_with=0.7):
    """일부 궤적에만 pmax 를 붙인다(나머지는 구 액터·지연 OOC 조각처럼 키 없음)."""
    rng = np.random.default_rng(seed)
    for _, _, it in items:
        if rng.random() < frac_with:
            p = rng.beta(0.4, 0.15, it["len"]).astype(np.float32)       # 1 근처에 몰린 분포
            it["pmax"] = np.clip(p, 0.02, 1.0)
    return items


def _prep(cfg, n_batches=2, seed=3, **kw):
    items = _with_pmax(make_items(seed, version=10, n_groups=60, n_combat=120))
    st, src = T.PrepState(), ListSource(items)
    return [T.collect_and_prep(st, src, 10 + i, cfg, **{**PREP_KW, **kw}) for i in range(n_batches)]


@pytest.mark.integration
@pytest.mark.parametrize("kw", [dict(), dict(combat_value_frac=0.5), dict(macro_cross_segment=False, run_group=1), dict(combat_only_pi=True)])
def test_prep_bit_identical_with_telemetry_on_off(kw):
    np.random.seed(99)
    off = _prep(make_cfg(stage0_telemetry=False, **kw))
    rng_off = np.random.get_state()[1].copy(), np.random.get_state()[2]
    np.random.seed(99)
    on = _prep(make_cfg(stage0_telemetry=True, **kw))
    rng_on = np.random.get_state()[1].copy(), np.random.get_state()[2]
    assert np.array_equal(rng_off[0], rng_on[0]) and rng_off[1] == rng_on[1]       # 전역 np.random 소비량 동일
    assert len(off) == len(on) == 2
    for a, b in zip(off, on):
        assert a.stage0 is None and isinstance(b.stage0, dict)
        for k in T.PreparedBatch.__dataclass_fields__:
            if k not in ("t_collect", "t_prep", "stage0"):
                same(getattr(a, k), getattr(b, k), k)
        assert a.adv_n.dtype == b.adv_n.dtype and np.array_equal(a.adv_n, b.adv_n)
        assert np.array_equal(a.ret, b.ret) and np.array_equal(a.use, b.use)
        assert set(a.per_step) == set(b.per_step) and "pmax" not in b.per_step      # 학습 배치 딕셔너리에 새 키 없음


@pytest.mark.integration
def test_stage0_dict_is_json_ready_and_has_all_keys():
    B = _prep(make_cfg(stage0_telemetry=True), n_batches=1)[0]
    assert tuple(B.stage0) == STAGE0_KEYS
    s = json.loads(json.dumps(B.stage0))             # rec["stage0"] 로 log.jsonl 에 그대로 직렬화됨
    assert s["n_elig"] > 0 and 0.0 < s["pmax_cov"] < 1.0
    assert s["pmax_f90"] >= s["pmax_f95"] >= s["pmax_f98"] >= s["pmax_f99"]
    assert 0.25 <= s["kappa_t98_k25"] <= s["kappa_t99_k25"] <= 1.0    # τ가 높을수록 확신 행이 적어 유지 비율이 크다
    assert len(s["ooc_ev_act"]) == len(s["ooc_n_act"]) == 3
    assert set(s["kind"]) <= {d.name for d in DecisionKind}


@pytest.mark.integration
def test_stage0_survives_shared_memory_round_trip():
    from sts2rl.prep_worker import pack_batch, unpack_batch
    B = _prep(make_cfg(stage0_telemetry=True), n_batches=1)[0]
    meta, h = pack_batch(B, f"sts2prep_test_prop5_stage0_{os.getpid()}")
    try:
        U = unpack_batch(meta)
        same(B.stage0, U.stage0, "stage0")
        U.release()
    finally:
        if h is not None:
            h.close()
            try:
                h.unlink()
            except FileNotFoundError:
                pass


@pytest.mark.integration
def test_legacy_trajectories_without_pmax():
    """pmax 키가 없는 궤적만 오면(구 액터): 학습은 그대로이고 계측의 pmax 항목만 None, OOC 항목은 계산된다."""
    items = make_items(3, version=10, n_groups=40, n_combat=80)
    st, src = T.PrepState(), ListSource(items)
    B = T.collect_and_prep(st, src, 10, make_cfg(stage0_telemetry=True), **PREP_KW)
    s = B.stage0
    assert s["n_elig"] == 0 and s["pmax_cov"] == 0.0 and s["pmax_f98"] is None and s["rho_v"] is None
    assert s["kappa_t98_k25"] == 1.0                      # 확신 행이 없으면 유지 비율 1
    assert s["ooc_n"] > 0 and s["kind_between_ratio"] is not None and any(e is not None for e in s["ooc_ev_act"])
    # 길이가 안 맞는 pmax 도 없는 것으로 취급
    t = {"len": 5, "pmax": np.zeros(3, np.float32)}
    assert np.isnan(S0.concat_pmax([t])).all() and len(S0.concat_pmax([t])) == 5


# ---------------------------------------------------------------- 같은 배치로 실제 네트의 PPO 한 스텝

def _real_items(n_traj=4):
    """mixed_obs 의 실제 프레임으로 만든 궤적(네트가 소비할 수 있음). 액터 역할의 한 번 전방으로 동작·logp·가치를 정한다."""
    obs, modes = mixed_obs()
    net = make_net(d=32, public_value_head=True).eval()
    with torch.no_grad():
        logits, values, _ = net.forward_phi(collate_ragged(Ragged.from_obs(obs, np.asarray(modes))).to("cpu"))
    lsm = torch.log_softmax(logits.float(), -1)
    acts = logits.argmax(-1).numpy().astype(np.int64)
    logp = lsm[np.arange(len(obs)), acts].numpy().astype(np.float32)
    pmax = lsm.exp().max(-1).values.numpy().astype(np.float32)
    macro = np.array([False, True, False, True, False, True])
    rng = np.random.default_rng(0)
    items = []
    for j in range(n_traj):
        n = len(obs)
        items.append(("traj", 0, {
            "mode": T.MODE_RUN, "ragged": Ragged.from_obs(obs, np.full(n, T.MODE_RUN)), "macro": macro.copy(), "len": n,
            "vers": np.full(n, 10, np.int64), "actions": acts.copy(), "logp": logp.copy(), "values": values.float().numpy().copy(),
            "rewards": rng.normal(0, 0.3, n).astype(np.float32), "forced": np.zeros(n, bool), "anc": np.zeros(n, bool),
            "boot": 0.0, "win": False, "floor": 3, "start_act": 0, "choices": {}, "v_send": np.int64(10), "t_send": 0.0,
            "pmax": pmax.copy()}))
    return net, items


def _ppo_step(net, B):
    """train.py 의 정책·가치 손실(클립 서로게이트, ΣW 정규화, MSE)과 같은 식을 B.use 행으로 한 번 계산하고 역전파한다."""
    net.zero_grad(set_to_none=True)
    idx = B.use
    batch = collate_ragged(B.data.select(idx)).to("cpu")
    logits, values, _ = net.forward_phi(batch)
    lsm = torch.log_softmax(logits.float(), -1)
    a = torch.from_numpy(B.per_step["ppo_a"][idx]); olp = torch.from_numpy(B.per_step["ppo_olp"][idx])
    A_ = torch.from_numpy(B.per_step["ppo_adv"][idx]); W = torch.from_numpy(B.per_step["ppo_w"][idx])
    ratio = (lsm[torch.arange(len(idx)), a] - olp).exp()
    l_pi = -(W * torch.min(ratio * A_, ratio.clamp(0.8, 1.2) * A_)).sum() / W.sum().clamp_min(1e-8)
    l_v = torch.nn.functional.mse_loss(values.float().squeeze(-1) if values.dim() > 1 else values.float(), torch.from_numpy(B.per_step["ppo_ret"][idx]))
    loss = l_pi + 0.5 * l_v
    loss.backward()
    return logits.detach().clone(), loss.detach().clone(), {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}


@pytest.mark.integration
def test_real_net_ppo_step_bit_identical_with_telemetry_on_off():
    net, items_a = _real_items()
    _, items_b = _real_items()
    cfg_kw = dict(batch_steps=20, macro_cross_segment=False, run_group=1, luck_cv_apply=False)
    Ba = T.collect_and_prep(T.PrepState(), ListSource(items_a), 10, make_cfg(stage0_telemetry=False, **cfg_kw), **{**PREP_KW, "want_fh": False, "want_co": False, "want_wp": False})
    Bb = T.collect_and_prep(T.PrepState(), ListSource(items_b), 10, make_cfg(stage0_telemetry=True, **cfg_kw), **{**PREP_KW, "want_fh": False, "want_co": False, "want_wp": False})
    assert Ba.stage0 is None and Bb.stage0 is not None and Bb.stage0["n_elig"] > 0
    assert len(Ba.use) > 0 and np.array_equal(Ba.use, Bb.use)
    assert np.array_equal(Ba.adv_n, Bb.adv_n) and np.array_equal(Ba.ret, Bb.ret)
    net.train()
    la, ca, ga = _ppo_step(net, Ba)
    lb, cb, gb = _ppo_step(net, Bb)
    assert torch.equal(la, lb) and torch.equal(ca, cb)
    assert ga.keys() == gb.keys() and len(ga) > 0
    for k in ga:
        assert torch.equal(ga[k], gb[k]), k


# ---------------------------------------------------------------- 통계의 해석해 대조

def _masks(n, **over):
    base = dict(fresh=np.ones(n, bool), macro=np.zeros(n, bool), forced=np.zeros(n, bool), det=np.zeros(n, bool), legacy=np.zeros(n, bool))
    base.update(over)
    return base


@pytest.mark.unit
def test_pmax_stats_exact_eligibility_and_kappa():
    #            0     1     2     3     4     5     6     7     8     9    10    11
    pmax = np.array([1.0, 0.995, 0.985, 0.97, 0.96, 0.5, 0.999, 0.999, 0.999, 0.999, np.nan, 0.999], np.float32)
    n = len(pmax)
    m = _masks(n)
    m["macro"][6] = True          # OOC 는 면제(적격 아님)
    m["forced"][7] = True         # 강제 탐색
    m["det"][8] = True            # 탐색·그리디 결정 행
    m["legacy"][9] = True
    m["fresh"][11] = False        # 오래된 행
    use = np.arange(n)[m["fresh"]]                      # 0..10
    s = S0.pmax_stats(pmax, m["fresh"], m["macro"], m["forced"], m["det"], m["legacy"], use)
    # 적격: 0..5 (pmax 가 NaN 인 10 번, 마스크된 6–9 번과 stale 11 번 제외) → 6 행
    assert s["n_elig"] == 6 and s["n_combat"] == 10     # fresh & ~macro = 0–5, 7–10 → 10
    assert s["pmax_cov"] == pytest.approx(6 / 7, abs=1e-4)      # base = fresh&~macro&~forced&~det&~legacy = 0–5 + 10
    assert s["pmax_f90"] == pytest.approx(5 / 6, abs=1e-4)      # 1.0 .995 .985 .97 .96 이상, 0.5 제외
    assert s["pmax_f95"] == pytest.approx(5 / 6, abs=1e-4)
    assert s["pmax_f98"] == pytest.approx(3 / 6, abs=1e-4)
    assert s["pmax_f99"] == pytest.approx(2 / 6, abs=1e-4)
    # κ = 1 − (확신 입훈 행 수 / 입훈 행 수)·(1 − keep): τ=0.98 → 3 행, τ=0.99 → 2 행, use = 11 행
    assert s["kappa_t98_k25"] == pytest.approx(1 - 3 / 11 * 0.75, abs=1e-4)
    assert s["kappa_t99_k25"] == pytest.approx(1 - 2 / 11 * 0.75, abs=1e-4)


@pytest.mark.unit
def test_value_ratio_stats_exact():
    n = 6
    pmax = np.array([0.99, 0.995, 1.0, 0.4, 0.5, 0.6], np.float32)           # 확신 3, 비확신 3
    ret = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], np.float32)
    values = np.array([0.9, 0.2, 1.0, 0.0, 0.0, 1.0], np.float32)             # 잔차: .1 .2 0 / 0 1 1
    w = np.ones(n, np.float32); adv_n = np.array([1, 1, 1, 2, 2, 2], np.float32)
    old_logp = np.log(np.array([0.9, 0.9, 1.0, 0.5, 0.5, 0.5])).astype(np.float32)
    m = _masks(n)
    s = S0.value_ratio_stats(pmax, m["fresh"], m["macro"], m["forced"], m["det"], m["legacy"], values, ret, w, adv_n, old_logp)
    assert (s["n_conf98"], s["n_non98"]) == (3, 3)
    assert s["v_mse_conf"] == pytest.approx((0.01 + 0.04 + 0) / 3, abs=1e-4)
    assert s["v_mse_non"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["rho_v"] == pytest.approx(((0.05 / 3) / (2 / 3)), abs=1e-3)
    assert s["ret_var_conf"] == pytest.approx(np.var([1, 0, 1]), abs=1e-4) and s["ret_var_ratio"] == pytest.approx(1.0, abs=1e-3)
    pi_c = np.mean([(1 * 1 * 0.1) ** 2] * 2 + [0.0]); pi_n = np.mean([(2 * 0.5) ** 2] * 3)
    assert s["rho_pi"] == pytest.approx(pi_c / pi_n, abs=1e-3)


@pytest.mark.unit
def test_kind_variance_decomposition_exact():
    rng = np.random.default_rng(5)
    names = [DecisionKind.CARD_REWARD, DecisionKind.MAP, DecisionKind.REST_SITE]
    ns = [400, 300, 100]                  # REST_SITE 는 256 미만 → 게이트 값에서 제외, raw 값에는 포함
    mus = [1.0, -0.5, 4.0]
    dec = np.concatenate([np.full(n, int(k)) for n, k in zip(ns, names)] + [np.full(50, int(DecisionKind.MAP))]).astype(np.int64)
    adv = np.concatenate([rng.normal(mu, 1.0, n) for n, mu in zip(ns, mus)] + [rng.normal(10.0, 1.0, 50)]).astype(np.float32)
    n = len(adv)
    multi = np.ones(n, bool); multi[-50:] = False          # 단일 선택 행(평균 10)은 분산분해에서 제외돼야 함
    m = _masks(n, macro=np.ones(n, bool))
    m["legacy"][:5] = True                                  # legacy 는 제외
    s = S0.kind_variance_stats(adv, m["fresh"], m["macro"], m["legacy"], multi, dec)
    sel = ~m["legacy"] & multi
    a = adv[sel].astype(np.float64); k = dec[sel]
    tot = a.var()
    between = lambda use_kinds: sum((k == d).sum() * (a[k == d].mean() - a.mean()) ** 2 for d in use_kinds) / len(a)
    gated = between([int(names[0]), int(names[1])])         # 다선택 행 ≥ 256 인 유형만
    raw = between([int(x) for x in names])
    assert s["ooc_n_multi"] == int(sel.sum()) and s["ooc_n"] == n - 5
    assert s["ooc_adv_var"] == pytest.approx(tot, abs=1e-3)
    assert s["kind_between_ratio"] == pytest.approx(gated / tot, abs=1e-3)
    assert s["kind_between_ratio_raw"] == pytest.approx(raw / tot, abs=1e-3)
    assert s["kind_between_ratio_raw"] > s["kind_between_ratio"] > 0.05
    assert s["kind"]["MAP"][:2] == [300, 50]                 # [다선택, 단일 선택]
    assert s["kind"]["CARD_REWARD"][2] == pytest.approx(1.0, abs=0.2)
    # 유형이 모두 같은 분포이면 between 비율은 ≈ 0
    flat = rng.normal(0, 1, 1200).astype(np.float32); dec2 = np.repeat([int(x) for x in names], [400, 400, 400]).astype(np.int64)
    m2 = _masks(1200, macro=np.ones(1200, bool))
    s2 = S0.kind_variance_stats(flat, m2["fresh"], m2["macro"], m2["legacy"], np.ones(1200, bool), dec2)
    assert s2["kind_between_ratio"] < 0.01
    # 다선택 OOC 가 하나뿐이면 None
    s3 = S0.kind_variance_stats(adv[:3], m["fresh"][:3], m["macro"][:3], np.zeros(3, bool), np.array([True, False, False]), dec[:3])
    assert s3["kind_between_ratio"] is None


@pytest.mark.unit
def test_per_act_ev_exact():
    rng = np.random.default_rng(2)
    n = 900
    act = np.repeat([0, 1, 2], 300).astype(np.int32)
    ret = rng.normal(0, 1, n).astype(np.float32)
    values = ret + rng.normal(0, np.where(act == 0, 3.0, 0.2)).astype(np.float32)        # 1막만 크리틱이 나쁨
    m = _masks(n, macro=np.ones(n, bool))
    m["fresh"][:10] = False
    s = S0.act_ev_stats(values, ret, m["fresh"], m["macro"], m["legacy"], act)
    for k in range(3):
        sel = m["fresh"] & (act == k)
        assert s["ooc_ev_act"][k] == explained_variance(values[sel].astype(np.float64), ret[sel].astype(np.float64))
        assert s["ooc_n_act"][k] == int(sel.sum())
    assert s["ooc_ev_act"][0] < 0.0 and s["ooc_ev_act"][1] > 0.9 and s["ooc_ev_act"][2] > 0.9
    # 막 번호가 범위를 벗어나면 0..2 로 자른다(intake_stats 와 같은 규칙)
    s2 = S0.act_ev_stats(values, ret, m["fresh"], m["macro"], m["legacy"], act + 5)
    assert s2["ooc_n_act"] == [0, 0, int(m["fresh"].sum())]
    # 전투 행은 OOC EV 에 들어가지 않는다
    m3 = _masks(n)
    assert S0.act_ev_stats(values, ret, m3["fresh"], m3["macro"], m3["legacy"], act)["ooc_n_act"] == [0, 0, 0]
