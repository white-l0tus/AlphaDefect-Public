"""제안 5 0단계(읽기 전용 계측: pmax + OOC 유형 분산분해 + 막별 OOC V_pub EV, config.stage0_telemetry)의 테스트.

  python -m pytest -q python/tests/integration/test_prop5_stage0.py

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

import numpy as np
import pytest
import torch


from sts2env.protocol import DecisionKind  # noqa: E402
from sts2rl import stage0 as S0  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from tests.support.batches import PREP_KW, ListSource, make_cfg, make_items, same  # noqa: E402
from tests.support.models import make_net, mixed_obs  # noqa: E402

STAGE0_KEYS = ("n_combat", "n_elig", "pmax_cov", "pmax_mean", "pmax_f90", "pmax_f95", "pmax_f98", "pmax_f99",
               "kappa_t98_k25", "kappa_t99_k25", "n_conf98", "n_non98", "v_mse_conf", "v_mse_non", "rho_v",
               "ret_var_conf", "ret_var_non", "ret_var_ratio", "rho_pi", "ooc_n", "ooc_n_multi", "kind",
               "ooc_adv_var", "kind_between_var", "kind_between_ratio", "kind_between_ratio_raw",
               "ooc_ev_act", "ooc_n_act", "ooc_ret_var_act", "ooc_ev_all")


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
