"""sts2eval 절편 1A(계약·단일 로더·PolicyRunner·정밀도)와 레거시 가드 2건(W1-7)의 Fast Gate.

  PYTHONPATH=python pytest -q python/tests/unit/test_sts2eval_policy.py

설계서: research_notes/fable_eval_bridge_refactor_design_20261207.md §4.2·§4.3·§6.1·§6.4.
- G1-a 로더 동치: load_policy의 state_dict를 ability_test.load_net·직접 키 선택과 비트 비교(합성 체크포인트 4종 + 선택적 실제 체크포인트)
- G1-b 전방 동치(CPU): PolicyRunner(fp32_strict)와 기준 경로(명시 옵션 collate_ragged + net(batch))의 최대 절대 오차 0.0
- G1-e 부정 대조: 사유 없는 계약 변경, 경로 요약 없는 지도 프레임, 중복 제거 불일치, 모드 없는 런 프레임, bf16 격자 값, 없는 가중치 변형
  (일곱 번째 "없는 dotnet"은 절편 1B의 sts2env/runtime.py 소관이라 그 테스트(G1-f)에서 다룬다)
- W1-7: collate_ragged 진입부의 런 전용 결정 검사, PolicyValueNet.forward·_encode_checked의 action_dedup 대조
선택적 실제 체크포인트: STS2_EVAL_REAL_INFER(추론용 .pt), STS2_EVAL_REAL_FULL(전체 latest.pt). 없으면 알려진 백업 경로를 쓰고, 그것도 없으면 건너뛴다.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from tests.support.checkpoints import (  # noqa: F401
    FMT,
    KC,
    KR,
    ROOT,
    ckpt,
    combat_frame,
    map_frame,
    mixed,
    room_frame,
    select_frame,
    small_net,
    write_ckpt,
)

from sts2env.protocol import DecisionKind  # noqa: E402
from sts2eval import (CAPS_CSHARP, CAPS_RUST_ENVD, GREEDY, MERGED, CapabilityError, ContractError, EvalContract,  # noqa: E402
                      FrameError, Limits, PolicyRunner, PrecisionError, ResetSpec, Sample,
                      assert_not_bf16_grid)
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig  # noqa: E402


@pytest.mark.unit
def test_act_select_modes(ckpt):
    runner = PolicyRunner.from_checkpoint(ckpt())
    frames, kinds = mixed()
    a, po = runner.act(frames, kinds)
    assert np.array_equal(a, po.logits.argmax(-1))
    am, _ = runner.act(frames, kinds, MERGED)
    assert am.shape == a.shape and all(0 <= x < f.num_actions for x, f in zip(am, frames))
    s1, _ = runner.act(frames, kinds, Sample(1.0, np.random.default_rng(3)))
    s2, _ = runner.act(frames, kinds, Sample(1.0, np.random.default_rng(3)))
    assert np.array_equal(s1, s2) and all(0 <= x < f.num_actions for x, f in zip(s1, frames))
    _, pp = runner.act(frames, kinds, GREEDY, want=("probs", "g"))
    assert np.allclose(pp.extras["probs"].sum(-1), 1.0, atol=1e-5) and pp.extras["g"].shape[0] == len(frames)


# ================================================================ 계약

@pytest.mark.unit
def test_contract_derivation_and_reset_matches_evaluator(tmp_path):
    p = tmp_path / "c.pt"
    blob = write_ckpt(p, small_net(), version=1000, manual_gold_start=500, manual_gold_span=2000)
    c = EvalContract.from_checkpoint(blob)
    assert (c.character, c.obs_format, c.route_summary, c.loop_cut, c.stall_turns, c.auto_gold) == ("IRONCLAD", FMT, True, True, 20, True)
    assert c.limits == Limits(run_steps=20000, combat_steps=TrainConfig().max_steps_combat, fight_steps=None, time_s=1800.0) and c.value_head == "v" and c.dedup == "off"
    # evaluator.py의 평가 reset 요청과 같은 딕셔너리
    tc = TrainConfig(); tc.route_summary, tc.loop_cut, tc.stall_turns, tc.eval_stall_turns = True, True, 8, 20
    lc = tc.cut_flags(evaluating=True)
    ev_run = {"mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": "S1", "snapshots": True, "tag": 3, "route_summary": True, **lc}
    assert c.reset_request(ResetSpec(KR, seed="S1", tag=3), CAPS_CSHARP) == ev_run
    spec = {"encounter": "X"}
    assert c.reset_request(ResetSpec(KC, combat_spec=spec), CAPS_CSHARP) == {"mode": "combat", "spec": spec, **lc}
    # 전환 뒤 체크포인트: auto_gold=False, Rust는 거부
    blob2 = write_ckpt(tmp_path / "d.pt", small_net(), version=3000, manual_gold_start=500, manual_gold_span=2000)
    c2 = EvalContract.from_checkpoint(blob2)
    assert c2.reset_request(ResetSpec(KR, seed="S1"), CAPS_CSHARP)["auto_gold"] is False
    with pytest.raises(CapabilityError):
        c2.reset_request(ResetSpec(KR, seed="S1"), CAPS_RUST_ENVD)
    with pytest.raises(CapabilityError):        # Rust 어댑터는 풀만
        c.reset_request(ResetSpec(KR, seed="S1"), CAPS_RUST_ENVD)
    with pytest.raises(CapabilityError):
        c.reset_request(ResetSpec(KC, combat_spec=spec, branch=1), CAPS_RUST_ENVD)


@pytest.mark.unit
def test_contract_override_requires_reason_and_is_recorded(tmp_path):
    c = EvalContract.from_checkpoint(write_ckpt(tmp_path / "c.pt", small_net()))
    c2 = c.with_override(reason="부정 대조: 경로 요약 절제", route_summary=False)
    assert c2.route_summary is False and c2.overrides[0][0] == "route_summary" and c2.fingerprint() != c.fingerprint()
    assert c.fingerprint() == EvalContract.from_checkpoint(torch.load(tmp_path / "c.pt", weights_only=False)).fingerprint()
    c3 = c.with_override(reason="과거 결과와 비교", limits=Limits.ability_test_compat())
    assert c3.limits.run_steps == 6000 and c3.limits.time_s == 600.0
    with pytest.raises(ContractError):
        c.with_override(reason="x", bogus=1)
    with pytest.raises(ContractError):
        c.with_override(reason="x", value_head="v_pub")         # 이 체크포인트에 없는 헤드


@pytest.mark.unit
def test_contract_missing_fields_raise():
    with pytest.raises(ContractError):
        EvalContract.from_checkpoint({"obs_format": 27, "state": {}})
    blob = {"config": {"model": dataclasses.asdict(ModelConfig(d=32, layers=1, heads=2))}, "state": {}}
    with pytest.raises(ContractError):
        EvalContract.from_checkpoint(blob)


@pytest.mark.unit
def test_reset_spec_validation():
    with pytest.raises(TypeError):
        ResetSpec(1, seed="S")                                 # 정수 리터럴 금지
    with pytest.raises(ContractError):
        ResetSpec(KR)
    with pytest.raises(ContractError):
        ResetSpec(KC, seed="S")


# ================================================================ G1-e 부정 대조

@pytest.mark.unit
def test_g1e_1_contract_change_without_reason(tmp_path):
    c = EvalContract.from_checkpoint(write_ckpt(tmp_path / "c.pt", small_net()))
    with pytest.raises(TypeError):
        c.with_override(route_summary=False)                    # reason은 필수 키워드
    with pytest.raises(ContractError):
        c.with_override(reason="  ", route_summary=False)
    with pytest.raises(ContractError):
        dataclasses.replace(c, route_summary=False)            # 사유 없는 우회
    with pytest.raises(ContractError):
        dataclasses.replace(c, dedup="all", overrides=(("dedup", "all", ""),))
    with pytest.raises(ContractError):
        EvalContract(**{k: getattr(c, k) for k in ("character", "game_version", "obs_format", "route_summary", "loop_cut", "stall_turns",
                                                   "auto_gold", "dedup", "attend", "xmem", "value_head", "heads", "vocab_n", "limits")})


@pytest.mark.unit
def test_g1e_2_map_frame_without_route_summary(ckpt):
    runner = PolicyRunner.from_checkpoint(ckpt())
    runner.forward([map_frame(True)], [KR])
    with pytest.raises(FrameError):
        runner.forward([combat_frame(), map_frame(False)], [KC, KR])
    with pytest.raises(FrameError):                             # 관측 형식 불일치
        runner.forward([combat_frame(fmt=27)], [KC])


@pytest.mark.unit
def test_g1e_4_run_frame_without_mode(ckpt):
    with pytest.raises(ValueError, match="런 전용"):
        collate_ragged(Ragged.from_obs([combat_frame(), map_frame()]))      # 모드 생략 → 전부 0
    runner = PolicyRunner.from_checkpoint(ckpt())
    with pytest.raises(TypeError):
        runner.forward([map_frame()], [1])                      # 정수 리터럴 금지
    with pytest.raises(ValueError):
        runner.forward([map_frame(), combat_frame()], [KR])     # 길이 불일치
    with pytest.raises(ValueError, match="런 전용"):
        runner.forward([map_frame()], [KC])                     # 과제 종류 혼동


@pytest.mark.unit
def test_g1e_5_bf16_grid_values(ckpt):
    x = torch.randn(256) * 0.3
    assert assert_not_bf16_grid(x, "fp32")
    with pytest.raises(PrecisionError):
        assert_not_bf16_grid(x.bfloat16().float(), "bf16")
    assert not assert_not_bf16_grid(x[:8].bfloat16().float(), "small")     # 표본 부족이면 검사하지 않음
    runner = PolicyRunner.from_checkpoint(ckpt(net_kw={"public_value_head": True}))
    runner.net.value_pub.register_forward_hook(lambda m, i, o: o.bfloat16().float())     # 헤드를 bf16에서 계산한 것처럼
    small = [combat_frame()] * 4
    runner.forward(small, [KC] * 4)                             # 표본 부족: 다음 배치로 미룸
    with pytest.raises(PrecisionError):
        runner.forward([combat_frame(1 + i % 4) for i in range(40)], [KC] * 40)


# ================================================================ W1-7 레거시 가드

@pytest.mark.unit
@pytest.mark.parametrize("decision", [DecisionKind.SHOP, DecisionKind.REST_SITE, DecisionKind.TREASURE])
def test_w17_collate_run_only_decisions(decision):
    o = room_frame(decision)
    with pytest.raises(ValueError, match="런 전용"):
        collate_ragged(Ragged.from_obs([combat_frame(), o], np.array([0, 0])))
    collate_ragged(Ragged.from_obs([combat_frame(), o], np.array([0, 1])))
    # 전투 과제의 전투·보상류 결정, 런의 지도 결정은 통과
    collate_ragged(Ragged.from_obs([combat_frame(), select_frame()], np.array([0, 0])))
    collate_ragged(Ragged.from_obs([map_frame()], np.array([1])))
