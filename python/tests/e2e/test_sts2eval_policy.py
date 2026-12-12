"""sts2eval 절편 1A(계약·단일 로더·PolicyRunner·정밀도)와 레거시 가드 2건(W1-7)의 Fast Gate.

  PYTHONPATH=python pytest -q python/tests/e2e/test_sts2eval_policy.py

설계서: research_notes/fable_eval_bridge_refactor_design_20261207.md §4.2·§4.3·§6.1·§6.4.
- G1-a 로더 동치: load_policy의 state_dict를 ability_test.load_net·직접 키 선택과 비트 비교(합성 체크포인트 4종 + 선택적 실제 체크포인트)
- G1-b 전방 동치(CPU): PolicyRunner(fp32_strict)와 기준 경로(명시 옵션 collate_ragged + net(batch))의 최대 절대 오차 0.0
- G1-e 부정 대조: 사유 없는 계약 변경, 경로 요약 없는 지도 프레임, 중복 제거 불일치, 모드 없는 런 프레임, bf16 격자 값, 없는 가중치 변형
  (일곱 번째 "없는 dotnet"은 절편 1B의 sts2env/runtime.py 소관이라 그 테스트(G1-f)에서 다룬다)
- W1-7: collate_ragged 진입부의 런 전용 결정 검사, PolicyValueNet.forward·_encode_checked의 action_dedup 대조
선택적 실제 체크포인트: STS2_EVAL_REAL_INFER(추론용 .pt), STS2_EVAL_REAL_FULL(전체 latest.pt). 없으면 알려진 백업 경로를 쓰고, 그것도 없으면 건너뛴다.
"""
from __future__ import annotations
import os
from pathlib import Path
import pytest
import torch

from tests.support.checkpoints import (
    _ability_test,
    assert_same_state,
    direct_net,
)
from sts2eval import (load_policy)


def _real(env, default):
    p = os.environ.get(env) or default
    return Path(p) if p and Path(p).exists() else None


REAL_INFER = _real("STS2_EVAL_REAL_INFER", str(Path.home() / "sts2/experiments/fool114/backup_run3/keep/v36500_ema.pt"))
REAL_FULL = _real("STS2_EVAL_REAL_FULL", str(Path.home() / "sts2/experiments/fool114/backup_run3/latest.pt"))


@pytest.mark.e2e
@pytest.mark.skipif(REAL_INFER is None, reason="실제 추론용 체크포인트 없음(STS2_EVAL_REAL_INFER)")
def test_g1a_real_infer_file():
    ref, _ = _ability_test().load_net(str(REAL_INFER))
    assert_same_state(load_policy(REAL_INFER).net, ref)


@pytest.mark.e2e
@pytest.mark.skipif(REAL_FULL is None, reason="실제 전체 체크포인트 없음(STS2_EVAL_REAL_FULL)")
def test_g1a_real_full_checkpoint_variants():
    blob = torch.load(REAL_FULL, map_location="cpu", weights_only=False)
    for w, sel in (("ema", {**blob["state"], **blob["ema"]}), ("sf_x", blob["sf_x"]), ("state", blob["state"])):
        assert_same_state(load_policy(REAL_FULL, weights=w).net, direct_net(blob, sel))
