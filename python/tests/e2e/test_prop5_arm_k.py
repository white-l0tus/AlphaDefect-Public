"""제안 5 K 암(confident_keep, ipw_all 모드)의 테스트.

  python -m pytest -q python/tests/e2e/test_prop5_arm_k.py

엔진·GPU 없이 합성 궤적과 작은 실제 네트로 확인한다:
  - 설정 검증: confident_keep 은 1.0(꺼짐) 또는 1/k(k >= 2 정수), tau·mode·sampling 허용값, 범위 밖 손실과의 동시 사용 금지, 액터의 pmax 기록 조건
  - 꺼짐(1.0) 비트 동일: prep 결과(배열 전부·전역 np.random 소비), per_step 에 새 키 없음, 실제 train.main 의 로그·체크포인트가 켬-무효(ω = 1) 경로와 허용오차 이내
  - 적격 판정: OOC·forced·det·legacy·pmax 없음(NaN)은 항상 유지되고 ipw = 1.0, 적격 행만 1/keep, adv_n·ret·GAE 는 대조군과 동일(드롭은 정규화 뒤)
  - 비편향성: 포함 확률(베르누이·체계 추출) 정확성, 몬테카를로로 Σipw·x 와 Σipw·x / Σipw 가 전체 값과 1% 이내, 실제 train.main 의 손실·그래디언트 평균이 대조군과 일치
  - 미니배치 크기: 버전당 스텝 수가 대조군과 같고 DDP 세계 크기의 배수, KL 가중, DDP 2·3랭크 패리티
"""
from __future__ import annotations
import pytest
import torch

from tests.support.prop5_arm_k import (
    _main_config,
    _run_main,
)


@pytest.mark.e2e
def test_resume_control_checkpoint_with_ck_on_is_lossless(tmp_path, monkeypatch):
    """T10: 대조군이 저장한 체크포인트를 K 암 설정으로 그대로 재개한다: 누락·잉여 키 0(새 파라미터·옵티마이저 상태 없음), nan_skipped 0, 버전·total_steps 이어짐."""
    log1, blob1, _ = _run_main(tmp_path, monkeypatch, _main_config(), name="r")
    assert log1["version"] == 1 and blob1["version"] == 1
    log2, blob2, _ = _run_main(tmp_path, monkeypatch, _main_config(total_steps=100, confident_keep=0.5, confident_tau=0.98), name="r")
    assert log2["version"] == 2 and blob2["version"] == 2 and log2["nan_skipped"] == 0 and log2["ck_n_kept"] < log2["ck_n_total"]
    assert blob2["total_steps"] == blob1["total_steps"] + log2["ck_n_kept"]
    assert set(blob1) == set(blob2) and blob1["state"].keys() == blob2["state"].keys()
    for k in blob1["state"]:
        assert blob1["state"][k].shape == blob2["state"][k].shape and torch.isfinite(blob2["state"][k].float()).all(), k
    for k in ("opt", "muon", "sf_x", "fh_opt", "fh_sd"):
        if k in blob1:
            assert type(blob1[k]) is type(blob2[k]), k
