"""모든 테스트 공통 설정."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_TESTS = Path(__file__).resolve().parent
_TIERS = {"unit", "integration", "e2e"}


def pytest_collection_modifyitems(items):
    """새 테스트의 경로와 마커가 어긋나면 부분 실행 전에 알린다."""
    for item in items:
        if not item.path.is_relative_to(_TESTS):
            continue
        tier = item.path.relative_to(_TESTS).parts[0]
        marks = [m.name for m in item.iter_markers() if m.name in _TIERS]
        if marks != [tier]:
            raise pytest.UsageError(f"{item.nodeid} 경로와 일치하는 계층 마커가 하나 필요합니다. 현재 마커 {marks}")


# PolicyValueNet 생성, set_dedup, train.main 경로가 바꾸는 프로세스 전역. 한 테스트가 남기면 같은 xdist 작업 프로세스의
# 다음 테스트가 다른 조립 방식으로 돈다(예: F6 재생이 남긴 DEDUP="all" 때문에 test_g1e_3_dedup_mismatch 가 순서에 따라 실패).
_FEATURE_GLOBALS = ("DEDUP", "ATTEND", "XMEM", "DOMAIN_CALC", "TACTICAL_CALC")


_DEFAULTS = {"DEDUP": "off", "ATTEND": False, "XMEM": False, "DOMAIN_CALC": False, "TACTICAL_CALC": False}


def _restore_around():
    features = sys.modules.get("sts2rl.features")
    saved = {n: getattr(features, n) for n in _FEATURE_GLOBALS} if features else dict(_DEFAULTS)    # 안에서 처음 임포트되면 기본값
    yield
    features = sys.modules.get("sts2rl.features")
    if features is not None:
        for name, value in saved.items():
            setattr(features, name, value)


# 범위가 둘인 까닭: 모듈 범위 픽스처(예: test_tactical_calc.real_resume)가 바꾼 값은 함수 단위 저장 시점보다 먼저 생긴다.
# autouse 픽스처는 같은 범위의 다른 픽스처보다 먼저 만들어지므로 모듈 쪽이 그 값까지 되돌린다.
@pytest.fixture(scope="module", autouse=True)
def _restore_feature_globals_per_module():
    yield from _restore_around()


@pytest.fixture(autouse=True)
def _restore_feature_globals():
    yield from _restore_around()


@pytest.fixture(autouse=True)
def _restore_cpu_state():
    """같은 워커의 다음 테스트에 스레드 설정과 전역 난수 상태를 넘기지 않는다."""
    threads = torch.get_num_threads()
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state()
    yield
    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
    random.setstate(python_rng)
    np.random.set_state(numpy_rng)
    torch.set_rng_state(torch_rng)
