"""모든 테스트 공통 설정."""
from __future__ import annotations

import sys

import pytest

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
