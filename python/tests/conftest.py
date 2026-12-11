"""모든 테스트 공통 설정."""
from __future__ import annotations

import sys

import pytest

# PolicyValueNet 생성, set_dedup, train.main 경로가 바꾸는 프로세스 전역. 한 테스트가 남기면 같은 xdist 작업 프로세스의
# 다음 테스트가 다른 조립 방식으로 돈다(예: F6 재생이 남긴 DEDUP="all" 때문에 test_g1e_3_dedup_mismatch 가 순서에 따라 실패).
_FEATURE_GLOBALS = ("DEDUP", "ATTEND", "XMEM", "DOMAIN_CALC", "TACTICAL_CALC")


@pytest.fixture(autouse=True)
def _restore_feature_globals():
    features = sys.modules.get("sts2rl.features")
    saved = {n: getattr(features, n) for n in _FEATURE_GLOBALS} if features else None
    yield
    features = sys.modules.get("sts2rl.features")
    if features is not None:
        # 테스트 안에서 처음 임포트됐다면 모듈 기본값으로 되돌린다
        for name, value in (saved or {"DEDUP": "off", "ATTEND": False, "XMEM": False, "DOMAIN_CALC": False, "TACTICAL_CALC": False}).items():
            setattr(features, name, value)
