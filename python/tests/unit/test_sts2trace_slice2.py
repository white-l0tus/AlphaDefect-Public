"""트레이스 설계서 Slice 2 묶음 E·F: `sts2eval` 이중 기록(G2-2), 기본 꺼짐(G2-1), 은행 뷰와 닫힘 실패 가드(G2-4).

실제 엔진 시험은 `STS2_RUST_BIN`(fool-envd)이 있을 때만 돈다. `STS2_REPLAY_BIN`(sts2-replay)까지 있으면 쓰기 시점 요약을
엔진 재생 요약과 필드별로 대조한다(T-9).
"""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

from tests.support.sts2trace_slice2 import (
    _raw,
    frame,
)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

import hard_case_scout as SCOUT  # noqa: E402
from sts2env.protocol import (DecisionKind as D)
from sts2eval.spec import SpecError, parse_spec  # noqa: E402


@pytest.mark.unit
@pytest.mark.parametrize("kw", [{"trace": "all"}, {"trace": "off", "trace_out": "t"}, {"backend": "rust-eval", "trace": "full"}])
def test_spec_rejects_bad_trace(kw):
    with pytest.raises(SpecError):
        parse_spec(_raw(**kw))


@pytest.mark.unit
def test_scout_defaults_trace_off():
    assert SCOUT.parse_args(["--ckpt", "c", "--out", "o"]).trace_out == ""
    assert "trace" not in SCOUT.RunRecord("HC1", 6, 30).finish(frame(D.GAME_OVER, floor=9, done=True), 3)
