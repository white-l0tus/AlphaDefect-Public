"""sts2rl.exit_teacher / exit_stats 순수 함수(설계 design_exit_gate0_v2_20261209.md 7.2절 항목 1–6, 9, 10).

  PYTHONPATH=python pytest -q python/tests/integration/test_exit_teacher.py
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from sts2rl import exit_teacher as et

from tests.support.exit_teacher import synth


@pytest.mark.integration
def test_calibrator_serialization_roundtrip_and_hash_guard(tmp_path):
    rng = np.random.default_rng(2)
    cal = et.PwinCalibrator.fit({b: synth(rng, 500, 0.7, -0.3) for b in et.BUCKETS}, synth(rng, 500, 1.0, 0.0), "abc123")
    path = tmp_path / "calibrator.json"
    cal.save(path)
    back = et.PwinCalibrator.load(path, "abc123")
    assert back.to_dict() == cal.to_dict() and back.sha() == cal.sha()
    json.loads(path.read_text())
    with pytest.raises(et.CalibratorError, match="다른 체크포인트"):
        et.PwinCalibrator.load(path, "def456")                                      # 체크포인트 해시 불일치 시 거부
    d = cal.to_dict()
    d["version"] = 99
    with pytest.raises(et.CalibratorError, match="버전"):
        et.PwinCalibrator.from_dict(d)
    ident = et.PwinCalibrator.identity()
    assert ident.p_win("act2", 0.0) == pytest.approx(0.5) and ident.p_win("act2", 2.0) == pytest.approx(float(et.sigmoid(2.0)))
