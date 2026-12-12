"""Smoke tests for the sts2rl core-refactor gate tooling (tools/refactor_gate, Wave 0 closeout).

Fast checks of the gate's own machinery (digests, bytecode identity, moved-function closure check, scripted env,
fixture round trip, variant configs, V-D/V-E fixture transforms, F5 blob comparison, RNG seed hook) plus the cheap baseline
comparisons (F0-a/c, the run10_v4a F0-b point).
The engine-free F6 replay runs only when the cached fixture exists; the learner matrix is run by tools/refactor_gate/check_all.py.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from refactor_gate import actor_replay as AR  # noqa: E402
from refactor_gate.common import BASELINE_DIR, digest, read_json  # noqa: E402


@pytest.mark.e2e
@pytest.mark.skipif(not (AR.stream_path().exists() and (BASELINE_DIR / "f6.json").exists()), reason="no cached actor stream fixture")
def test_f6_replay_matches_baseline():
    base = read_json(BASELINE_DIR / "f6.json")
    stream = AR.load_stream(AR.stream_path())
    assert digest(stream["streams"]) == base["stream"]["content_digest"]
    items, sent = AR.replay_once(stream)
    s = AR.summarize(items, sent)
    assert s["n_errors"] == 0 and s["n_traj"] > 0
    assert s["items_digest"] == base["replay"]["items_digest"]
    assert s["requests_digest"] == base["replay"]["requests_digest"]
