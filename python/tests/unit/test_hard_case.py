"""어려운 사례 재시작: 설정, 은행(sts2rl/hard_case.py), 수집 프로세스 배선, scout(tools/hard_case_scout.py).

hard_case_frac = 0이면 reset 요청·큐 항목·학습 기록에 새 키가 하나도 없어야 한다(비트 동일성은 Fast Gate F6이 본다).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

from tests.support.collector import (
    _record,
    _run_actor,
)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))        # spawn 워커가 scout 모듈을 이름으로 가져온다

import hard_case_scout as SCOUT  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.prep_worker import slim_summary  # noqa: E402


# ---------------------------------------------------------------- 설정

@pytest.mark.unit
def test_config_default_is_off():
    c = TrainConfig.from_args([])
    assert c.hard_case_frac == 0.0 and c.hard_case_bank == ""


@pytest.mark.unit
@pytest.mark.parametrize("frac", ["0.01", "0.5"])
def test_config_accepts_bounds_with_rust(frac, tmp_path):
    c = TrainConfig.from_args(["--env-backend", "rust", "--hard-case-frac", frac, "--hard-case-bank", "b.jsonl"])
    assert c.hard_case_frac == float(frac) and c.to_dict()["hard_case_bank"] == "b.jsonl"
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"engine": "rust", "hard_case_frac": float(frac), "hard_case_bank": "b.jsonl"}))
    assert TrainConfig.from_args(["--config", str(p)]).hard_case_frac == float(frac)


@pytest.mark.unit
@pytest.mark.parametrize("argv", [
    ["--env-backend", "rust", "--hard-case-frac", "-0.1", "--hard-case-bank", "b"],
    ["--env-backend", "rust", "--hard-case-frac", "0.51", "--hard-case-bank", "b"],
    ["--env-backend", "rust", "--hard-case-frac", "nan", "--hard-case-bank", "b"],
    ["--env-backend", "rust", "--hard-case-frac", "0.2"],
    ["--env-backend", "csharp", "--hard-case-frac", "0.2", "--hard-case-bank", "b"],
    ["--hard-case-frac", "0.2", "--hard-case-bank", "b"],
])
def test_config_rejected(argv):
    with pytest.raises(SystemExit):
        TrainConfig.from_args(argv)


@pytest.mark.unit
def test_config_rejects_run_start_probs_with_hard_case(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"env_backend": "rust", "hard_case_frac": 0.2, "hard_case_bank": "b.jsonl", "run_start_probs": [0.5, 0.5, 0.0]}))
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--config", str(p)])


@pytest.mark.unit
def test_record_separates_hard_case_win_rate(tmp_path, monkeypatch):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=24)
    ended = [slim_summary(t) for t in r.ended]          # 비동기 조립 경로에서도 표지가 남는다
    for k, t in enumerate(t for t in ended if t.get("hard_case")):
        t["win"] = k % 2 == 0
    n_hc = sum(bool(t.get("hard_case")) for t in ended)
    rec = _record(r.cfg, ended)
    assert (rec["hc_n"], rec["hc_win"], rec["hc_fallback"], rec["hc_mismatch"]) == (n_hc, (n_hc + 1) // 2, 0, 0)
    assert rec["run_episodes"] == 24 - n_hc and rec["run_win_rate"] == 0.0 and "mid_runs" not in rec
    ended[0] = {**ended[0], "hc_fallback": True}
    assert _record(r.cfg, ended)["hc_fallback"] == 1


@pytest.mark.unit
def test_record_has_no_hard_case_keys_when_off(tmp_path, monkeypatch):
    r = _run_actor(tmp_path, monkeypatch, 0.0, runs=4)
    rec = _record(r.cfg, r.ended)
    assert not [k for k in rec if k.startswith("hc_")] and rec["run_episodes"] == 4


# ---------------------------------------------------------------- scout

@pytest.mark.unit
@pytest.mark.parametrize("prefix,start", [("W1", 0), ("RV1_", 0), ("val", 0), ("CANARY", 0), ("EVAL", 0), ("W", 1_000_000),
                                          ("RV", 1_000_000)])
def test_scout_forbids_eval_seed_prefixes(prefix, start):
    with pytest.raises(H.HardCaseError):
        SCOUT.scout_seeds(prefix, start, 3)


@pytest.mark.unit
def test_scout_defaults():
    a = SCOUT.parse_args(["--ckpt", "c", "--out", "o"])
    assert (a.seeds_prefix, a.start_seed, a.num_runs, a.workers, a.envs_per_worker) == ("HC", 0, 5000, 8, 16)
    assert (a.floor_min, a.floor_max, a.max_per_run, a.route_summary, a.game_mode, a.device) == (12, 46, 3, True, "standard", "cpu")


@pytest.mark.unit
def test_scout_select_snapshots():
    c = list(range(25))
    assert SCOUT.select_snapshots(c, 3) == [0, 12, 24] and SCOUT.select_snapshots(c[:2], 3) == [0, 1]
    assert SCOUT.select_snapshots(c, 1) == [12] and SCOUT.select_snapshots([], 3) == []
