"""트레이스 설계서 Slice 2 묶음 E·F: `sts2eval` 이중 기록(G2-2), 기본 꺼짐(G2-1), 은행 뷰와 닫힘 실패 가드(G2-4).

실제 엔진 시험은 `STS2_RUST_BIN`(fool-envd)이 있을 때만 돈다. `STS2_REPLAY_BIN`(sts2-replay)까지 있으면 쓰기 시점 요약을
엔진 재생 요약과 필드별로 대조한다(T-9).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
import pytest

from tests.support.sts2trace_slice2 import assert_same_records

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

import hard_case_scout as SCOUT  # noqa: E402
from sts2eval.spec import parse_spec  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2trace import bank, dataset  # noqa: E402


# ---------------------------------------------------------------- 실제 fool-envd(있을 때만)

def _env_file(name: str) -> str:
    p = os.environ.get(name)
    if not p or not Path(p).is_file():
        pytest.skip(f"{name} 필요")
    return p


def _tiny_ckpt(tmp_path: Path, envd: str) -> Path:
    torch = pytest.importorskip("torch")
    from sts2rl.catalog import Catalog
    from sts2rl.config import TrainConfig
    from sts2rl.model import ModelConfig, PolicyValueNet
    mc = ModelConfig(d=32, layers=1, heads=2, n_zones=19)
    cfg = TrainConfig(character="FOOL", env_backend="rust", route_summary=True, action_dedup=True, loop_cut=True, stall_turns=8,
                      solver_share=0.0, rust_bin=envd, run_dir=str(tmp_path), model=mc)
    torch.manual_seed(0)
    path = tmp_path / "tiny_ema.pt"
    torch.save({"config": cfg.to_dict(), "state": PolicyValueNet(mc).state_dict(), "obs_format": 27, "version": 1,
                "vocab_n": Catalog().vocab_size}, path)
    return path


def _check_replay(trace_dir: Path, tmp_path: Path) -> None:
    """T-9: 엔진 재생 요약과의 차이는 알려진 `enc_hp0`(전투 시작 회복)뿐이어야 한다."""
    replay = os.environ.get("STS2_REPLAY_BIN")
    if not replay:
        return
    for k, seg in enumerate(sorted((trace_dir / "seg").glob("*.s2t"))):
        report = tmp_path / f"verify{k}.json"
        subprocess.run([replay, "verify", str(seg), "--level", "v1", "--threads", "4", "--allow-fp-mismatch",
                        "--report", str(report)], capture_output=True)
        r = json.loads(report.read_text())
        assert r["replayed"] == r["runs"] > 0 and set(r.get("diff_fields") or {}) <= {"enc_hp0"}, r.get("diff_fields")


@pytest.mark.e2e
def test_real_engine_dual_write_through_the_cli_unit(tmp_path):
    from sts2eval.__main__ import Unit
    envd = _env_file("STS2_RUST_BIN")
    ckpt = _tiny_ckpt(tmp_path, envd)
    spec = parse_spec({"name": "g22", "backend": "rust-envd", "seeds": {"prefix": "VAL", "count": 12}, "weights": "state",
                       "envs": 4, "hooks": ["card_stats", "ancient_stats", "event_stats", "route"], "trace": "full"})
    out = tmp_path / "out"
    unit = Unit(spec, str(ckpt), out, "w000")
    try:
        unit.run_chunk(spec.tasks(), threading.Event())
        flushed = sum(1 for _ in dataset.open_dataset(out / "trace").iter())     # 청크가 끝나면 이미 파일에 있다
    finally:
        unit.close()
    assert flushed == 12
    recs = assert_same_records(out)
    assert len(recs) == 12 and all(r.ext.get("deck.final/1") and r.ext.get("ooc.choices/1") for r in recs.values())
    _check_replay(out / "trace", tmp_path)


@pytest.mark.e2e
def test_real_engine_scout_bank_matches_view(tmp_path):
    envd = _env_file("STS2_RUST_BIN")
    ckpt = _tiny_ckpt(tmp_path, envd)
    argv = ["--ckpt", str(ckpt), "--rust-bin", envd, "--num-runs", "6", "--workers", "1", "--envs-per-worker", "3",
            "--floor-min", "1", "--max-per-run", "2"]
    assert SCOUT.main([*argv, "--out", str(tmp_path / "off.jsonl")]) == 0
    assert SCOUT.main([*argv, "--out", str(tmp_path / "on.jsonl"), "--trace-out", str(tmp_path / "trace")]) == 0
    assert bank.main(["export", str(tmp_path / "trace"), str(tmp_path / "view.jsonl")]) == 0
    want = (tmp_path / "off.jsonl").read_bytes()
    assert (tmp_path / "on.jsonl").read_bytes() == want == (tmp_path / "view.jsonl").read_bytes()
    assert H.read_bank(tmp_path / "view.jsonl")[1]
    _check_replay(tmp_path / "trace", tmp_path)
