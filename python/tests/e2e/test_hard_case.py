"""어려운 사례 재시작: 설정, 은행(sts2rl/hard_case.py), 수집 프로세스 배선, scout(tools/hard_case_scout.py).

hard_case_frac = 0이면 reset 요청·큐 항목·학습 기록에 새 키가 하나도 없어야 한다(비트 동일성은 Fast Gate F6이 본다).
"""
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path
import pytest
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))        # spawn 워커가 scout 모듈을 이름으로 가져온다

import hard_case_scout as SCOUT  # noqa: E402
from sts2env.protocol import DecisionKind  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig  # noqa: E402


# ---------------------------------------------------------------- 실제 fool-envd(있을 때만)

def _envd() -> Path:
    p = os.environ.get("STS2_RUST_BIN")
    if not p or not Path(p).is_file():
        pytest.skip("STS2_RUST_BIN=<fool-envd> 필요")
    return Path(p)


@pytest.mark.e2e
def test_scout_real_engine_bank_replays_and_loads(tmp_path):
    """작은 무작위 망으로 scout를 돌린다. 은행의 행동을 그대로 걸어가면 기록한 층의 지도 결정에 닿고, 학습 설정으로 열린다."""
    from sts2env.rust_collector import RustCollector
    from sts2rl.catalog import Catalog
    from sts2rl.model import PolicyValueNet
    envd = _envd()
    mc = ModelConfig(d=32, layers=1, heads=2, n_zones=19)
    cfg = TrainConfig(character="FOOL", env_backend="rust", route_summary=True, action_dedup=True, loop_cut=True, stall_turns=8,
                      solver_share=0.0, rust_bin=str(envd), run_dir=str(tmp_path), model=mc)
    torch.manual_seed(0)
    torch.save({"config": cfg.to_dict(), "state": PolicyValueNet(mc).state_dict(), "obs_format": 27, "version": 1,
                "vocab_n": Catalog().vocab_size}, tmp_path / "tiny_ema.pt")
    out = tmp_path / "bank.jsonl"
    assert SCOUT.main(["--ckpt", str(tmp_path / "tiny_ema.pt"), "--rust-bin", str(envd), "--out", str(out), "--num-runs", "6",
                       "--workers", "2", "--envs-per-worker", "2", "--floor-min", "1", "--max-per-run", "2"]) == 0
    head, entries = H.read_bank(out)
    assert head["scout"]["runs"] == 6 and head["cut_flags"] == {"loop_cut": True, "stall_turns": 8}
    assert entries and not out.with_name("bank.jsonl.partial").exists()
    cfg.hard_case_frac, cfg.hard_case_bank = 0.5, "bank.jsonl"
    assert len(H.HardCaseBank.for_config(cfg)) == len(entries)
    cfg.envs_per_actor = 1
    env = RustCollector(cfg, subprocess.DEVNULL)
    try:
        for e in entries[:3]:
            env.send(0, {"op": "reset", "mode": "run", "character": "FOOL", "ascension": 10, "seed": e["seed"],
                         "route_summary": True, **head["cut_flags"]})
            (_, o), = env.recv_ready(1)
            for a in e["actions"]:
                env.send_step(0, a)
                (_, o), = env.recv_ready(1)
            assert (o.decision, o.floor, o.act, o.done) == (DecisionKind.MAP, e["floor"], e["act"], False)
        if H.engine_hello(str(envd))["features"].get("hard_case"):       # 재생을 지원하는 빌드: reset 한 번의 계약
            reset = {"op": "reset", "mode": "run", "character": "FOOL", "ascension": 10, "route_summary": True,
                     "snapshots": True, "fallback_seed": "R0_1", "reseed_ooc": 7, **head["cut_flags"]}
            e = entries[-1]
            env.send(0, {**reset, "seed": e["seed"], "replay": e["actions"]})
            (_, o), = env.recv_ready(1)
            assert H.replay_ok(o.extra) and (o.decision, o.floor, o.act) == (DecisionKind.MAP, e["floor"], e["act"])
            env.send(0, {**reset, "seed": e["seed"], "replay": e["actions"] + [10_000]})
            (_, o), = env.recv_ready(1)
            assert not H.replay_ok(o.extra) and o.floor <= 1 and not o.done
    finally:
        env.close()
