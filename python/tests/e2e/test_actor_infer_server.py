"""실제 수집기의 프로파일과 추론 서버를 연결한 학습 종료를 검증한다."""
from __future__ import annotations

import contextlib
import dataclasses
from tests.support.inference import check_training_server, STAGES
from tests.support.engine import needs_engine, _smoke_env
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import pytest
import torch

from tests.support.inference import (
    ThreadServer,
    save_weights,
)

ROOT = Path(__file__).resolve().parents[3]


from sts2env.rust_collector import DEFAULT_BIN, RustCollector  # noqa: E402
from sts2rl import actor  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import PolicyValueNet  # noqa: E402
from tests.support.models import FULL, make_net  # noqa: E402

NET_KW = dict(FULL, unified_cand=True, cand_attn=True, randomize=True)


# ---------------------------------------------------------------- 采集进程分段计时（actor_profile）

RUST_BIN = Path(os.environ.get("STS2_RUST_BIN", Path(os.environ.get("STS2_BIN_DIR", DEFAULT_BIN.parent)) / "fool-envd"))

# c891283（加 actor_profile 之前）的轨迹键：整局中途的段；最后一段、战斗练习另加 FINAL_KEYS
SEGMENT_KEYS = set("""aux_m aux_win aux_hp mode macro phi ragged actions logp logp_mu forced anc det values rewards vers len boot dedup_mode
    v_send t_send gid sig grp segment version""".split())
FINAL_KEYS = (SEGMENT_KEYS - {"segment"}) | set("""surv_ragged shaped phi_label hp_shaped choices pot_wasted deck_shaped dmg_shaped pot_cost skip_cost
    relic_shaped elite_fights elite_pots boss_pots ancient cards reward win stuck run_len seconds hp_delta act encounter slot room real probe deck_n
    cert second chain chain_reached wp_shaped pg_shaped bv_shaped wp floor final_act start_act death bosses""".split())


class _StopQueue:
    """采集队列的替身：收满 n 条就置 stop。"""

    def __init__(self, n: int, stop):
        self.items, self.n, self.stop = [], n, stop

    def put(self, item, block=True, timeout=None):
        self.items.append(item)
        if len(self.items) >= self.n:
            self.stop.set()


def _run_actor_loop(tmp_path: Path, n_items: int, infer_sock: str | None = None, **kw) -> tuple[list, float]:
    """本进程里用真引擎（fool-envd）跑 _actor_loop，收满 n_items 条就停；返回 (条目, 秒数)。"""
    cfg = TrainConfig(run_dir=str(tmp_path), env_backend="rust", rust_bin=str(RUST_BIN), character="FOOL", actors=1, envs_per_actor=8,
                      run_fraction=0.5, run_segment_steps=8, boss_fraction=1.0, solver_share=0.0, route_summary=True, eval_runs=0,
                      actor_threads=1, actor_device="cpu", actor_nice=0, action_dedup=True, action_dedup_scope="all", **kw)
    cfg.model = dataclasses.replace(make_net(**{**NET_KW, "obs_v29": False, "future_head": False}).cfg)
    wpath = tmp_path / "w.pt"
    if not wpath.exists():
        torch.manual_seed(0)
        save_weights(wpath, PolicyValueNet(cfg.model).state_dict(), 1)
    stop = threading.Event()
    q = _StopQueue(n_items, stop)
    old = actor._STOP, actor._FH_LABELS[0], actor._CO_LABELS[0], actor._DEDUP_MODE[0]
    actor._STOP = stop
    t0 = time.perf_counter()
    try:
        if infer_sock is not None:
            infer_sock(cfg, wpath)
        with contextlib.closing(RustCollector(cfg, subprocess.DEVNULL)) as env:
            actor._actor_loop(0, cfg, str(wpath), q, stop, env, infer_sock=None if infer_sock is None else str(tmp_path / "s.sock"))
    finally:
        actor._STOP, actor._FH_LABELS[0], actor._CO_LABELS[0], actor._DEDUP_MODE[0] = old
        actor._PROF[0] = None
        actor._weights_mtime.pop(str(wpath), None)
    assert all(it[0] == "traj" for it in q.items)
    return [it[2] for it in q.items], time.perf_counter() - t0


@pytest.mark.e2e
@pytest.mark.perf
@pytest.mark.skipif(not RUST_BIN.is_file(), reason="没有 fool-envd")
@pytest.mark.parametrize("server", [False, True], ids=["local", "infer_server"])
def test_actor_profile_keys_and_stage_coverage(tmp_path, server):
    """actor_profile 关：轨迹键集合与加这个功能之前完全相同；开：只多一个 prof，各段合计 ≥ 90% 墙钟，各条的墙钟相加不超过总时间。"""
    srvs = []

    def start_srv(cfg, wpath):
        srvs.append(ThreadServer(cfg, wpath, tmp_path / "s.sock", reader_threads=4))
    sock = start_srv if server else None
    try:
        off, _ = _run_actor_loop(tmp_path, 40, sock)
        [s.close() for s in srvs]; srvs.clear()
        on, secs = _run_actor_loop(tmp_path, 40, sock, actor_profile=True)
    finally:
        [s.close() for s in srvs]
    for items, extra in ((off, set()), (on, {"prof"})):
        assert {bool(t.get("segment")) for t in items} == {True, False}
        for t in items:
            assert set(t) == (SEGMENT_KEYS if t.get("segment") else FINAL_KEYS) | extra, set(t) ^ ((SEGMENT_KEYS if t.get("segment") else FINAL_KEYS) | extra)
    tot = {k: sum(t["prof"][k] for t in on) for k in STAGES + ("t_wall",)}
    assert all(set(t["prof"]) == set(STAGES) | {"t_wall"} and min(t["prof"].values()) >= 0 for t in on)
    assert all(tot[k] > 0 for k in STAGES)
    assert 0.90 * tot["t_wall"] <= sum(tot[k] for k in STAGES) <= tot["t_wall"] * (1 + 1e-6), tot
    assert tot["t_wall"] <= secs        # 送出后清零：相加不重复计


@pytest.mark.e2e
@needs_engine
def test_real_engine_server(tmp_path):
    run_dir = tmp_path / "run"
    args = ["--actor-infer-server", "true", "--actor-device", "cpu", "--actors", "1", "--envs-per-actor", "2",
            "--async-prep-proc", "true", "--batch-steps", "64", "--minibatch", "32", "--epochs", "1", "--eval-runs", "0",
            "--model-d", "64", "--model-heads", "4", "--model-layers", "1", "--learner-threads", "1",
            "--run-dir", str(run_dir), "--total-steps", "128"]
    with subprocess.Popen([sys.executable, "-m", "sts2rl.train", *args], cwd=ROOT / "python", env=_smoke_env(tmp_path),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        try:
            out, _ = p.communicate(timeout=300)
        finally:
            if p.poll() is None:
                p.terminate()
        assert p.returncode == 0, out[-6000:]
        check_training_server(run_dir, out, p.pid, async_prep=True)
        assert "async_prep_proc" in out and (run_dir / "latest.pt").exists()
        assert not list(Path("/dev/shm").glob(f"sts2prep_{p.pid}_*"))
