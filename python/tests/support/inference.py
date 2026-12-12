"""actor_infer_server 공용 테스트 도구."""
from __future__ import annotations
import json
import os
import threading
from pathlib import Path

import numpy as np
import torch

from sts2rl import actor_infer_server as AIS  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from tests.support.models import mixed_obs, varied_frame  # noqa: E402


def save_weights(path: Path, state: dict, version: int, progress: float = 0.25, shaping: float = 0.0, **extra) -> None:
    """同学习进程 publish：先写临时文件再原子改名（推理进程按修改时间判断换没换）。"""
    tmp = path.with_suffix(".tmp")
    torch.save(dict(version=version, progress=progress, shaping=shaping, state=state, **extra), tmp)
    os.replace(tmp, path)


def frames(seed: int, n: int) -> Ragged:
    """战斗、局外混合的 n 帧（各帧随 seed 变）。"""
    obs, modes = mixed_obs()
    rng = np.random.default_rng(seed)
    pick = [varied_frame(int(rng.integers(2, 8)), int(rng.integers(1 << 20))) if k % 3 == 0 else obs[(k + seed) % len(obs)]
            for k in range(n)]
    md = [int(modes[(k + seed) % len(obs)]) if k % 3 else int(rng.integers(2)) for k in range(n)]
    return Ragged.from_obs(pick, np.asarray(md))


class ThreadServer:
    """同进程线程里跑的推理进程（数值、热换权重的测试用；并发的测试另开进程）。"""

    def __init__(self, cfg, wpath, sock, **kw):
        self.srv = AIS.ActorInferServer(cfg, "cpu", str(wpath), str(sock), log=lambda m: None, **kw)
        self.srv.bind()
        self.stop = threading.Event()
        self.th = threading.Thread(target=self.srv.serve, kwargs=dict(stop=self.stop.is_set, stats_every=0), daemon=True)
        self.th.start()

    def close(self):
        self.stop.set()
        self.th.join(timeout=10)
        assert not self.th.is_alive()


STAGES = ("t_env", "t_feat", "t_infer", "t_post")


def check_training_server(run_dir, out, pid, *, readers=False, pipeline=False, async_prep=False):
    tail = out[-6000:]
    assert "采集推理：1 个推理进程" in out and "[推理进程 0] 就绪" in out, tail
    recs = [json.loads(x) for x in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(recs) >= 2 and recs[-1]["version"] >= 2, tail
    assert all(r.get("nan_skipped", 0) == 0 for r in recs), tail
    assert "Traceback" not in out, tail
    exit_line = [l for l in out.splitlines() if "[推理进程 0] 退出" in l]
    assert exit_line, tail
    assert ("收包线程 每连接一个" in out) == readers and ("收包线程" in exit_line[0]) == readers, tail
    assert ("组批与前向重叠 开" in out) == pipeline and ("重叠：" in exit_line[0]) == pipeline, tail
    if readers:     # 分段计时进了 log.jsonl["prep_profile"]["actor"]
        for r in recs:
            a = r["prep_profile"]["actor"]
            assert a["n"] > 0 and 0.9 * a["t_wall"] <= sum(a[k] for k in STAGES) <= a["t_wall"] + 1e-3, a
    elif async_prep:
        assert all("actor" not in r["prep_profile"] and "t_prep_wait" in r for r in recs)
    else:
        assert all("prep_profile" not in r for r in recs)
    assert list(Path("/dev/shm").glob(f"sts2rl_{pid}_ais*.sock")) == []
    assert not list(Path("/dev/shm").glob(f"sts2rl_{pid}.pt"))
