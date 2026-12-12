"""실엔진에서 준비 프로세스와 학습을 겹쳐 실행한 뒤 정상 종료와 자식 회수를 검사한다."""
from __future__ import annotations
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sts2rl import train as T
from tests.support.batches import SHM_DIR, _log_lines
from tests.support.engine import ROOT, SMOKE_ARGS, _smoke_env, needs_engine


def _children(pid: int) -> list[int]:
    try:
        out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [int(x) for x in out.split()]


@pytest.mark.e2e
@needs_engine
def test_real_engine_sigterm_proc(tmp_path):
    """训练中途收到一次 SIGTERM：走 finally（组批进程停下、共享内存块删掉、存 latest.pt），退出码 0，不留子进程。"""
    run_dir = tmp_path / "run"
    args = [*SMOKE_ARGS, "--actors", "1", "--batch-steps", "64", "--model-d", "64", "--model-heads", "4",
            "--model-layers", "1", "--learner-threads", "1", "--run-dir", str(run_dir), "--total-steps", "100000000"]
    p = subprocess.Popen([sys.executable, "-m", "sts2rl.train", *args],
                         cwd=ROOT / "python", env=_smoke_env(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 300
        while len(_log_lines(run_dir)) < 5 and time.time() < deadline and p.poll() is None:
            time.sleep(0.5)
        assert p.poll() is None and len(_log_lines(run_dir)) >= 5
        kids = _children(p.pid)
        assert kids
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=120)
    finally:
        if p.poll() is None:
            p.kill(); p.wait()
    assert p.returncode == 0, out[-4000:]
    tail = out[-4000:]
    assert "async_prep_proc" in out, tail
    recs = _log_lines(run_dir)
    assert len(recs) >= 5, tail
    assert all("t_prep_wait" in r for r in recs) and all(r["episodes"] >= 0 for r in recs)
    assert recs[-1]["version"] >= 5 and (run_dir / "latest.pt").exists()
    assert list(SHM_DIR.glob(f"{T.SHM_PREFIX}_{p.pid}_*")) == []
    deadline = time.monotonic() + 2
    while any(Path(f"/proc/{pid}").exists() for pid in kids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not [pid for pid in kids if Path(f"/proc/{pid}").exists()]
