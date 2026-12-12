from pathlib import Path

import pytest
import torch
from tests.support.batches import _log_lines
from tests.support.engine import ROOT, SMOKE_ARGS, _smoke_env, needs_engine


@pytest.mark.e2e
@needs_engine
def test_sigterm_releases_shared_batch(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    run_dir = tmp_path / "run"
    args = [
        sys.executable,
        "-m",
        "sts2rl.train",
        *SMOKE_ARGS,
        "--run-dir",
        str(run_dir),
        "--learner-device",
        "cpu,cpu",
        "--learner-threads",
        "1",
        "--total-steps",
        "1000000",
        "--minibatch",
        "31",
        "--model-d",
        "64",
        "--model-heads",
        "4",
        "--model-layers",
        "1",
    ]
    shm = Path("/dev/shm")
    with (tmp_path / "train.log").open("w") as log:
        proc = subprocess.Popen(args, cwd=ROOT / "python", env=_smoke_env(tmp_path), stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 120
            while not list(shm.glob(f"sts2ddp_{proc.pid}_*_perm")):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=90) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=90)
    blob = torch.load(run_dir / "latest.pt", weights_only=False)
    assert blob["version"] == _log_lines(run_dir)[-1]["version"] >= 1
    assert not list(shm.glob(f"sts2ddp_{proc.pid}_*"))
    assert not list(shm.glob(f"sts2prep_{proc.pid}_*"))
    assert not (shm / f"sts2rl_{proc.pid}.pt").exists()
