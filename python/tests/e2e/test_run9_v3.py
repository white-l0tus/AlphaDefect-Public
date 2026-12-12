import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from tests.support.engine import cfg as rust_config  # noqa: F401
from sts2rl.model import PolicyValueNet

from tests.support.run9_v3 import source

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.e2e
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    torch.cuda.device_count() < 3 or not torch.distributed.is_nccl_available(), reason="NCCL GPU 3장 필요"))])
def test_rust_ddp(tmp_path, rust_config, device):
    cfg = rust_config
    cfg.model.layers = 6
    cfg.model.d, cfg.model.heads, cfg.model.ff_mult = 64, 4, 2
    cfg.learner_device = "cpu,cpu,cpu"
    if device == "cuda":
        cfg.learner_device = "cuda:0,1,2"
        cfg.ddp_backend = "nccl"
    cfg.batch_steps, cfg.total_steps = 192, 384
    blob = source(PolicyValueNet(cfg.model))
    blob["config"] = cfg.to_dict()
    blob["vocab_n"] = cfg.model.vocab_size
    src = tmp_path / "run8.pt"
    torch.save(blob, src)
    run = tmp_path / "v3"
    subprocess.run([sys.executable, "-m", "sts2rl.warmstart_v3", str(src), str(run)], check=True)
    initial = torch.load(run / "latest.pt", weights_only=False)["state"]["value_pub.2.weight"]
    subprocess.run([sys.executable, str(ROOT / "python/train_defect.py"), "--config", str(run / "config.json")],
                   check=True, timeout=360)
    logs = [json.loads(row) for row in (run / "log.jsonl").read_text().splitlines()]
    assert [row["version"] for row in logs] == [1, 2]
    for row in logs:
        assert row["nan_skipped"] == 0
        assert all(math.isfinite(row[k]) for k in ("loss_v", "loss_pi", "loss_v_pub", "v_pub_gap"))
    assert not torch.equal(torch.load(run / "latest.pt", weights_only=False)["state"]["value_pub.2.weight"],
                           initial)
