import pytest
import torch

from sts2rl import ddp
from sts2rl.config import TrainConfig


@pytest.mark.unit
@pytest.mark.parametrize("ws", [2, 3, 4])
def test_device_config(ws):
    cpus = ",".join(["cpu"] * ws)
    cuda = "cuda:" + ",".join(map(str, range(ws)))
    assert ddp.learner_devices(cpus) == [torch.device("cpu")] * ws
    assert ddp.learner_devices(cuda) == [torch.device("cuda", i) for i in range(ws)]
    with pytest.raises(ValueError):
        ddp.learner_devices(cuda + ",0")
    with pytest.raises(ValueError):
        ddp.learner_devices(cpus + ",0")


@pytest.mark.unit
def test_env_backend_alias(tmp_path):
    import json

    cfg = TrainConfig(engine="rust")
    assert cfg.engine == cfg.to_dict()["env_backend"] == "rust"
    assert "engine" not in cfg.to_dict()
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"engine": "rust"}))
    assert TrainConfig.from_args(["--config", str(path)]).env_backend == "rust"
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--config", str(path), "--env-backend", "csharp"])
