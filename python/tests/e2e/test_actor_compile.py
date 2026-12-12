from contextlib import closing
import subprocess

import pytest

from sts2env.rust_collector import RustCollector
from tests.support.engine import cfg as rust_config  # noqa: F401
import torch

from sts2rl import actor
from tests.support.models import batch_of, make_net


@pytest.mark.e2e
@torch.no_grad()
def test_actor_compile_bf16(monkeypatch, rust_config, tmp_path):
    cfg = rust_config
    cfg.actor_compile = cfg.actor_bf16 = True
    monkeypatch.setattr(actor, "_BF16_DEVICES", ("cpu",))
    net = make_net(layers=8, public_value_head=True, unified_cand=True, n_zones=19)
    path = tmp_path / "weights.pt"
    torch.save(dict(version=1, progress=0.1, state=net.state_dict()), path)
    assert actor.load_weights(net, str(path), -1)[0] == 1
    with closing(RustCollector(cfg, subprocess.DEVNULL)) as env:
        env.send(0, dict(op="reset", mode="run", character="FOOL", ascension=10,
                         seed="compile-smoke", privileged=True))
        (_, obs), = env.recv_ready(timeout=1)
        logits, values, phi = actor.infer_phi(net, batch_of([obs], [1], dedup="all"),
                                              cfg, torch.device("cpu"))
        assert torch.isfinite(values).all() and torch.isfinite(phi).all()
        env.send_step(0, torch.distributions.Categorical(logits=logits).sample().item())
        (slot, _), = env.recv_ready(timeout=1)
        assert slot == 0
