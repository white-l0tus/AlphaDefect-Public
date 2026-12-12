from contextlib import closing
import subprocess

import pytest

from sts2env.rust_collector import RustCollector
from test_rust_collector import cfg as rust_config
import torch
from torch._dynamo.utils import counters

from sts2rl import actor
from sts2rl.config import TrainConfig
from test_cand_attn import batch_of, make_net, select_frame, strikes_frame, varied_frame


def make_batch(size, n, seed):
    frames = [varied_frame(n, seed), select_frame(), strikes_frame()]
    obs = [frames[i % 3] for i in range(size)]
    return batch_of(obs, [int(i % 3 == 1) for i in range(size)], dedup="all")


@pytest.mark.integration
@pytest.mark.slow
@torch.no_grad()
def test_dynamic_actor(tmp_path):
    cfg = TrainConfig.from_args(["--actor-compile", "true"])
    eager = TrainConfig.from_args(["--actor-compile", "false"])
    assert eager.actor_compile is False and TrainConfig().actor_compile is False
    net = make_net(layers=8, public_value_head=True, unified_cand=True, cand_attn=True,
                   cand_edge_bias=True, cand_zero_sum=True, randomize=True)
    device = torch.device("cpu")
    torch._dynamo.reset()
    try:
        initial = counters["stats"]["unique_graphs"]
        for size in (7, 1, 128):
            actor.infer_phi(net, make_batch(size, 9, size), cfg, device)
        baseline = counters["stats"]["unique_graphs"]
        assert baseline > initial
        with torch._dynamo.config.patch(error_on_recompile=True):
            for i in range(30):
                if i == 15:
                    state = dict(net.state_dict())
                    state["phi_mlp.2.bias"] = state["phi_mlp.2.bias"] + 1
                    path = tmp_path / "weights.pt"
                    torch.save(dict(version=2, progress=0.5, state=state), path)
                    assert actor.load_weights(net, str(path), 1)[0] == 2
                size = (1, 7, 16, 64, 128)[i % 5]
                b = make_batch(size, 7 + i % 6, i)
                actual = actor.infer_phi(net, b, cfg, device)
                expected = actor.infer_phi(net, b, eager, device)
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
        assert counters["stats"]["unique_graphs"] == baseline
    finally:
        torch._dynamo.reset()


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
