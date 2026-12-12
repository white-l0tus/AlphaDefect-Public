import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from test_cand_attn import batch_of, make_net, mixed_obs, varied_frame
from test_rust_collector import cfg as rust_config
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.warmstart_v3 import convert

ROOT = Path(__file__).resolve().parents[2]


def source(net):
    return {"state": net.state_dict(), "config": {"model": vars(net.cfg)},
            "content_names": list(net.content_names), "vocab_n": 2048, "obs_format": 27}


@pytest.mark.integration
def test_legacy_and_warmstart():
    b = batch_of(*mixed_obs())
    legacy = make_net(layers=6)
    default_off = make_net(layers=6, public_value_head=False)
    blob = source(legacy)
    assert not any("value_pub" in k for k in blob["state"])
    result = convert(dict(blob, opt={"obsolete": True}))
    assert "opt" not in result
    assert result["content_names"] == blob["content_names"] and result["vocab_n"] == 2048
    net = PolicyValueNet(ModelConfig(**result["config"]["model"])).eval()
    net.load_state_dict(result["state"])
    for k, v in blob["state"].items():
        assert torch.equal(v, result["state"][k])
    with torch.no_grad():
        for baseline, explicit, grown in zip(legacy.forward_phi(b), default_off.forward_phi(b), net.forward_phi(b)):
            assert torch.equal(baseline, explicit)
            torch.testing.assert_close(baseline, grown, atol=1e-5, rtol=0)


@pytest.mark.integration
@pytest.mark.parametrize("detach", [True, False])
def test_public_value(detach):
    net = make_net(layers=8, public_value_head=True, pub_val_stop_grad=detach, value_hl=True)
    obs, modes = mixed_obs()
    for o in obs:
        o.tok_priv.fill(0)
    b = batch_of(obs, modes)
    public = net.forward_all(b)[3]["v_pub"]
    for o in obs:
        o.tok_priv[:] = torch.rand(o.tok_priv.shape).numpy()
    other = batch_of(obs, modes)
    assert torch.equal(public, net.forward_all(other)[3]["v_pub"])
    assert torch.equal(public, net.forward_infer(other)[1])
    assert torch.equal(public, net.forward_all(other)[1])
    assert torch.equal(public, net(other)[1])
    private = net.forward_phi(other)[1]
    torch.testing.assert_close(net.train().forward_all(other)[1], private)
    public.square().mean().backward()
    grads = {k for k, p in net.named_parameters() if p.grad is not None and p.grad.count_nonzero()}
    assert any(k.startswith("value_pub.") for k in grads)
    if detach:
        assert all(k.startswith("value_pub.") for k in grads)
    else:
        assert any(k.startswith("encoder.") for k in grads)


@pytest.mark.integration
def test_onnx(tmp_path):
    for name in ("onnx", "onnxruntime"):        # 내보내기·대조 스크립트의 선택 의존성(학습 venv 에는 없다)
        pytest.importorskip(name, reason=f"{name} 가 설치돼 있지 않아 ONNX 대조를 건너뜀")
    net = make_net(layers=8, public_value_head=True, unified_cand=True, combat_aux=True, future_head=True,
                   obs_v16=True, obs_v17=True, obs_v18=True, obs_v19=True, obs_v26=True, obs_v27=True, n_zones=19)
    path = tmp_path / "model.pt"
    torch.save(source(net), path)
    subprocess.run([sys.executable, str(ROOT.parent / "experiments/advisor/check_framenet.py"), str(path),
                    str(tmp_path / "v3.onnx")], check=True, timeout=120)


@pytest.mark.e2e
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    torch.cuda.device_count() < 3 or not torch.distributed.is_nccl_available(), reason="NCCL GPU 3장 필요"))])
def test_rust_ddp(tmp_path, rust_config, device):
    cfg = rust_config
    cfg.model.layers = 6
    cfg.model.d, cfg.model.heads, cfg.model.ff_mult = 384, 6, 4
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


@pytest.mark.integration
@pytest.mark.slow
def test_compile_run9_width():
    from torch._dynamo.utils import counters

    net = make_net(d=384, heads=6, ff_mult=4, layers=8, public_value_head=True).train()
    obs, modes = mixed_obs()
    backend = os.environ.get("STS2_RUN9_COMPILE_BACKEND", "inductor")
    torch._dynamo.reset()
    initial = counters["stats"]["unique_graphs"]
    try:
        compiled = torch.compile(net.forward_all, backend=backend, fullgraph=True, dynamic=True)
        for i in range(4):
            obs[0] = varied_frame(8 + i, seed=i)
            b = batch_of(obs, modes)
            b["width_ref"] = torch.empty(b["width"])
            eager = net.forward_all(b)
            with torch._dynamo.config.patch(error_on_recompile=True):
                out = compiled(b)
            torch.testing.assert_close(out, eager)
            out[3]["v_pub"].square().mean().backward()
            assert counters["stats"]["unique_graphs"] - initial == 1
    finally:
        torch._dynamo.reset()
