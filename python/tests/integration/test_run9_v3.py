import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from tests.support.models import batch_of, make_net, mixed_obs, varied_frame
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.warmstart_v3 import convert

from tests.support.run9_v3 import source

ROOT = Path(__file__).resolve().parents[3]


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
