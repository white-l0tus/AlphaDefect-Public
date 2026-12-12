"""원본 수집·서빙 순전파와 정적 버퍼의 fp32 패리티 및 재캡처 없는 갱신."""
import sys
from pathlib import Path

import pytest
import torch

from tests.support.architecture import A1, bare_frame, rich_combat_frame, deck_only_frame, net_of, batch
from sts2rl.actor_cg import CUDAGraphActorRunner, StaticBatch
from sts2rl.model import load_state

pytestmark = pytest.mark.integration

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "experiments/advisor"))
try:
    from batchnet_v4 import BatchFrameNetV4
except ImportError:
    BatchFrameNetV4 = None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA 장치 필요"))])
@pytest.mark.parametrize("v4", [False, True])
@pytest.mark.parametrize("serving", [False, True])
@torch.no_grad()
def test_parity(device, v4, serving):
    if serving and BatchFrameNetV4 is None:
        pytest.skip("experiments/advisor/batchnet_v4.py 미존재")
    flags = dict(A1, layers=8, xmem_layers=(1, 3, 5, 7)) if v4 else dict(layers=8)
    net = net_of(**flags).to(device)
    runner = (BatchFrameNetV4 if serving else CUDAGraphActorRunner)(net, [(4, 32, 40, 128, 8)])
    ptr = net.content_proj.weight.data_ptr()
    worst = 0.
    for i, obs in enumerate(([rich_combat_frame(), bare_frame()], [deck_only_frame()],
                             [rich_combat_frame(1)], [bare_frame()] * 5)):
        if i == 2:
            load_state(net, net_of(seed=22, **flags).state_dict())
        b = batch(obs, [1]*len(obs), xmem=v4)
        ref_b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
        ref_b["groups"] = [(idx.to(device), k) for idx, k in b["groups"]]
        lg, v, phi, extra = net.forward_all(ref_b, private_value=not serving)
        expected = (lg, v, extra["aux"], extra["fh"]) if serving else (lg, v, phi)
        for a, e in zip(runner(b), expected):
            eps = 1e-6 if device == "cpu" else 1e-5
            torch.testing.assert_close(a, e, atol=eps, rtol=0)
            diff = (a-e).nan_to_num().abs()
            if diff.numel():
                worst = max(worst, float(diff.max()))
        stage, = runner.stages.values()
        if i == 0:
            graph = stage.graph
            folded_ptr = stage.inputs["actor_content"].data_ptr()
        assert stage.graph is graph and (graph is not None) == (device == "cuda")
        assert stage.inputs["actor_content"].data_ptr() == folded_ptr
    assert runner.fallbacks == 1 and net.content_proj.weight.data_ptr() == ptr
    print(f"{device} v4={v4} serving={serving} max_abs={worst:.3g}")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA 장치 필요"))])
def test_static_batch_reuses_host_buffers(monkeypatch, device):
    first = batch([rich_combat_frame(), bare_frame()], [1, 1], xmem=True)
    second = batch([deck_only_frame()], [1], xmem=True)
    stage = StaticBatch(first, (4, 32, 40, 128, 8), torch.device(device))
    ptrs = {dtype: host.data_ptr() for dtype, host in stage.host.items()}
    assert ptrs and ptrs.keys() == stage.storage.keys()
    for dtype, host in stage.host.items():
        assert host.is_pinned() if device == "cuda" else host is stage.storage[dtype]

    def unused(*args, **kwargs):
        pytest.fail("copy()에서 torch.empty_like 호출")
    monkeypatch.setattr(torch, "empty_like", unused)
    snapshots = []
    for b in (first, second, first):
        stage.copy(b)
        assert {dtype: host.data_ptr() for dtype, host in stage.host.items()} == ptrs
        snapshots.append({dtype: buf.cpu().clone() for dtype, buf in stage.storage.items()})
    # 재사용한 버퍼에 직전 배치의 값이 남지 않는다.
    for dtype, expected in snapshots[0].items():
        torch.testing.assert_close(snapshots[2][dtype], expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("v4", [False, True])
@torch.no_grad()
def test_server_checkpoint_and_wire(tmp_path, v4):
    from types import SimpleNamespace
    import numpy as np
    from infer_server_v4 import ServerNet
    from infer_server import parse_request, encode_response

    net = net_of(**(A1 if v4 else {}))
    path = tmp_path / "model.pt"
    config = vars(net.cfg).copy()
    if not v4:
        for name in A1:
            config.pop(name)
    torch.save(dict(config=dict(model=config), state=net.state_dict()), path)
    server = ServerNet(SimpleNamespace(ckpt=path, device="cpu", dtype="fp32"))
    obs = [rich_combat_frame(), deck_only_frame()]
    frames = []
    for o in obs:
        fields = (o.header.astype("<i4"), o.tok_ints.astype("<i4"), o.tok_feats[:, :22].astype("<f4"),
                  o.cand_ints.astype("<i4"), o.cand_feats[:, :14].astype("<f4"))
        frames.append(parse_request(b"".join(a.tobytes() for a in fields), len(o.tok_ints), len(o.cand_ints)))
        o.tok_priv.fill(0)
    job = server.submit(frames)
    assert server.ready(job)
    result = server.collect(job)
    lg, value, _, ex = net.forward_all(batch(obs, [1, 1], xmem=v4, dedup="off"))
    offset = 0
    for i, (o, reply) in enumerate(zip(obs, result)):
        c = len(o.cand_ints)
        message = encode_response(*reply)
        assert int.from_bytes(message[:4], "little") == c
        expected = torch.cat((value[i:i+1], ex["aux"][i], lg[i, :c], ex["fh"][offset:offset+c].flatten()))
        np.testing.assert_allclose(np.frombuffer(message[4:], "<f4"), expected.numpy(), atol=1e-6, rtol=0)
        offset += c


@torch.no_grad()
def test_actor_entrypoint_dedup_and_heads():
    from tests.support.compile_inputs import make_batch
    from sts2rl.actor import infer_phi
    from sts2rl.config import TrainConfig

    cfg = TrainConfig.from_args(["--actor-cudagraph", "true"])
    assert cfg.actor_cudagraph and not TrainConfig().actor_cudagraph
    net = net_of(**A1)
    b = make_batch(7, 9, 2)
    expected = net.forward_phi(b)
    def unused(*args):
        pytest.fail("수집에서 미사용 헤드가 실행됨")
    for head in (net.value_pub, net.value_pub_hl, net.value_aux, net.surv_head):
        head.register_forward_hook(unused)
    actual = infer_phi(net, b, cfg, torch.device("cpu"))
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    assert net._actor_runner.fallbacks == 0


@torch.no_grad()
def test_memory_overflow_preserves_full_batch():
    b = batch([rich_combat_frame()], [1], xmem=True)
    net = net_of(**A1)
    runner = CUDAGraphActorRunner(net, [(1, 64, b["mem_W"] - 1, 128, 16)])
    torch.testing.assert_close(runner(b), net.forward_phi(b), atol=0, rtol=0)
    assert runner.fallbacks == 1 and not runner.stages
