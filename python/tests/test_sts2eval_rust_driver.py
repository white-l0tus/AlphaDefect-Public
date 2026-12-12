"""2G CPU Fast Gate."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2rl.features import Ragged, collate_ragged

from sts2eval.driver_rust import RustEvalDriver, adapt_ability_test, adapt_run_eval
from sts2eval.policy import PolicyRunner, PrecisionError
from sts2eval.policy_batch import BatchPolicy, BucketNet
from test_sts2eval_policy import KR, combat_frame, map_frame, write_ckpt
from test_v4_a1_arch import A1, net_of


def policy(tmp_path, arch, precision="fp32_strict"):
    path = tmp_path / "model.pt"
    write_ckpt(path, net_of(**arch))
    return PolicyRunner.from_checkpoint(path, precision=precision)


def wire(obs):
    return obs.header, obs.tok_ints, obs.tok_feats, obs.tok_priv, obs.cand_ints, obs.cand_feats


@pytest.mark.integration
@pytest.mark.parametrize("arch", [{}, A1], ids=["v3", "v4"])
@pytest.mark.parametrize("overflow", [False, True])
def test_policy_parity(tmp_path, arch, overflow):
    reference = policy(tmp_path, arch)
    server = BatchPolicy(reference, **({"buckets": ()} if overflow else {}))
    frames = [combat_frame(), map_frame()]
    expected = reference.forward(frames, [KR, KR], want=("aux",))
    batch = collate_ragged(Ragged.from_obs(frames, np.ones(2, np.int64)), **reference.contract.collate_kwargs())
    with torch.inference_mode():
        _, _, _, extra = reference.net.forward_all(batch.to("cpu"))
    job = server.submit([wire(f) for f in frames])
    assert server.ready(job)
    for i, (logits, value, aux, fh) in enumerate(server.collect(job)):
        n = frames[i].num_actions
        np.testing.assert_allclose(logits, expected.logits[i, :n], rtol=0, atol=1e-5)
        np.testing.assert_allclose(value, expected.value[i], rtol=0, atol=1e-5)
        np.testing.assert_allclose(aux, expected.extras["aux"][i], rtol=0, atol=1e-5)
        assert logits.argmax() == expected.logits[i].argmax()
        dense_fh = np.zeros((n, 5), np.float32)
        mask = batch.cand_step == i
        dense_fh[batch.cand_slot[mask]] = extra["fh"].numpy()[mask]
        np.testing.assert_allclose(fh, dense_fh, rtol=0, atol=1e-5)
    assert server.runner.fallbacks == int(overflow)


@pytest.mark.unit
@pytest.mark.parametrize("broken", [False, True])
def test_startup_guard(tmp_path, monkeypatch, broken):
    server = BatchPolicy(policy(tmp_path, A1, "bf16_trunk"), value_mode="v_pub_blend")
    if broken:
        original = BucketNet.forward

        def quantized(self, batch):
            *other, public = original(self, batch)
            return *other, public.bfloat16().float()

        monkeypatch.setattr(BucketNet, "forward", quantized)
        with pytest.raises(PrecisionError, match="bf16"):
            server.warmup()
    else:
        server.warmup()
        assert server.next_check == 1000


@pytest.mark.unit
def test_adapters():
    fight = dict(floor=7, act=0, room="Monster", enc="A", hp0=20)
    raw = dict(seed="W1", win=0, act=0, floor=7, stuck=0, death=fight, fights=[fight], s=1.25,
               searches=2, changed=1, steps=4)
    r = adapt_run_eval(raw, arm="search", worker="w1", spec="hash")
    assert r["schema"] == "sts2eval.run/1"
    assert r["key"] == dict(seed="W1", arm="search", asc=10, character="FOOL", parent=None, tag=None, kind="run")
    assert r["result"]["pos"] == [0, 7, 0] and r["result"]["secs"] == 1.25
    assert r["death"] == fight
    assert r["hooks"]["search"] == dict(searches=2, changed=1)
    combat = r["hooks"]["diagnostics"]["combats"][0]
    assert combat["encounter"] == "A" and combat["hp"] == 20
    assert "enc" in fight
    legacy = dict(seed="W1", asc=9, character="FOOL", win=False, stuck=False, floor=7, act=0,
                  combats=[combat], cards={"A": [2, 1]})
    r = adapt_ability_test(legacy, arm="greedy")
    assert r["death"] == combat and r["hooks"]["card_stats"] == legacy["cards"]
    assert r["key"]["asc"] == 9 and r["result"]["steps"] is None
    assert adapt_ability_test(dict(legacy, stuck=True), arm="a")["death"] is None
    assert adapt_run_eval(dict(seed="W2", win=0, stuck=1, err="panic"), arm="a")["result"]["err"] == "panic"


@pytest.mark.integration
def test_shard_retry(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds"
    seeds.write_text(json.dumps(["skip", "A", "B"]))
    out = tmp_path / "raw"
    binary = tmp_path / "run_eval"
    binary.write_text("""#!/usr/bin/env python3
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index('--out') + 1])
if out.suffix != '.retry1':
    out.write_text('incomplete')
    sys.exit(75)
out.write_text(''.join(json.dumps(dict(seed=s, win=1, stuck=0)) + chr(10) for s in ('A', 'B')))
""")
    binary.chmod(0o755)
    monkeypatch.setenv("STS2_BIN_DIR", str(tmp_path))
    driver = RustEvalDriver(model="m", socket_path="sock", arm_args=["--mode", "greedy"])
    assert driver.command(seeds, out, start=1, count=2) == [
        str(binary), "--seeds", str(seeds), "--start", "1", "--count", "2", "--shard", "0/1",
        "--infer", "remote:sock", "--model", "m", "--out", str(out), "--mode", "greedy"]
    restarts = []
    records = driver.run_chunk(seeds, out, start=1, count=2, restart_server=lambda: restarts.append(1))
    assert restarts == [1] and [r["key"]["seed"] for r in records] == ["A", "B"]
    assert out.read_text() == "incomplete" and Path(str(out) + ".retry1").is_file()


@pytest.mark.integration
def test_socket_roundtrip(tmp_path):
    import socket
    import struct
    import sys

    from sts2eval.policy_batch import _transport_path

    try:
        _transport_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    reference = policy(tmp_path, {})
    driver = RustEvalDriver(binary=sys.executable, model="m", socket_path=tmp_path / "server.sock")
    obs = combat_frame()
    # ADINFER1에서 전송할 수 있는 특성 폭으로 기준 프레임도 맞춘다.
    obs.tok_feats[:, 22:] = 0
    obs.cand_feats[:, 14:] = 0
    h, t, f, _, c, a = wire(obs)
    expected = BatchPolicy(reference)
    [(lg, v, aux, fh)] = expected.collect(expected.submit([wire(obs)]))
    with driver.inference_server(tmp_path / "model.pt", device="cpu", timeout=30):
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(10)
            client.connect(driver.socket_path)
            assert client.recv(20, socket.MSG_WAITALL) == b"ADINFER1" + struct.pack("<III", 34, 22, 14)
            client.sendall(struct.pack("<II", len(t), len(c)) + h.tobytes() + t.tobytes() + f[:, :22].tobytes()
                           + c.tobytes() + a[:, :14].tobytes())
            assert struct.unpack("<I", client.recv(4, socket.MSG_WAITALL)) == (len(c),)
            want = np.r_[v, aux, lg, fh.flatten()]
            response = client.recv(4 * len(want), socket.MSG_WAITALL)
            np.testing.assert_allclose(np.frombuffer(response, "<f4"), want, rtol=0, atol=1e-5)
    assert not Path(driver.socket_path).exists()
