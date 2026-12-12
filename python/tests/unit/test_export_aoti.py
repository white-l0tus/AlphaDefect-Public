"""정적 공개 추론 계약과 독립 C ABI 검증."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from sts2env import protocol
from sts2eval import export_aoti as aoti
from sts2eval.policy import load_policy
from tests.support.architecture import A1, net_of
from tests.support.checkpoints import write_ckpt
from tests.support.tactical_calc import _restore_globals  # noqa: F401

pytestmark = pytest.mark.unit
DIMS = (2, 16, 16, 32, 8)


@pytest.fixture
def policy(tmp_path):
    net = net_of(**(A1 | dict(layers=1, xmem_layers=(0,), domain_calc=True, tactical_calc=1,
                              combat_aux_v5=True, cand_room_head=True)))
    path = tmp_path / "weights.pt"
    write_ckpt(path, net, action_dedup=True)
    return load_policy(path)


@pytest.mark.parametrize("bad", ["", "1:2", "1:2:3:0:5", "1:2:3:4:5,1:2:3:4:5"])
def test_invalid_buckets(bad):
    with pytest.raises(ValueError):
        aoti.parse_buckets(bad)


@pytest.mark.parametrize("mixed", [False, True])
def test_manifest_and_fixture(policy, tmp_path, monkeypatch, mixed):
    calls = []

    def compile_stub(ep, *, package_path, inductor_configs):
        calls.append((Path(package_path).name, inductor_configs["aot_inductor.metadata"]))
        assert len(ep.example_inputs[0]) > 2

    monkeypatch.setattr(torch._inductor, "aoti_compile_and_package", compile_stub)
    fixture = tmp_path / "fixture"
    fastpath = torch.backends.mha.get_fastpath_enabled()
    aoti.export(policy, tmp_path, aoti.parse_buckets("2:16:16:32:8,1:16:16:16:8"),
                fixture=fixture, precision="bf16_trunk" if mixed else "fp32_strict", skip_aux=not mixed)
    assert torch.backends.mha.get_fastpath_enabled() == fastpath
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["checkpoint_sha256"] == policy.provenance["sha256"]
    assert m["contract"] == dict(attend=False, dedup="all", domain_calc=True, tactical_calc=True, xmem=True)
    assert [c[0] for c in calls] == [b["file"] for b in m["buckets"]]
    assert all(c[1]["STS2_DEVICE"] == "cpu" for c in calls)
    names = ["logits", "v_pub"] + (["surv", "aux_v5", "cand_room"] if mixed else [])
    assert [s["name"] for s in m["output_specs"]] == names
    assert all(s["dtype"] == "f32" for s in m["output_specs"])
    b = m["buckets"][0]
    assert b["input_shapes"]["tok_ints"] == [33, 5]
    assert b["input_shapes"]["core_idx"] == [3, 16]
    assert b["output_shapes"]["logits"] == [3, 8]
    assert b["output_shapes"]["v_pub"] == [3]
    f = json.loads((fixture / "fixture.json").read_text())
    frames = [protocol.parse((fixture / file).read_bytes()) for file in f["frames"]]
    assert len(frames) == 2 and all(x.tac_glob is not None for x in frames)
    assert list(f["inputs"]) == [s["name"] for s in m["input_specs"]]
    assert f["collated"]["cand_dc"]["shape"] == [4, 8]
    assert np.fromfile(fixture / "collated_cand_dc.bin", np.float32).any()
    assert np.fromfile(fixture / "collated_cand_mult.bin", np.float32).max() == 2


@pytest.mark.slow
def test_cpu_c_abi(policy, tmp_path):
    runner = Path(__file__).resolve().parents[3] / "tools/aoti_runner"
    for name in ("build_runner.sh", "sts2_aoti_runner.cpp", "sts2_aoti_runner.h"):
        shutil.copy(runner / name, tmp_path)
    subprocess.run([tmp_path / "build_runner.sh"], check=True, env=dict(os.environ, PYTHON=sys.executable))
    for precision, dims in (("fp32_strict", DIMS), ("bf16_trunk", (1, 16, 16, 16, 8))):
        out = tmp_path / precision
        aoti.export(policy, out, [dims], fixture=out / "fixture", precision=precision, skip_aux=precision == "fp32_strict")
        subprocess.run([sys.executable, runner / "verify_fixture.py", out / "bucket_b0.pt2",
                        out / "fixture", "--library", tmp_path / "libsts2_aoti.so"], check=True)
