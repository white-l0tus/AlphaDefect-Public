"""Smoke tests for the sts2rl core-refactor gate tooling (tools/refactor_gate, Wave 0 closeout).

Fast checks of the gate's own machinery (digests, bytecode identity, moved-function closure check, scripted env,
fixture round trip, variant configs, V-D/V-E fixture transforms, F5 blob comparison, RNG seed hook) plus the cheap baseline
comparisons (F0-a/c, the run10_v4a F0-b point).
The engine-free F6 replay runs only when the cached fixture exists; the learner matrix is run by tools/refactor_gate/check_all.py.
"""
from __future__ import annotations
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.refactor_gate import _ragged

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from refactor_gate import actor_replay as AR  # noqa: E402
from refactor_gate import dry_resume as DR  # noqa: E402
from refactor_gate import fingerprints as FP  # noqa: E402
from refactor_gate import replay as RP  # noqa: E402
from refactor_gate.common import BASELINE_DIR, digest, read_json  # noqa: E402

BASE_F0 = BASELINE_DIR / "f0.json"


@pytest.mark.integration
def test_hash_seed_independent_digest():
    code = ("import sys; sys.path[:0]=[%r,%r]; from refactor_gate.common import digest; "
            "print(digest({'k': frozenset(['a','b','c','d']), 'n': {'x','y'}}))" % (str(ROOT / "tools"), str(ROOT / "python")))
    outs = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": s}, capture_output=True, text=True,
                           check=True).stdout for s in ("1", "2", "3")}
    assert len(outs) == 1


# ---------------------------------------------------------------- F0 against the committed baseline (cheap parts)

@pytest.mark.integration
@pytest.mark.skipif(not BASE_F0.exists(), reason="no baseline/f0.json")
def test_f0a_frozen_zone_matches_baseline():
    import json
    cur = json.loads(json.dumps(FP.f0a()))
    base = read_json(BASE_F0)["F0-a"]
    assert cur["n_funcs"] == FP.N_FROZEN_FUNCS == 56 and cur["n_consts"] == FP.N_FROZEN_CONSTS == 36
    assert set(cur["funcs"]) == set(base["funcs"])
    assert [k for k in cur["funcs"] if cur["funcs"][k] != base["funcs"][k]] == []
    assert cur["consts"] == base["consts"] and cur["extras"] == base["extras"]
    assert set(cur["class_modules"]) == {"CandAttnBlock", "XRead", "PolicyValueNet", "ModelConfig"}
    assert set(cur["class_modules"].values()) == {"sts2rl.model"}


@pytest.mark.integration
def test_frozen_constants_are_exactly_what_frozen_code_reads():
    """§6.1: the 36 constants are the plain-value globals the 56 frozen functions read (N_POOLS, UNK_ID in; CA_BUCKETS* out)."""
    read = FP.read_constants(FP.frozen_funcs())
    assert read == sorted(FP.FROZEN_CONSTS) and len(read) == 36
    assert {"N_POOLS", "UNK_ID"} <= set(read) and not {"CA_BUCKETS", "CA_BUCKETS_NOCROSS"} & set(read)


@pytest.mark.integration
def test_f0a_ignores_runtime_state_of_mutable_cells():
    """A warm process (CaTail already built → _CA_EAGER == [True]) must fingerprint like a fresh one."""
    import sts2rl.model as M
    before = FP.f0a()["extras"]
    old = list(M._CA_EAGER)
    try:
        M._CA_EAGER[0] = not M._CA_EAGER[0]
        assert FP.f0a()["extras"] == before
    finally:
        M._CA_EAGER[:] = old


@pytest.mark.integration
def test_prod_model_matches_design_b3_counts():
    rec = FP.net_record(dict(FP.model_grid())["prod"])
    assert (len(rec["params"]), len(rec["buffers"]), rec["n_state"]) == (296, 8, 297)


@pytest.mark.integration
@pytest.mark.skipif(not BASE_F0.exists(), reason="no baseline/f0.json")
def test_f0c_configs_and_f0b_prod_init_match_baseline():
    import json
    base = read_json(BASE_F0)
    assert json.loads(json.dumps(FP.f0c())) == base["F0-c"]
    prod = dict(FP.model_grid())["prod"]
    rec = FP.net_record(prod); rec["overrides"] = prod
    rec = json.loads(json.dumps(rec))
    want = base["F0-b"]["prod"]
    # 초기값 해시는 CPU의 torch 난수 커널에 종속이다(fingerprints.compare 와 같은 규칙): 기준선을 찍은 호스트에서만 대조하고,
    # 파라미터·버퍼의 이름·모양·순서는 어디서나 대조한다
    if base["host"]["key"] != FP.host_info()["key"]:
        rec, want = ({k: v for k, v in r.items() if "init_digest" not in k} for r in (rec, want))
    assert rec == want
    assert "error" not in rec and rec["n_state"] > 0


# ---------------------------------------------------------------- F6 scripted env / fixture round trip

@pytest.mark.integration
def test_scripted_env_order_errors_and_deterministic_cut():
    from sts2env import EngineError
    stop = threading.Event()
    env = AR.ScriptedEnv([[{"err": "boom-0"}], [{"err": "boom-1a"}, {"err": "boom-1b"}]], stop)
    env.send(1, {"op": "reset"}); env.send(0, {"op": "reset"})
    out = env.recv_ready()
    assert [i for i, _ in out] == [0, 1] and all(isinstance(o, EngineError) for _, o in out)
    assert str(out[1][1]) == "boom-1a" and not env.pending
    env.send_step(0, 3); env.send_step(1, 4)
    assert env.recv_ready() == [] and stop.is_set()          # slot 0 exhausted: stop, nothing returned
    assert env.sent[-2:] == [[0, {"op": "step", "action": 3}], [1, {"op": "step", "action": 4}]]


@pytest.mark.integration
def test_items_plain_round_trip():
    from sts2rl.features import Ragged
    r = Ragged(np.zeros((2, 24), np.int32), np.ones((3, 5), np.int32), np.ones((3, 16), np.float32), np.zeros((3, 2), np.float32),
               np.array([0, 1, 3]), np.ones((4, 5), np.int32), np.ones((4, 4), np.float32), np.array([0, 2, 4]))
    r.mode = np.array([1, 1])
    item = {"ragged": r, "actions": np.array([0, 1]), "grp": None, "len": 2, "tup": (1, 2)}
    plain = AR.to_plain(item)
    assert "__ragged__" in plain["ragged"]
    back = AR.from_plain(plain)
    assert isinstance(back["ragged"], Ragged) and digest(back) == digest(item)


@pytest.mark.integration
def test_child_argv_round_trips_through_from_args(tmp_path):
    from sts2rl.config import TrainConfig
    cfgd = RP.variant_config("V-E", "cpu,cpu", str(tmp_path / "run"))
    cfg = TrainConfig.from_args(RP.child_argv(cfgd, tmp_path / "cfg.json"))
    assert cfg.learner_device == "cpu,cpu" and cfg.model.xmem_layers == (1,) and cfg.model.typed_stem and cfg.model.survival_head
    assert cfg.phi_coef > 0 and cfg.survival_coef > 0
    assert cfg.batch_steps == RP.BATCH_STEPS and cfg.total_steps == RP.BATCH_STEPS * RP.VERSIONS and cfg.max_policy_lag >= 10 ** 6
    assert cfg.character == "FOOL" and cfg.model.n_zones == 19


@pytest.mark.integration
def test_v_e_augment_feeds_survival_label_and_phi():
    from sts2rl.train import survival_label
    run = {"ragged": _ragged(3), "len": 3, "mode": 1, "stuck": False, "win": False, "floor": 7, "final_act": 1, "act": 2, "bosses": []}
    combat = {**run, "mode": 0}
    out = RP.augment_surv_phi([run, combat])
    assert len(out[0]["surv_ragged"]) == 3 and "surv_ragged" not in out[1] and "surv_ragged" not in run
    assert survival_label(out[0]) is not None
    assert all(len(t["phi_label"]["view"]) == 1 and 0.0 <= t["phi_label"]["y"] <= 1.0 for t in out)
    assert digest(RP.augment_surv_phi([run, combat])) == digest(out)          # no RNG


@pytest.mark.integration
def test_dry_resume_compare_blobs(tmp_path):
    t = torch.arange(4.0)
    orig = {"version": 5, "state": {"w": t}, "opt_sf": {"k": 1}, "muon": {"buf": {}}, "ema": {"w": t}, "sf_x": {"w": t}, "fh_sd": {},
            "config": {"run_dir": "/a", "lr": 1.0}}
    torch.save(orig, tmp_path / "a.pt")
    torch.save({**orig, "config": {"run_dir": "/b", "lr": 1.0}}, tmp_path / "b.pt")
    r = DR.compare_blobs(tmp_path / "a.pt", tmp_path / "b.pt")
    assert r["must_match_ok"] and r["parts"]["config"]["same"]
    torch.save({**orig, "ema": {"w": t + 1}}, tmp_path / "c.pt")
    r = DR.compare_blobs(tmp_path / "a.pt", tmp_path / "c.pt")
    assert not r["must_match_ok"] and r["must_match"]["ema"] is False


@pytest.mark.integration
def test_seed_hook_seeds_global_numpy_in_fresh_interpreters():
    env = {**os.environ, "PYTHONPATH": str(RP.SEED_HOOK), "REFACTOR_GATE_NP_SEED": "0"}
    code = "import numpy as np; print(np.random.random())"
    outs = {subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout for _ in range(2)}
    np.random.seed(0)
    assert outs == {f"{np.random.random()}\n"}


@pytest.mark.integration
def test_host_info_key_is_stable_and_f0b_host_mismatch_compares_structure_only():
    from refactor_gate.common import host_info
    h1, h2 = host_info(), host_info()
    assert h1 == h2 and len(h1["key"]) == 16 and h1["isa"]
    rec = {"params": [["w", [2], "torch.float32"]], "init_digest": "aa", "co_heads_init_digest": "bb", "overrides": {}}
    stub = {"F0-a": {"n_funcs": 55, "n_consts": 36, "funcs": {}, "consts": {}, "class_modules": {"X": "sts2rl.model"}},
            "F0-c": {}, "F0-d": {"namespaces": {}, "switch_groups": []}, "F0-e": {}}
    base = {**stub, "host": {"key": "host-a"}, "F0-b": {"prod": rec}}
    other_init = {**stub, "host": {"key": "host-b"}, "F0-b": {"prod": {**rec, "init_digest": "cc"}}}
    other_shape = {**stub, "host": {"key": "host-b"}, "F0-b": {"prod": {**rec, "params": [["w", [3], "torch.float32"]]}}}
    same_host_init = {**other_init, "host": {"key": "host-a"}}
    assert FP.compare(base, other_init)["F0-b"]["ok"] and "warning" in FP.compare(base, other_init)["F0-b"]
    assert not FP.compare(base, other_shape)["F0-b"]["ok"]
    assert not FP.compare(base, same_host_init)["F0-b"]["ok"]
