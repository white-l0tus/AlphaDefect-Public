"""Smoke tests for the sts2rl core-refactor gate tooling (tools/refactor_gate, Wave 0A).

Fast checks of the gate's own machinery (digests, bytecode identity, moved-function closure check, scripted env,
fixture round trip, variant configs, RNG seed hook) plus the cheap baseline comparisons (F0-a/c, the prod F0-b point).
The engine-free F6 replay runs only when the cached fixture exists; the learner matrix is run by tools/refactor_gate/check_all.py.
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from refactor_gate import actor_replay as AR  # noqa: E402
from refactor_gate import fingerprints as FP  # noqa: E402
from refactor_gate import replay as RP  # noqa: E402
from refactor_gate.common import BASELINE_DIR, digest, read_json  # noqa: E402

BASE_F0 = BASELINE_DIR / "f0.json"


def _fn(src: str, name: str, g: dict | None = None):
    g = {} if g is None else g
    exec(compile(textwrap.dedent(src), "<gate-test>", "exec"), g)
    return g[name]


# ---------------------------------------------------------------- digest

def test_digest_canonical_and_sensitive():
    a = {"b": np.arange(3, dtype=np.int32), "a": [1.0, torch.tensor(2.5)], "s": frozenset({"x", "y", "z"})}
    b = {"s": frozenset({"z", "x", "y"}), "a": [1.0, torch.tensor(2.5)], "b": np.arange(3, dtype=np.int32)}
    assert digest(a) == digest(b)                                            # key / set order independent
    assert digest(a) != digest({**a, "b": np.arange(3, dtype=np.int64)})     # dtype matters
    assert digest(a) != digest({**a, "a": [1.0, torch.tensor(2.5001)]})      # value matters
    assert digest(torch.tensor(1.0)) != digest(torch.tensor([1.0]))          # shape matters (0-dim ok)
    assert digest((1, 2)) != digest([1, 2])


def test_hash_seed_independent_digest():
    code = ("import sys; sys.path[:0]=[%r,%r]; from refactor_gate.common import digest; "
            "print(digest({'k': frozenset(['a','b','c','d']), 'n': {'x','y'}}))" % (str(ROOT / "tools"), str(ROOT / "python")))
    outs = {subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": s}, capture_output=True, text=True,
                           check=True).stdout for s in ("1", "2", "3")}
    assert len(outs) == 1


# ---------------------------------------------------------------- bytecode identity / closure (F0-a, F0-e)

def test_code_fp_position_independent_and_sensitive():
    f1 = _fn("def f(x):\n    return helper(x) + 1\n", "f")
    f2 = _fn("\n\n\n# moved down\n\ndef f(x):\n    return helper(x) + 1\n", "f")
    f3 = _fn("def f(x):\n    return helper(x) + 2\n", "f")
    f4 = _fn("def f(y):\n    return helper(y) + 1\n", "f")
    assert FP.code_fp(f1.__code__) == FP.code_fp(f2.__code__)
    assert FP.code_fp(f1.__code__) != FP.code_fp(f3.__code__)
    assert FP.code_fp(f1.__code__) != FP.code_fp(f4.__code__)
    assert FP.global_names(f1.__code__) == ["helper"]


def test_closure_detects_rebound_global():
    helper_src = "def helper(x):\n    return x * 2\n"
    body = "def f(x):\n    return helper(x) + K\n"
    g_old = {}; _fn(helper_src, "helper", g_old)
    r_old = FP.func_record(_fn(body, "f", {**g_old, "K": 3}))
    # moved verbatim next to an identical helper and constant: same code and closure
    g_new = {}; _fn(helper_src, "helper", g_new)
    r_new = FP.func_record(_fn(body, "f", {**g_new, "K": 3}))
    assert r_old["code"] == r_new["code"] and r_old["globals"] == r_new["globals"]
    # K resolves to another value / helper missing in the new module: closure differs
    assert FP.func_record(_fn(body, "f", {**g_new, "K": 4}))["globals"]["K"] != r_old["globals"]["K"]
    assert FP.func_record(_fn(body, "f", {"K": 3}))["globals"]["helper"] == "MISSING"


def test_check_moved_reports_identity_move_change_missing(monkeypatch):
    mod_old = types.ModuleType("sts2rl._gate_old"); mod_new = types.ModuleType("sts2rl._gate_new")
    exec(compile("def a(x):\n    return x + 1\n\ndef b(x):\n    return x - 1\n", "<old>", "exec"), mod_old.__dict__)
    for f in (mod_old.a, mod_old.b):
        f.__module__ = mod_old.__name__
    base = {f"{mod_old.__name__}:{q}": FP.func_record(getattr(mod_old, q)) for q in ("a", "b")}
    # new tree: a moved verbatim to _gate_new, b changed in place
    exec(compile("def a(x):\n    return x + 1\n", "<new>", "exec"), mod_new.__dict__)
    mod_new.a.__module__ = mod_new.__name__
    del mod_old.a
    exec(compile("def b(x):\n    return x - 2\n", "<old2>", "exec"), mod_old.__dict__)
    mod_old.b.__module__ = mod_old.__name__
    monkeypatch.setitem(sys.modules, mod_old.__name__, mod_old)
    monkeypatch.setitem(sys.modules, mod_new.__name__, mod_new)
    monkeypatch.setattr(FP, "INVENTORY_MODULES", ())
    rep = FP.check_moved(base)
    assert rep["moved_identical"] == ["sts2rl._gate_old:a -> sts2rl._gate_new:a"]
    assert list(rep["changed"]) == ["sts2rl._gate_old:b"] and rep["changed"]["sts2rl._gate_old:b"]["fields"][0] == "code"
    assert not rep["ok"]
    del mod_new.a
    assert FP.check_moved(base)["missing"] == ["sts2rl._gate_old:a"]


# ---------------------------------------------------------------- F0 against the committed baseline (cheap parts)

@pytest.mark.skipif(not BASE_F0.exists(), reason="no baseline/f0.json")
def test_f0a_frozen_zone_matches_baseline():
    import json
    cur = json.loads(json.dumps(FP.f0a()))
    base = read_json(BASE_F0)["F0-a"]
    assert cur["n_funcs"] == FP.N_FROZEN_FUNCS == 55 and cur["n_consts"] == FP.N_FROZEN_CONSTS == 36
    assert set(cur["funcs"]) == set(base["funcs"])
    assert [k for k in cur["funcs"] if cur["funcs"][k] != base["funcs"][k]] == []
    assert cur["consts"] == base["consts"]
    assert set(cur["class_modules"].values()) == {"sts2rl.model"}


@pytest.mark.skipif(not BASE_F0.exists(), reason="no baseline/f0.json")
def test_f0c_configs_and_f0b_prod_init_match_baseline():
    import json
    base = read_json(BASE_F0)
    assert json.loads(json.dumps(FP.f0c())) == base["F0-c"]
    prod = dict(FP.model_grid())["prod"]
    rec = FP.net_record(prod); rec["overrides"] = prod
    rec = json.loads(json.dumps(rec))
    assert rec == base["F0-b"]["prod"]
    assert "error" not in rec and rec["n_state"] > 0


def test_f0b_grid_covers_every_bool_switch():
    from sts2rl.model import ModelConfig
    names = {n for n, _ in FP.model_grid()}
    bools = [f.name for f in dataclasses.fields(ModelConfig) if isinstance(getattr(ModelConfig(), f.name), bool)]
    assert {f"on:{b}" for b in bools} <= names and {"prod", "all_off", "group:pub_hl"} <= names


# ---------------------------------------------------------------- F6 scripted env / fixture round trip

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


def test_strip_excludes_only_volatile_keys():
    it = ("traj", 0, {"gid": "ab", "t_send": 1.0, "seconds": 2.0, "len": 3, "nested": {"gid": "x", "v": 1}})
    assert AR.strip(it) == ("traj", 0, {"len": 3, "nested": {"v": 1}})


def test_freeze_normalize_is_deterministic():
    traj = [{"gid": "ff01", "t_send": 9.5, "len": 1}, {"gid": "aa02", "seconds": 3.0, "len": 2}, {"gid": "ff01", "t_send": 1.0, "len": 3},
            {"gid": None, "len": 4}]
    out = AR.normalize(traj)
    assert [t["gid"] for t in out] == ["g0000", "g0001", "g0000", None]
    assert out[0]["t_send"] == 0.0 and out[1]["seconds"] == 0.0 and traj[0]["gid"] == "ff01"    # input untouched


@pytest.mark.skipif(not (AR.stream_path().exists() and (BASELINE_DIR / "f6.json").exists()), reason="no cached actor stream fixture")
def test_f6_replay_matches_baseline():
    base = read_json(BASELINE_DIR / "f6.json")
    stream = AR.load_stream(AR.stream_path())
    assert digest(stream["streams"]) == base["stream"]["content_digest"]
    items, sent = AR.replay_once(stream)
    s = AR.summarize(items, sent)
    assert s["n_errors"] == 0 and s["n_traj"] > 0
    assert s["items_digest"] == base["replay"]["items_digest"]
    assert s["requests_digest"] == base["replay"]["requests_digest"]


# ---------------------------------------------------------------- F1/F2/F4 runner plumbing

def test_variant_overrides_are_real_config_fields():
    from sts2rl.config import TrainConfig
    from sts2rl.model import ModelConfig
    tf = {f.name for f in dataclasses.fields(TrainConfig)}
    mf = {f.name for f in dataclasses.fields(ModelConfig)}
    assert set(RP.COMMON_TRAIN) <= tf and set(RP.COMMON_MODEL) <= mf and set(RP.ALL_OFF_MODEL) <= mf
    for name, v in RP.VARIANTS.items():
        assert set(v["train"]) <= tf, (name, set(v["train"]) - tf)
        assert set(v["model"]) <= mf, (name, set(v["model"]) - mf)
    assert sorted(RP.VARIANTS) == ["V-A", "V-B", "V-C", "V-D", "V-E", "V-F"]
    assert RP.VARIANTS["V-C"]["train"]["co_heads"] is True and RP.VARIANTS["V-C"]["model"]["value_hl"] is False


def test_child_argv_round_trips_through_from_args(tmp_path):
    from sts2rl.config import TrainConfig
    cfgd = RP.variant_config("V-E", "cpu,cpu", str(tmp_path / "run"))
    cfg = TrainConfig.from_args(RP.child_argv(cfgd, tmp_path / "cfg.json"))
    assert cfg.learner_device == "cpu,cpu" and cfg.model.xmem_layers == (1,) and cfg.model.typed_stem
    assert cfg.batch_steps == RP.BATCH_STEPS and cfg.total_steps == RP.BATCH_STEPS * RP.VERSIONS and cfg.max_policy_lag >= 10 ** 6
    assert cfg.character == "FOOL" and cfg.model.n_zones == 19


def test_log_filter_drops_only_timing_fields():
    rec = {"time": 1.0, "sps": 9, "t_ppo": 0.1, "ppo_profile": {"fwd": 1}, "rank_lag": {"0": [1, 0, 0.3]},
           "prep_profile": {"pack": 0.1}, "ppg_seconds": 2.8, "loss_pi": 0.5, "version": 2, "health": {"grad_norm": 1.0}}
    assert RP._drop(rec) == {"loss_pi": 0.5, "version": 2, "health": {"grad_norm": 1.0}}


def test_seed_hook_seeds_global_numpy_in_fresh_interpreters():
    env = {**os.environ, "PYTHONPATH": str(RP.SEED_HOOK), "REFACTOR_GATE_NP_SEED": "0"}
    code = "import numpy as np; print(np.random.random())"
    outs = {subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout for _ in range(2)}
    np.random.seed(0)
    assert outs == {f"{np.random.random()}\n"}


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
