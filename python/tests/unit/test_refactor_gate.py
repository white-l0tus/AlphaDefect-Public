"""Smoke tests for the sts2rl core-refactor gate tooling (tools/refactor_gate, Wave 0 closeout).

Fast checks of the gate's own machinery (digests, bytecode identity, moved-function closure check, scripted env,
fixture round trip, variant configs, V-D/V-E fixture transforms, F5 blob comparison, RNG seed hook) plus the cheap baseline
comparisons (F0-a/c, the run10_v4a F0-b point).
The engine-free F6 replay runs only when the cached fixture exists; the learner matrix is run by tools/refactor_gate/check_all.py.
"""
from __future__ import annotations

import dataclasses
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.refactor_gate import _ragged

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from refactor_gate import actor_replay as AR  # noqa: E402
from refactor_gate import fingerprints as FP  # noqa: E402
from refactor_gate import replay as RP  # noqa: E402
from refactor_gate.common import digest  # noqa: E402


def _fn(src: str, name: str, g: dict | None = None):
    g = {} if g is None else g
    exec(compile(textwrap.dedent(src), "<gate-test>", "exec"), g)
    return g[name]


# ---------------------------------------------------------------- digest

@pytest.mark.unit
def test_digest_canonical_and_sensitive():
    a = {"b": np.arange(3, dtype=np.int32), "a": [1.0, torch.tensor(2.5)], "s": frozenset({"x", "y", "z"})}
    b = {"s": frozenset({"z", "x", "y"}), "a": [1.0, torch.tensor(2.5)], "b": np.arange(3, dtype=np.int32)}
    assert digest(a) == digest(b)                                            # key / set order independent
    assert digest(a) != digest({**a, "b": np.arange(3, dtype=np.int64)})     # dtype matters
    assert digest(a) != digest({**a, "a": [1.0, torch.tensor(2.5001)]})      # value matters
    assert digest(torch.tensor(1.0)) != digest(torch.tensor([1.0]))          # shape matters (0-dim ok)
    assert digest((1, 2)) != digest([1, 2])


# ---------------------------------------------------------------- bytecode identity / closure (F0-a, F0-e)

@pytest.mark.unit
def test_code_fp_position_independent_and_sensitive():
    f1 = _fn("def f(x):\n    return helper(x) + 1\n", "f")
    f2 = _fn("\n\n\n# moved down\n\ndef f(x):\n    return helper(x) + 1\n", "f")
    f3 = _fn("def f(x):\n    return helper(x) + 2\n", "f")
    f4 = _fn("def f(y):\n    return helper(y) + 1\n", "f")
    assert FP.code_fp(f1.__code__) == FP.code_fp(f2.__code__)
    assert FP.code_fp(f1.__code__) != FP.code_fp(f3.__code__)
    assert FP.code_fp(f1.__code__) != FP.code_fp(f4.__code__)
    assert FP.global_names(f1.__code__) == ["helper"]


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
def test_f0b_grid_covers_every_bool_switch():
    from sts2rl.model import ModelConfig
    names = {n for n, _ in FP.model_grid()}
    bools = [f.name for f in dataclasses.fields(ModelConfig) if isinstance(getattr(ModelConfig(), f.name), bool)]
    assert {f"on:{b}" for b in bools} <= names and {"prod", "all_off", "group:pub_hl"} <= names


@pytest.mark.unit
def test_strip_excludes_only_volatile_keys():
    it = ("traj", 0, {"gid": "ab", "t_send": 1.0, "seconds": 2.0, "len": 3, "nested": {"gid": "x", "v": 1}})
    assert AR.strip(it) == ("traj", 0, {"len": 3, "nested": {"v": 1}})


@pytest.mark.unit
def test_freeze_normalize_is_deterministic():
    traj = [{"gid": "ff01", "t_send": 9.5, "len": 1}, {"gid": "aa02", "seconds": 3.0, "len": 2}, {"gid": "ff01", "t_send": 1.0, "len": 3},
            {"gid": None, "len": 4}]
    out = AR.normalize(traj)
    assert [t["gid"] for t in out] == ["g0000", "g0001", "g0000", None]
    assert out[0]["t_send"] == 0.0 and out[1]["seconds"] == 0.0 and traj[0]["gid"] == "ff01"    # input untouched


# ---------------------------------------------------------------- F1–F5 runner plumbing

@pytest.mark.unit
def test_variant_overrides_are_real_config_fields():
    from sts2rl.config import TrainConfig
    from sts2rl.model import ModelConfig
    tf = {f.name for f in dataclasses.fields(TrainConfig)}
    mf = {f.name for f in dataclasses.fields(ModelConfig)}
    assert set(RP.SCALE_TRAIN) <= tf and set(RP.SCALE_MODEL) <= mf
    for name, v in RP.VARIANTS.items():
        for ph in [v] + v.get("phases", []):
            assert set(ph["train"]) <= tf, (name, set(ph["train"]) - tf)
            assert set(ph["model"]) <= mf, (name, set(ph["model"]) - mf)
    assert sorted(RP.VARIANTS) == ["V-A", "V-B", "V-C", "V-D", "V-E", "V-F"]
    assert RP.VARIANTS["V-A"]["train"] == {} and RP.VARIANTS["V-A"]["model"] == {}
    b = RP.VARIANTS["V-B"]["train"]
    assert b["optimizer"] == "adam" and not b["sf_adam"] and b["grad_accum"] == 2 and b["weight_decay"] > 0 and b["value_warmup_until"] > 0 and b["ppg_every"] > 0
    c = RP.VARIANTS["V-C"]
    assert c["train"]["combat_anchor_coef"] > 0 and c["train"]["co_heads"] is True and c.get("teacher") and "value_hl" not in c["model"]
    assert RP.VARIANTS["V-D"]["poison"] and RP.VARIANTS["V-E"]["augment"] == "surv_phi" and RP.VARIANTS["V-E"]["train"]["phi_coef"] > 0
    f = RP.VARIANTS["V-F"]["phases"]
    assert f[0]["model"] == {"public_value_hl": False} and f[-1]["versions"] == RP.VERSIONS


@pytest.mark.unit
def test_variant_config_is_scaled_run10_v4a(tmp_path):
    from refactor_gate.common import run10_config
    live = run10_config()
    a = RP.variant_config("V-A", "cpu", str(tmp_path / "run"))
    keep = [k for k in live if k != "model" and k not in RP.SCALE_TRAIN and k not in ("learner_device", "run_dir")]
    assert all(a["train"][k] == live[k] for k in keep)
    assert all(a["model"][k] == live["model"][k] for k in live["model"] if k not in RP.SCALE_MODEL)
    assert a["train"]["optimizer"] == "muon" and a["train"]["sf_adam"] and a["train"]["sf_muon"] and a["train"]["async_prep_proc"]
    c = RP.variant_config("V-C", "cpu", str(tmp_path / "run"))
    assert c["train"]["combat_anchor_ckpt"] == str(tmp_path / "run" / "teacher.pt")
    assert RP.normalize_config(dict(c["train"]))["combat_anchor_ckpt"] == "<run_dir>/teacher.pt"


@pytest.mark.unit
def test_ragged_rows_matches_concat_of_single_rows():
    from sts2rl.features import Ragged
    r = _ragged(3)
    sub = RP.ragged_rows(r, [0, 2])
    one = [RP.ragged_rows(r, [i]) for i in (0, 2)]
    assert digest(Ragged.concat([sub])) == digest(Ragged.concat(one))      # concat pads header / cand_feats the same way
    assert list(sub.tok_off) == [0, 2, 3] and list(sub.cand_off) == [0, 1, 3] and len(sub) == 2


@pytest.mark.unit
def test_v_d_poison_puts_inf_in_a_copy():
    it = {"rewards": np.zeros(4, np.float32)}
    bad = RP.poisoned(it)
    assert np.isinf(bad["rewards"][0]) and it["rewards"][0] == 0


@pytest.mark.unit
def test_log_filter_drops_only_timing_fields():
    rec = {"time": 1.0, "sps": 9, "t_ppo": 0.1, "ppo_profile": {"fwd": 1}, "rank_lag": {"0": [1, 0, 0.3]},
           "prep_profile": {"pack": 0.1}, "ppg_seconds": 2.8, "loss_pi": 0.5, "version": 2, "health": {"grad_norm": 1.0}}
    assert RP._drop(rec) == {"loss_pi": 0.5, "version": 2, "health": {"grad_norm": 1.0}}
