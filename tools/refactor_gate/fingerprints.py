"""F0 static fingerprints for the sts2rl core refactor (Wave 0A).

  F0-a  frozen zone of sts2rl/model.py (§4.3 grade C): 56 functions (bytecode + AST + defaults + global-name closure),
        the 36 module constants they read (value digests; the read set itself must stay exactly these 36),
        zone extras _install_ca_eager / ModelConfig, and ``__module__ == "sts2rl.model"`` for every frozen function and class.
  F0-b  PolicyValueNet parameter / buffer / state_dict order + ``seed=0`` initial-state hash over a config grid
        (run10_v4a prod model, all-off, default, and all-off + each bool switch incl. the 14 SWITCH_GROUPS / the pub_hl group).
  F0-c  TrainConfig (301) / ModelConfig (50) field names, order, defaults, annotations, and ``to_dict()`` JSON bytes
        (defaults and the run10_v4a config through ``TrainConfig.from_args(["--config", ...])``).
  F0-d  namespace inventory of sts2rl.train / model / actor (facade completeness) + fresh-interpreter import
        of every sts2rl module (circular-import check).
  F0-e  inventory of every function defined in the core modules (bytecode/AST identity + resolved free-name
        closure), used to verify that moved functions are byte-identical and still see the same globals.

Usage (tree under test = --root, default this checkout):
  python tools/refactor_gate/fingerprints.py snapshot  [--root R] [--out baseline/f0.json]
  python tools/refactor_gate/fingerprints.py check     [--root R] [--baseline baseline/f0.json] [--moves moves.json]

  python tools/refactor_gate/fingerprints.py expect    [--root R] --key sts2rl.ddp:read_fields --reason "..."

``baseline/expected_changes.json`` (Wave 1Z+) pins *intended* edits of an inventoried function (design §5.2: the M3 swap in
``train.main``, the ``ddp.py`` import relocation). Each entry holds the exact new record (code / AST / defaults / resolved globals)
of that function on the tree that made the change; F0-e accepts the function only if it equals the baseline record (unchanged) or
that pinned record exactly. Any further edit fails again until the entry is re-pinned with ``expect`` (one entry per function,
with the reason and the changed globals spelled out for review). The baseline itself (f0.json) is never rewritten for this.

``moves.json`` (optional, for Wave 1+) maps an old location to the new one, e.g.
  {"sts2rl.train:gae": "sts2rl.ppo_math:gae", "sts2rl.model:load_state": "sts2rl.ckpt:load_state"}
Functions missing from their old module and not listed in moves are searched in every loaded sts2rl module by qualname.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import dataclasses
import dis
import importlib
import inspect
import json
import subprocess
import sys
import textwrap
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refactor_gate.common import BASELINE_DIR, child_env, digest, host_info, read_json, use_root, write_json  # noqa: E402

# ---------------------------------------------------------------- frozen zone definition (F0-a, design §4.3 grade C / §6.1)
# 56 functions = _mha + CandAttnBlock (2) + XRead (3) + PolicyValueNet (40, incl. forward_actor) + _split_v11.._split_v13 (8) + _split + _zero_sum.
# 36 constants = exactly the module globals those 56 functions read that are not callables / modules / classes
# (§6.1 "그 함수들이 읽는 모듈 상수 36개"): 34 defined in model.py + N_POOLS (from features) + UNK_ID (read by _vemb; §4.3 moves
# its definition to model_state.py in Wave 1, the value read by the frozen bytecode must stay). CA_BUCKETS / CA_BUCKETS_NOCROSS
# are NOT read by frozen code (grade B, batch layout) and are tracked by F0-e through their readers.
# Zone extras (§4.3 grade C, outside the 56 count): _install_ca_eager (patches PolicyValueNet._ca_stack_eager) and ModelConfig
# (fields / defaults are F0-c; its module must stay sts2rl.model).
# Batch/layout helpers (packed_meta, cand_attn_meta, batch_to, ...) and checkpoint/vocab helpers (load_state, zero_new_vocab, ...)
# are movable: they are tracked by the F0-e inventory instead.
FROZEN_CLASSES = ("CandAttnBlock", "XRead", "PolicyValueNet")
FROZEN_FUNCS_TOP = ("_mha", "_split_v11", "_split_v19", "_split_v18", "_split_v17", "_split_v16", "_split_v15", "_split_v14",
                    "_split_v13", "_split", "_zero_sum")
FROZEN_CONSTS = ("BUY", "CARD", "COMBAT_STAT", "CREATURE", "FUT_CODES", "GLOBAL", "ID_ROLES", "MAP_NODE", "MINIGAME_CELL", "MOVE",
                 "N_POOLS", "OPTION", "ORB", "ORC_SLOTS", "ORC_SUBS", "PLE_CAND_COLS", "PLE_EDGES", "PLE_TOK_COLS", "POWER", "RCY_C",
                 "RCY_S", "RELIC", "ROUTE_SUMMARY", "SELECTED_CARD", "SPHERE_CELL", "STEM_F", "STEM_TYPES", "SURV_BINS",
                 "SURV_MILESTONES", "UNK_ID", "V29_CF", "V29_KINDS", "V29_TF", "XM_OWNERS", "XM_ROLES", "XM_SUBS")
FROZEN_EXTRA_FUNCS = ("_install_ca_eager",)
FROZEN_EXTRA_CLASSES = ("ModelConfig",)
N_FROZEN_FUNCS, N_FROZEN_CONSTS = 56, 36
# Design §4.7 namespace counts at a743fdb (module globals without dunders); F0-d records and checks the live counts.
DESIGN_NAMESPACE_COUNTS = {"sts2rl.train": 159, "sts2rl.model": 92, "sts2rl.actor": 110}

# Modules whose functions are inventoried for F0-e (anything Wave 1 may move out of / within).
INVENTORY_MODULES = ("sts2rl.train", "sts2rl.model", "sts2rl.actor", "sts2rl.config", "sts2rl.ddp", "sts2rl.ddp_learner")
FACADE_MODULES = ("sts2rl.train", "sts2rl.model", "sts2rl.actor")

# Copy of train.SWITCH_GROUPS keys at a743fdb (checked against the live constant in F0-d).
SWITCH_KEYS = ("future_content", "value_hl", "combat_aux", "macro_attend", "oracle", "obs_v26", "obs_v27", "recycle", "obs_v29",
               "cand_attn", "unified_cand", "xmem_attn", "typed_stem", "survival_head")
# Flags that only matter together with a parent switch.
FLAG_PARENTS = {"cand_attn_cross": ("cand_attn",), "cand_edge_bias": ("cand_attn",), "cand_zero_sum": ("cand_attn",),
                "hl_detach": ("value_hl",), "fh_detach": ("future_head",), "public_value_hl": ("public_value_head", "value_hl"),
                "pub_val_stop_grad": ("public_value_head",)}
# Extra settings a switch needs to be constructible at the default depth (layers=2).
FLAG_EXTRA = {"xmem_attn": {"xmem_layers": (1,)}}


def prod_model() -> dict:
    """run10_v4a ModelConfig overrides (full size: d=256, 8 layers; design B.1/B.3: 296 tensors, 8 buffers, 297 state keys)."""
    from refactor_gate.common import run10_config
    return dict(run10_config()["model"])


# Module-level cells the code mutates at run time (design §2.5): list / set cells, re-bound flags and timers. Their identity is
# their type, not their current value — otherwise a fingerprint taken in a warm process (a pytest worker that already built a
# CaTail flips _CA_EAGER to [True]) differs from a fresh one. Constant containers (_NEW_HEADS, EXPLORE_KINDS, ...) keep value digests.
RUNTIME_STATE = frozenset({"_GC2", "_gc2_start", "_REMAP_SEEN", "_CA_EAGER", "_CA_EAGER_LOCK", "_weights_mtime", "_DEDUP_MODE",
                           "_cur_version", "_FH_LABELS", "_CO_LABELS", "_STOP", "_pipe_seq"})


# ---------------------------------------------------------------- code identity helpers (shared by F0-a / F0-e)

def code_fp(co: types.CodeType) -> str:
    """Position-independent bytecode fingerprint (no filename / line table / qualname); nested code recursed."""
    consts = []
    for c in co.co_consts:
        consts.append(("code", code_fp(c)) if isinstance(c, types.CodeType) else (type(c).__name__, repr(c)))
    return digest([co.co_name, co.co_argcount, co.co_posonlyargcount, co.co_kwonlyargcount, co.co_nlocals, co.co_flags,
                   co.co_code, list(co.co_names), list(co.co_varnames), list(co.co_freevars), list(co.co_cellvars),
                   getattr(co, "co_exceptiontable", b""), consts])


def global_names(co: types.CodeType) -> list[str]:
    """Names read as globals (LOAD_GLOBAL / LOAD_NAME / STORE_GLOBAL), nested code included, sorted."""
    out = set()
    stack = [co]
    while stack:
        c = stack.pop()
        for ins in dis.get_instructions(c):
            if ins.opname in ("LOAD_GLOBAL", "LOAD_NAME", "STORE_GLOBAL", "DELETE_GLOBAL"):
                out.add(ins.argval)
        stack.extend(x for x in c.co_consts if isinstance(x, types.CodeType))
    return sorted(out)


def ast_fp(fn) -> str | None:
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return None
    node = ast.parse(src).body[0]
    return digest(ast.dump(node, annotate_fields=True, include_attributes=False))


def ident(obj) -> str:
    """Location-independent identity of a global a function resolves to (moved helpers keep the same identity)."""
    if isinstance(obj, types.ModuleType):
        return f"module:{obj.__name__}"
    if isinstance(obj, types.FunctionType):
        return f"func:{obj.__qualname__}:{code_fp(obj.__code__)[:16]}"
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return f"builtin:{getattr(obj, '__module__', None)}.{obj.__qualname__}"
    if isinstance(obj, type):
        mod = obj.__module__
        # sts2rl / sts2env classes may move between modules; third-party classes are pinned by module
        return f"class:{obj.__qualname__}" if mod.split(".")[0] in ("sts2rl", "sts2env") else f"class:{mod}.{obj.__qualname__}"
    if isinstance(obj, (int, float, str, bytes, bool, tuple, frozenset, type(None), dict, list, set)):
        try:
            return f"val:{type(obj).__name__}:{digest(obj)[:16]}"
        except Exception:
            pass
    if callable(obj) and hasattr(obj, "__qualname__"):
        return f"callable:{type(obj).__name__}:{getattr(obj, '__module__', '?')}.{obj.__qualname__}"
    return f"obj:{type(obj).__module__}.{type(obj).__qualname__}"


def resolve(fn, name: str) -> str:
    g = fn.__globals__
    if name in g:
        return f"state:{type(g[name]).__name__}" if name in RUNTIME_STATE else ident(g[name])
    if hasattr(builtins, name):
        return ident(getattr(builtins, name))
    return "MISSING"


def unwrap(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def func_record(fn, *, closure: bool = True) -> dict:
    fn = unwrap(fn)
    co = fn.__code__
    rec = {"qualname": fn.__qualname__, "module": fn.__module__, "code": code_fp(co), "ast": ast_fp(fn),
           "defaults": digest([repr(fn.__defaults__), repr(sorted((fn.__kwdefaults__ or {}).items()))])}
    if closure:
        rec["globals"] = {n: resolve(fn, n) for n in global_names(co)}
    return rec


def module_functions(mod) -> dict[str, object]:
    """qualname -> function for every function / method defined in ``mod`` (by __module__), properties included."""
    out = {}
    for obj in vars(mod).values():
        if isinstance(obj, types.FunctionType) and obj.__module__ == mod.__name__:
            out[obj.__qualname__] = obj
        elif isinstance(obj, type) and obj.__module__ == mod.__name__:
            for v in vars(obj).values():
                for f in ((v.fget, v.fset, v.fdel) if isinstance(v, property) else (getattr(v, "__func__", v),)):
                    if isinstance(f, types.FunctionType) and f.__module__ == mod.__name__:
                        out[f.__qualname__] = f
    return out


# ---------------------------------------------------------------- F0-a

def frozen_funcs() -> dict:
    import sts2rl.model as M
    funcs = {name: getattr(M, name) for name in FROZEN_FUNCS_TOP}
    for cname in FROZEN_CLASSES:
        for v in vars(getattr(M, cname)).values():
            if isinstance(v, types.FunctionType):
                funcs[v.__qualname__] = v
    return funcs


def read_constants(funcs) -> list[str]:
    """Module globals the frozen functions read that hold plain values (not callables, modules or classes)."""
    import sts2rl.model as M
    used = set()
    for f in funcs.values():
        used |= set(global_names(unwrap(f).__code__))
    return sorted(n for n in used if n in vars(M) and not callable(getattr(M, n)) and not isinstance(getattr(M, n), types.ModuleType))


def f0a() -> dict:
    import sts2rl.model as M
    funcs = frozen_funcs()
    consts = {}
    for name in FROZEN_CONSTS:
        v = getattr(M, name, "<MISSING>")
        consts[name] = {"type": type(v).__name__, "repr": repr(v)[:200], "digest": digest(v)}
    extras = {name: func_record(getattr(M, name)) for name in FROZEN_EXTRA_FUNCS if hasattr(M, name)}
    read = read_constants(funcs)
    return {"n_funcs": len(funcs), "n_consts": len(consts),
            "class_modules": {c: getattr(M, c).__module__ for c in FROZEN_CLASSES + FROZEN_EXTRA_CLASSES},
            "funcs": {q: func_record(f) for q, f in sorted(funcs.items())}, "consts": consts, "extras": extras,
            "read_consts": read, "read_consts_match": read == sorted(FROZEN_CONSTS)}


# ---------------------------------------------------------------- F0-b

def model_grid() -> list[tuple[str, dict]]:
    from sts2rl.model import ModelConfig
    bools = [f.name for f in dataclasses.fields(ModelConfig) if isinstance(getattr(ModelConfig(), f.name), bool)]
    off = {k: False for k in bools}
    grid = [("prod", {**off, **prod_model()}), ("all_off", dict(off)), ("default", {})]
    for k in bools:
        cfg = dict(off)
        for p in FLAG_PARENTS.get(k, ()):
            cfg[p] = True
        cfg[k] = True
        cfg.update(FLAG_EXTRA.get(k, {}))
        grid.append((f"on:{k}", cfg))
    grid.append(("group:pub_hl", {**off, "public_value_head": True, "value_hl": True, "public_value_hl": True}))
    return grid


def net_record(overrides: dict) -> dict:
    import torch
    from sts2rl.model import CombatOutcomeHeads, ModelConfig, PolicyValueNet
    cfg = ModelConfig(**{k: tuple(v) if isinstance(getattr(ModelConfig(), k, None), tuple) else v for k, v in overrides.items()})
    torch.manual_seed(0)
    net = PolicyValueNet(cfg)
    sd = net.state_dict()
    rec = {"params": [[n, list(p.shape), str(p.dtype)] for n, p in net.named_parameters()],
           "buffers": [[n, list(b.shape), str(b.dtype)] for n, b in net.named_buffers()],
           "state_keys_digest": digest(list(sd.keys())), "n_state": len(sd),
           "init_digest": digest([(k, v) for k, v in sd.items()]),
           "param_order_digest": digest([n for n, _ in net.named_parameters()])}
    torch.manual_seed(0)
    rec["co_heads_init_digest"] = digest(list(CombatOutcomeHeads(cfg.d).state_dict().items()))
    return rec


FULL_LISTS = ("prod", "all_off", "default")     # other grid points keep digests + counts only (keeps f0.json small)


def f0b() -> dict:
    out = {}
    for name, ov in model_grid():
        try:
            r = net_record(ov)
            if name not in FULL_LISTS:
                r["n_params"], r["n_buffers"] = len(r["params"]), len(r["buffers"])
                r["params"], r["buffers"] = digest(r["params"]), digest(r["buffers"])
        except Exception as e:      # an invalid combination is recorded as such (and must stay invalid)
            r = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        r["overrides"] = ov
        out[name] = r
    return out


# ---------------------------------------------------------------- F0-c

def _default_repr(f) -> str:
    if f.default is not dataclasses.MISSING:
        return repr(f.default)
    if f.default_factory is not dataclasses.MISSING:
        v = f.default_factory()
        return f"factory:{type(v).__name__}:{digest(dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v)[:16]}"
    return "<required>"


def f0c() -> dict:
    from sts2rl.config import TrainConfig
    from sts2rl.model import ModelConfig
    out = {}
    for cls in (TrainConfig, ModelConfig):
        out[cls.__name__] = {"module": cls.__module__,
                             "fields": [[f.name, str(f.type), _default_repr(f)] for f in dataclasses.fields(cls)]}
    td = json.dumps(TrainConfig().to_dict(), ensure_ascii=False).encode()
    out["TrainConfig.to_dict"] = {"sha256": digest(td), "bytes": len(td)}
    pa = json.dumps(TrainConfig.from_args([]).to_dict(), ensure_ascii=False).encode()
    out["TrainConfig.from_args([]).to_dict"] = {"sha256": digest(pa), "same_as_default": pa == td}
    pc = TrainConfig.from_args(["--character", "FOOL", "--optimizer", "muon", "--sf-adam", "True", "--model-d", "256",
                                "--model-value-hl", "True", "--model-xmem-layers", "1,3"])
    out["TrainConfig.from_args(sample).to_dict"] = {"sha256": digest(json.dumps(pc.to_dict(), ensure_ascii=False).encode())}
    out["ModelConfig.asdict"] = {"sha256": digest(json.dumps(dataclasses.asdict(ModelConfig()), ensure_ascii=False).encode())}
    # §6.1: to_dict() of the live (run10_v4a) config through the real CLI path, as main() writes it to config.json
    from refactor_gate.common import BASE_CONFIG
    pr = TrainConfig.from_args(["--config", str(BASE_CONFIG)]).to_dict()
    pb = json.dumps(pr, ensure_ascii=False, indent=2).encode()
    out["TrainConfig.from_args(run10_v4a).to_dict"] = {"sha256": digest(pb), "bytes": len(pb),
                                                       "top_keys_in_field_order": list(pr) == [f.name for f in dataclasses.fields(TrainConfig)]}
    out["counts"] = {"TrainConfig": len(dataclasses.fields(TrainConfig)), "ModelConfig": len(dataclasses.fields(ModelConfig))}
    return out


# ---------------------------------------------------------------- F0-d

def namespace(modname: str) -> dict[str, str]:
    mod = importlib.import_module(modname)
    return {k: (f"state:{type(v).__name__}" if k in RUNTIME_STATE else ident(v))
            for k, v in sorted(vars(mod).items()) if not (k.startswith("__") and k.endswith("__"))}


def sts2rl_modules(root: Path) -> list[str]:
    return ["sts2rl"] + sorted(f"sts2rl.{p.stem}" for p in (root / "python" / "sts2rl").glob("*.py") if p.stem != "__init__")


def import_check(root: Path, jobs: int = 4) -> dict[str, str]:
    """Each sts2rl module imported alone in a fresh interpreter (catches circular imports a warm process hides)."""
    env = child_env(root)

    def one(m):
        p = subprocess.run([sys.executable, "-c", f"import {m}"], cwd=str(root / "python"), env=env, capture_output=True, text=True, timeout=300)
        return m, "ok" if p.returncode == 0 else ("FAIL: " + p.stderr.strip().splitlines()[-1][:300] if p.stderr.strip() else "FAIL")

    with ThreadPoolExecutor(jobs) as ex:
        return dict(sorted(ex.map(one, sts2rl_modules(root))))


def f0d(root: Path, with_imports: bool = True) -> dict:
    import sts2rl.train as T
    out = {"namespaces": {m: namespace(m) for m in FACADE_MODULES},
           "name_counts": {m: len(namespace(m)) for m in FACADE_MODULES}, "design_name_counts": DESIGN_NAMESPACE_COUNTS,
           "switch_groups": [list(x) for x in T.SWITCH_GROUPS],
           "switch_keys_match": tuple(k for _, k in T.SWITCH_GROUPS) == SWITCH_KEYS}
    if with_imports:
        out["imports"] = import_check(root)
    return out


# ---------------------------------------------------------------- F0-e

def f0e() -> dict:
    inv = {}
    for m in INVENTORY_MODULES:
        mod = importlib.import_module(m)
        for q, f in sorted(module_functions(mod).items()):
            inv[f"{m}:{q}"] = func_record(f)
    return inv


def snapshot(root: Path, with_imports: bool = True) -> dict:
    import torch
    return {"tool": "refactor_gate.fingerprints/1", "python": sys.version.split()[0], "torch": torch.__version__, "host": host_info(),
            "F0-a": f0a(), "F0-b": f0b(), "F0-c": f0c(), "F0-d": f0d(root, with_imports), "F0-e": f0e()}


# ---------------------------------------------------------------- comparison

def _find_moved(qualname: str) -> list[str]:
    hits = []
    for m in sorted(sys.modules):
        mod = sys.modules[m]
        if m.split(".")[0] != "sts2rl" or mod is None:
            continue
        if module_functions(mod).get(qualname) is not None:
            hits.append(f"{m}:{qualname}")
    return hits


def _locate(key: str):
    m, q = key.split(":", 1)
    try:
        mod = importlib.import_module(m)
    except ImportError:
        return None
    return module_functions(mod).get(q)


EXPECTED_FILE = BASELINE_DIR / "expected_changes.json"
RECORD_KEYS = ("code", "ast", "defaults", "globals")


def check_moved(base_inv: dict, moves: dict[str, str] | None = None, expected: dict | None = None) -> dict:
    """F0-e: every baseline function is identical where it was, or identical where it moved (code, AST, defaults, closure),
    or equals the record pinned for it in expected_changes.json (an intended, reviewed edit)."""
    moves = dict(moves or {})
    expected = {k: v for k, v in (expected or {}).items() if not k.startswith("_")}
    for m in sorted({k.split(":")[0] for k in moves.values()} | set(INVENTORY_MODULES)):
        try:
            importlib.import_module(m)
        except ImportError:
            pass
    rep = {"identical": 0, "moved_identical": [], "expected_changed": [], "expected_unmet": [], "changed": {}, "missing": [], "ambiguous": {}}
    for key, rec in base_inv.items():
        target = moves.get(key, key)
        f = _locate(target)
        if f is None and key not in moves:
            hits = [h for h in _find_moved(key.split(":", 1)[1]) if h != key]
            if len(hits) == 1:
                target, f = hits[0], _locate(hits[0])
            elif len(hits) > 1:
                rep["ambiguous"][key] = hits
                continue
        if f is None:
            rep["missing"].append(key)
            continue
        cur = func_record(f)
        diffs = [k for k in ("code", "ast", "defaults") if cur[k] != rec[k]]
        gdiff = {n: [rec["globals"].get(n), cur["globals"].get(n)] for n in sorted(set(rec["globals"]) | set(cur["globals"]))
                 if rec["globals"].get(n) != cur["globals"].get(n)}
        if gdiff:
            diffs.append("globals")
        exp = expected.get(key)
        if diffs and exp is not None and exp.get("at", key) == target and {k: cur[k] for k in RECORD_KEYS} == exp["record"]:
            rep["expected_changed"].append(key)
            continue
        if exp is not None and not diffs:
            rep["expected_unmet"].append(key)          # pinned edit not present (tree older than the pin): unchanged is fine
        if diffs:
            rep["changed"][key] = {"at": target, "fields": diffs, **({"globals": gdiff} if gdiff else {})}
        elif target != key:
            rep["moved_identical"].append(f"{key} -> {target}")
        else:
            rep["identical"] += 1
    rep["ok"] = not (rep["changed"] or rep["missing"] or rep["ambiguous"])
    return rep


def compare(base: dict, cur: dict, moves: dict | None = None, expected: dict | None = None) -> dict:
    res = {}
    a0, a1 = base["F0-a"], cur["F0-a"]
    fa = {"n_funcs": [a0["n_funcs"], a1["n_funcs"]], "n_consts": [a0["n_consts"], a1["n_consts"]],
          "func_diff": sorted(k for k in set(a0["funcs"]) | set(a1["funcs"]) if a0["funcs"].get(k) != a1["funcs"].get(k)),
          "const_diff": sorted(k for k in a0["consts"] if a0["consts"][k] != a1["consts"].get(k)),
          "module_ok": all(v == "sts2rl.model" for v in a1["class_modules"].values())
                       and all(f["module"] == "sts2rl.model" for f in a1["funcs"].values())}
    fa["extras_diff"] = sorted(k for k in set(a0.get("extras", {})) | set(a1.get("extras", {})) if a0.get("extras", {}).get(k) != a1.get("extras", {}).get(k))
    fa["read_consts_match"] = a1.get("read_consts_match", False)
    fa["ok"] = (a1["n_funcs"] == N_FROZEN_FUNCS and a1["n_consts"] == N_FROZEN_CONSTS and not fa["func_diff"]
                and not fa["const_diff"] and fa["module_ok"] and not fa["extras_diff"] and fa["read_consts_match"])
    res["F0-a"] = fa
    # F0-b holds init digests (torch CPU RNG kernels): only comparable on the same host key; F0-a/c/d/e are static
    b0, b1 = base["F0-b"], cur["F0-b"]
    same_host = base.get("host", {}).get("key") == cur.get("host", {}).get("key")
    fb = {"diff": sorted(k for k in set(b0) | set(b1) if b0.get(k) != b1.get(k)), "n": len(b1), "same_host": same_host}
    # structure (param / buffer names, shapes, order) is host independent and always compared
    fb["structure_diff"] = sorted(k for k in set(b0) | set(b1)
                                  if {kk: vv for kk, vv in (b0.get(k) or {}).items() if "init_digest" not in kk}
                                  != {kk: vv for kk, vv in (b1.get(k) or {}).items() if "init_digest" not in kk})
    fb["ok"] = not fb["diff"] if same_host else not fb["structure_diff"]
    if not same_host:
        fb["warning"] = (f"baseline host {base.get('host', {}).get('key')} != current {cur.get('host', {}).get('key')}: "
                         "init digests not compared (use check_all.py --ref-root for a same-host A/B)")
    res["F0-b"] = fb
    c0, c1 = base["F0-c"], cur["F0-c"]
    fc = {"diff": sorted(k for k in set(c0) | set(c1) if c0.get(k) != c1.get(k))}
    fc["ok"] = not fc["diff"]
    res["F0-c"] = fc
    # F0-d: facade completeness (names may be re-exports of moved objects, identities must match) + imports
    d0, d1 = base["F0-d"], cur["F0-d"]
    missing, changed, added = {}, {}, {}
    for m, ns0 in d0["namespaces"].items():
        ns1 = d1["namespaces"].get(m, {})
        missing[m] = sorted(k for k in ns0 if k not in ns1)
        changed[m] = {k: [ns0[k], ns1[k]] for k in ns0 if k in ns1 and ns0[k] != ns1[k]}
        added[m] = sorted(k for k in ns1 if k not in ns0)
    imp_fail = {m: s for m, s in d1.get("imports", {}).items() if s != "ok"}
    # a facade name whose new identity is exactly a pinned intended edit (expected_changes.json) is accepted, not "changed"
    pinned = {f"func:{k.split(':', 1)[1]}:{v['record']['code'][:16]}" for k, v in (expected or {}).items() if not k.startswith("_")}
    exp_ns = {m: sorted(k for k, (_, new) in v.items() if new in pinned) for m, v in changed.items()}
    changed = {m: {k: v for k, v in c.items() if k not in exp_ns[m]} for m, c in changed.items()}
    fd = {"missing": {m: v for m, v in missing.items() if v}, "changed": {m: v for m, v in changed.items() if v},
          "expected_changed": {m: v for m, v in exp_ns.items() if v},
          "added": {m: v for m, v in added.items() if v}, "import_failures": imp_fail,
          "switch_groups_same": d0["switch_groups"] == d1["switch_groups"]}
    fd["ok"] = not fd["missing"] and not fd["changed"] and not imp_fail and fd["switch_groups_same"]
    res["F0-d"] = fd
    res["F0-e"] = check_moved(base["F0-e"], moves, expected)
    res["ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("snapshot", "check", "expect"))
    ap.add_argument("--root", default=None, help="tree under test (default: this checkout)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline", default=str(BASELINE_DIR / "f0.json"))
    ap.add_argument("--moves", default=None, help="JSON {old 'mod:qualname': new 'mod:qualname'} for F0-e")
    ap.add_argument("--no-imports", action="store_true", help="skip the fresh-interpreter import sweep (F0-d)")
    ap.add_argument("--expected", default=str(EXPECTED_FILE), help="pinned intended edits (F0-e); 'none' to ignore")
    ap.add_argument("--key", action="append", default=[], help="expect: 'mod:qualname' of an inventoried function to pin (repeatable)")
    ap.add_argument("--reason", default=None, help="expect: why the function changed (required)")
    a = ap.parse_args(argv)
    root = use_root(a.root)
    exp_path = None if a.expected == "none" else Path(a.expected)
    expected = read_json(exp_path) if exp_path is not None and exp_path.exists() else {}
    if a.cmd == "expect":
        if not a.key or not a.reason:
            ap.error("expect needs --key and --reason")
        base_inv = read_json(a.baseline)["F0-e"]
        for key in a.key:
            f = _locate(key)
            if f is None:
                ap.error(f"{key}: no such function in this tree")
            cur = func_record(f)
            # not inventoried by F0-e (e.g. muon.select re-exported as train.muon_select): pinned for the F0-d facade identity only
            old = base_inv.get(key) or {"code": None, "ast": None, "defaults": None, "globals": {}}
            gdiff = {n: [old["globals"].get(n), cur["globals"].get(n)] for n in sorted(set(old["globals"]) | set(cur["globals"]))
                     if old["globals"].get(n) != cur["globals"].get(n)}
            expected[key] = {"reason": a.reason, "inventoried": key in base_inv, "fields": [k for k in ("code", "ast", "defaults") if cur[k] != old[k]] + (["globals"] if gdiff else []),
                             "globals_diff": gdiff, "record": {k: cur[k] for k in RECORD_KEYS}}
        expected = {"_doc": "F0-e pinned intended edits (fingerprints.py expect). See README 'Wave 1 사용법'.",
                    **{k: v for k, v in sorted(expected.items()) if not k.startswith("_")}}
        write_json(exp_path or EXPECTED_FILE, expected)
        print(json.dumps({k: {"fields": expected[k]["fields"], "globals_diff": expected[k]["globals_diff"]} for k in a.key}, ensure_ascii=False, indent=1))
        return 0
    snap = snapshot(root, with_imports=not a.no_imports)
    if a.cmd == "snapshot":
        out = Path(a.out or BASELINE_DIR / "f0.json")
        write_json(out, snap)
        print(json.dumps({"out": str(out), "digest": digest(json.loads(json.dumps(snap))), "n_funcs": snap["F0-a"]["n_funcs"],
                          "n_consts": snap["F0-a"]["n_consts"], "grid": len(snap["F0-b"]), "inventory": len(snap["F0-e"])}))
        return 0
    base = read_json(a.baseline)
    snap = json.loads(json.dumps(snap, ensure_ascii=False))     # compare in JSON form (tuples -> lists, like the baseline)
    if a.no_imports:
        base["F0-d"].pop("imports", None)
    res = compare(base, snap, read_json(a.moves) if a.moves else None, expected)
    res["snapshot_digest"] = digest(snap)
    if a.out:
        write_json(Path(a.out), res)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:20000])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
