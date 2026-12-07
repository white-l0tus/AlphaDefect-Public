"""F1 / F2 / F3 / F4 deterministic fixed-batch learner replay (Wave 0 closeout, design §6.1).

The real ``sts2rl.train.main`` (CLI path: ``TrainConfig.from_args`` → single learner, or ``ddp.launch`` for "cpu,cpu" /
"cpu,cpu,cpu" gloo DDP) runs a few PPO versions on CPU. The only substitution is the actor process: rank 0 spawns
``fixture_actor`` (``train.run_actor`` monkeypatched in the parent; rank 0 lives in the parent, ranks ≥ 1 never spawn actors),
which cycles the frozen trajectory items from ``actor_replay.py baseline`` into the real queue in a fixed order.

Every variant starts from the live ``run10_v4a`` config (baseline/run10_v4a_config.json, a byte copy of
experiments/fool114/run10_v4a_config.json) scaled down by SCALE_TRAIN / SCALE_MODEL, then applies the §6.1 overrides:

  V-A  run10_v4a as-is (Muon + SF-Adam + sf_muon + EMA + fh + value_hl + public value head with HL + unified candidates +
       candidate attention without cross + edge bias + zero sum + XMem + typed stem + shared ID table + survival head +
       obs v16–v27 + future content + combat aux + action dedup + async_prep_proc)
  V-B  plain Adam (no SF-Adam / Muon), grad_accum = 2, weight_decay, value_warmup_until, ppg_every
  V-C  teacher KL (combat_anchor_coef > 0; teacher = seed-1 net of the same config) + outcome heads (co_heads, with value_hl: B-1);
       shared_id_emb off (main() rejects co_heads + shared ID table)
  V-D  non-finite gradient injection (+inf in one replayed trajectory's rewards) → guarded skip, neutralize, nan_batches
  V-E  survival buffer filled (surv_ragged on every run item) + deck-score labels (phi_label, phi_coef > 0) → surv_update, phi_update
       (the v2 fixture already has the actor's surv_ragged on its finished run items; phi labels never occur in 3000 frames)
  V-F  resume from an "old" checkpoint (public_value_hl off, 1 version) with the pub_hl switch group on → align_opt_groups

  F1  latest.pt content digest per (variant, devices); nan_skipped = 0 except V-D (where it must be > 0)
  F2  log.jsonl digest with time / throughput fields removed, and config.json digest without run_dir
  F3  (Wave 0: baseline capture) ownership snapshot of the real main(): every optimizer built (class, groups → parameter
      names), Muon targets, opt.no_step_params, and the parameters each optimizer actually stepped. Cases on "cpu".
  F4  cross resume (``cross``): tree X runs K versions and saves, tree Y resumes to 2K; (ref,ref) (ref,cand) (cand,ref)
      (cand,cand) must give the same digest, on "cpu" and "cpu,cpu,cpu"

  python tools/refactor_gate/replay.py matrix [--root R] [--variants V-A,V-B] [--devices cpu+cpu,cpu] [--reps 2] [--jobs 3] [--out f]
  python tools/refactor_gate/replay.py check  [--root R]                    (1 rep each, compared to baseline/f1f2f3.json)
  python tools/refactor_gate/replay.py cross  [--root CAND] [--ref-root REF] [--out f] [--baseline baseline/f4.json]

The global NumPy / ``random`` RNGs are seeded in every gate process (``_seed/sitecustomize.py``, incl. spawn children):
the learner draws minibatch permutations from the unseeded global ``np.random`` (TrainConfig.seed seeds torch only).
Every learner run is a separate process wrapped in ``timeout -k 10 <--timeout>``; the CLI entry point is behind
``if __name__ == "__main__"`` because the DDP ranks, the fixture actor and the prep process are ``spawn`` children.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import queue
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refactor_gate.common import (BASELINE_DIR, CACHE_DIR, SCALE_MODEL, child_env, config_source_info, digest,  # noqa: E402
                                  file_sha256, host_info, read_json, run10_config, use_root, write_json)

DEVICE_SPECS = ("cpu", "cpu,cpu", "cpu,cpu,cpu")
BATCH_STEPS, VERSIONS = 256, 3
SEED_HOOK = Path(__file__).resolve().parent / "_seed"
TEACHER_SEED = 1

# Scale-down of run10_v4a for a CPU replay. Everything not listed keeps the live value (incl. learner_bf16 / learner_fast /
# ddp_backend, which main() itself turns off on CPU, and async_prep_proc / collate_workers / prefetch_steps).
SCALE_TRAIN = {
    "actors": 1, "envs_per_actor": 1, "actor_device": "cpu", "actor_threads": 1, "learner_threads": 1, "learner_compile": False,
    "actor_compile": False, "actor_fast": False, "actor_bf16": False, "batch_steps": BATCH_STEPS, "minibatch": 64, "epochs": 2,
    "total_steps": BATCH_STEPS * VERSIONS, "save_every": 1, "log_every": 1, "max_policy_lag": 1_000_000, "eval_runs": 0,
    "eval_combats": 0, "eval_every_s": 0.0, "exam_every": 0, "value_probe": False, "bridge_port": None, "target_kl": 1e9,
    "seed": 0,
}

# §6.1 F1 variants. "train" / "model" override the scaled run10_v4a config. Optional keys:
#   phases   list of {"versions": cumulative versions at the end of the phase, "train": {...}, "model": {...}} run in order
#            on the same run dir (the later phase resumes the earlier one's latest.pt)
#   teacher  write a seed-TEACHER_SEED net of the case config as combat_anchor_ckpt before main()
#   poison   1-based delivery indices of the fixture actor whose item gets rewards[0] = +inf
#   augment  "surv_phi": every run item carries surv_ragged (≤ 24 evenly spaced rows) and every item a phi_label
VARIANTS = {
    "V-A": {"doc": "run10_v4a scaled down, all live switches as-is", "train": {}, "model": {}},
    "V-B": {"doc": "plain Adam (optimizer=adam, sf_adam/sf_muon off), grad_accum=2, weight_decay=0.01, value_warmup_until=2, ppg_every=2",
            "train": {"optimizer": "adam", "sf_adam": False, "sf_muon": False, "grad_accum": 2, "weight_decay": 0.01,
                      "value_warmup_until": 2, "ppg_every": 2}, "model": {}},
    "V-C": {"doc": "teacher KL (combat_anchor_coef=0.1, seed-1 teacher of the same arch) + outcome heads (co_heads with value_hl: B-1 path); "
                   "shared_id_emb off because main() refuses co_heads with the shared ID table",
            "train": {"combat_anchor_coef": 0.1, "combat_anchor_until": 250, "co_heads": True}, "model": {"shared_id_emb": False}, "teacher": True},
    "V-D": {"doc": "non-finite gradient injection: +inf reward in the 3rd delivered item (version 1) → skip / neutralize / nan_batches",
            "train": {}, "model": {}, "poison": [3]},
    "V-E": {"doc": "survival buffer filled (surv_ragged on run items) + deck-score labels (phi_label, phi_coef=0.1, phi_batch=16)",
            "train": {"phi_coef": 0.1, "phi_batch": 16}, "model": {}, "augment": "surv_phi"},
    "V-F": {"doc": "resume from an old checkpoint (public_value_hl off, 1 version) with the pub_hl switch group on (versions 2–3)",
            "train": {}, "model": {},
            "phases": [{"versions": 1, "train": {}, "model": {"public_value_hl": False}}, {"versions": VERSIONS, "train": {}, "model": {}}]},
}
# log.jsonl fields that measure wall time / throughput (not training state). Everything else is compared.
LOG_EXCLUDE = {"time", "sps", "elapsed", "started_at", "ppo_profile", "parent_profile", "rank_lag", "rss", "mem", "cpu", "gpu"}
LOG_EXCLUDE_PREFIX = ("t_", "sec", "wait", "res_", "host_")
LOG_EXCLUDE_SUFFIX = ("_profile", "_seconds")     # prep_profile (async_prep_proc), ppg_seconds (PPG phase), ...


# ---------------------------------------------------------------- fixture actor (runs in a spawn child of rank 0)

def ragged_rows(r, rows):
    """Row subset of a features.Ragged (per-step arrays, tokens and candidates re-sliced, offsets rebuilt)."""
    import numpy as np
    rows = np.asarray(rows, np.int64)
    to, co = np.asarray(r.tok_off), np.asarray(r.cand_off)
    tsel = np.concatenate([np.arange(to[i], to[i + 1]) for i in rows]) if len(rows) else np.zeros(0, np.int64)
    csel = np.concatenate([np.arange(co[i], co[i + 1]) for i in rows]) if len(rows) else np.zeros(0, np.int64)
    toff = np.concatenate([[0], np.cumsum(to[rows + 1] - to[rows])]).astype(to.dtype)
    coff = np.concatenate([[0], np.cumsum(co[rows + 1] - co[rows])]).astype(co.dtype)
    return type(r)(r.header[rows], r.tok_ints[tsel], r.tok_feats[tsel], r.tok_priv[tsel], toff, r.cand_ints[csel], r.cand_feats[csel],
                   coff, r.modes()[rows])


def augment_surv_phi(items: list[dict]) -> list[dict]:
    """V-E labels without RNG: run items (mode 1) without the actor's own surv_ragged get ≤ 24 evenly spaced rows of their own steps; every item gets a
    one-row phi_label (row 0, mode 1) with a fixed target. survival_label() accepts the run items as they are (not segment, not stuck)."""
    import numpy as np
    out = []
    for k, t in enumerate(items):
        t = dict(t)
        rag, n = t["ragged"], int(t["len"])
        if int(t.get("mode", 0)) == 1 and not t.get("stuck") and t.get("surv_ragged") is None:
            m = min(n, 24)
            sub = ragged_rows(rag, np.unique(np.linspace(0, n - 1, m).round().astype(np.int64)))
            sub.mode = np.ones(len(sub), np.int64)
            t["surv_ragged"] = sub
        view = ragged_rows(rag, [0])
        view.mode = np.ones(1, np.int64)
        t["phi_label"] = {"view": view, "act": int(t.get("act", 1) or 1), "y": float((k * 37) % 101) / 100.0, "probe": False}
        out.append(t)
    return out


def poisoned(item: dict) -> dict:
    import numpy as np
    item = dict(item)
    r = np.array(item["rewards"], copy=True)
    r[0] = np.inf
    item["rewards"] = r
    return item


def fixture_actor(rank, cfg, weights_path, out_queue, stop_event) -> None:
    """Stands in for sts2rl.actor.run_actor: cycles the frozen items into the real queue in a fixed order."""
    from refactor_gate.actor_replay import load_items
    try:
        items = load_items(Path(os.environ["REFACTOR_GATE_ITEMS"]))
        if os.environ.get("REFACTOR_GATE_AUGMENT") == "surv_phi":
            items = augment_surv_phi(items)
        poison = {int(x) for x in os.environ.get("REFACTOR_GATE_POISON", "").split(",") if x}
        k = 0
        while not stop_event.is_set():
            item = items[k % len(items)]; k += 1
            if k in poison:
                item = poisoned(item)
            while not stop_event.is_set():
                try:
                    out_queue.put(("traj", rank, item), timeout=0.5)
                    break
                except queue.Full:
                    if os.getppid() == 1:
                        return
    except Exception:
        import traceback
        out_queue.put(("error", rank, traceback.format_exc()))
    finally:
        out_queue.cancel_join_thread()


# ---------------------------------------------------------------- config

def variant_config(name: str, devices: str, run_dir: str, phase: dict | None = None) -> dict:
    base = run10_config()
    v = VARIANTS[name]
    ph = phase or {}
    train = {**{k: x for k, x in base.items() if k != "model"}, **SCALE_TRAIN, **v["train"], **ph.get("train", {}),
             "learner_device": devices, "run_dir": run_dir}
    model = {**base["model"], **SCALE_MODEL, **v["model"], **ph.get("model", {})}
    if v.get("teacher"):        # inside the run dir, so the digests normalize it together with run_dir
        train["combat_anchor_ckpt"] = str(Path(run_dir) / "teacher.pt")
    return {"train": train, "model": model}


def phases_of(name: str) -> list[dict]:
    return VARIANTS[name].get("phases") or [{"versions": VERSIONS, "train": {}, "model": {}}]


def child_argv(cfgd: dict, cfg_path: Path) -> list[str]:
    """--config JSON for everything except tuple-typed model fields (JSON would turn them into lists)."""
    tuples = {k: v for k, v in cfgd["model"].items() if k in ("xmem_layers",)}
    blob = {**{k: v for k, v in cfgd["train"].items() if k != "engine"}, "model": {k: v for k, v in cfgd["model"].items() if k not in tuples}}
    cfg_path.write_text(json.dumps(blob, ensure_ascii=False, indent=1), encoding="utf-8")
    argv = ["--config", str(cfg_path)]
    for k, v in tuples.items():
        argv += ["--model-" + k.replace("_", "-"), ",".join(str(int(x)) for x in v)]
    return argv


# ---------------------------------------------------------------- child process (timeout-wrapped)

def write_teacher(argv: list[str], path: Path) -> None:
    """Seed-TEACHER_SEED PolicyValueNet of the case config, saved in the shape build_teacher() reads (config / state / content_names)."""
    import torch
    import sts2rl.features as _features
    from sts2rl.config import TrainConfig
    from sts2rl.model import PolicyValueNet
    cfg = TrainConfig.from_args(argv)
    saved = (_features.ATTEND, _features.XMEM)
    try:
        torch.manual_seed(TEACHER_SEED)
        net = PolicyValueNet(cfg.model)
    finally:
        _features.ATTEND, _features.XMEM = saved
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"version": 0, "config": cfg.to_dict(), "state": net.state_dict(), "content_names": list(getattr(net, "content_names", ()))}, tmp)
    os.replace(tmp, path)


class Ownership:
    """F3 capture: records every PolicyValueNet, torch optimizer and Muon built inside main() (single-process runs only)."""

    def __init__(self):
        self.nets, self.opts, self.muons = [], [], []

    def install(self):
        import torch
        import sts2rl.model as M
        import sts2rl.muon as MU
        own = self
        pv_init, opt_init, mu_init = M.PolicyValueNet.__init__, torch.optim.Optimizer.__init__, MU.Muon.__init__

        def pv(self, *a, **k):
            pv_init(self, *a, **k)
            own.nets.append(self)

        def op(self, params, *a, **k):
            opt_init(self, params, *a, **k)
            own.opts.append(self)

        def mu(self, items, *a, **k):
            mu_init(self, items, *a, **k)
            own.muons.append((self, [(n, p) for n, p, *_ in items]))

        M.PolicyValueNet.__init__, torch.optim.Optimizer.__init__, MU.Muon.__init__ = pv, op, mu

    def report(self) -> dict:
        import torch
        names = {}
        for i, net in enumerate(self.nets):
            pre = "" if i == 0 else f"net{i}:"
            for n, p in net.named_parameters():
                names.setdefault(id(p), pre + n)

        def nm(p):
            return names.get(id(p), f"<{type(p).__name__}{tuple(p.shape)}>")

        def stepped(o, p):
            st = o.state.get(p) or {}
            for k in ("sf_steps", "step"):
                if k in st:
                    v = st[k]
                    return float(v.item() if torch.is_tensor(v) else v) > 0
            return bool(st)

        opts = []
        for o in self.opts:
            opts.append({"class": type(o).__name__, "groups": [[nm(p) for p in g["params"]] for g in o.param_groups],
                         "group_sizes": [len(g["params"]) for g in o.param_groups],
                         "no_step_params": [nm(p) for p in getattr(o, "no_step_params", [])] if hasattr(o, "no_step_params") else None,
                         "has_muon": getattr(o, "muon", None) is not None,
                         "stepped": [nm(p) for g in o.param_groups for p in g["params"] if stepped(o, p)]})
        muons = [{"targets": [n for n, _ in items], "target_params": [nm(p) for _, p in items],
                  "with_buf": sorted(n for n in (getattr(m, "buf", None) or {}) if isinstance(n, str))} for m, items in self.muons]
        student = [n for n, _ in self.nets[0].named_parameters()] if self.nets else []
        return {"n_nets": len(self.nets), "student_params": len(student), "optimizers": opts, "muon": muons,
                "digest": digest({"opts": [{k: v for k, v in o.items() if k != "stepped"} for o in opts], "muon": muons}),
                "stepped_digest": digest([o["stepped"] for o in opts])}


def _no_scan_under_capture() -> None:
    """The F3 capture (Ownership) holds a strong reference to every optimizer main() builds, including the plain Adam that
    SF-Adam replaces and main() drops. optim_setup.verify_ownership(scan=True) rightly reports that live leftover as an optimizer
    outside the table, so under capture only the start check runs with scan=False (all other start-check rules still apply).
    The scan itself runs in every non-capture case (DDP devices, F4, F5) and in tests/test_optim_ownership.py.
    Must run before sts2rl.train is imported (train binds verify_ownership by name). No-op on trees without optim_setup."""
    try:
        import sts2rl.optim_setup as OS
    except ImportError:
        return
    real = OS.verify_ownership
    OS.verify_ownership = lambda *a, **k: real(*a, **{**k, "scan": False})


def _child(argv: list[str], items: str, teacher: str | None, ownership: str | None) -> int:
    """Inside the timeout-wrapped child: patch run_actor, then the production CLI entry point."""
    os.environ["REFACTOR_GATE_ITEMS"] = items
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    if teacher and not Path(teacher).exists():
        write_teacher(argv, Path(teacher))
    own = None
    if ownership:
        own = Ownership(); own.install()
        _no_scan_under_capture()
    import sts2rl.train as T
    from refactor_gate import replay as R      # module-qualified so spawn children unpickle it by reference
    T.run_actor = R.fixture_actor
    T.main(argv)
    if own is not None:
        write_json(Path(ownership), own.report())
    return 0


# ---------------------------------------------------------------- digests

# TrainConfig fields added after the F1–F5 baselines were made, with their "feature off" defaults. A field at its default is left
# out of the digests, so a tree with the field compares equal to the baseline; any other value stays in and changes the digest.
OPT_IN_DEFAULTS = {"game_mode": "standard", "hard_case_frac": 0.0, "hard_case_bank": ""}


def normalize_config(c: dict) -> dict:
    """config.run_dir is excluded (§6.2), as are opt-in fields at their defaults (OPT_IN_DEFAULTS); a path under run_dir
    (V-C teacher) is kept relative to it."""
    rd = c.pop("run_dir", None)
    for k, default in OPT_IN_DEFAULTS.items():
        if k in c and c[k] == default:
            del c[k]
    ca = c.get("combat_anchor_ckpt")
    if rd and isinstance(ca, str) and ca.startswith(str(rd).rstrip("/") + "/"):
        c["combat_anchor_ckpt"] = "<run_dir>" + ca[len(str(rd).rstrip("/")):]
    return c


def ckpt_digest(path: Path) -> dict:
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob.get("config"), dict):
        normalize_config(blob["config"])
    return {"content": digest(blob), "file_sha256": file_sha256(path), "version": blob.get("version"),
            "total_steps": blob.get("total_steps"), "keys": sorted(blob),
            "parts": {k: digest(blob[k])[:16] for k in sorted(blob)}}


def _excluded(k: str) -> bool:
    return k in LOG_EXCLUDE or k.startswith(LOG_EXCLUDE_PREFIX) or k.endswith(LOG_EXCLUDE_SUFFIX)


def _drop(rec):
    if isinstance(rec, dict):
        return {k: _drop(v) for k, v in rec.items() if not _excluded(k)}
    return rec


def log_digest(path: Path) -> dict:
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    kept = [_drop(r) for r in recs]
    nan = [r.get("nan_skipped") for r in recs if "nan_skipped" in r]
    return {"lines": len(recs), "digest": digest(kept), "line_digests": [digest(r)[:16] for r in kept],
            "dropped_keys": sorted({k for r in recs for k in r if _excluded(k)}), "nan_skipped": nan}


def config_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return digest(normalize_config(json.loads(path.read_text(encoding="utf-8"))))


# ---------------------------------------------------------------- one run (possibly multi-phase, possibly cross-tree)

def run_case(roots: list[Path], variant: str, devices: str, case: Path, tag: str, items: Path, timeout: int,
             phases: list[dict] | None = None, ownership: bool = False) -> dict:
    """Runs the phases of one case in order on the same run dir (phase i in roots[i]); returns digests of the final state."""
    run_dir = case / "run"          # same path for every rep (config.run_dir is inside the checkpoint)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    case.mkdir(parents=True, exist_ok=True)
    v = VARIANTS[variant]
    phases = phases or phases_of(variant)
    res = {"variant": variant, "devices": devices, "tag": tag, "phases": [], "roots": [str(r) for r in roots]}
    t_all = time.time()
    for i, ph in enumerate(phases):
        root = roots[min(i, len(roots) - 1)]
        cfgd = variant_config(variant, devices, str(run_dir), ph)
        cfgd["train"]["total_steps"] = BATCH_STEPS * int(ph["versions"])
        argv = child_argv(cfgd, case / f"config_in_{tag}_p{i}.json")
        extra = ["--teacher", cfgd["train"]["combat_anchor_ckpt"]] if v.get("teacher") else []
        own_path = case / f"ownership_{tag}.json" if (ownership and i == len(phases) - 1 and devices == "cpu") else None
        if own_path:
            extra += ["--ownership", str(own_path)]
        cmd = ["timeout", "-k", "10", str(timeout), "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()), "_child",
               "--root", str(root), "--items", str(items), *extra, "--", *argv]
        env = child_env(root, REFACTOR_GATE_NP_SEED="0")
        env["PYTHONPATH"] = os.pathsep.join([str(SEED_HOOK), env["PYTHONPATH"]])
        if v.get("augment"):
            env["REFACTOR_GATE_AUGMENT"] = v["augment"]
        if v.get("poison"):
            env["REFACTOR_GATE_POISON"] = ",".join(str(x) for x in v["poison"])
        t0 = time.time()
        p = subprocess.run(cmd, cwd=str(root / "python"), env=env, capture_output=True, text=True)
        (case / f"{tag}_p{i}.out").write_text(p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-200000:], encoding="utf-8")
        res["phases"].append({"root": str(root), "rc": p.returncode, "seconds": round(time.time() - t0, 1), "versions": ph["versions"]})
        if p.returncode != 0:
            res["error"] = f"phase {i}: " + (p.stderr or p.stdout)[-1500:]
            break
        if own_path and own_path.exists():
            res["ownership"] = read_json(own_path)
    res["seconds"] = round(time.time() - t_all, 1)
    ck, lg = run_dir / "latest.pt", run_dir / "log.jsonl"
    if "error" not in res and (not ck.exists() or not lg.exists()):
        res["error"] = "no latest.pt / log.jsonl"
    if "error" in res:
        return res
    res["ckpt"] = ckpt_digest(ck)
    res["log"] = log_digest(lg)
    res["config_json"] = config_digest(run_dir / "config.json")
    keep = case / tag
    if keep.exists():
        shutil.rmtree(keep)
    shutil.move(str(run_dir), str(keep))
    return res


def _nan_ok(variant: str, nan: list) -> bool:
    if VARIANTS[variant].get("poison"):
        return any((x or 0) > 0 for x in nan)
    return all((x or 0) == 0 for x in nan)


def matrix(root: Path, variants: list[str], devices: list[str], reps: int, jobs: int, work: Path, items: Path, timeout: int) -> dict:
    cases = [(v, d) for v in variants for d in devices]

    def one(vd):
        v, d = vd
        case = work / f"{v}__{d.replace(',', '+')}"
        return [run_case([root], v, d, case, f"rep{r}", items, timeout, ownership=True) for r in range(1, reps + 1)]

    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(one, cases))
    table = {}
    for (v, d), runs in zip(cases, results):
        ok_runs = [r for r in runs if "error" not in r]
        ent = {"reps": len(runs), "ok": len(ok_runs) == len(runs), "seconds": [r["seconds"] for r in runs]}
        if ok_runs:
            r0 = ok_runs[0]
            ent.update({"ckpt_content": r0["ckpt"]["content"], "ckpt_file_sha256": r0["ckpt"]["file_sha256"], "ckpt_parts": r0["ckpt"]["parts"],
                        "log": r0["log"]["digest"], "log_lines": r0["log"]["lines"], "config_json": r0["config_json"],
                        "nan_skipped": r0["log"]["nan_skipped"], "nan_ok": _nan_ok(v, r0["log"]["nan_skipped"]),
                        "version": r0["ckpt"]["version"], "total_steps": r0["ckpt"]["total_steps"],
                        "log_line_digests": r0["log"]["line_digests"], "log_dropped_keys": r0["log"]["dropped_keys"],
                        "identical_ckpt": all(r["ckpt"]["content"] == r0["ckpt"]["content"] for r in ok_runs),
                        "identical_file": all(r["ckpt"]["file_sha256"] == r0["ckpt"]["file_sha256"] for r in ok_runs),
                        "identical_log": all(r["log"]["digest"] == r0["log"]["digest"] for r in ok_runs),
                        "identical_config": all(r["config_json"] == r0["config_json"] for r in ok_runs)})
            if "ownership" in r0:
                ent["ownership"] = r0["ownership"]
                ent["identical_ownership"] = all(r.get("ownership", {}).get("digest") == r0["ownership"]["digest"]
                                                 and r.get("ownership", {}).get("stepped_digest") == r0["ownership"]["stepped_digest"] for r in ok_runs)
            ent["identical"] = (ent["ok"] and ent["identical_ckpt"] and ent["identical_log"] and ent["identical_config"]
                                and ent.get("identical_ownership", True) and ent["nan_ok"])
        else:
            ent["identical"] = False
        errs = [r["error"] for r in runs if "error" in r]
        if errs:
            ent["error"] = errs[0]
        table[f"{v}|{d}"] = ent
    return table


def compare_matrix(base: dict, table: dict) -> dict:
    mism = {}
    for k, e in table.items():
        b = base.get(k)
        if b is None:
            mism[k] = "not in baseline"
            continue
        same = {"ckpt": e.get("ckpt_content") == b["ckpt_content"], "log": e.get("log") == b["log"],
                "config": e.get("config_json") == b.get("config_json")}
        if "ownership" in b:
            same["ownership"] = e.get("ownership", {}).get("digest") == b["ownership"]["digest"]
            same["stepped"] = e.get("ownership", {}).get("stepped_digest") == b["ownership"]["stepped_digest"]
        if not e.get("ok") or not all(same.values()):
            first = next((i for i, (x, y) in enumerate(zip(b["log_line_digests"], e.get("log_line_digests", []))) if x != y), None)
            parts = {p: [b.get("ckpt_parts", {}).get(p), e.get("ckpt_parts", {}).get(p)] for p in sorted(set(b.get("ckpt_parts", {})) | set(e.get("ckpt_parts", {})))
                     if b.get("ckpt_parts", {}).get(p) != e.get("ckpt_parts", {}).get(p)}
            mism[k] = {**same, "first_divergent_log_line": first, "ckpt_parts_diff": parts, **({"error": e["error"][-500:]} if "error" in e else {})}
    return mism


# ---------------------------------------------------------------- F4 cross resume

CROSS_K = 2         # versions per half: X runs 0→K and saves, Y resumes K→2K


def cross(ref: Path, cand: Path, devices: list[str], jobs: int, work: Path, items: Path, timeout: int, variant: str = "V-A") -> dict:
    phases = [{"versions": CROSS_K, "train": {}, "model": {}}, {"versions": 2 * CROSS_K, "train": {}, "model": {}}]
    pairs = {"ref>ref": [ref, ref], "ref>cand": [ref, cand], "cand>ref": [cand, ref], "cand>cand": [cand, cand]}
    jobs_l = [(d, name, roots) for d in devices for name, roots in pairs.items()]

    def one(x):
        d, name, roots = x
        tag = name.replace(">", "_to_")       # one case dir per pair: pairs run concurrently and each owns its run dir
        return run_case(roots, variant, d, work / f"F4_{variant}__{d.replace(',', '+')}__{tag}", tag, items, timeout, phases)

    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(one, jobs_l))
    out = {}
    for d in devices:
        rs = {name: r for (dd, name, _), r in zip(jobs_l, results) if dd == d}
        ent = {name: ({"ckpt_content": r["ckpt"]["content"], "log": r["log"]["digest"], "seconds": r["seconds"], "nan_skipped": r["log"]["nan_skipped"]}
                      if "error" not in r else {"error": r["error"][-800:]}) for name, r in rs.items()}
        digs = {(e.get("ckpt_content"), e.get("log")) for e in ent.values()}
        out[f"{variant}|{d}"] = {"pairs": ent, "identical": len(digs) == 1 and all("error" not in e for e in ent.values()),
                                 "ckpt_content": ent["ref>ref"].get("ckpt_content"), "log": ent["ref>ref"].get("log")}
    return out


# ---------------------------------------------------------------- CLI

def _items_guard(items: Path, f6_path: str) -> str | None:
    from refactor_gate.actor_replay import items_content_digest
    d = items_content_digest(items)
    f6 = read_json(f6_path) if Path(f6_path).exists() else None
    if f6 and d != f6["train_items"]["content_digest"]:
        print(f"items fixture {items} does not match {f6_path} content digest", file=sys.stderr)
        return None
    return d


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_child":
        ap = argparse.ArgumentParser()
        ap.add_argument("_cmd"); ap.add_argument("--root"); ap.add_argument("--items"); ap.add_argument("--teacher"); ap.add_argument("--ownership")
        rest = argv[argv.index("--") + 1:] if "--" in argv else []
        a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
        use_root(a.root)
        return _child(rest, a.items, a.teacher, a.ownership)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("matrix", "check", "cross"))
    ap.add_argument("--root", default=None, help="tree under test (candidate)")
    ap.add_argument("--ref-root", default=None, help="cross: reference tree (default: same as --root)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--devices", default=None, help="'+'-separated device specs, e.g. cpu+cpu,cpu (cross default: cpu+cpu,cpu,cpu)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--items", default=None)
    ap.add_argument("--work", default=None, help="scratch dir for run dirs (default: a fresh dir under the cache, removed after)")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--f6", default=str(BASELINE_DIR / "f6.json"), help="f6 baseline whose train_items content digest the items must match")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = use_root(a.root)
    from refactor_gate.actor_replay import items_path
    items = Path(a.items) if a.items else items_path()
    items_digest = _items_guard(items, a.f6)
    if items_digest is None:
        return 2
    host = host_info()
    baseline = Path(a.baseline or BASELINE_DIR / ("f4.json" if a.cmd == "cross" else "f1f2f3.json"))
    if a.cmd in ("check", "cross") and baseline.exists() and read_json(baseline).get("host", {}).get("key") != host["key"]:
        if a.cmd == "check":
            print(f"{baseline} was made on host {read_json(baseline).get('host')}; this host is {host}. Learner digests are "
                  "CPU-numeric: compare on the same host or use check_all.py --ref-root <pristine baseline tree>.", file=sys.stderr)
            return 3
        baseline = Path("/nonexistent")      # cross is self-contained (ref vs cand on this host); skip the stored digests
    work = Path(a.work) if a.work else CACHE_DIR / f"work_{os.getpid()}"
    t0 = time.time()
    if a.cmd == "cross":
        ref = Path(a.ref_root).resolve() if a.ref_root else root
        devices = [d for d in (a.devices or "cpu+cpu,cpu,cpu").split("+") if d]
        table = cross(ref, root, devices, a.jobs, work, items, a.timeout)
        res = {"tool": "refactor_gate.replay.cross/1", "host": host, "items_content_digest": items_digest, "config": config_source_info(),
               "ref_root": str(ref), "root": str(root), "k_versions": CROSS_K, "seconds": round(time.time() - t0, 1), "cases": table}
        ok = all(e["identical"] for e in table.values())
        if baseline.exists():
            base = read_json(baseline)["cases"]
            res["baseline_mismatch"] = {k: "differs" for k, e in table.items() if k not in base or e["ckpt_content"] != base[k]["ckpt_content"] or e["log"] != base[k]["log"]}
            ok = ok and not res["baseline_mismatch"]
    else:
        variants = [v for v in a.variants.split(",") if v]
        devices = [d for d in (a.devices or "+".join(DEVICE_SPECS)).split("+") if d]
        reps = 1 if a.cmd == "check" else a.reps
        table = matrix(root, variants, devices, reps, a.jobs, work, items, a.timeout)
        res = {"tool": "refactor_gate.replay/2", "host": host, "items_content_digest": items_digest, "config": config_source_info(),
               "batch_steps": BATCH_STEPS, "versions": VERSIONS, "reps": reps, "seconds": round(time.time() - t0, 1), "cases": table,
               "scale_train": SCALE_TRAIN, "scale_model": SCALE_MODEL,
               "variants": {v: {k: x for k, x in VARIANTS[v].items()} for v in variants}, "log_exclude": sorted(LOG_EXCLUDE),
               "log_exclude_prefix": list(LOG_EXCLUDE_PREFIX), "log_exclude_suffix": list(LOG_EXCLUDE_SUFFIX)}
        ok = all(e["identical"] for e in table.values())
        if a.cmd == "check" and baseline.exists():
            res["baseline_mismatch"] = compare_matrix(read_json(baseline)["cases"], table)
            ok = ok and not res["baseline_mismatch"]
    res["ok"] = ok
    if a.out:
        write_json(Path(a.out), res)
    if a.cmd == "cross":
        brief = {k: {"identical": e["identical"], "ckpt": (e["ckpt_content"] or "")[:16],
                     "pairs": {n: (p.get("ckpt_content", "ERR")[:16], p.get("seconds")) for n, p in e["pairs"].items()}} for k, e in table.items()}
    else:
        brief = {k: {kk: (e.get(kk)[:16] if kk in ("ckpt_content", "log") and e.get(kk) else e.get(kk))
                     for kk in ("ok", "identical", "ckpt_content", "log", "nan_skipped", "seconds", "error")} for k, e in table.items()}
    print(json.dumps({"ok": ok, "seconds": res["seconds"], "cases": brief, **({"baseline_mismatch": res["baseline_mismatch"]} if "baseline_mismatch" in res else {})},
                     ensure_ascii=False, indent=1))
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
