"""F1 / F2 / F4 deterministic fixed-batch learner replay (Wave 0A).

The real ``sts2rl.train.main`` (CLI path: ``TrainConfig.from_args`` → single learner, or ``ddp.launch`` for "cpu,cpu" /
"cpu,cpu,cpu" gloo DDP) runs a few PPO versions on CPU. The only substitution is the actor process: rank 0 spawns
``fixture_actor`` (``train.run_actor`` monkeypatched in the parent; rank 0 lives in the parent, ranks ≥ 1 never spawn actors),
which cycles the frozen trajectory items from ``actor_replay.py baseline`` into the real queue in a fixed order.

  F1  single learner on cpu                 (variants × "cpu")
  F2  gloo DDP learners                     (variants × "cpu,cpu", "cpu,cpu,cpu")
  F4  configuration variants V-A … V-F      (see VARIANTS)

Each (variant, devices) runs ``--reps`` times in the same run-dir path; the digest of ``latest.pt`` (canonical content,
plus raw file bytes for information) and of ``log.jsonl`` with time / throughput fields removed must be identical across
reps (and equal to baseline/f1f2f4.json in ``check``).

  python tools/refactor_gate/replay.py matrix   [--root R] [--variants V-A,V-B] [--devices cpu+cpu,cpu] [--reps 2] [--jobs 2]
  python tools/refactor_gate/replay.py check    [--root R]   (1 rep each, compared to baseline)

The global NumPy / ``random`` RNGs are seeded in every gate process (``_seed/sitecustomize.py``, incl. spawn children):
the learner draws minibatch permutations from the unseeded global ``np.random`` (TrainConfig.seed seeds torch only).

Every learner run is a separate process wrapped in ``timeout -k 10 <--timeout>`` (default 300 s); the CLI entry point is
behind ``if __name__ == "__main__"`` because the DDP ranks, the fixture actor and the prep process are ``spawn`` children.
"""
from __future__ import annotations

import argparse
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
from refactor_gate.common import BASELINE_DIR, CACHE_DIR, child_env, digest, file_sha256, host_info, read_json, use_root, write_json  # noqa: E402

DEVICE_SPECS = ("cpu", "cpu,cpu", "cpu,cpu,cpu")
BATCH_STEPS, VERSIONS = 256, 3
SEED_HOOK = Path(__file__).resolve().parent / "_seed"
# Common learner settings on top of the FOOL prod TrainConfig (baseline/prod_train_config.json).
COMMON_TRAIN = {
    "actors": 1, "envs_per_actor": 1, "actor_device": "cpu", "actor_threads": 1, "learner_threads": 1, "learner_fast": False,
    "learner_compile": False, "batch_steps": BATCH_STEPS, "minibatch": 64, "epochs": 2, "total_steps": BATCH_STEPS * VERSIONS,
    "save_every": 1, "log_every": 1, "max_policy_lag": 1_000_000, "eval_runs": 0, "eval_combats": 0, "eval_every_s": 0.0,
    "exam_every": 0, "async_prep": False, "async_prep_proc": False, "prefetch_steps": 0.0, "collate_workers": 1, "seed": 0,
    "value_probe": False, "bridge_port": None, "local_queue_items": None, "search_kl_coef": 0.0, "combat_anchor_coef": 0.0,
    "grad_decomp": False, "distill_on": False, "room_log": 0.0, "calib_log": False, "ddp_grad_dtype": "fp32",
    "solver_export_every_s": [0.0, 0.0, 0.0], "target_kl": 1e9, "env_backend": "csharp",
}
COMMON_MODEL = {"d": 64, "layers": 2, "heads": 4, "ff_mult": 2}
ALL_OFF_MODEL = {k: False for k in (
    "content_enchant", "content_upgrade", "obs_v16", "obs_v17", "obs_v18", "obs_v19", "obs_v26", "obs_v27", "future_content",
    "value_hl", "hl_detach", "combat_aux", "macro_attend", "oracle", "future_head", "recycle", "obs_v29", "fh_detach", "cand_attn",
    "unified_cand", "cand_edge_bias", "cand_zero_sum", "public_value_head", "public_value_hl", "xmem_attn", "typed_stem",
    "shared_id_emb", "survival_head")}

# F4 variants: {"train": TrainConfig overrides, "model": ModelConfig overrides} applied after prod + COMMON.
VARIANTS = {
    "V-A": {"doc": "FOOL prod switches as-is (Muon + schedule-free Adam/Muon, EMA, HL value head, combat aux, future head, run segments)",
            "train": {}, "model": {}},
    "V-B": {"doc": "all switches off: plain Adam, no EMA / schedule-free / head clip, every ModelConfig bool False",
            "train": {"optimizer": "adam", "sf_adam": False, "sf_muon": False, "ema_decay": 0.0, "head_own_clip": False, "fh_coef": 0.0,
                      "hl_scalar_full": False, "explore_offpolicy": False, "combat_fight_boot": False, "combat_fight_boot_map": False,
                      "combat_fight_center": False, "phi_detach": False},
            "model": dict(ALL_OFF_MODEL)},
    "V-C": {"doc": "co_heads=True with value_hl=False (co_heads + value_hl waits for B-1 / Wave 0B)",
            "train": {"co_heads": True}, "model": {"value_hl": False}},
    "V-D": {"doc": "candidate attention + unified candidates (arch 1/2) + action dedup + async_prep_proc (shared-memory prep process)",
            "train": {"action_dedup": True, "async_prep_proc": True},
            "model": {"cand_attn": True, "cand_attn_cross": False, "cand_edge_bias": True, "cand_zero_sum": True, "unified_cand": True}},
    "V-E": {"doc": "v4 A1 arch: XMem, typed stem, shared ID table, survival head (survival_coef 0.1), recycle; future_head off",
            "train": {"survival_coef": 0.1, "fh_coef": 0.0},
            "model": {"xmem_attn": True, "xmem_layers": [1], "typed_stem": True, "shared_id_emb": True, "survival_head": True,
                      "recycle": True, "future_head": False}},
    "V-F": {"doc": "macro cross-segment advantages (+ per-segment bootstrap), public value head with HL (pub_hl group), macro_attend, PPG aux phase",
            "train": {"macro_cross_segment": True, "macro_seg_adv": True, "ppg_every": 2},
            "model": {"public_value_head": True, "public_value_hl": True, "macro_attend": True}},
}
# log.jsonl fields that measure wall time / throughput (not training state). Everything else is compared.
LOG_EXCLUDE = {"time", "sps", "elapsed", "started_at", "ppo_profile", "parent_profile", "rank_lag", "rss", "mem", "cpu", "gpu"}
LOG_EXCLUDE_PREFIX = ("t_", "sec", "wait", "res_", "host_")
LOG_EXCLUDE_SUFFIX = ("_profile", "_seconds")     # prep_profile (async_prep_proc), ppg_seconds (PPG phase), ...


# ---------------------------------------------------------------- fixture actor (runs in a spawn child of rank 0)

def fixture_actor(rank, cfg, weights_path, out_queue, stop_event) -> None:
    """Stands in for sts2rl.actor.run_actor: cycles the frozen items into the real queue in a fixed order."""
    from refactor_gate.actor_replay import load_items
    try:
        items = load_items(Path(os.environ["REFACTOR_GATE_ITEMS"]))
        k = 0
        while not stop_event.is_set():
            item = items[k % len(items)]; k += 1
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

def variant_config(name: str, devices: str, run_dir: str) -> dict:
    p = read_json(BASELINE_DIR / "prod_train_config.json")
    v = VARIANTS[name]
    train = {**p["train"], **COMMON_TRAIN, **v["train"], "learner_device": devices, "run_dir": run_dir}
    model = {**p["model"], **COMMON_MODEL, **v["model"]}
    return {"train": train, "model": model}


def child_argv(cfgd: dict, cfg_path: Path) -> list[str]:
    """--config JSON for everything except tuple-typed model fields (JSON would turn them into lists)."""
    tuples = {k: v for k, v in cfgd["model"].items() if k in ("xmem_layers",)}
    blob = {**{k: v for k, v in cfgd["train"].items() if k != "engine"}, "model": {k: v for k, v in cfgd["model"].items() if k not in tuples}}
    cfg_path.write_text(json.dumps(blob, ensure_ascii=False, indent=1), encoding="utf-8")
    argv = ["--config", str(cfg_path)]
    for k, v in tuples.items():
        argv += ["--model-" + k.replace("_", "-"), ",".join(str(int(x)) for x in v)]
    return argv


def _child(argv: list[str], items: str) -> int:
    """Inside the timeout-wrapped child: patch run_actor, then the production CLI entry point."""
    os.environ["REFACTOR_GATE_ITEMS"] = items
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    import sts2rl.train as T
    from refactor_gate import replay as R      # module-qualified so spawn children unpickle it by reference
    T.run_actor = R.fixture_actor
    T.main(argv)
    return 0


# ---------------------------------------------------------------- digests

def ckpt_digest(path: Path) -> dict:
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    (blob.get("config") or {}).pop("run_dir", None)
    return {"content": digest(blob), "file_sha256": file_sha256(path), "version": blob.get("version"),
            "total_steps": blob.get("total_steps"), "keys": sorted(blob)}


def _excluded(k: str) -> bool:
    return k in LOG_EXCLUDE or k.startswith(LOG_EXCLUDE_PREFIX) or k.endswith(LOG_EXCLUDE_SUFFIX)


def _drop(rec):
    if isinstance(rec, dict):
        return {k: _drop(v) for k, v in rec.items() if not _excluded(k)}
    return rec


def log_digest(path: Path) -> dict:
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    kept = [_drop(r) for r in recs]
    return {"lines": len(recs), "digest": digest(kept), "line_digests": [digest(r)[:16] for r in kept],
            "dropped_keys": sorted({k for r in recs for k in r if _excluded(k)})}


# ---------------------------------------------------------------- one run / matrix

def run_one(root: Path, variant: str, devices: str, work: Path, rep: int, items: Path, timeout: int) -> dict:
    case = work / f"{variant}__{devices.replace(',', '+')}"
    run_dir = case / "run"          # same path for every rep (config.run_dir is inside the checkpoint)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    case.mkdir(parents=True, exist_ok=True)
    cfgd = variant_config(variant, devices, str(run_dir))
    argv = child_argv(cfgd, case / "config_in.json")
    cmd = ["timeout", "-k", "10", str(timeout), "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()), "_child",
           "--root", str(root), "--items", str(items), "--", *argv]
    env = child_env(root, REFACTOR_GATE_NP_SEED="0")
    env["PYTHONPATH"] = os.pathsep.join([str(SEED_HOOK), env["PYTHONPATH"]])
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(root / "python"), env=env, capture_output=True, text=True)
    sec = round(time.time() - t0, 1)
    (case / f"rep{rep}.out").write_text(p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-200000:], encoding="utf-8")
    res = {"variant": variant, "devices": devices, "rep": rep, "rc": p.returncode, "seconds": sec}
    ck, lg = run_dir / "latest.pt", run_dir / "log.jsonl"
    if p.returncode != 0 or not ck.exists() or not lg.exists():
        res["error"] = (p.stderr or p.stdout)[-1500:]
        return res
    res["ckpt"] = ckpt_digest(ck)
    res["log"] = log_digest(lg)
    keep = case / f"rep{rep}"
    if keep.exists():
        shutil.rmtree(keep)
    shutil.move(str(run_dir), str(keep))
    return res


def matrix(root: Path, variants: list[str], devices: list[str], reps: int, jobs: int, work: Path, items: Path, timeout: int) -> dict:
    cases = [(v, d) for v in variants for d in devices]

    def case(vd):
        v, d = vd
        return [run_one(root, v, d, work, r, items, timeout) for r in range(1, reps + 1)]     # reps of a case run sequentially

    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(case, cases))
    table = {}
    for (v, d), runs in zip(cases, results):
        ok_runs = [r for r in runs if "error" not in r]
        ent = {"reps": len(runs), "ok": len(ok_runs) == len(runs), "seconds": [r["seconds"] for r in runs]}
        if ok_runs:
            r0 = ok_runs[0]
            ent.update({"ckpt_content": r0["ckpt"]["content"], "ckpt_file_sha256": r0["ckpt"]["file_sha256"], "log": r0["log"]["digest"],
                        "log_lines": r0["log"]["lines"], "version": r0["ckpt"]["version"], "total_steps": r0["ckpt"]["total_steps"],
                        "log_line_digests": r0["log"]["line_digests"], "log_dropped_keys": r0["log"]["dropped_keys"],
                        "identical_ckpt": all(r["ckpt"]["content"] == r0["ckpt"]["content"] for r in ok_runs),
                        "identical_file": all(r["ckpt"]["file_sha256"] == r0["ckpt"]["file_sha256"] for r in ok_runs),
                        "identical_log": all(r["log"]["digest"] == r0["log"]["digest"] for r in ok_runs)})
            ent["identical"] = ent["ok"] and ent["identical_ckpt"] and ent["identical_log"]
        else:
            ent["identical"] = False
        errs = [r["error"] for r in runs if "error" in r]
        if errs:
            ent["error"] = errs[0]
        table[f"{v}|{d}"] = ent
    return table


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_child":
        ap = argparse.ArgumentParser()
        ap.add_argument("_cmd"); ap.add_argument("--root"); ap.add_argument("--items")
        rest = argv[argv.index("--") + 1:] if "--" in argv else []
        a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
        use_root(a.root)
        return _child(rest, a.items)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("matrix", "check"))
    ap.add_argument("--root", default=None)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--devices", default="+".join(DEVICE_SPECS), help="'+'-separated device specs, e.g. cpu+cpu,cpu")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--items", default=str(CACHE_DIR / "train_items_v1.pkl.gz"))
    ap.add_argument("--work", default=None, help="scratch dir for run dirs (default: a fresh dir under the cache, removed after)")
    ap.add_argument("--baseline", default=str(BASELINE_DIR / "f1f2f4.json"))
    ap.add_argument("--f6", default=str(BASELINE_DIR / "f6.json"), help="f6 baseline whose train_items content digest the items must match")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = use_root(a.root)
    items = Path(a.items)
    from refactor_gate.actor_replay import items_content_digest
    items_digest = items_content_digest(items)
    f6 = read_json(a.f6) if Path(a.f6).exists() else None
    if f6 and items_digest != f6["train_items"]["content_digest"]:
        print(f"items fixture {items} does not match {a.f6} content digest", file=sys.stderr)
        return 2
    host = host_info()
    if a.cmd == "check" and Path(a.baseline).exists() and read_json(a.baseline).get("host", {}).get("key") != host["key"]:
        print(f"{a.baseline} was made on host {read_json(a.baseline).get('host')}; this host is {host}. Learner digests are "
              "CPU-numeric: compare on the same host or use check_all.py --ref-root <pristine baseline tree>.", file=sys.stderr)
        return 3
    work = Path(a.work) if a.work else CACHE_DIR / f"work_{os.getpid()}"
    variants = [v for v in a.variants.split(",") if v]
    devices = [d for d in a.devices.split("+") if d]
    reps = 1 if a.cmd == "check" else a.reps
    t0 = time.time()
    table = matrix(root, variants, devices, reps, a.jobs, work, items, a.timeout)
    res = {"host": host, "items_content_digest": items_digest, "batch_steps": BATCH_STEPS, "versions": VERSIONS, "reps": reps,
           "seconds": round(time.time() - t0, 1), "cases": table,
           "variants": {v: VARIANTS[v] for v in variants}, "log_exclude": sorted(LOG_EXCLUDE), "log_exclude_prefix": list(LOG_EXCLUDE_PREFIX),
           "log_exclude_suffix": list(LOG_EXCLUDE_SUFFIX)}
    ok = all(e["identical"] for e in table.values())
    if a.cmd == "check" and Path(a.baseline).exists():
        base = read_json(a.baseline)["cases"]
        mism = {}
        for k, e in table.items():
            b = base.get(k)
            if b is None:
                mism[k] = "not in baseline"
            elif not e.get("ok") or e.get("ckpt_content") != b["ckpt_content"] or e.get("log") != b["log"]:
                first = next((i for i, (x, y) in enumerate(zip(b["log_line_digests"], e.get("log_line_digests", []))) if x != y), None)
                mism[k] = {"ckpt_same": e.get("ckpt_content") == b["ckpt_content"], "log_same": e.get("log") == b["log"],
                           "first_divergent_version_line": first, **({"error": e["error"][-500:]} if "error" in e else {})}
        res["baseline_mismatch"] = mism
        ok = ok and not mism
    if a.out:
        write_json(Path(a.out), res)
    brief = {k: {kk: e.get(kk) for kk in ("ok", "identical", "identical_file", "ckpt_content", "log", "log_lines", "seconds", "error")}
             for k, e in table.items()}
    print(json.dumps({"ok": ok, "seconds": res["seconds"], "cases": brief, **({"baseline_mismatch": res["baseline_mismatch"]} if "baseline_mismatch" in res else {})},
                     ensure_ascii=False, indent=1))
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
