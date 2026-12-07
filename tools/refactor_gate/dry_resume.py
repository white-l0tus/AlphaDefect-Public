"""F5 dry resume of a real run10_v4a full checkpoint (design §6.1).

The checkpoint (``*_full.pt`` from ``gdrive-sts2:fool114/run10_v4a/keep/``, cached in $REFACTOR_GATE_CACHE/ckpt/) is copied to
a scratch run dir as ``latest.pt``; then the tree's real CLI entry point runs

  python -m sts2rl.train --config <copy of run10_v4a config> --run-dir <scratch> --actors 0 --eval-runs 0 --learner-device cpu
         --learner-compile false --combat-anchor-coef 0 --async-prep-proc false --total-steps 0 --learner-threads 1

i.e. main() loads the checkpoint (weights, Adam → SF-Adam, Muon, EMA, fh_opt, ...), takes zero steps (total_steps 0 ≤ the
checkpoint's) and re-saves latest.pt on exit. Pass criteria:
  * the re-saved file has the same content digest in both trees (ref vs candidate, config.run_dir excluded)
  * ``state`` / ``opt_sf`` / ``muon`` / ``ema`` / ``fh_sd`` of the re-save are bit-identical to the original; ``sf_x`` (a derived,
    write-only export recomputed at save) within SF_X_ULP = 1 ulp of the GPU-made original (CUDA FMA vs CPU), see MUST_MATCH

  python tools/refactor_gate/dry_resume.py fetch                    (rclone ls → newest *_full.pt into the cache)
  python tools/refactor_gate/dry_resume.py run   [--root R] [--ckpt P] [--out f]
  python tools/refactor_gate/dry_resume.py check [--root CAND] [--ref-root REF] [--ckpt P] [--baseline baseline/f5.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refactor_gate.common import (BASE_CONFIG, BASELINE_DIR, CACHE_DIR, child_env, config_source_info, digest,  # noqa: E402
                                  file_sha256, host_info, read_json, use_root, write_json)
from refactor_gate.replay import normalize_config  # noqa: E402

REMOTE = os.environ.get("REFACTOR_GATE_CKPT_REMOTE", "gdrive-sts2:fool114/run10_v4a/keep/")
CKPT_DIR = CACHE_DIR / "ckpt"
MUST_MATCH = ("state", "opt_sf", "muon", "ema", "sf_x", "fh_sd")
# sf_x is write-only (never read on resume): save recomputes x = (y − (1 − β1)·z) / β1 from opt_sf / muon. On a GPU-made
# checkpoint re-saved on CPU it differs in the last bit only (CUDA contracts the expression into FMA; measured on v5200:
# 282 of 297 tensors differ, every element by ≤ 1 ulp). So against the original it must be ≤ SF_X_ULP; between the two trees
# (same host, same code path) the re-saves must still be bit-identical as a whole.
SF_X_ULP = 1
SEED_HOOK = Path(__file__).resolve().parent / "_seed"
FLAGS = ["--actors", "0", "--eval-runs", "0", "--learner-device", "cpu", "--learner-compile", "false", "--combat-anchor-coef", "0",
         "--async-prep-proc", "false", "--total-steps", "0", "--learner-threads", "1"]


def remote_full_ckpts() -> list[tuple[int, str, int]]:
    """(version, name, bytes) of every *_full.pt under REMOTE, newest last."""
    p = subprocess.run(["rclone", "ls", REMOTE], capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise SystemExit(f"rclone ls {REMOTE} failed: {p.stderr.strip()[-500:]}")
    out = []
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].endswith("_full.pt"):
            m = re.match(r"v(\d+)_full\.pt$", parts[1])
            if m:
                out.append((int(m.group(1)), parts[1], int(parts[0])))
    return sorted(out)


def fetch(name: str | None = None) -> Path:
    if name is None:
        ck = remote_full_ckpts()
        if not ck:
            raise SystemExit(f"no *_full.pt under {REMOTE}")
        name = ck[-1][1]
    dst = CKPT_DIR / name
    if not dst.exists():
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rclone", "copy", REMOTE + name, str(CKPT_DIR)], check=True, timeout=3600)
    return dst


def default_ckpt() -> Path:
    local = sorted(CKPT_DIR.glob("v*_full.pt"), key=lambda p: int(re.match(r"v(\d+)", p.name).group(1)))
    if not local:
        raise SystemExit(f"no cached checkpoint in {CKPT_DIR}; run `dry_resume.py fetch` first")
    return local[-1]


def run_tree(root: Path, ckpt: Path, work: Path, tag: str, timeout: int = 900) -> dict:
    run_dir = work / f"run_{tag}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    shutil.copyfile(ckpt, run_dir / "latest.pt")
    cfg = read_json(BASE_CONFIG)
    cfg["run_dir"] = str(run_dir)
    cfg_path = work / f"config_{tag}.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    cmd = ["timeout", "-k", "10", str(timeout), "nice", "-n", "10", sys.executable, "-m", "sts2rl.train", "--config", str(cfg_path),
           "--run-dir", str(run_dir), *FLAGS]
    env = child_env(root, REFACTOR_GATE_NP_SEED="0")
    env["PYTHONPATH"] = os.pathsep.join([str(SEED_HOOK), env["PYTHONPATH"]])
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(root / "python"), env=env, capture_output=True, text=True)
    (work / f"{tag}.out").write_text(p.stdout[-100000:] + "\n--- stderr ---\n" + p.stderr[-100000:], encoding="utf-8")
    res = {"root": str(root), "rc": p.returncode, "seconds": round(time.time() - t0, 1), "cmd_flags": FLAGS}
    if p.returncode != 0:
        res["error"] = (p.stderr or p.stdout)[-2000:]
        return res
    res.update(compare_blobs(ckpt, run_dir / "latest.pt"))
    shutil.rmtree(run_dir, ignore_errors=True)
    return res


def compare_blobs(orig_path: Path, new_path: Path) -> dict:
    import torch
    orig = torch.load(orig_path, map_location="cpu", weights_only=False)
    new = torch.load(new_path, map_location="cpu", weights_only=False)
    for b in (orig, new):
        if isinstance(b.get("config"), dict):
            normalize_config(b["config"])      # run_dir 와 꺼진 opt-in 필드를 뺀다(F1–F4 와 같은 규칙)
    parts = {}
    for k in sorted(set(orig) | set(new)):
        a, b = (digest(orig[k]) if k in orig else None), (digest(new[k]) if k in new else None)
        parts[k] = {"orig": a and a[:16], "resaved": b and b[:16], "same": a == b}
    must = {k: parts.get(k, {}).get("same", False) for k in MUST_MATCH}
    sfx = max_ulp(orig.get("sf_x"), new.get("sf_x"))
    if not must.get("sf_x") and sfx is not None and sfx <= SF_X_ULP:
        must["sf_x"] = f"<= {SF_X_ULP} ulp"
    return {"resaved_content": digest(new), "sf_x_max_ulp": sfx, "resaved_parts": {k: v["resaved"] for k, v in parts.items()}, "parts": parts,
            "must_match": must, "must_match_ok": all(v is True or isinstance(v, str) for v in must.values()), "version": new.get("version"), "total_steps": new.get("total_steps"),
            "orig_version": orig.get("version"), "keys_orig": sorted(orig), "keys_resaved": sorted(new)}


def max_ulp(a: dict | None, b: dict | None) -> int | None:
    """Largest element-wise distance in units in the last place between two same-keyed float tensor dicts (None if not comparable)."""
    import torch
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return None
    worst = 0
    for k, x in a.items():
        y = b[k]
        if not (torch.is_tensor(x) and torch.is_tensor(y)) or x.shape != y.shape or x.dtype != y.dtype:
            return None
        if torch.equal(x, y):
            continue
        if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            return None
        iv = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}[x.dtype]
        xi, yi = x.contiguous().view(iv).long(), y.contiguous().view(iv).long()
        if ((xi < 0) != (yi < 0)).any():
            return None
        worst = max(worst, int((xi - yi).abs().max()))
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("fetch", "run", "check"))
    ap.add_argument("--root", default=None)
    ap.add_argument("--ref-root", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--name", default=None, help="fetch: remote file name (default: newest *_full.pt)")
    ap.add_argument("--work", default=None)
    ap.add_argument("--baseline", default=str(BASELINE_DIR / "f5.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        p = fetch(a.name)
        print(json.dumps({"path": str(p), "bytes": p.stat().st_size, "remote": REMOTE}))
        return 0
    root = use_root(a.root)
    ckpt = Path(a.ckpt) if a.ckpt else default_ckpt()
    work = Path(a.work) if a.work else CACHE_DIR / f"f5_{os.getpid()}"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    trees = {"cand": root} if a.cmd == "run" else {"ref": Path(a.ref_root).resolve() if a.ref_root else root, "cand": root}
    runs = {tag: run_tree(r, ckpt, work, tag) for tag, r in trees.items()}
    res = {"tool": "refactor_gate.dry_resume/1", "host": host_info(), "config": config_source_info(), "remote": REMOTE,
           "ckpt": {"name": ckpt.name, "bytes": ckpt.stat().st_size, "sha256": file_sha256(ckpt)}, "seconds": round(time.time() - t0, 1),
           "runs": runs}
    ok = all("error" not in r and r["must_match_ok"] for r in runs.values())
    if len(runs) == 2:
        res["trees_identical"] = runs["ref"].get("resaved_content") == runs["cand"].get("resaved_content")
        ok = ok and res["trees_identical"]
    base = read_json(a.baseline) if Path(a.baseline).exists() else None
    if base and a.cmd == "check":
        same_input = base["ckpt"]["sha256"] == res["ckpt"]["sha256"]
        same_host = base.get("host", {}).get("key") == res["host"]["key"]
        res["baseline"] = {"same_input": same_input, "same_host": same_host}
        if same_input:
            # the re-save is a pure load/save round trip: its content digest does not depend on CPU numerics
            res["baseline"]["resaved_same"] = base["runs"]["cand"].get("resaved_content") == runs["cand"].get("resaved_content")
            ok = ok and res["baseline"]["resaved_same"]
    res["ok"] = ok
    if a.out:
        write_json(Path(a.out), res)
    brief = {t: {k: r.get(k) for k in ("rc", "seconds", "must_match", "sf_x_max_ulp", "version", "error")} | {"resaved": (r.get("resaved_content") or "")[:16]}
             for t, r in runs.items()}
    print(json.dumps({"ok": ok, "ckpt": res["ckpt"]["name"], "runs": brief, **{k: res[k] for k in ("trees_identical", "baseline") if k in res}},
                     ensure_ascii=False, indent=1))
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
