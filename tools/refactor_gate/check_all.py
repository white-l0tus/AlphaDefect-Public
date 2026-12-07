"""One-shot sts2rl core-refactor Fast Gate (design §6.1): F0 (static), F6 (actor replay), F1/F2/F3 (learner replay matrix),
F4 (cross resume), F5 (real checkpoint dry resume) against baseline/.

  python tools/refactor_gate/check_all.py [--root CAND] [--ref-root REF] [--quick] [--moves moves.json] [--out report.json]

--root is the tree under test (default: this checkout). --ref-root is the pristine baseline tree (``git worktree add
<persistent dir> refactor-base`` + this tools/refactor_gate): F4 and F5 always compare the two trees on this host; when the
committed baseline was made on another host (numeric digests are CPU-bound, see common.host_info), F6 and F1/F2/F3 reference
digests are first regenerated from --ref-root on this host (about twice the time). Without --ref-root, F4/F5 use --root for
both sides (reproducibility of restart / round trip only) and the committed baseline must come from this host.

--quick runs F0 + F6 + V-A on "cpu" and "cpu,cpu" + F4 on "cpu" (F5 skipped). Exit code 0 only when every selected gate passes.
F3 here is the baseline-capture half (ownership snapshot of the real main(), compared like any digest); the plan-vs-main and
negative-control halves of F3 arrive with optim_setup.py in Wave 1C. F7 (pytest) is run separately: see README.
Each gate runs as its own subprocess so the tree under test is imported fresh.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refactor_gate.common import BASELINE_DIR, CACHE_DIR, DEFAULT_ROOT, GATE_DIR, child_env, read_json, write_json  # noqa: E402


def _run(name: str, cmd: list[str], root: Path, timeout: int) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(["nice", "-n", "10", sys.executable, *cmd], cwd=str(root / "python"), env=child_env(root),
                           capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -9, e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    return {"gate": name, "ok": rc == 0, "rc": rc, "seconds": round(time.time() - t0, 1),
            "tail": (out[-3000:] + err[-2000:]) if rc else out[-1500:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--ref-root", default=None, help="pristine baseline tree (F4/F5 A/B; regenerates F6/F1–F3 references on a new host)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--moves", default=None)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    ref = Path(a.ref_root).resolve() if a.ref_root else root
    g = str(GATE_DIR)
    sel = ["--variants", "V-A", "--devices", "cpu+cpu,cpu"] if a.quick else []
    base = {"f0": BASELINE_DIR / "f0.json", "f6": BASELINE_DIR / "f6.json", "f1": BASELINE_DIR / "f1f2f3.json", "items": None}
    results = []
    from refactor_gate.common import host_info
    host = host_info()["key"]
    regen = a.ref_root and read_json(base["f6"]).get("host", {}).get("key") != host
    if regen:
        tmp = CACHE_DIR / f"ref_{os.getpid()}"
        tmp.mkdir(parents=True, exist_ok=True)
        base = {"f0": BASELINE_DIR / "f0.json", "f6": tmp / "f6.json", "f1": tmp / "f1f2f3.json", "items": tmp / "train_items.pkl.gz"}
        results += [_run("ref:F6", [f"{g}/actor_replay.py", "baseline", "--root", str(ref), "--baseline", str(base["f6"]), "--out", str(base["items"])], ref, 900)]
        results.append(_run("ref:F1/F2/F3", [f"{g}/replay.py", "matrix", "--root", str(ref), "--reps", "1", "--jobs", str(a.jobs), "--items", str(base["items"]),
                                             "--f6", str(base["f6"]), "--out", str(base["f1"]), *sel], ref, 3600))
        if not all(r["ok"] for r in results):
            print(json.dumps({"ok": False, "reference_failed": [r for r in results if not r["ok"]]}, ensure_ascii=False, indent=1)[:6000])
            return 2
    items = ["--items", str(base["items"])] if base["items"] else []
    f0 = [f"{g}/fingerprints.py", "check", "--root", str(root), "--baseline", str(base["f0"])] + (["--moves", a.moves] if a.moves else [])
    f6 = [f"{g}/actor_replay.py", "check", "--root", str(root), "--baseline", str(base["f6"])]
    learner = [f"{g}/replay.py", "check", "--root", str(root), "--jobs", str(a.jobs), "--baseline", str(base["f1"]), "--f6", str(base["f6"]), *items, *sel]
    f4 = [f"{g}/replay.py", "cross", "--root", str(root), "--ref-root", str(ref), "--jobs", str(a.jobs), "--f6", str(base["f6"]), *items,
          *(["--devices", "cpu"] if a.quick else [])]
    gates = [_run("F0", f0, root, 900), _run("F6", f6, root, 900), _run("F1/F2/F3", learner, root, 3600), _run("F4", f4, root, 3600)]
    if not a.quick:
        gates.append(_run("F5", [f"{g}/dry_resume.py", "check", "--root", str(root), "--ref-root", str(ref)], root, 1800))
    rep = {"root": str(root), "ref_root": str(ref), "regenerated_reference": bool(regen), "quick": a.quick,
           "ok": all(r["ok"] for r in gates), "gates": results + gates}
    if a.out:
        write_json(Path(a.out), rep)
    for r in results + gates:
        note = "  (rc 3: baseline made on another host; rerun with --ref-root)" if r["rc"] == 3 else ""
        print(f"{r['gate']:13s} {'PASS' if r['ok'] else 'FAIL'}  rc={r['rc']}  {r['seconds']}s{note}")
    for r in gates:
        if not r["ok"]:
            print(f"\n--- {r['gate']} ---\n{r['tail']}")
    print(json.dumps({"ok": rep["ok"]}))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
