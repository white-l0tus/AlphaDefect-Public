"""F6 actor record / replay harness (Wave 0A).

``record``    runs the real ``sts2rl.actor._actor_loop`` against the real C# engine with a recording VecEnv and saves,
              per engine slot, the raw engine response bytes (or engine error text) in arrival order. The stream is plain
              builtins (dict / list / bytes / str) pickled + gzipped, so it does not depend on any sts2rl class location.
``replay``    runs ``_actor_loop`` (fixed seed, CPU, 1 thread) against a ScriptedEnv that answers every pending request
              from the recorded stream in slot order, synchronously, and captures every queued item and every request.
              Items are compared with ``gid`` / ``t_send`` / ``seconds`` removed (os.urandom / wall clock).
``baseline``  two replays must agree; freezes the replayed trajectory items as the fixed learner input for F1/F2/F4
              (replay.py) and writes baseline/f6.json. Ragged objects are stored as plain field dicts and rebuilt with
              whatever ``sts2rl.features.Ragged`` the tree under test has; gid / wall-clock fields are normalized so the
              frozen file is byte-reproducible from the stream.
``check``     one replay compared with baseline/f6.json.

  python tools/refactor_gate/actor_replay.py record   [--frames 3000] [--envs 4]     (needs the C# engine; not deterministic)
  python tools/refactor_gate/actor_replay.py replay   [--root R] [--runs 2] [--out f6_runs.json]
  python tools/refactor_gate/actor_replay.py baseline
  python tools/refactor_gate/actor_replay.py check    [--root R]

Fixtures go to $REFACTOR_GATE_CACHE (default ~/refactor_gate_cache); their content digest is pinned in baseline/f6.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import pickle
import sys
import tempfile
import threading
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refactor_gate.common import (BASELINE_DIR, CACHE_DIR, ENGINE_DLL, SCALE_MODEL, config_source_info, digest,  # noqa: E402
                                  file_sha256, host_info, read_json, run10_config, use_root, write_json)

# v2 (Wave 0 closeout): recorded and replayed with the run10_v4a actor config (v1 used the older v24181 prod config)
STREAM_NAME = "actor_stream_v2.pkl.gz"
ITEMS_NAME = "train_items_v2.pkl.gz"
EXCLUDE_KEYS = ("gid", "t_send", "seconds")
SEED = 0


# ---------------------------------------------------------------- config

def apply_cfg(cfg, train: dict, model: dict):
    import sts2rl.config as C
    known = {f.name for f in dataclasses.fields(C.TrainConfig)} | {"engine"}
    for k, v in train.items():
        if k in known:
            setattr(cfg, k, v)
    for k, v in model.items():
        setattr(cfg.model, k, tuple(v) if isinstance(getattr(cfg.model, k, None), tuple) else v)
    return cfg


def actor_cfg(run_dir: str, envs: int = 4):
    """run10_v4a TrainConfig with a small actor net (SCALE_MODEL), CPU, one actor, the C# engine and every label producer on
    (co_heads; fh / survival labels follow the live future_head / survival_head)."""
    from sts2rl.config import TrainConfig
    p = run10_config()
    cfg = apply_cfg(TrainConfig(), {k: v for k, v in p.items() if k != "model"}, p["model"])
    return apply_cfg(cfg, {
        "run_dir": run_dir, "seed": SEED, "actors": 1, "envs_per_actor": envs, "actor_device": "cpu", "learner_device": "cpu",
        "actor_threads": 1, "actor_fast": False, "actor_compile": False, "actor_bf16": False, "actor_nice": 0, "eval_runs": 0,
        "co_heads": True, "value_probe": False, "run_replay_frac": 0.0, "luck_cv": False, "skip_easy": False,
        "search_collect_rooms": "", "bridge_port": None, "chain_problems": "", "env_backend": "csharp",
    }, SCALE_MODEL)


def publish_weights(cfg, path: Path) -> None:
    """Version-0 weights for the actor: seed-0 PolicyValueNet, published with the tree's own train.publish."""
    import torch
    from sts2rl.model import PolicyValueNet
    from sts2rl.train import publish
    torch.manual_seed(SEED)
    net = PolicyValueNet(cfg.model)
    publish(net, path, 0, cfg.progress_init, 0.0, None)


# ---------------------------------------------------------------- envs / queue

class ListQueue:
    """Stands in for the actor's mp.Queue: records items in put order."""

    def __init__(self):
        self.items = []

    def put(self, item, block=True, timeout=None):
        self.items.append(item)

    def cancel_join_thread(self):
        pass


class RecordingEnv:
    """Real VecEnv; every engine response (bytes or EngineError text) is appended to streams[i]."""

    def __init__(self, n: int, log, stop: threading.Event, frames: int):
        from sts2env import VecEnv
        self.v = VecEnv(n, dll=ENGINE_DLL, log=log, engine="csharp")
        self.streams = [[] for _ in range(n)]
        self.reqs = [[] for _ in range(n)]
        self.stop, self.frames, self.count = stop, frames, 0
        for i, e in enumerate(self.v.envs):
            self._wrap(i, e)

    def _wrap(self, i, e):
        from sts2env import EngineError
        raw = e._proc.recv

        def recv():
            try:
                b = raw()
            except EngineError as err:
                self.streams[i].append({"err": str(err)})
                raise
            self.streams[i].append({"buf": bytes(b)})
            self.count += 1
            if self.count >= self.frames:
                self.stop.set()
            return b
        e._proc.recv = recv

    @property
    def envs(self):
        return self.v.envs

    @property
    def pending(self):
        return self.v.pending

    def send(self, i, req):
        self.reqs[i].append(req)
        self.v.send(i, req)

    def send_step(self, i, a):
        self.send(i, {"op": "step", "action": int(a)})

    def recv_ready(self, timeout=None):
        return self.v.recv_ready(timeout)

    def close(self):
        self.v.close()


class ScriptedEnv:
    """Deterministic replay: answers all pending requests in slot order from the recorded per-slot stream.
    The first time any pending slot runs out, sets the stop event and returns nothing (a deterministic cut)."""

    def __init__(self, streams: list[list[dict]], stop: threading.Event):
        self.streams = [list(s) for s in streams]
        self.pos = [0] * len(streams)
        self._pending: set[int] = set()
        self.sent: list = []
        self.stop = stop

    @property
    def envs(self):
        raise RuntimeError("ScriptedEnv has no engine handles (luck_cv must be off)")

    @property
    def pending(self):
        return self._pending

    def send(self, i, req):
        self.sent.append([int(i), req])
        self._pending.add(i)

    def send_step(self, i, a):
        self.send(i, {"op": "step", "action": int(a)})

    def recv_ready(self, timeout=None):
        from sts2env import EngineError
        from sts2env.protocol import parse
        if not self._pending:
            return []
        ids = sorted(self._pending)
        if any(self.pos[i] >= len(self.streams[i]) for i in ids):
            self.stop.set()
            return []
        out = []
        for i in ids:
            rec = self.streams[i][self.pos[i]]; self.pos[i] += 1
            self._pending.discard(i)
            out.append((i, EngineError(rec["err"]) if "err" in rec else parse(rec["buf"])))
        return out

    def close(self):
        pass


# ---------------------------------------------------------------- record / replay

def stream_path() -> Path:
    return CACHE_DIR / STREAM_NAME


def _gz_dump(obj, out: Path) -> None:
    """gzip with mtime=0 so the same content always gives the same file bytes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as f:
        pickle.dump(obj, f, protocol=4)


def record(frames: int, envs: int, out: Path) -> dict:
    import torch
    from sts2rl import actor as A
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="rg_rec_") as td:
        cfg = actor_cfg(td, envs)
        wpath = Path(td) / "weights.pt"
        publish_weights(cfg, wpath)
        stop = threading.Event()
        q = ListQueue()
        with open(Path(td) / "engine.log", "ab") as log:
            env = RecordingEnv(envs, log, stop, frames)
            t0 = time.time()
            A._STOP = stop
            A._actor_loop(0, cfg, str(wpath), q, stop, env)
    blob = {"format": "refactor_gate.actor_stream/1", "frames": frames, "envs": envs, "seed": SEED,
            "streams": env.streams, "requests": env.reqs}
    _gz_dump(blob, out)
    return {"path": str(out), "sha256": file_sha256(out), "bytes": out.stat().st_size, "frames": sum(len(s) for s in env.streams),
            "per_env": [len(s) for s in env.streams], "items_seen": len(q.items), "seconds": round(time.time() - t0, 1)}


def stream_info(sp: Path, stream: dict) -> dict:
    """The fixture is pinned by content (engine bytes per slot), not by the gzip file bytes."""
    return {"path": str(sp), "content_digest": digest(stream["streams"]), "sha256": file_sha256(sp),
            "frames": sum(len(s) for s in stream["streams"]), "envs": stream["envs"]}


def load_stream(path: Path) -> dict:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def replay_once(stream: dict) -> tuple[list, list]:
    """Returns (queued items, requests) of one deterministic replay."""
    import numpy as np
    import torch
    from sts2rl import actor as A
    torch.set_num_threads(1)
    torch.manual_seed(SEED); np.random.seed(SEED)
    with tempfile.TemporaryDirectory(prefix="rg_rep_") as td:
        cfg = actor_cfg(td, stream["envs"])
        wpath = Path(td) / "weights.pt"
        publish_weights(cfg, wpath)
        stop = threading.Event()
        q = ListQueue()
        env = ScriptedEnv(stream["streams"], stop)
        A._STOP = stop
        A._actor_loop(0, cfg, str(wpath), q, stop, env)
    return q.items, env.sent


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in EXCLUDE_KEYS}
    if isinstance(x, (list, tuple)):
        return type(x)(strip(v) for v in x)
    return x


def summarize(items: list, sent: list) -> dict:
    errors = [it for it in items if it and it[0] == "error"]
    traj = [it for it in items if it and it[0] == "traj"]
    steps = sum(int(it[2].get("len", 0)) for it in traj)
    return {"n_items": len(items), "n_traj": len(traj), "n_steps": steps, "n_errors": len(errors), "n_requests": len(sent),
            "items_digest": digest(strip(items)), "requests_digest": digest(sent),
            "item_digests": [digest(strip(it))[:16] for it in items],
            **({"errors": [e[2][-600:] for e in errors]} if errors else {})}


# ---------------------------------------------------------------- frozen learner fixture

def to_plain(x):
    from sts2rl.features import Ragged
    if isinstance(x, Ragged):
        return {"__ragged__": {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}}
    if isinstance(x, dict):
        return {k: to_plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [to_plain(v) for v in x]
    if isinstance(x, tuple):
        return tuple(to_plain(v) for v in x)
    return x


def from_plain(x):
    from sts2rl.features import Ragged
    if isinstance(x, dict):
        if "__ragged__" in x and len(x) == 1:
            return Ragged(**x["__ragged__"])
        return {k: from_plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [from_plain(v) for v in x]
    if isinstance(x, tuple):
        return tuple(from_plain(v) for v in x)
    return x


def items_path() -> Path:
    return CACHE_DIR / ITEMS_NAME


def normalize(traj: list[dict]) -> list[dict]:
    """Makes the frozen items reproducible from the stream: gid (os.urandom) -> 'g0000'… in first-seen order
    (segments of one run keep sharing an id), wall-clock fields -> 0.0."""
    ids: dict = {}
    out = []
    for t in traj:
        t = dict(t)
        if t.get("gid") is not None:
            t["gid"] = ids.setdefault(t["gid"], f"g{len(ids):04d}")
        for k in ("t_send", "seconds"):
            if k in t:
                t[k] = 0.0
        out.append(t)
    return out


def freeze(items: list, out: Path) -> dict:
    traj = normalize([to_plain(it[2]) for it in items if it and it[0] == "traj"])
    _gz_dump({"format": "refactor_gate.train_items/1", "items": traj}, out)
    return {"path": str(out), "sha256": file_sha256(out), "bytes": out.stat().st_size, "n_items": len(traj),
            "n_steps": sum(int(t["len"]) for t in traj), "content_digest": digest(traj)}


def items_content_digest(path: Path) -> str:
    with gzip.open(path, "rb") as f:
        return digest(pickle.load(f)["items"])


def load_items(path: Path) -> list[dict]:
    with gzip.open(path, "rb") as f:
        return [from_plain(t) for t in pickle.load(f)["items"]]


# ---------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("record", "replay", "check", "baseline"))
    ap.add_argument("--root", default=None)
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--stream", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline", default=str(BASELINE_DIR / "f6.json"))
    a = ap.parse_args(argv)
    use_root(a.root)
    sp = Path(a.stream) if a.stream else stream_path()
    if a.cmd == "record":
        print(json.dumps(record(a.frames, a.envs, sp)))
        return 0
    stream = load_stream(sp)
    if a.cmd == "baseline":
        runs = []
        for _ in range(max(2, a.runs)):
            items, sent = replay_once(stream)
            runs.append((items, sent, summarize(items, sent)))
        same = all(r[2]["items_digest"] == runs[0][2]["items_digest"] and r[2]["requests_digest"] == runs[0][2]["requests_digest"] for r in runs)
        if not same:
            print(json.dumps({"identical": False, "runs": [r[2]["items_digest"] for r in runs]}))
            return 1
        res = {"tool": "refactor_gate.actor_replay/2", "host": host_info(), "config": config_source_info(), "exclude_keys": list(EXCLUDE_KEYS),
               "stream": stream_info(sp, stream),
               "replay": runs[0][2], "reproducible_runs": len(runs),
               "train_items": freeze(runs[0][0], Path(a.out) if a.out else items_path())}
        write_json(Path(a.baseline), res)
        print(json.dumps({k: v for k, v in res.items() if k != "replay"} | {"replay": {k: v for k, v in res["replay"].items() if k != "item_digests"}}))
        return 0
    base = read_json(a.baseline) if Path(a.baseline).exists() else None
    if base and digest(stream["streams"]) != base["stream"]["content_digest"]:
        print(f"stream fixture {sp} does not match baseline content digest {base['stream']['content_digest']}", file=sys.stderr)
        return 2
    if base and a.cmd == "check" and base.get("host", {}).get("key") != host_info()["key"]:
        print(f"baseline/f6.json was made on host {base.get('host')}; this host is {host_info()}. Item values are CPU-numeric: "
              "compare on the same host or use check_all.py --ref-root <pristine baseline tree>.", file=sys.stderr)
        return 3
    runs = []
    for _ in range(a.runs if a.cmd == "replay" else 1):
        t0 = time.time()
        items, sent = replay_once(stream)
        s = summarize(items, sent); s["seconds"] = round(time.time() - t0, 1)
        runs.append(s)
    res = {"stream": stream_info(sp, stream), "runs": runs,
           "identical": all(r["items_digest"] == runs[0]["items_digest"] and r["requests_digest"] == runs[0]["requests_digest"] for r in runs)}
    if base:
        b = base["replay"]
        res["matches_baseline"] = runs[0]["items_digest"] == b["items_digest"] and runs[0]["requests_digest"] == b["requests_digest"]
        if not res["matches_baseline"]:
            cur = runs[0]["item_digests"]
            res["first_divergent_item"] = next((k for k, (x, y) in enumerate(zip(b["item_digests"], cur)) if x != y),
                                               min(len(cur), len(b["item_digests"])))
    if a.out:
        write_json(Path(a.out), res)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"} | {"runs": [{k: v for k, v in r.items() if k != "item_digests"} for r in runs]}))
    ok = res["identical"] and res.get("matches_baseline", True) and all(r["n_errors"] == 0 for r in runs)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
