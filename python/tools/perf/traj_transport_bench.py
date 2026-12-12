"""궤적 전송(config.traj_transport: queue / sock)의 다중 프로세스 취수 벤치마크.

실제 공포 모드 궤적(fool-envd, run_actor 가 큐에 넣은 그대로)을 먼저 녹화해 두고(--record), 측정 때는 엔진 없이 N 개 생산자 프로세스가
그 궤적을 actor._put 으로 계속 보낸다(매번 새 gid·t_send, 분단 제출 단은 뺀다). 받는 쪽은 두 가지로 잰다:
  ingest   (= feeder) 취수 스레드(prep.Feeder)만: 이 프로세스가 버퍼에서 꺼내 버리기만 한다 → 취수 상한(스텝/초). feeder_get 의 100 만 스텝 환산 = 1048576 / 이 값
  prep     실제 조립 프로세스(PrepProcessPipeline: Feeder + collect_and_prep + 공유 메모리 포장)를 배치 단위로 돌린다 → 끝에서 끝까지의 스텝/초와
           t_collect·t_prep·feeder_get(배치당, 100 만 스텝 환산)
각 조건은 새 생산자·새 수신자로 --reps 번, 번갈아 돈다. 생산자는 nice 를 더 낮춰(+9) 받는 쪽이 코어를 먼저 쓰게 한다.

  cd python && OMP_NUM_THREADS=1 nice -n 10 python tools/perf/traj_transport_bench.py --record /path/trajs.pkl --record-steps 100000
  cd python && OMP_NUM_THREADS=1 nice -n 10 python tools/perf/traj_transport_bench.py --trajs /path/trajs.pkl [--producers 8] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import statistics
import sys
import tempfile
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))

CONFIG = REPO / "tools" / "refactor_gate" / "baseline" / "run10_v4a_config.json"
M = 1_048_576


def make_cfg(run_dir: str):
    """run10_v4a 의 수집·조립 스위치에 공포 모드, 망은 줄인다(녹화 때만 CPU 로 돈다)."""
    from sts2rl.config import TrainConfig
    cfg = TrainConfig.from_args(["--config", str(CONFIG)])
    cfg.run_dir, cfg.actor_device, cfg.actor_threads, cfg.learner_device = run_dir, "cpu", 1, "cpu"
    cfg.actor_compile = cfg.actor_fast = cfg.actor_bf16 = cfg.actor_cudagraph = False
    cfg.model.d, cfg.model.heads, cfg.model.layers, cfg.model.ff_mult, cfg.model.xmem_layers = 64, 4, 2, 2, (1,)
    cfg.game_mode, cfg.env_backend = "dread", "rust"
    return cfg


def record(path: str, steps: int, actors: int, rust_bin: str | None) -> None:
    """run_actor(fool-envd, 공포 모드, 무작위 초기화 망)가 큐에 넣는 건을 그대로 모아 저장한다."""
    import torch

    from sts2rl.actor import run_actor
    from sts2rl.model import PolicyValueNet
    with tempfile.TemporaryDirectory(prefix="trajrec_") as td:
        cfg = make_cfg(td)
        cfg.actors, cfg.envs_per_actor, cfg.actor_nice, cfg.rust_env_threads = actors, 48, 0, 1
        if rust_bin:
            cfg.rust_bin = rust_bin
        weights = f"{td}/w.pt"
        torch.save(dict(version=0, progress=0.5, shaping=0.0, state=PolicyValueNet(cfg.model).state_dict()), weights)
        ctx = mp.get_context("spawn")
        q, stop = ctx.Queue(maxsize=4096), ctx.Event()
        procs = [ctx.Process(target=run_actor, args=(r, cfg, weights, q, stop), daemon=True) for r in range(actors)]
        for p in procs:
            p.start()
        items, got = [], 0
        try:
            while got < steps:
                it = q.get(timeout=600)
                if it[0] == "error":
                    raise RuntimeError(it[2])
                items.append(it); got += it[2]["len"]
        finally:
            stop.set()
            for p in procs:
                p.join(10)
                if p.is_alive():
                    p.kill()
    with open(path, "wb") as f:
        pickle.dump(items, f, protocol=5)
    print(f"녹화: {len(items)} 건, {got} 스텝 → {path}", flush=True)


def producer_main(k: int, path: str, out_q, stop, ready) -> None:
    from sts2rl import actor
    from sts2rl.actor import MODE_RUN
    try:
        os.nice(9)
    except OSError:
        pass
    actor._STOP = stop
    with open(path, "rb") as f:
        dicts = [it[2] for it in pickle.load(f) if it[0] == "traj" and not it[2].get("segment")]
    ready.put(k)
    j = k * 997
    try:
        while not stop.is_set():
            d = dict(dicts[j % len(dicts)]); j += 1
            d["t_send"] = time.time()
            if d["mode"] == MODE_RUN:
                d["gid"] = os.urandom(8).hex()
            actor._put(out_q, ("traj", k, d))
    finally:
        out_q.cancel_join_thread()


def make_src(ctx, transport: str, cap: int):
    if transport == "sock":
        from sts2rl.traj_transport import TrajSock
        return TrajSock()
    return ctx.Queue(maxsize=cap)


def run_one(ctx, cfg, path: str, transport: str, mode: str, producers: int, seconds: float, warm: float) -> dict:
    from sts2rl.prep import Feeder
    from sts2rl.prep_worker import PrepProcessPipeline
    q_cap = max(64, int(cfg.queue_steps * cfg.batch_steps / cfg.queue_item_steps))
    prefetch = int(cfg.prefetch_steps * cfg.batch_steps / cfg.queue_item_steps)
    src = make_src(ctx, transport, q_cap)
    cap = prefetch + (q_cap if transport == "sock" else 0)        # train.start_runtime 과 같은 규칙
    stop, ready = ctx.Event(), ctx.Queue()
    procs = [ctx.Process(target=producer_main, args=(k, path, src, stop, ready), daemon=True) for k in range(producers)]
    for p in procs:
        p.start()
    out: dict = {}
    feeder = pipe = None
    try:
        for _ in procs:
            ready.get(timeout=120)
        if mode in ("ingest", "feeder"):
            feeder = Feeder(src, cap)
            t_end = time.perf_counter() + warm
            while time.perf_counter() < t_end:
                feeder.get(10)
            a0, t0, steps, n = feeder.activity, time.perf_counter(), 0, 0
            while (now := time.perf_counter()) - t0 < seconds:
                steps += feeder.get(10)[2]["len"]; n += 1
            a1 = feeder.activity
            out = {"steps_s": steps / (now - t0), "items_s": n / (now - t0), "feeder_get_frac": (a1[1] - a0[1]) / (now - t0)}
        else:
            pipe = PrepProcessPipeline(src, cfg, dd="off", run_dir=None, want_wp=False, want_fh=bool(cfg.model.future_head), want_co=False,
                                       prefetch_items=cap, ctx=ctx)
            pipe.submit(0); pipe.result().release()         # 첫 배치는 예열
            t0, steps, rows = time.perf_counter(), 0, []
            while time.perf_counter() - t0 < seconds or not rows:
                pipe.submit(0)
                B = pipe.result()
                got = sum(int(c[1]) for c in B.cur.values())
                steps += got
                rows.append({"steps": got, "t_collect": B.t_collect, "t_prep": B.t_prep, **{k: pipe.profile.get(k, 0.0) for k in
                             ("source_get", "feeder_get", "feeder_put", "feeder_items", "pack", "ragged_copy", "submit_to_ready")}})
                B.release()
            wall = time.perf_counter() - t0
            tot = sum(r["steps"] for r in rows)
            out = {"steps_s": steps / wall, "batches": len(rows),
                   **{k + "_1m": sum(r[k] for r in rows) / tot * M for k in rows[0] if k not in ("steps", "feeder_items")},
                   "wall_1m": wall / tot * M, "items_per_batch": statistics.mean(r["feeder_items"] for r in rows)}
    finally:
        stop.set()
        if feeder is not None:
            feeder.stop.set(); feeder.thread.join()
        if pipe is not None:
            pipe.close(timeout=20)
        for p in procs:
            p.join(5)
            if p.is_alive():
                p.kill(); p.join(5)
        if transport == "queue":
            src.cancel_join_thread(); src.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default=None, help="녹화만 하고 끝낸다(저장할 경로)")
    ap.add_argument("--record-steps", type=int, default=100_000)
    ap.add_argument("--record-actors", type=int, default=5)
    ap.add_argument("--rust-bin", default=None)
    ap.add_argument("--trajs", default=None, help="녹화해 둔 궤적 파일")
    ap.add_argument("--producers", type=int, default=8)
    ap.add_argument("--max-trajs", type=int, default=400, help="생산자가 돌려 보내는 궤적 수(녹화에서 고르게 뽑는다; 메모리 상한)")
    ap.add_argument("--transports", default="queue,sock")
    ap.add_argument("--modes", default="ingest,prep")
    ap.add_argument("--batch-steps", type=int, default=131072)
    ap.add_argument("--prefetch-steps", type=float, default=1.0)
    ap.add_argument("--prep-threads", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--warm", type=float, default=1.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.record:
        return record(a.record, a.record_steps, a.record_actors, a.rust_bin)
    if not a.trajs:
        ap.error("--trajs 또는 --record 가 필요하다")
    from multiprocessing.reduction import ForkingPickler
    with open(a.trajs, "rb") as f:
        items = [it for it in pickle.load(f) if it[0] == "traj" and not it[2].get("segment")]
    # 생산자마다 녹화 전체(10 만 스텝 ≈ 1.2 GiB)를 올리면 16 프로세스에서 32 GiB 를 넘긴다(2026-12-12 OOM): 고르게 뽑은 --max-trajs 건만
    # 따로 저장해 생산자는 그것만 읽는다(400 건 ≈ 100 MiB / 프로세스)
    items = items[:: max(1, len(items) // a.max_trajs)][:a.max_trajs]
    raw = sum(len(ForkingPickler.dumps(it)) for it in items) / sum(it[2]["len"] for it in items)
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="trajbench_") as td:
        sub = f"{td}/sub.pkl"
        with open(sub, "wb") as f:
            pickle.dump(items, f, protocol=5)
        info_sub = {"trajs": len(items), "steps": sum(it[2]["len"] for it in items)}
        del items
        a.trajs = sub
        cfg = make_cfg(td)
        cfg.batch_steps, cfg.prefetch_steps, cfg.prep_threads, cfg.async_prep_proc = a.batch_steps, a.prefetch_steps, a.prep_threads, True
        info = {"host_cpus": os.cpu_count(), "load": os.getloadavg()[0], "producers": a.producers, "seconds": a.seconds, "reps": a.reps,
                "batch_steps": a.batch_steps, "prefetch_steps": a.prefetch_steps, "bytes_per_step": round(raw), "gib_per_1m": round(raw * M / 2**30, 2), **info_sub}
        print(json.dumps(info), flush=True)
        trs, raws = a.transports.split(","), []
        for mode in a.modes.split(","):
            got = {t: [] for t in trs}
            for rep in range(a.reps):
                for t in (trs if rep % 2 == 0 else trs[::-1]):
                    r = run_one(ctx, cfg, a.trajs, t, mode, a.producers, a.seconds, a.warm)
                    got[t].append(r); raws.append({"mode": mode, "transport": t, "rep": rep, **r})
            for t in trs:
                med = {k: statistics.median(x[k] for x in got[t]) for k in got[t][0]}
                ss = [x["steps_s"] for x in got[t]]
                extra = f"  feeder_get_1m={M / med['steps_s']:.1f}s" if mode in ("ingest", "feeder") else ""
                print(f"{mode:<6} {t:<5}: {med['steps_s']:>9.0f} steps/s [{min(ss):.0f}, {max(ss):.0f}]{extra}  "
                      + "  ".join(f"{k}={v:.2f}" for k, v in med.items() if k != "steps_s"), flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps({"info": info, "runs": raws}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
