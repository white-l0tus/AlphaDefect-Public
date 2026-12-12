"""采集推理进程（sts2rl/actor_infer_server.py）的微基准：收包方式（reader_threads = 0 单线程收包 / 4 每个连接一个收包线程）
与组批、前向是否重叠（actor_infer_pipeline = 0 串行 / 1 重叠）的各种组合（--variants，如 r0p0,r0p1）。

N 个客户端进程（默认 16）各自循环发真实的 fool-envd 帧（随机出手的整局与 Boss 练习混合，先录好，测的时候不开引擎），每个请求 64 或 128 帧；
推理进程照常收包、解码、凑批、组批（collate_ragged + _to_device），只有网络前向换成 sleep(a + b × 帧数)——放开 GIL 地等，同等显卡一样。
三个工况：cpu_ceiling（a = b = 0，只剩 CPU 活，即推理进程的 CPU 上限）、fixed_7ms（每批固定 7 毫秒）、per_row_40us（每帧 40 微秒）。
CPU 上没有锁页拷贝与 unified_packed_meta，t_pack 比显卡上小；这里比的是两种收包方式的相对差，不是显卡机的绝对吞吐。

--dread：帧用恐惧模式（reset 带 game_mode=dread）录。--max-rows：推理进程每批最多帧数（默认用配置的 1024；重叠要它不超过同时在途帧数的一半，
16 个客户端 × 64 帧时用 512）。--fwd real：不换前向，真的在 CPU 上跑缩小的网络（前向占 GIL 的部分也在，比 sleep 更接近真实）。
每个条件 = 新开一个推理进程，客户端连上后先预热再计时；各种方式交替跑 --reps 遍取中位数。报告：
  rows/s       计时窗口内收到回复的帧数 / 窗口秒数；
  send_wait    客户端卡在发送（sendall，消息比套接字缓冲大，推理进程不收就发不完）的时间占窗口的比例（各客户端平均）；
  reply_wait   发完到收齐回复的时间占比；srv_cpu 推理进程用掉的 CPU 核数；其余为推理进程自己的统计（每批、每请求毫秒）。

  cd python && OMP_NUM_THREADS=1 nice -n 10 python tools/perf/actor_infer_bench.py [--seconds 5] [--reps 3] [--json out.json]
  cd python && OMP_NUM_THREADS=1 nice -n 10 python tools/perf/actor_infer_bench.py --dread --variants r0p0,r0p1 --max-rows 512
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))

import numpy as np  # noqa: E402

CONFIG = REPO / "tools" / "refactor_gate" / "baseline" / "run10_v4a_config.json"
POINTS = {"cpu_ceiling": (0.0, 0.0), "fixed_7ms": (7e-3, 0.0), "per_row_40us": (0.0, 40e-6)}
N_BATCH = 8         # 每种请求大小录几份不同的帧，客户端轮流发


def make_cfg(run_dir: str):
    """run10_v4a 的组批开关，网络缩小（前向不跑，只为建网）。"""
    from sts2rl.config import TrainConfig
    cfg = TrainConfig.from_args(["--config", str(CONFIG)])
    cfg.run_dir, cfg.actor_device, cfg.actor_threads = run_dir, "cpu", 1
    cfg.actor_compile = cfg.actor_fast = cfg.actor_bf16 = cfg.actor_cudagraph = False
    cfg.model.d, cfg.model.heads, cfg.model.layers, cfg.model.ff_mult, cfg.model.xmem_layers = 64, 4, 2, 2, (1,)
    return cfg


def record_frames(cfg, sizes: list[int], rust_bin: str | None, seed: int = 0, dread: bool = False) -> dict[int, list]:
    """fool-envd 上随机出手，录下 {请求帧数: [Ragged × N_BATCH]}：一半引擎打整局、一半打 Boss 练习，前 40 步不要（都在开局）。"""
    import dataclasses

    from sts2env.rust_collector import RustCollector
    from sts2rl.features import Ragged
    n = max(sizes)
    c = dataclasses.replace(cfg, envs_per_actor=n, rust_bin=rust_bin or "", rust_env_threads=1, **({"game_mode": "dread"} if dread else {}))
    mf = c.mode_flags()
    rng = np.random.default_rng(seed)
    out: dict[int, list] = {s: [] for s in sizes}
    k_seed = 0

    def reset(env, i):
        nonlocal k_seed
        k_seed += 1
        if i % 2 == 0:
            env.send(i, dict(op="reset", mode="run", character="FOOL", ascension=10, seed=f"BENCH{k_seed}", privileged=True, future_content=True, **mf))
        else:
            env.send(i, dict(op="reset", mode="combat", privileged=True, **mf,
                             spec=dict(character="FOOL", act=int(rng.integers(3)), ascension=10, seed=f"BENCHC{k_seed}", encounter="boss")))
    with closing(RustCollector(c, subprocess.DEVNULL)) as env:
        for i in range(n):
            reset(env, i)
        step, pool = 0, []
        while len(pool) < N_BATCH * n:
            step += 1
            for i, o in env.recv_ready(timeout=10):
                if o.done or o.stuck or o.num_actions == 0:
                    reset(env, i)
                    continue
                if step >= 40 and step % 10 == 0:
                    pool.append((o, 1 - i % 2))
                env.send_step(i, int(rng.integers(o.num_actions)))
    for s in sizes:
        for j in range(N_BATCH):
            part = pool[j * n:j * n + s]
            out[s].append(Ragged.from_obs([o for o, _ in part], np.array([m for _, m in part])))
    return out


def server_main(cfg, weights: str, sock: str, readers: int, pipeline: int, a: float | None, b: float, ready, stop) -> None:
    import torch

    from sts2rl import actor
    from sts2rl import actor_infer_server as AIS

    def stub(net, batch, cfg_, device):
        n = len(batch["decision"])
        t = a + b * n
        if t > 0:
            time.sleep(t)
        return torch.zeros(n, int(batch["width"])), torch.zeros(n), torch.zeros(n)
    sys.stdout = open(os.devnull, "w")      # 推理进程的就绪、退出行不混进结果表
    if a is not None:           # None：真的跑网络前向（--fwd real）
        actor.infer_phi = stub      # ActorInferServer.run 在调用时才取它
    # pipeline 为 0 时不传这个参数：这个文件原样拷到没有 actor_infer_pipeline 的旧版本上也能跑（前后对比用）
    AIS.run_actor_infer_server(0, "cpu", cfg, weights, sock, ready, stop, readers, *((pipeline,) if pipeline else ()))


def client_main(k: int, frames_path: str, jobs, res) -> None:
    """等活 (套接字, 帧数, 预热结束时刻, 停止时刻)，按时钟（CLOCK_MONOTONIC，跨进程同一个）测完交回计数；None 结束。"""
    from sts2rl import actor_infer_server as AIS
    from sts2rl.infer import _recv_msg, _send
    with open(frames_path, "rb") as f:
        frames = pickle.load(f)
    res.put(("ready", k))
    while (job := jobs.recv()) is not None:
        sock, rows, warm, seconds = job
        cl = AIS.ActorInferClient(sock)
        cl.meta()
        res.put(("connected", k))
        t_start = jobs.recv() + warm
        t_stop = t_start + seconds
        j, n_req, t_enc, t_send, t_reply = k, 0, 0.0, 0.0, 0.0
        while True:
            t0 = time.perf_counter()
            parts = AIS.encode_request(frames[rows][j % N_BATCH]); j += 1
            t1 = time.perf_counter()
            _send(cl.sock, AIS.T_INFER, parts)
            t2 = time.perf_counter()
            typ, _ = _recv_msg(cl.sock)
            t3 = time.perf_counter()
            if typ != AIS.T_INFER:
                raise RuntimeError(f"推理进程回复类型 {typ}")
            if t3 >= t_stop:
                break
            if t3 >= t_start:       # 按收齐回复的时刻算进窗口
                n_req += 1; t_enc += t1 - t0; t_send += t2 - t1; t_reply += t3 - t2
        cl.close()
        res.put(("done", k, n_req, t_enc, t_send, t_reply))


def cpu_seconds(pid: int) -> float:
    f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def gather(res, kind: str, n: int) -> list:
    out = [res.get(timeout=180) for _ in range(n)]
    if any(x[0] != kind for x in out):
        raise RuntimeError(f"客户端回复 {[x[0] for x in out]}，应为 {kind}")
    return out


def run_one(ctx, cfg, weights, td, pipes, res, rows, readers, pipeline, a, b, warm, seconds) -> dict:
    from sts2rl import actor_infer_server as AIS
    sock = f"{td}/bench.sock"
    rx, tx = ctx.Pipe(duplex=False)
    stop = ctx.Event()
    srv = ctx.Process(target=server_main, args=(cfg, weights, sock, readers, pipeline, a, b, tx, stop), daemon=True)
    srv.start(); tx.close()
    try:
        if not rx.poll(120):
            raise RuntimeError("推理进程没有就绪")
        status, info = rx.recv()
        if status != "ok":
            raise RuntimeError(info)
        n = len(pipes)
        for p in pipes:
            p.send((sock, rows, warm, seconds))
        gather(res, "connected", n)
        ctl = AIS.ActorInferClient(sock)        # 取统计后马上断开：多连着一个不发请求的客户端会让“都在等”的凑批条件失效
        ctl.close()
        time.sleep(0.1)
        t0 = time.perf_counter()
        for p in pipes:
            p.send(t0)
        time.sleep(max(0.0, t0 + warm - time.perf_counter()))
        c0, w0 = cpu_seconds(srv.pid), time.perf_counter()
        time.sleep(max(0.0, t0 + warm + seconds - 0.05 - time.perf_counter()))
        cpu = (cpu_seconds(srv.pid) - c0) / (time.perf_counter() - w0)
        done = gather(res, "done", n)
        ctl = AIS.ActorInferClient(sock)
        st = ctl.stats()
        ctl.close()
    finally:
        stop.set()
        srv.join(10)
        if srv.is_alive():
            srv.kill()
    assert st["errors"] == 0 and srv.exitcode == 0
    req = sum(d[2] for d in done)
    return {"rows_s": req * rows / seconds, "send_wait": sum(d[4] for d in done) / (n * seconds), "reply_wait": sum(d[5] for d in done) / (n * seconds),
            "encode": sum(d[3] for d in done) / (n * seconds), "srv_cpu": cpu, "batch_rows": st["avg_batch_rows"], "collate_ms": st["collate_ms"],
            "pack_ms": st["pack_ms"], "fwd_ms": st["fwd_ms"], "reply_ms": st["send_ms"], "recv_main_ms_req": 1000 * st["t_recv"] / max(1, st["reqs"]),
            "recv_thread_ms_req": st["recv_thread_ms"], "queue_wait_ms_req": st["queue_wait_ms"], "concat_ms": st.get("concat_ms", 0.0),
            "fwd_idle": st.get("t_fwd_idle", 0.0) / max(1e-9, st["uptime"]), "batches_s": st["batches"] / max(1e-9, st["uptime"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--rows", default="64,128")
    ap.add_argument("--variants", default="r0p0,r4p0", help="逗号分隔的 r<收包线程>p<重叠>，如 r0p0,r0p1")
    ap.add_argument("--max-rows", type=int, default=0, help="推理进程每批最多帧数（0：用配置的值）")
    ap.add_argument("--wait-ms", type=float, default=-1.0, help="凑批最多等的毫秒数（负：用配置的值）")
    ap.add_argument("--dread", action="store_true", help="帧用恐惧模式录")
    ap.add_argument("--fwd", default="stub", choices=["stub", "real"], help="real：真的在 CPU 上跑缩小的网络（这时 --points 只取名字、不取等待时间）")
    ap.add_argument("--points", default=",".join(POINTS))
    ap.add_argument("--warm", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rust-bin", default=None)
    ap.add_argument("--json", default=None, help="逐次结果写到这个文件")
    a = ap.parse_args()
    import torch

    from sts2rl import actor_infer_server as AIS
    from sts2rl.model import PolicyValueNet
    sizes = [int(x) for x in a.rows.split(",")]
    modes = [(int(v[1:v.index("p")]), int(v[v.index("p") + 1:])) for v in a.variants.split(",")]
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="ais_bench_") as td:
        cfg = make_cfg(td)
        if a.max_rows > 0:
            cfg.actor_infer_max_rows = a.max_rows
        if a.wait_ms >= 0:
            cfg.actor_infer_wait_ms = a.wait_ms
        frames = record_frames(cfg, sizes, a.rust_bin, dread=a.dread)
        fpath, weights = f"{td}/frames.pkl", f"{td}/w.pt"
        with open(fpath, "wb") as f:
            pickle.dump(frames, f, protocol=5)
        torch.save(dict(version=0, progress=0.5, shaping=0.0, state=PolicyValueNet(cfg.model).state_dict()), weights)
        info = {"host_cpus": os.cpu_count(), "load": os.getloadavg()[0], "clients": a.clients, "seconds": a.seconds, "reps": a.reps,
                "wait_ms": cfg.actor_infer_wait_ms, "max_rows": cfg.actor_infer_max_rows, "dread": a.dread, "fwd": a.fwd}
        for s in sizes:
            byt = [sum(len(p) if isinstance(p, bytes) else p.nbytes for p in AIS.encode_request(r)) for r in frames[s]]
            info[f"msg_kib_{s}"] = round(sum(byt) / len(byt) / 1024, 1)
            info[f"tok_per_row_{s}"] = round(sum(len(r.tok_ints) for r in frames[s]) / (s * N_BATCH), 1)
        print(json.dumps(info), flush=True)
        res, pipes, procs = ctx.Queue(), [], []
        for k in range(a.clients):
            rx, tx = ctx.Pipe(duplex=False)
            p = ctx.Process(target=client_main, args=(k, fpath, rx, res), daemon=True)
            p.start(); rx.close()
            pipes.append(tx); procs.append(p)
        raw = []
        try:
            gather(res, "ready", a.clients)
            for rows in sizes:
                for name in (["real"] if a.fwd == "real" else a.points.split(",")):
                    pa, pb = (None, 0.0) if a.fwd == "real" else POINTS[name]
                    got = {m: [] for m in modes}
                    for rep in range(a.reps):
                        for m in (modes if rep % 2 == 0 else modes[::-1]):
                            r = run_one(ctx, cfg, weights, td, pipes, res, rows, m[0], m[1], pa, pb, a.warm, a.seconds)
                            got[m].append(r); raw.append({"rows": rows, "point": name, "readers": m[0], "pipeline": m[1], "rep": rep, **r})
                    for m in modes:
                        med = {k: statistics.median(x[k] for x in got[m]) for k in got[m][0]}
                        rs = [x["rows_s"] for x in got[m]]
                        print(f"rows={rows:<4} {name:<13} readers={m[0]} pipeline={m[1]}: {med['rows_s']:>8.0f} rows/s [{min(rs):.0f}, {max(rs):.0f}]  "
                              + "  ".join(f"{k}={v:.3f}" for k, v in med.items() if k != "rows_s"), flush=True)
        finally:
            for tx in pipes:
                try:
                    tx.send(None)
                except OSError:
                    pass
            for p in procs:
                p.join(5)
                if p.is_alive():
                    p.kill()
        if a.json:
            Path(a.json).write_text(json.dumps({"info": info, "runs": raw}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
