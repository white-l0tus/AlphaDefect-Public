"""采集进程共用推理进程（config.actor_infer_server，sts2rl/actor_infer_server.py）的测试。

  OMP_NUM_THREADS=1 python -m pytest -q python/tests/test_actor_infer_server.py

合成帧（借 test_cand_attn / test_action_dedup 的造法）：
  - 线上编码逐位往返（含 Rust 战术计算扩展块）；设备表与不支持组合的报错；
  - 数值对照：推理进程 + ActorInferClient 与本地 collate_ragged + actor.infer_phi 在战斗、局外混合帧上的对数几率、价值、牌组打分；
  - 权重热换：改写权重文件后推理进程原地换权重，回复的版本加一、输出随之变；progress / shaping / combat_temp 跟着回；
  - 8 个客户端同时发：跨请求凑批、按请求切开（各自对照本地前向）、max_rows 分块、推理进程退出与套接字清理；
  - 异步收包（actor_infer_reader_threads）：与单线程路径逐位相同、消息发到一半断开、退出时线程与套接字清理、排队时热换权重；
  - 采集进程分段计时（actor_profile）：关时轨迹键集合不变，开时各段合计 ≥ 90% 墙钟（要 fool-envd），组批合计进 profile["actor"]。
真引擎 CPU 冒烟（没有引擎或 dotnet 时跳过）：python -m sts2rl.train --actor-infer-server true --actor-device cpu --actors 4，
跑满 ≥ 2 版、nan_skipped 为 0、正常退出、不留套接字文件。
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import multiprocessing as mp
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env.rust_collector import DEFAULT_BIN, RustCollector  # noqa: E402
from sts2rl import actor  # noqa: E402
from sts2rl import actor_infer_server as AIS  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, dedup_mode  # noqa: E402
from sts2rl.model import PolicyValueNet, load_state  # noqa: E402
from test_cand_attn import FULL, make_net, mixed_obs, varied_frame  # noqa: E402
from test_action_dedup import select_frame, strikes_frame  # noqa: E402

NET_KW = dict(FULL, unified_cand=True, cand_attn=True, randomize=True)


def make_cfg(tmp_path: Path, **kw) -> TrainConfig:
    cfg = TrainConfig(run_dir=str(tmp_path), action_dedup=True, action_dedup_scope="all", actor_threads=1, **kw)
    cfg.model = dataclasses.replace(make_net(**NET_KW).cfg)
    return cfg


def save_weights(path: Path, state: dict, version: int, progress: float = 0.25, shaping: float = 0.0, **extra) -> None:
    """同学习进程 publish：先写临时文件再原子改名（推理进程按修改时间判断换没换）。"""
    tmp = path.with_suffix(".tmp")
    torch.save(dict(version=version, progress=progress, shaping=shaping, state=state, **extra), tmp)
    os.replace(tmp, path)


def local_net(cfg: TrainConfig, state: dict) -> PolicyValueNet:
    net = PolicyValueNet(cfg.model).eval()
    load_state(net, state)
    return net


@torch.no_grad()
def local_infer(net, cfg, r: Ragged):
    bt = collate_ragged(r, dedup=dedup_mode(cfg.action_dedup, cfg.action_dedup_scope))
    lg, vl, z = actor.infer_phi(net, bt.to("cpu"), cfg, torch.device("cpu"))
    return lg.numpy(), vl.numpy(), z.numpy()


def frames(seed: int, n: int) -> Ragged:
    """战斗、局外混合的 n 帧（各帧随 seed 变）。"""
    obs, modes = mixed_obs()
    rng = np.random.default_rng(seed)
    pick = [varied_frame(int(rng.integers(2, 8)), int(rng.integers(1 << 20))) if k % 3 == 0 else obs[(k + seed) % len(obs)]
            for k in range(n)]
    md = [int(modes[(k + seed) % len(obs)]) if k % 3 else int(rng.integers(2)) for k in range(n)]
    return Ragged.from_obs(pick, np.asarray(md))


class ThreadServer:
    """同进程线程里跑的推理进程（数值、热换权重的测试用；并发的测试另开进程）。"""

    def __init__(self, cfg, wpath, sock, **kw):
        self.srv = AIS.ActorInferServer(cfg, "cpu", str(wpath), str(sock), log=lambda m: None, **kw)
        self.srv.bind()
        self.stop = threading.Event()
        self.th = threading.Thread(target=self.srv.serve, kwargs=dict(stop=self.stop.is_set, stats_every=0), daemon=True)
        self.th.start()

    def close(self):
        self.stop.set()
        self.th.join(timeout=10)
        assert not self.th.is_alive()


def assert_close(a, b, tol=1e-5):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    fa, fb = np.isfinite(a), np.isfinite(b)
    assert (fa == fb).all() and (a[~fa] == b[~fb]).all()        # -inf 填充位置一致
    if fa.any():
        assert float(np.abs(a[fa] - b[fb]).max()) <= tol


# ---------------------------------------------------------------- 编码、配置

@pytest.mark.unit
def test_wire_roundtrip_bit_exact_with_tac_blocks():
    obs, modes = mixed_obs()
    r = Ragged.from_obs(obs, modes)
    for tac in (False, True):
        if tac:
            rng = np.random.default_rng(0)
            r.tac_glob = rng.random((len(r), 24), dtype=np.float32)
            r.tac_cand = rng.random((len(r.cand_ints), 16), dtype=np.float32)
        parts = AIS.encode_request(r)
        buf = bytearray(b"".join(bytes(p) if isinstance(p, (bytes, bytearray)) else np.ascontiguousarray(p).tobytes() for p in parts))
        q = AIS.decode_request(buf)
        for k in ("header", "tok_ints", "tok_feats", "tok_priv", "tok_off", "cand_ints", "cand_feats", "cand_off"):
            a, b = getattr(r, k), getattr(q, k)
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), k
        assert np.array_equal(r.modes(), q.modes()) and q.modes().dtype == np.int64
        if tac:
            assert np.array_equal(q.tac_glob, r.tac_glob) and np.array_equal(q.tac_cand, r.tac_cand)
        else:
            assert q.tac_glob is None and "tac_glob" not in q.__dict__


@pytest.mark.unit
def test_server_devices_and_config_flags():
    assert AIS.server_devices("cpu") == ["cpu"]
    assert AIS.server_devices("cuda") == ["cuda"]
    assert AIS.server_devices("cuda:3") == ["cuda:3"]
    assert AIS.server_devices("cuda:2,3") == ["cuda:2", "cuda:3"]
    assert AIS.server_devices("cuda:2,cuda:3,3") == ["cuda:2", "cuda:3", "cuda:3"]
    assert [AIS.rank_device("cuda:2,3", r) for r in range(3)] == ["cuda:2", "cuda:3", "cuda:2"]
    assert [AIS.rank_device("cuda:2,cuda:3", r) for r in range(2)] == ["cuda:2", "cuda:3"]     # 原来会拼出 "cuda:cuda:3"
    assert AIS.rank_device("cuda:1", 5) == "cuda:1" and AIS.rank_device("cpu", 3) == "cpu"
    d = TrainConfig()
    assert d.actor_infer_pipeline == 0 and TrainConfig.from_args(["--actor-infer-pipeline", "1"]).actor_infer_pipeline == 1
    assert d.actor_infer_server is False and d.actor_infer_wait_ms == 1.5 and d.actor_infer_max_rows == 1024
    c = TrainConfig.from_args(["--actor-infer-server", "true", "--actor-infer-wait-ms", "0.5", "--actor-infer-max-rows", "256"])
    assert c.actor_infer_server is True and c.actor_infer_wait_ms == 0.5 and c.actor_infer_max_rows == 256
    assert TrainConfig.from_args(["--actor-infer-server", "false"]).actor_infer_server is False
    assert d.actor_infer_reader_threads == 0 and d.actor_profile is False
    c = TrainConfig.from_args(["--actor-infer-reader-threads", "4", "--actor-profile", "true"])
    assert c.actor_infer_reader_threads == 4 and c.actor_profile is True
    assert TrainConfig.from_args(["--actor-profile", "false"]).actor_profile is False
    assert AIS.unsupported_reason(d) is None
    for kw in (dict(skip_easy=True), dict(wp_shaping=0.1), dict(search_collect_rooms="Boss")):
        c = TrainConfig(**kw)
        assert AIS.unsupported_reason(c)
        with pytest.raises(ValueError, match="actor_infer_server"):
            AIS.start_servers(c, mp.get_context("spawn"), "/nonexistent/w.pt", None)


# ---------------------------------------------------------------- 数值、热换权重

@pytest.mark.integration
@torch.no_grad()
def test_parity_with_local_infer_phi(tmp_path):
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, state, 1)
    ref = local_net(cfg, state)
    srv = ThreadServer(cfg, wpath, sock)
    try:
        cl = AIS.ActorInferClient(str(sock))
        assert cl.meta()[0] == 1
        for seed, n in ((0, 6), (1, 1), (2, 17), (3, 40)):
            r = frames(seed, n)
            lg, vl, z, ver = cl.infer(r)
            assert ver == 1 and cl.last_meta[1] == 0.25
            elg, evl, ez = local_infer(ref, cfg, r)
            assert lg.shape == elg.shape and vl.shape == (n,) and z.shape == (n,)
            assert_close(lg, elg); assert_close(vl, evl); assert_close(z, ez)
            assert lg.flags.writeable       # torch.from_numpy 不报只读警告
        s = cl.stats()
        assert s["batches"] == 4 and s["rows"] == 6 + 1 + 17 + 40 and s["errors"] == 0 and s["reloads"] == 0
        cl.close()
    finally:
        srv.close()
    assert not sock.exists()


@pytest.mark.integration
@torch.no_grad()
def test_hot_weight_reload_in_place(tmp_path):
    cfg = make_cfg(tmp_path)
    s1 = make_net(**NET_KW).state_dict()
    s2 = make_net(seed=7, **NET_KW).state_dict()
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, s1, 5)
    srv = ThreadServer(cfg, wpath, sock)
    try:
        params_before = [p.data_ptr() for p in srv.srv.net.parameters()]
        cl = AIS.ActorInferClient(str(sock))
        r = frames(11, 12)
        lg1, vl1, z1, v1 = cl.infer(r)
        assert v1 == 5 and np.isnan(cl.last_meta[3])
        assert_close(lg1, local_infer(local_net(cfg, s1), cfg, r)[0])
        save_weights(wpath, s2, 6, progress=0.75, shaping=0.5, combat_temp=0.8)
        deadline = time.time() + 10
        while cl.infer(r)[3] != 6:
            assert time.time() < deadline
            time.sleep(0.06)
        lg2, vl2, z2, v2 = cl.infer(r)
        assert v2 == 6 and cl.last_meta[1:] == (0.75, 0.5, pytest.approx(0.8))
        extra = {}
        assert cl.apply_meta(extra) == (6, 0.75, 0.5) and extra["combat_temp"] == pytest.approx(0.8)
        elg, evl, ez = local_infer(local_net(cfg, s2), cfg, r)
        assert_close(lg2, elg); assert_close(vl2, evl); assert_close(z2, ez)
        assert not np.allclose(vl1, vl2)
        assert [p.data_ptr() for p in srv.srv.net.parameters()] == params_before        # 原地换：编译图、CUDA Graph 照常可用
        assert cl.stats()["reloads"] == 1
        cl.close()
    finally:
        srv.close()


@pytest.mark.integration
def test_max_rows_splits_batches(tmp_path):
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, state, 1)
    srv = ThreadServer(cfg, wpath, sock, wait_ms=300.0, max_rows=5)
    try:
        clients = [AIS.ActorInferClient(str(sock)) for _ in range(4)]
        out = [None] * 4
        go = threading.Barrier(4)

        def work(k):
            go.wait()
            out[k] = clients[k].infer(frames(20 + k, 4))
        ths = [threading.Thread(target=work, args=(k,)) for k in range(4)]
        [t.start() for t in ths]; [t.join(30) for t in ths]
        assert all(o is not None and o[3] == 1 for o in out)
        s = clients[0].stats()
        assert s["reqs"] == 4 and s["batches"] == 4 and s["rows"] == 16       # 每批 ≤ 5 帧：4 帧的请求两两不能合
        [c.close() for c in clients]
    finally:
        srv.close()


@pytest.mark.integration
def test_infer_before_weights_waits(tmp_path):
    """权重文件还没有时：meta 回 −1，推理请求挂着，权重一到就回复。"""
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    srv = ThreadServer(cfg, wpath, sock)
    try:
        cl = AIS.ActorInferClient(str(sock))
        assert cl.meta()[0] == -1
        res = []
        th = threading.Thread(target=lambda: res.append(cl.infer(frames(3, 3))))
        th.start()
        time.sleep(0.3)
        assert not res
        save_weights(wpath, state, 2)
        th.join(10)
        assert res and res[0][3] == 2
        cl.close()
    finally:
        srv.close()


# ---------------------------------------------------------------- 多客户端并发（推理进程单独一个进程）

def _client_proc(sock: str, k: int, rounds: int, q, go) -> None:
    import torch as _t
    try:
        cl = AIS.ActorInferClient(sock)
        go.wait(60)         # 全部连上再一起发：推理进程按“所有已连接的都在等”凑批
        res = []
        for j in range(rounds):
            lg, vl, z, ver = cl.infer(frames(100 * k + j, 3 + k))
            res.append((lg.copy(), vl.copy(), z.copy(), ver))
        cl.close()
        q.put((k, res, _t.cuda.is_initialized()))
    except Exception as e:      # noqa: BLE001
        q.put((k, repr(e), None))


@pytest.mark.integration
@torch.no_grad()
def test_concurrent_clients_microbatch_and_teardown(tmp_path):
    cfg = make_cfg(tmp_path, actor_infer_wait_ms=500.0)
    state = make_net(**NET_KW).state_dict()
    wpath = tmp_path / "w.pt"
    save_weights(wpath, state, 3)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    sock = str(tmp_path / "srv_ais0.sock")
    rx, tx = ctx.Pipe(duplex=False)
    srv = ctx.Process(target=AIS.run_actor_infer_server, args=(0, "cpu", cfg, str(wpath), sock, tx, stop), daemon=True)
    srv.start(); tx.close()
    assert rx.poll(120) and rx.recv() == ("ok", sock)
    n_cl, rounds = 8, 3
    q, go = ctx.Queue(), ctx.Barrier(n_cl)
    procs = [ctx.Process(target=_client_proc, args=(sock, k, rounds, q, go), daemon=True) for k in range(n_cl)]
    try:
        [p.start() for p in procs]
        got = dict((k, (res, cu)) for k, res, cu in (q.get(timeout=120) for _ in range(n_cl)))
        [p.join(30) for p in procs]
        ref = local_net(cfg, state)
        for k in range(n_cl):
            res, cuda_init = got[k]
            assert isinstance(res, list), res
            assert cuda_init is False
            for j, (lg, vl, z, ver) in enumerate(res):
                assert ver == 3
                elg, evl, ez = local_infer(ref, cfg, frames(100 * k + j, 3 + k))
                # 跨请求合批：CPU 上批形状不同时对数几率差约 2e-5（test baseline 记录），按请求切开不能错位
                assert_close(lg, elg, 1e-4); assert_close(vl, evl, 1e-4); assert_close(z, ez, 1e-4)
        st = AIS.ActorInferClient(sock).stats()
        assert st["reqs"] == n_cl * rounds and st["rows"] == rounds * sum(3 + k for k in range(n_cl)) and st["errors"] == 0
        assert st["reqs"] / st["batches"] >= 4.0, st        # 确实跨请求凑了批（都到齐时一批 8 个请求）
    finally:
        stop.set()
        srv.join(15)
        if srv.is_alive():
            srv.kill()
    assert srv.exitcode == 0
    assert not Path(sock).exists()


# ---------------------------------------------------------------- 异步收包（actor_infer_reader_threads）

def reader_threads_alive() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("ais-")]


@pytest.mark.integration
def test_reader_threads_bit_exact_with_single_thread_path(tmp_path):
    """同一串请求，两种收包方式的回复逐位相同（对数几率、价值、牌组打分、版本），统计的批数、帧数也相同。"""
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    out, stats = {}, {}
    for k in (0, 4):
        wpath, sock = tmp_path / f"w{k}.pt", tmp_path / f"s{k}.sock"
        save_weights(wpath, state, 3, combat_temp=0.9)
        srv = ThreadServer(cfg, wpath, sock, reader_threads=k)
        try:
            cl = AIS.ActorInferClient(str(sock))
            assert cl.meta() == (3, 0.25, 0.0, pytest.approx(0.9))
            assert len(reader_threads_alive()) == (2 if k else 0)       # 监听 + 一个连接；0 时不开线程
            res = []
            for seed, n in ((0, 6), (1, 1), (2, 17), (3, 64), (4, 33), (0, 6)):
                lg, vl, z, ver = cl.infer(frames(seed, n))
                res.append((lg.copy(), vl.copy(), z.copy(), ver, cl.last_meta))
            out[k], stats[k] = res, cl.stats()
            line = srv.srv.stats_line()
            assert ("收包线程" in line) == bool(k) and "装箱" in line
            cl.close()
        finally:
            srv.close()
    for a, b in zip(out[0], out[4]):
        for x, y in zip(a[:3], b[:3]):
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        assert a[3:] == b[3:]
    for k in ("batches", "rows", "reqs", "errors", "rows_hist"):
        assert stats[0][k] == stats[4][k], k
    assert stats[0]["t_recv_thread"] == stats[0]["t_queue_wait"] == 0.0 and stats[0]["t_pack"] > 0
    assert stats[4]["t_recv_thread"] > 0 and stats[4]["t_queue_wait"] > 0 and 0 < stats[4]["t_pack"] <= stats[4]["t_collate"]


@pytest.mark.integration
def test_reader_threads_client_disconnect_mid_message(tmp_path):
    """消息发到一半的客户端不挡别人（单线程收包会卡在它上面），断开后推理进程照常；发完就断开、内容坏了的请求同样不影响其余客户端。"""
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, state, 1)
    ref = local_net(cfg, state)
    srv = ThreadServer(cfg, wpath, sock, reader_threads=4)

    def check(cl, seed):
        r = frames(seed, 5)
        lg, vl, z, ver = cl.infer(r)
        elg, evl, ez = local_infer(ref, cfg, r)
        assert ver == 1
        assert_close(lg, elg, 1e-4); assert_close(vl, evl, 1e-4); assert_close(z, ez, 1e-4)

    def wait_clients(n):
        deadline = time.time() + 5
        while good[0].stats()["clients"] != n:
            assert time.time() < deadline
            time.sleep(0.01)
    try:
        good = [AIS.ActorInferClient(str(sock)) for _ in range(3)]
        bad = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bad.connect(str(sock))
        wait_clients(4)
        body = b"".join(bytes(p) if isinstance(p, bytes) else np.ascontiguousarray(p).tobytes() for p in AIS.encode_request(frames(9, 8)))
        bad.sendall(struct.pack("<IB", len(body) + 1, AIS.T_INFER) + body[:len(body) // 2])
        for k, cl in enumerate(good):       # 半条消息挂着时
            check(cl, 30 + k)
        bad.close()
        wait_clients(3)
        for k, cl in enumerate(good):
            check(cl, 40 + k)
        gone = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)        # 整条请求发完、不等回复就断开
        gone.connect(str(sock))
        gone.sendall(struct.pack("<IB", len(body) + 1, AIS.T_INFER) + body)
        gone.close()
        junk = AIS.ActorInferClient(str(sock))      # 解码失败：只有它收到错误，连接还能接着用
        with pytest.raises(RuntimeError, match="采集推理进程出错"):
            junk._call(AIS.T_INFER, [b"\xff" * 64])
        check(junk, 50)
        junk.close()
        wait_clients(3)
        ths = [threading.Thread(target=lambda c=c, k=k: res.append(c.infer(frames(60 + k, 4))[3])) for k, c in enumerate(good)]
        res = []
        [t.start() for t in ths]; [t.join(20) for t in ths]
        assert res == [1, 1, 1]
        s = good[0].stats()
        assert s["errors"] == 1 and s["clients"] == 3
        [c.close() for c in good]
    finally:
        srv.close()
    assert reader_threads_alive() == []


@pytest.mark.integration
@pytest.mark.perf
def test_reader_threads_stop_exits_within_2s(tmp_path):
    """置 stop：空闲的、发到一半的、正在等回复的（还没有权重）连接都在，2 秒内主循环与全部收包线程退出，套接字文件删掉，客户端看到断开。"""
    cfg = make_cfg(tmp_path)
    sock = tmp_path / "s.sock"
    srv = ThreadServer(cfg, tmp_path / "never.pt", sock, reader_threads=4)
    idle = [AIS.ActorInferClient(str(sock)) for _ in range(5)]
    assert idle[0].meta()[0] == -1
    half = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    half.connect(str(sock))
    half.sendall(struct.pack("<IB", 1 << 20, AIS.T_INFER) + b"x" * 100)
    err = []

    def waiting():
        try:
            idle[1].infer(frames(0, 3))
        except (ConnectionError, OSError) as e:
            err.append(e)
    th = threading.Thread(target=waiting)
    th.start()
    deadline = time.time() + 5
    while len(reader_threads_alive()) != 7:     # 监听 + 6 个连接
        assert time.time() < deadline
        time.sleep(0.01)
    time.sleep(0.1)
    t0 = time.perf_counter()
    srv.stop.set()
    srv.th.join(timeout=10)
    took = time.perf_counter() - t0
    assert not srv.th.is_alive() and took < 2.0, took
    assert reader_threads_alive() == []
    assert not sock.exists()
    th.join(5)
    assert len(err) == 1 and not th.is_alive()
    [c.close() for c in idle]; half.close()


@pytest.mark.integration
@pytest.mark.perf
@torch.no_grad()
def test_reader_threads_hot_reload_while_queued(tmp_path):
    """前向放慢让请求一直在排队，中途换两次权重：每批整批用一个版本，回复带的版本就是算它用的那份参数。"""
    cfg = make_cfg(tmp_path)
    states = {v: make_net(seed=v, **NET_KW).state_dict() for v in (1, 2, 3)}
    refs = {v: local_net(cfg, st) for v, st in states.items()}
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, states[1], 1)
    srv = ThreadServer(cfg, wpath, sock, reader_threads=4, max_rows=12)       # 6 个客户端各 4 帧：每批最多 3 个请求，其余排队
    batches, inner = [], srv.srv.forward

    def slow_forward(r):
        v = srv.srv.version
        time.sleep(0.03)
        out = inner(r)
        assert srv.srv.version == v
        batches.append((v, len(r)))
        return out
    srv.srv.forward = slow_forward
    got, errs, done = [], [], threading.Event()

    def work(k):
        try:
            cl = AIS.ActorInferClient(str(sock))
            j = 0
            while not done.is_set():
                r = frames(1000 * k + j % 4, 4); j += 1
                lg, vl, z, ver = cl.infer(r)
                got.append((k, r, lg.copy(), vl.copy(), z.copy(), ver))
            cl.close()
        except Exception as e:      # noqa: BLE001
            errs.append(repr(e))
    try:
        ths = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        [t.start() for t in ths]
        for v in (2, 3):
            time.sleep(0.5)
            save_weights(wpath, states[v], v)
        time.sleep(0.6)
        done.set()
        [t.join(20) for t in ths]
    finally:
        done.set()
        srv.close()
    assert not errs, errs
    vs = [v for v, _ in batches]
    assert vs == sorted(vs) and set(vs) == {1, 2, 3}
    assert srv.srv.st["t_queue_wait"] / srv.srv.st["reqs"] > 0.005      # 确实在排队
    assert srv.srv.st["errors"] == 0 and srv.srv.st["reloads"] == 2 and max(n for _, n in batches) <= 12
    for v in (1, 2, 3):
        assert sum(n for b, n in batches if b == v) == sum(len(g[1]) for g in got if g[5] == v)
    for k in range(6):
        mine = [g[5] for g in got if g[0] == k]
        assert mine == sorted(mine)
    for _, r, lg, vl, z, v in got[::3]:
        elg, evl, ez = local_infer(refs[v], cfg, r)
        assert_close(lg, elg, 1e-4); assert_close(vl, evl, 1e-4); assert_close(z, ez, 1e-4)


# ---------------------------------------------------------------- 采集进程分段计时（actor_profile）

RUST_BIN = Path(os.environ.get("STS2_RUST_BIN", Path(os.environ.get("STS2_BIN_DIR", DEFAULT_BIN.parent)) / "fool-envd"))
STAGES = ("t_env", "t_feat", "t_infer", "t_post")
# c891283（加 actor_profile 之前）的轨迹键：整局中途的段；最后一段、战斗练习另加 FINAL_KEYS
SEGMENT_KEYS = set("""aux_m aux_win aux_hp mode macro phi ragged actions logp logp_mu forced anc det values rewards vers len boot dedup_mode
    v_send t_send gid sig grp segment version""".split())
FINAL_KEYS = (SEGMENT_KEYS - {"segment"}) | set("""surv_ragged shaped phi_label hp_shaped choices pot_wasted deck_shaped dmg_shaped pot_cost skip_cost
    relic_shaped elite_fights elite_pots boss_pots ancient cards reward win stuck run_len seconds hp_delta act encounter slot room real probe deck_n
    cert second chain chain_reached wp_shaped pg_shaped bv_shaped wp floor final_act start_act death bosses""".split())



# ---------------------------------------------------------------- 组批与前向重叠（actor_infer_pipeline）

@pytest.mark.integration
@pytest.mark.parametrize("readers", [0, 4])
def test_pipeline_bit_exact_with_serial_path(tmp_path, readers):
    """同一串请求，串行与重叠（主线程组批、前向线程前向）的回复逐位相同，统计的批数、帧数也相同；退出后前向线程不留。"""
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    out, stats = {}, {}
    for k in (0, 1):
        wpath, sock = tmp_path / f"w{k}.pt", tmp_path / f"s{k}.sock"
        save_weights(wpath, state, 3, combat_temp=0.9)
        srv = ThreadServer(cfg, wpath, sock, reader_threads=readers, pipeline=k)
        try:
            cl = AIS.ActorInferClient(str(sock))
            assert cl.meta() == (3, 0.25, 0.0, pytest.approx(0.9))
            assert ("ais-forward" in reader_threads_alive()) == bool(k)
            res = []
            for seed, n in ((0, 6), (1, 1), (2, 17), (3, 64), (4, 33), (0, 6)):
                lg, vl, z, ver = cl.infer(frames(seed, n))
                res.append((lg.copy(), vl.copy(), z.copy(), ver, cl.last_meta))
            out[k], stats[k] = res, cl.stats()
            assert ("重叠：" in srv.srv.stats_line()) == bool(k)
            cl.close()
        finally:
            srv.close()
        assert not reader_threads_alive()
    for a, b in zip(out[0], out[1]):
        for x, y in zip(a[:3], b[:3]):
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        assert a[3:] == b[3:]
    for k in ("batches", "rows", "reqs", "errors", "rows_hist"):
        assert stats[0][k] == stats[1][k], k
    assert stats[0]["pipeline"] == 0 and stats[1]["pipeline"] == 1 and stats[0]["t_fwd_idle"] == 0.0 and stats[1]["t_fwd_idle"] > 0
    assert all(0 < stats[k]["t_pack"] <= stats[k]["t_collate"] and stats[k]["t_h2d"] <= stats[k]["t_fwd"] for k in (0, 1))


@pytest.mark.integration
@torch.no_grad()
@pytest.mark.parametrize("readers", [0, 4])
def test_pipeline_overlaps_and_hot_reloads(tmp_path, readers):
    """前向放慢：下一批的组批确实发生在上一批前向期间；中途换两次权重，每批整批用一个版本，回复带的版本就是算它用的那份参数。"""
    cfg = make_cfg(tmp_path)
    states = {v: make_net(seed=v, **NET_KW).state_dict() for v in (1, 2, 3)}
    refs = {v: local_net(cfg, st) for v, st in states.items()}
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, states[1], 1)
    srv = ThreadServer(cfg, wpath, sock, reader_threads=readers, pipeline=1, max_rows=12)     # 6 个客户端各 4 帧：每批最多 3 个请求
    batches, running, overlaps = [], threading.Event(), []
    inner_run, inner_prep = srv.srv.run, srv.srv.prepare

    def slow_run(prep):
        assert threading.current_thread().name == "ais-forward"
        v = srv.srv.version
        running.set()
        try:
            time.sleep(0.03)
            out = inner_run(prep)
        finally:
            running.clear()
        assert srv.srv.version == v      # 前向期间主线程不换权重
        batches.append((v, len(out[1])))
        return out

    def prep(r):
        assert threading.current_thread().name != "ais-forward"
        overlaps.append(running.is_set())
        return inner_prep(r)
    srv.srv.run, srv.srv.prepare = slow_run, prep
    got, errs, done = [], [], threading.Event()

    def work(k):
        try:
            cl = AIS.ActorInferClient(str(sock))
            j = 0
            while not done.is_set():
                r = frames(1000 * k + j % 4, 4); j += 1
                lg, vl, z, ver = cl.infer(r)
                got.append((k, r, lg.copy(), vl.copy(), z.copy(), ver))
            cl.close()
        except Exception as e:      # noqa: BLE001
            errs.append(repr(e))
    try:
        ths = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        [t.start() for t in ths]
        for v in (2, 3):
            time.sleep(0.5)
            save_weights(wpath, states[v], v)
        time.sleep(0.6)
        done.set()
        [t.join(20) for t in ths]
    finally:
        done.set()
        srv.close()
    assert not errs, errs
    st = srv.srv.st
    vs = [v for v, _ in batches]
    assert vs == sorted(vs) and set(vs) == {1, 2, 3}
    assert st["errors"] == 0 and st["reloads"] == 2 and max(n for _, n in batches) <= 12
    assert sum(overlaps) >= 3 and st["t_slot_wait"] > 0, (sum(overlaps), len(overlaps))     # 确实重叠了（机器忙时比例不定，只要求发生过）
    assert st["batches"] == len(batches) and st["rows"] == sum(n for _, n in batches) == 4 * len(got)
    for v in (1, 2, 3):
        assert sum(n for b, n in batches if b == v) == sum(len(g[1]) for g in got if g[5] == v)
    for k in range(6):
        mine = [g[5] for g in got if g[0] == k]
        assert mine == sorted(mine)
    for _, r, lg, vl, z, v in got[::3]:
        elg, evl, ez = local_infer(refs[v], cfg, r)
        assert_close(lg, elg, 1e-4); assert_close(vl, evl, 1e-4); assert_close(z, ez, 1e-4)


@pytest.mark.integration
def test_pipeline_forward_error_and_disconnect_while_in_flight(tmp_path):
    """重叠时前向出错：这一批的客户端收到出错回复，推理进程照常服务；请求在途时断开的客户端由主线程关掉，不影响别人。"""
    cfg = make_cfg(tmp_path)
    state = make_net(**NET_KW).state_dict()
    wpath, sock = tmp_path / "w.pt", tmp_path / "s.sock"
    save_weights(wpath, state, 5)
    srv = ThreadServer(cfg, wpath, sock, pipeline=1, wait_ms=0.0)
    inner, boom, hold = srv.srv.run, [False], threading.Event()

    def run(prep):
        hold.wait(5)
        if boom[0]:
            raise RuntimeError("故意出错")
        return inner(prep)
    srv.srv.run = run
    hold.set()
    try:
        cl = AIS.ActorInferClient(str(sock))
        ref = local_infer(local_net(cfg, state), cfg, frames(1, 5))
        assert_close(cl.infer(frames(1, 5))[0], ref[0])
        boom[0] = True
        with pytest.raises(RuntimeError, match="故意出错"):
            cl.infer(frames(1, 5))
        boom[0] = False
        assert_close(cl.infer(frames(1, 5))[0], ref[0])
        # 请求在途（前向卡住）时断开：回复发不出去，主线程把它关掉
        gone = AIS.ActorInferClient(str(sock))
        assert cl.stats()["clients"] == 2
        hold.clear()
        from sts2rl.infer import _send
        _send(gone.sock, AIS.T_INFER, AIS.encode_request(frames(2, 3)))
        time.sleep(0.2)
        gone.sock.shutdown(socket.SHUT_RDWR); gone.close()
        hold.set()
        t_end = time.time() + 5
        while ((st := cl.stats())["clients"] != 1 or st["batches"] != 4) and time.time() < t_end:     # 主线程发现断开与前向线程做完这一批谁先都行
            time.sleep(0.02)
        assert st["clients"] == 1 and st["errors"] == 1 and st["batches"] == 4
        assert_close(cl.infer(frames(1, 5))[0], ref[0])
        cl.close()
    finally:
        hold.set()
        srv.close()
    assert not reader_threads_alive()


@pytest.mark.unit
@torch.no_grad()
@pytest.mark.parametrize("n_roll,n_fut,n_orc", [(0, 0, 0), (1, 1, 1), (0, 1, 3), (1, 3, 1), (3, 3, 3)])
def test_stable_sparse_sizes_keeps_outputs(n_roll, n_fut, n_orc):
    """编译前向用的稀疏下标补行（actor.stable_sparse_sizes）：补完行数都 ≥ 2（0 行的 fut / orc 不补），前向输出与不补逐位相同。"""
    net = make_net(**dict(NET_KW, future_content=True, oracle=True))
    r = frames(7, 24)
    bt = collate_ragged(r, dedup="all")
    S, B = len(bt.tok_ints), len(bt.core_idx)
    rng = np.random.default_rng(n_roll * 9 + n_fut * 3 + n_orc)
    bt.roll_tok, bt.roll_step = rng.integers(0, S, n_roll), rng.integers(0, B, n_roll)
    bt.fut_tok, bt.fut_step, bt.fut_code = rng.integers(0, S, n_fut), rng.integers(0, B, n_fut), rng.integers(0, 50, n_fut)
    bt.fut_w = rng.random(n_fut).astype(np.float32)
    bt.orc_tok, bt.orc_step, bt.orc_slot, bt.orc_sub = (rng.integers(0, S, n_orc), rng.integers(0, B, n_orc), rng.integers(0, 40, n_orc),
                                                         rng.integers(0, 30, n_orc))
    bt.orc_w = rng.random(n_orc).astype(np.float32)
    for m in net.modules():     # 清零初始化的输出层换成随机的，补错了行会体现在输出上
        if isinstance(m, torch.nn.Linear) and float(m.weight.abs().sum()) == 0:
            torch.nn.init.normal_(m.weight, std=0.2); torch.nn.init.normal_(m.bias, std=0.2)
    ref = [x.clone() for x in net.forward_phi(bt.to("cpu"))]
    b = actor.stable_sparse_sizes(bt.to("cpu"), net.cfg)
    assert b["priv_scratch"] is True and b["roll_tok"].shape[0] == b["roll_step"].shape[0] == max(2, n_roll) and b["priv_enc"].shape[0] >= 2
    assert b["fut_tok"].shape[0] == b["fut_w"].shape[0] == b["fut_code"].shape[0] == (2 if n_fut == 1 else n_fut)
    assert b["orc_tok"].shape[0] == b["orc_w"].shape[0] == b["orc_sub"].shape[0] == (2 if n_orc == 1 else n_orc)
    got = net.forward_phi(b)
    for x, y in zip(ref, got):
        assert x.shape == y.shape and torch.equal(x, y)
    # 只有一帧、一条全局记录：priv_enc 也补到 2 行
    one = collate_ragged(r.select(np.array([0])), dedup="all")
    ref1 = [x.clone() for x in net.forward_phi(one.to("cpu"))]
    b1 = actor.stable_sparse_sizes(one.to("cpu"), net.cfg)
    assert b1["priv_enc"].shape[0] == b1["priv_enc_step"].shape[0] == 2 and int(b1["priv_enc_step"][-1]) == 1
    for x, y in zip(ref1, net.forward_phi(b1)):
        assert torch.equal(x, y)


@pytest.mark.unit
def test_tune_malloc_is_safe_to_call():
    assert AIS.tune_malloc() in (True, False)
    assert AIS.tune_malloc() in (True, False)       # 重复调用无害
    x = np.ones((1 << 20,), np.float32)             # 调过之后大块内存照常分配、释放
    assert float(x.sum()) == float(1 << 20)


class _StopQueue:
    """采集队列的替身：收满 n 条就置 stop。"""

    def __init__(self, n: int, stop):
        self.items, self.n, self.stop = [], n, stop

    def put(self, item, block=True, timeout=None):
        self.items.append(item)
        if len(self.items) >= self.n:
            self.stop.set()


def _run_actor_loop(tmp_path: Path, n_items: int, infer_sock: str | None = None, **kw) -> tuple[list, float]:
    """本进程里用真引擎（fool-envd）跑 _actor_loop，收满 n_items 条就停；返回 (条目, 秒数)。"""
    cfg = TrainConfig(run_dir=str(tmp_path), env_backend="rust", rust_bin=str(RUST_BIN), character="FOOL", actors=1, envs_per_actor=8,
                      run_fraction=0.5, run_segment_steps=8, boss_fraction=1.0, solver_share=0.0, route_summary=True, eval_runs=0,
                      actor_threads=1, actor_device="cpu", actor_nice=0, action_dedup=True, action_dedup_scope="all", **kw)
    cfg.model = dataclasses.replace(make_net(**{**NET_KW, "obs_v29": False, "future_head": False}).cfg)
    wpath = tmp_path / "w.pt"
    if not wpath.exists():
        torch.manual_seed(0)
        save_weights(wpath, PolicyValueNet(cfg.model).state_dict(), 1)
    stop = threading.Event()
    q = _StopQueue(n_items, stop)
    old = actor._STOP, actor._FH_LABELS[0], actor._CO_LABELS[0], actor._DEDUP_MODE[0]
    actor._STOP = stop
    t0 = time.perf_counter()
    try:
        if infer_sock is not None:
            infer_sock(cfg, wpath)
        with contextlib.closing(RustCollector(cfg, subprocess.DEVNULL)) as env:
            actor._actor_loop(0, cfg, str(wpath), q, stop, env, infer_sock=None if infer_sock is None else str(tmp_path / "s.sock"))
    finally:
        actor._STOP, actor._FH_LABELS[0], actor._CO_LABELS[0], actor._DEDUP_MODE[0] = old
        actor._PROF[0] = None
        actor._weights_mtime.pop(str(wpath), None)
    assert all(it[0] == "traj" for it in q.items)
    return [it[2] for it in q.items], time.perf_counter() - t0


@pytest.mark.e2e
@pytest.mark.perf
@pytest.mark.skipif(not RUST_BIN.is_file(), reason="没有 fool-envd")
@pytest.mark.parametrize("server", [False, True], ids=["local", "infer_server"])
def test_actor_profile_keys_and_stage_coverage(tmp_path, server):
    """actor_profile 关：轨迹键集合与加这个功能之前完全相同；开：只多一个 prof，各段合计 ≥ 90% 墙钟，各条的墙钟相加不超过总时间。"""
    srvs = []

    def start_srv(cfg, wpath):
        srvs.append(ThreadServer(cfg, wpath, tmp_path / "s.sock", reader_threads=4))
    sock = start_srv if server else None
    try:
        off, _ = _run_actor_loop(tmp_path, 40, sock)
        [s.close() for s in srvs]; srvs.clear()
        on, secs = _run_actor_loop(tmp_path, 40, sock, actor_profile=True)
    finally:
        [s.close() for s in srvs]
    for items, extra in ((off, set()), (on, {"prof"})):
        assert {bool(t.get("segment")) for t in items} == {True, False}
        for t in items:
            assert set(t) == (SEGMENT_KEYS if t.get("segment") else FINAL_KEYS) | extra, set(t) ^ ((SEGMENT_KEYS if t.get("segment") else FINAL_KEYS) | extra)
    tot = {k: sum(t["prof"][k] for t in on) for k in STAGES + ("t_wall",)}
    assert all(set(t["prof"]) == set(STAGES) | {"t_wall"} and min(t["prof"].values()) >= 0 for t in on)
    assert all(tot[k] > 0 for k in STAGES)
    assert 0.90 * tot["t_wall"] <= sum(tot[k] for k in STAGES) <= tot["t_wall"] * (1 + 1e-6), tot
    assert tot["t_wall"] <= secs        # 送出后清零：相加不重复计


@pytest.mark.integration
def test_prep_aggregates_actor_prof():
    """collect_and_prep 取走 prof、按段合计进 profile["actor"]；没有 prof 时 profile 的键与原来相同，组出来的批逐位相同。"""
    from test_async_prep import ListSource, PREP_KW, make_cfg as prep_cfg, make_items, same_batch
    from sts2rl import train as T
    plain, marked = make_items(seed=5), make_items(seed=5)
    prof = {"t_env": 1.0, "t_feat": 2.0, "t_infer": 3.0, "t_post": 4.0, "t_wall": 11.0}
    for it in marked[::2]:
        it[2]["prof"] = dict(prof)
    out = []
    for items in (plain, marked):
        src, profile = ListSource(items), {}
        out.append((T.collect_and_prep(T.PrepState(), src, 10, prep_cfg(), profile=profile, **PREP_KW), profile, len(items) - len(src.q)))
    (A, pa, na), (B, pb, nb) = out
    same_batch(A, B)
    assert na == nb and "actor" not in pa and set(pb) - set(pa) == {"actor"}
    n = (nb + 1) // 2
    assert pb["actor"] == {"n": n, **{k: v * n for k, v in prof.items()}}
    assert not any("prof" in it[2] for it in marked[:nb]) and not any("prof" in t for t in B.trajs)


@pytest.mark.integration
def test_server_process_reports_startup_error(tmp_path):
    """建网失败（模型配置坏）时 start_servers 报出推理进程的堆栈，不挂住。"""
    cfg = make_cfg(tmp_path, actor_device="cpu", actors=1)
    cfg.model.tactical_calc = 7        # PolicyValueNet 拒绝
    with pytest.raises(RuntimeError, match="tactical_calc"):
        AIS.start_servers(cfg, mp.get_context("spawn"), str(tmp_path / "w.pt"), mp.get_context("spawn").Event(), timeout=120)
    assert list(tmp_path.glob("*_ais*.sock")) == []


# ---------------------------------------------------------------- 真引擎 CPU 冒烟（可选）

ENGINE_DLL = ROOT / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"
DOTNET_HOME = Path(os.environ.get("STS2_DOTNET_HOME", Path.home() / ".dotnet9"))
needs_engine = pytest.mark.skipif(not (ENGINE_DLL.exists() and (DOTNET_HOME / "dotnet").exists()), reason="没有引擎或 dotnet")


@pytest.mark.e2e
@needs_engine
@pytest.mark.parametrize("extra", [[], ["--actor-infer-reader-threads", "4", "--actor-profile", "true"], ["--actor-infer-pipeline", "1"]],
                         ids=["default", "readers_prof", "pipeline"])
def test_train_smoke_with_actor_infer_server(tmp_path, extra):
    home = tmp_path / "home"; home.mkdir()
    (home / ".dotnet").symlink_to(DOTNET_HOME)
    env = dict(os.environ, HOME=str(home), PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    run_dir = tmp_path / "run"
    readers, pipeline = "--actor-infer-reader-threads" in extra, "--actor-infer-pipeline" in extra
    args = ["--actor-infer-server", "true", "--actor-device", "cpu", "--actors", "4", "--envs-per-actor", "2",
            "--batch-steps", "256", "--minibatch", "128", "--epochs", "1", "--eval-runs", "0", "--save-every", "1000",
            "--async-prep-proc", "true" if readers else "false", "--run-dir", str(run_dir), "--total-steps", str(256 * 3), *extra]
    p = subprocess.Popen([sys.executable, "-m", "sts2rl.train", *args], cwd=ROOT / "python", env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = p.communicate(timeout=900)
    finally:
        if p.poll() is None:
            p.kill(); p.wait()
    tail = out[-6000:]
    assert p.returncode == 0, tail
    assert "采集推理：1 个推理进程" in out and "[推理进程 0] 就绪" in out, tail
    recs = [json.loads(x) for x in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(recs) >= 2 and recs[-1]["version"] >= 2, tail
    assert all(r.get("nan_skipped", 0) == 0 for r in recs), tail
    assert "Traceback" not in out, tail
    exit_line = [l for l in out.splitlines() if "[推理进程 0] 退出" in l]
    assert exit_line, tail
    assert ("收包线程 每连接一个" in out) == readers and ("收包线程" in exit_line[0]) == readers, tail
    assert ("组批与前向重叠 开" in out) == pipeline and ("重叠：" in exit_line[0]) == pipeline, tail
    if readers:     # 分段计时进了 log.jsonl["prep_profile"]["actor"]
        for r in recs:
            a = r["prep_profile"]["actor"]
            assert a["n"] > 0 and 0.9 * a["t_wall"] <= sum(a[k] for k in STAGES) <= a["t_wall"] + 1e-3, a
    else:
        assert all("prep_profile" not in r for r in recs)
    assert list(Path("/dev/shm").glob(f"sts2rl_{p.pid}_ais*.sock")) == []
    assert not list(Path("/dev/shm").glob(f"sts2rl_{p.pid}.pt"))
