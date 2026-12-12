"""합성 입력으로 추론 서버의 통신, 동시 처리, 가중치 교체와 학습 로그를 검증한다."""
from __future__ import annotations
import dataclasses
import multiprocessing as mp
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.inference import (
    ThreadServer,
    frames,
    save_weights,
)

from sts2rl import actor  # noqa: E402
from sts2rl import actor_infer_server as AIS  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, dedup_mode  # noqa: E402
from sts2rl.model import PolicyValueNet, load_state  # noqa: E402
from tests.support.models import FULL, make_net  # noqa: E402

NET_KW = dict(FULL, unified_cand=True, cand_attn=True, randomize=True)


def make_cfg(tmp_path: Path, **kw) -> TrainConfig:
    cfg = TrainConfig(run_dir=str(tmp_path), action_dedup=True, action_dedup_scope="all", actor_threads=1, **kw)
    cfg.model = dataclasses.replace(make_net(**NET_KW).cfg)
    return cfg


def local_net(cfg: TrainConfig, state: dict) -> PolicyValueNet:
    net = PolicyValueNet(cfg.model).eval()
    load_state(net, state)
    return net


@torch.no_grad()
def local_infer(net, cfg, r: Ragged):
    bt = collate_ragged(r, dedup=dedup_mode(cfg.action_dedup, cfg.action_dedup_scope))
    lg, vl, z = actor.infer_phi(net, bt.to("cpu"), cfg, torch.device("cpu"))
    return lg.numpy(), vl.numpy(), z.numpy()


def assert_close(a, b, tol=1e-5):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    fa, fb = np.isfinite(a), np.isfinite(b)
    assert (fa == fb).all() and (a[~fa] == b[~fb]).all()        # -inf 填充位置一致
    if fa.any():
        assert float(np.abs(a[fa] - b[fb]).max()) <= tol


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


@pytest.mark.integration
def test_prep_aggregates_actor_prof():
    """collect_and_prep 取走 prof、按段合计进 profile["actor"]；没有 prof 时 profile 的键与原来相同，组出来的批逐位相同。"""
    from tests.support.batches import ListSource, PREP_KW, make_cfg as prep_cfg, make_items, same_batch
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


@pytest.mark.integration
@pytest.mark.timeout(150)
@pytest.mark.parametrize("extra", [[], ["--actor-infer-reader-threads", "4", "--actor-profile", "true"], ["--actor-infer-pipeline", "1"]],
                         ids=["default", "readers_prof", "pipeline"])
def test_train_smoke_with_actor_infer_server(tmp_path, extra, capfd, monkeypatch):
    import os
    from sts2rl import train
    from tests.support.inference import check_training_server
    from tests.support.synthetic_train import scripted_actor, training_session

    run_dir = tmp_path / "run"
    readers = "--actor-infer-reader-threads" in extra
    pipeline = "--actor-infer-pipeline" in extra
    monkeypatch.setattr(train, "run_actor", scripted_actor)
    with training_session(monkeypatch):
        train.main(["--actor-infer-server", "true", "--actor-device", "cpu", "--actors", "1", "--envs-per-actor", "4",
                    "--batch-steps", "48", "--minibatch", "24", "--epochs", "1", "--eval-runs", "0", "--run-fraction", "1",
                    "--model-d", "64", "--model-heads", "4", "--model-layers", "1", "--learner-threads", "1",
                    "--async-prep-proc", "true" if readers else "false", "--run-dir", str(run_dir), "--total-steps", "144", *extra])
    out, err = capfd.readouterr()
    check_training_server(run_dir, out + err, os.getpid(), readers=readers, pipeline=pipeline)
