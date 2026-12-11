"""采集进程共用推理进程（config.actor_infer_server，sts2rl/actor_infer_server.py）的测试。

  OMP_NUM_THREADS=1 python -m pytest -q python/tests/test_actor_infer_server.py

合成帧（借 test_cand_attn / test_action_dedup 的造法）：
  - 线上编码逐位往返（含 Rust 战术计算扩展块）；设备表与不支持组合的报错；
  - 数值对照：推理进程 + ActorInferClient 与本地 collate_ragged + actor.infer_phi 在战斗、局外混合帧上的对数几率、价值、牌组打分；
  - 权重热换：改写权重文件后推理进程原地换权重，回复的版本加一、输出随之变；progress / shaping / combat_temp 跟着回；
  - 8 个客户端同时发：跨请求凑批、按请求切开（各自对照本地前向）、max_rows 分块、推理进程退出与套接字清理。
真引擎 CPU 冒烟（没有引擎或 dotnet 时跳过）：python -m sts2rl.train --actor-infer-server true --actor-device cpu --actors 4，
跑满 ≥ 2 版、nan_skipped 为 0、正常退出、不留套接字文件。
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import os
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


def test_server_devices_and_config_flags():
    assert AIS.server_devices("cpu") == ["cpu"]
    assert AIS.server_devices("cuda") == ["cuda"]
    assert AIS.server_devices("cuda:3") == ["cuda:3"]
    assert AIS.server_devices("cuda:2,3") == ["cuda:2", "cuda:3"]
    assert AIS.server_devices("cuda:2,cuda:3,3") == ["cuda:2", "cuda:3", "cuda:3"]
    d = TrainConfig()
    assert d.actor_infer_server is False and d.actor_infer_wait_ms == 1.5 and d.actor_infer_max_rows == 1024
    c = TrainConfig.from_args(["--actor-infer-server", "true", "--actor-infer-wait-ms", "0.5", "--actor-infer-max-rows", "256"])
    assert c.actor_infer_server is True and c.actor_infer_wait_ms == 0.5 and c.actor_infer_max_rows == 256
    assert TrainConfig.from_args(["--actor-infer-server", "false"]).actor_infer_server is False
    assert AIS.unsupported_reason(d) is None
    for kw in (dict(skip_easy=True), dict(wp_shaping=0.1), dict(search_collect_rooms="Boss")):
        c = TrainConfig(**kw)
        assert AIS.unsupported_reason(c)
        with pytest.raises(ValueError, match="actor_infer_server"):
            AIS.start_servers(c, mp.get_context("spawn"), "/nonexistent/w.pt", None)


# ---------------------------------------------------------------- 数值、热换权重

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


@needs_engine
def test_train_smoke_with_actor_infer_server(tmp_path):
    home = tmp_path / "home"; home.mkdir()
    (home / ".dotnet").symlink_to(DOTNET_HOME)
    env = dict(os.environ, HOME=str(home), PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    run_dir = tmp_path / "run"
    args = ["--actor-infer-server", "true", "--actor-device", "cpu", "--actors", "4", "--envs-per-actor", "2",
            "--batch-steps", "256", "--minibatch", "128", "--epochs", "1", "--eval-runs", "0", "--save-every", "1000",
            "--async-prep-proc", "false", "--run-dir", str(run_dir), "--total-steps", str(256 * 3)]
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
    assert list(Path("/dev/shm").glob(f"sts2rl_{p.pid}_ais*.sock")) == []
    assert not list(Path("/dev/shm").glob(f"sts2rl_{p.pid}.pt"))
