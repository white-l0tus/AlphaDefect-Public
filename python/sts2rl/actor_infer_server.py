"""采集进程共用的显卡推理进程（config.actor_infer_server，2026-12-11）。

为什么：4×4090 机上每个采集进程各开一个 CUDA 上下文、各放一份网络（每个 1.2–1.8 GiB 显存），显存只够 14–18 个采集进程，
上百个 CPU 核闲着，采集只有约 15k 步/秒，而 3 卡 DDP 的学习端能吃 35k+。打开 actor_infer_server 后：
  - 每块推理卡一个推理进程（actor_device "cuda:3" 一个，"cuda:2,3" 两个，"cpu" 一个 CPU 推理进程，单元测试用），只有它持有网络；
  - 采集进程只管引擎、抽样与轨迹，不碰显卡（不建 PolicyValueNet、不读权重文件、不建 CUDA 上下文），经 Unix 套接字把整批帧
    （Ragged）发给第 rank % 推理进程数 个推理进程，收回 (对数几率, 价值, 牌组打分对数几率, 权重版本)。
推理进程的凑批同 sts2rl.infer.serve：收到第一个请求后，等到所有已连接的采集进程都在等（采集进程同步，一次一个请求在途），
或等满 actor_infer_wait_ms，或凑满 actor_infer_max_rows 帧，就合成一批（Ragged.concat → collate_ragged → actor.infer_phi，
与采集进程本地推理同一个函数，actor_bf16 / actor_fast / actor_compile / actor_cudagraph 照旧生效），再按请求切开回复。
权重热换：两批之间按 actor.load_weights 的办法（修改时间没变不读，读时 mmap）查权重文件，换在原网络上（编译图、CUDA Graph 照常可用）；
每个回复都带这一批实际用的权重版本，采集进程据此记轨迹的 vers、v_send，学习端的落后版本统计照旧准确。
异步收包（actor_infer_reader_threads > 0，2026-12-12，默认 0 为上面的单线程主循环）：一个监听线程接受连接，每个连接一个守护线程收包、解码，
连同到达时刻放进一个 SimpleQueue；主线程从队列取，按同样的规则凑批、前向。所有回复（推理、权重信息、统计、出错）都只由主线程发，
每个套接字只有一个写者。前向等显卡（不占 GIL）时下一批的请求照样在收，主线程回来就能接着组批。
组批与前向重叠（actor_infer_pipeline > 0，2026-12-12，默认 0 为上面的串行）：主线程收包、凑批、组批（Ragged.concat、collate_ragged、
按数据类型拼进锁页内存），拼好的批交给一个前向线程；前向线程把它拷上显卡、前向（等显卡时不占 GIL）、发回复。前向线程手里最多一批在算、
一批在等（主线程拼好的下一批），所以第 N 批前向时主线程在收第 N+1 批的请求、给它组批。凑批规则里“所有已连接的采集进程都在等”改为
“所有没有请求在途（已交给前向线程、还没回复）的采集进程都在等”。换权重只在前向线程两批之间或没有批在途时做（_net_lock）。
每个套接字仍只有一个写者：推理回复由前向线程发，权重信息、统计由主线程发（同步的采集进程不会同时等两种回复）。
还不支持（start_runtime 直接报错）：skip_easy（结果头）、wp_shaping > 0（胜率模型随权重换）、search_collect_rooms（采集端搜索要本地网络）。

线上协议（小端；外层帧同 sts2rl.infer：u32 长度（不含这 4 字节）+ u8 类型 + 内容；不用 pickle）：
  类型 1 推理请求：u32 N、u32 数组个数 K，再 K 段，每段 = u8 键号、u8 数据类型号、u8 维数 D、u8 0、u32 各维[D]、数据（补 0 到 8 字节对齐）。
    键号：0 header [N, H]、1 每帧记录数 [N]、2 每帧候选数 [N]、3 tok_ints、4 tok_feats、5 tok_priv、6 cand_ints、7 cand_feats、8 mode [N]、
    9 tac_glob、10 tac_cand（后两段只在 Rust 战术计算扩展块存在时有）。各数组按原数据类型、原列数原样发送，推理进程还原的 Ragged 与采集端逐位相同。
    回复类型 1：u32 N、u32 宽度 W、u32 z 列数（0 为 [N]）、u32 0、i64 权重版本、f64 progress、f64 shaping、f64 combat_temp（没有为 NaN），
    接着对数几率 f32[N, W]（W 为本请求的最大候选数，同本地组批的宽度）、价值 f32[N]、牌组打分对数几率 f32[N]。
  类型 3 权重信息：回复类型 3：i64 版本（还没有权重为 −1）、f64 progress、f64 shaping、f64 combat_temp。
  类型 2 统计：回复类型 2，JSON。类型 9 出错：回复内容为 UTF-8 错误文本（推理进程不退出）。
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import selectors
import socket
import struct
import threading
import time
import traceback
from collections import deque

import numpy as np

from .features import Ragged
from .infer import _recv_exact, _recv_msg, _send

T_INFER, T_STATS, T_META, T_ERROR = 1, 2, 3, 9
_KEYS = ("header", "tok_counts", "cand_counts", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats", "mode",
         "tac_glob", "tac_cand")
_DTYPES = tuple(np.dtype(x) for x in ("<i4", "<i8", "<f4", "<f8", "|b1", "|u1", "|i1", "<i2", "<u2", "<f2", "<u4", "<u8"))
_DT_ID = {d.str: i for i, d in enumerate(_DTYPES)}
_HEAD = struct.Struct("<II")
_RESP = struct.Struct("<IIIIqddd")
_META = struct.Struct("<qddd")


def _pad8(n: int) -> int:
    return (-n) % 8


# ---------------------------------------------------------------- 线上编码

def encode_request(r: Ragged) -> list:
    """Ragged → 推理请求的内容（若干段，直接交给 infer._send）。"""
    arrs = [("header", r.header), ("tok_counts", np.diff(r.tok_off)), ("cand_counts", np.diff(r.cand_off)),
            ("tok_ints", r.tok_ints), ("tok_feats", r.tok_feats), ("tok_priv", r.tok_priv), ("cand_ints", r.cand_ints),
            ("cand_feats", r.cand_feats), ("mode", r.modes())]
    if r.tac_glob is not None:
        arrs += [("tac_glob", r.tac_glob), ("tac_cand", r.tac_cand)]
    parts: list = [_HEAD.pack(len(r), len(arrs))]
    for k, a in arrs:
        a = np.ascontiguousarray(a)
        if a.dtype.str not in _DT_ID:
            raise TypeError(f"推理请求不支持数据类型 {a.dtype}（{k}）")
        parts.append(struct.pack(f"<BBBB{a.ndim}I", _KEYS.index(k), _DT_ID[a.dtype.str], a.ndim, 0, *a.shape))
        parts.append(b"\0" * _pad8(4 + 4 * a.ndim))
        if a.nbytes:
            parts.append(a)
        if (p := _pad8(a.nbytes)):
            parts.append(b"\0" * p)
    return parts


def decode_request(buf) -> Ragged:
    N, K = _HEAD.unpack_from(buf, 0)
    off = _HEAD.size + _pad8(_HEAD.size)
    got: dict = {}
    for _ in range(K):
        key, dt, nd, _z = struct.unpack_from("<BBBB", buf, off)
        shape = struct.unpack_from(f"<{nd}I", buf, off + 4)
        off += 4 + 4 * nd
        off += _pad8(4 + 4 * nd)
        dtype = _DTYPES[dt]
        count = int(np.prod(shape)) if nd else 1
        a = np.frombuffer(buf, dtype=dtype, count=count, offset=off).reshape(shape)
        off += a.nbytes + _pad8(a.nbytes)
        got[_KEYS[key]] = a
    tok_off = np.concatenate([[0], np.cumsum(got["tok_counts"])]).astype(np.int64)
    cand_off = np.concatenate([[0], np.cumsum(got["cand_counts"])]).astype(np.int64)
    tac = {k: got[k] for k in ("tac_glob", "tac_cand") if k in got}
    r = Ragged(got["header"], got["tok_ints"], got["tok_feats"], got["tok_priv"], tok_off, got["cand_ints"], got["cand_feats"],
               cand_off, got["mode"].astype(np.int64, copy=False), **tac)
    if len(r) != N:
        raise ValueError(f"推理请求帧数不符：头部 {N}，数组 {len(r)}")
    return r


def tune_malloc() -> bool:
    """推理进程启动时调一次（2026-12-12）：glibc 的 malloc 对大块内存（组批的临时数组，每批几兆到几十兆）默认直接 mmap、释放时还给系统，
    每批都重新缺页清零。把 mmap 阈值提到上限 32 MiB、收缩阈值 1 GiB、堆顶预留 64 MiB 后这些数组从堆里复用：实测（8 核 CPU，真实的恐惧模式帧）
    Ragged.concat 快 2–5 倍、拼块快 2–3 倍、collate_ragged 快 10–20%。只多占几十兆常驻内存；不是 glibc（没有 mallopt）时什么都不做，返回假。"""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        ok = libc.mallopt(-3, 32 << 20)         # M_MMAP_THRESHOLD（上限 32 MiB）
        ok &= libc.mallopt(-1, 1 << 30)         # M_TRIM_THRESHOLD
        ok &= libc.mallopt(-2, 64 << 20)        # M_TOP_PAD
        return bool(ok)
    except Exception:
        return False


def server_devices(spec: str) -> list[str]:
    """actor_device → 推理进程的设备表："cpu" → ["cpu"]；"cuda" → ["cuda"]；"cuda:3" → ["cuda:3"]；
    "cuda:2,3"（或 "cuda:2,cuda:3"）→ ["cuda:2", "cuda:3"]（同一块卡写两遍就开两个推理进程）。采集进程 rank 连第 rank % 个数 个。"""
    spec = str(spec).strip()
    if not spec.startswith("cuda"):
        return [spec]
    out = []
    for p in spec.split(","):
        p = p.strip()
        if not p:
            continue
        out.append(p if p.startswith("cuda") else f"cuda:{p}")
    return out


def rank_device(spec: str, rank: int) -> str:
    """不走推理进程时，第 rank 个采集进程自己用哪块卡（与 server_devices 同一个解析，按 rank 轮转）。"""
    devs = server_devices(spec)
    return devs[rank % len(devs)]


def unsupported_reason(cfg) -> str | None:
    """actor_infer_server 还没接上的功能（要采集进程本地持有网络或随权重换的辅助模型）：有就返回说明，没有返回 None。"""
    bad = []
    if cfg.skip_easy:
        bad.append("skip_easy（跳过稳赢战斗要本地的结果头 CombatOutcomeHeads 与 net.forward_all）")
    if cfg.wp_shaping > 0:
        bad.append("wp_shaping > 0（胜率势能模型随权重文件换，采集进程不读权重文件）")
    if cfg.search_collect_rooms:
        bad.append("search_collect_rooms（采集端搜索要本地网络）")
    return "；".join(bad) if bad else None


# ---------------------------------------------------------------- 推理进程

class _Conn:
    __slots__ = ("sock", "name", "thread")

    def __init__(self, sock, name):
        self.sock, self.name, self.thread = sock, name, None


_ACCEPTED, _BAD_REQUEST, _WAKE = -1, -2, -3     # 收包队列里的内部消息类型（线上的类型是 u8，不会撞）：新连接、解码失败（内容为堆栈文字）、前向线程叫醒主线程
_JOIN_TIMEOUT = 2.0     # 退出时等收包线程的总秒数


class _Readers:
    """异步收包（actor_infer_reader_threads > 0）：一个监听线程 + 每个连接一个守护收包线程。收包线程只读自己的套接字、从不写，
    往 q 放 (连接, 类型, 内容, 到达时刻, 收包解码秒数)：推理请求的内容是解码好的 Ragged；断开时放 (连接, None, None, ...) 后退出。
    同一连接的消息按到达顺序排，_ACCEPTED 一定在它的第一条消息之前。
    套接字的关闭：主线程先只 shutdown（叫醒卡在 recv 里的收包线程），等收包线程退出（收到断开标记或 join）后才 close，文件描述符不会在读到一半时被复用。"""

    def __init__(self, lis: socket.socket):
        self.lis, self.q, self.stopping = lis, queue.SimpleQueue(), False
        self.alive: set[_Conn] = set()      # 还没收到断开标记的连接（只有主线程碰）
        self.acceptor = threading.Thread(target=self._accept, daemon=True, name="ais-accept")
        self.acceptor.start()

    def _accept(self) -> None:
        with selectors.DefaultSelector() as sel:
            sel.register(self.lis, selectors.EVENT_READ)
            k = 0
            while not self.stopping:
                if not sel.select(0.2):
                    continue
                try:
                    s, _ = self.lis.accept()
                except (BlockingIOError, InterruptedError, ConnectionAbortedError):
                    continue
                except OSError:     # 监听套接字已关（退出）；别的错误（文件描述符用完等）稍等再试
                    if self.stopping:
                        return
                    time.sleep(0.05)
                    continue
                s.setblocking(True)
                c = _Conn(s, f"c{k}"); k += 1
                c.thread = threading.Thread(target=self._read, args=(c,), daemon=True, name=f"ais-read-{c.name}")
                self.q.put((c, _ACCEPTED, None, time.perf_counter(), 0.0))
                try:
                    c.thread.start()
                except RuntimeError:        # 开不了新线程（线程数到上限）：当作断开，对端会看到连接关闭
                    self.q.put((c, None, None, time.perf_counter(), 0.0))

    def _read(self, c: _Conn) -> None:
        try:
            while True:
                n, typ = struct.unpack("<IB", _recv_exact(c.sock, 5))       # 同 infer._recv_msg，只是从收到消息头起计时（不算空等）
                t0 = time.perf_counter()
                body = _recv_exact(c.sock, n - 1)
                if typ == T_INFER:
                    try:
                        body = decode_request(body)
                    except Exception:
                        typ, body = _BAD_REQUEST, traceback.format_exc()
                t = time.perf_counter()
                self.q.put((c, typ, body, t, t - t0))
                del body        # 等下一条消息时不留着这一批的数组
        except Exception:       # 断开（ConnectionError、OSError）或消息头坏了：都按断开处理，不影响别的连接
            pass
        finally:
            self.q.put((c, None, None, time.perf_counter(), 0.0))

    def close(self) -> int:
        """叫醒并等所有线程退出（合计最多 _JOIN_TIMEOUT 秒），关掉所有套接字；返回没按时退出的线程数。"""
        self.stopping = True
        t_end = time.perf_counter() + _JOIN_TIMEOUT
        with contextlib.suppress(OSError):
            self.lis.shutdown(socket.SHUT_RDWR)
        self.acceptor.join(max(0.0, t_end - time.perf_counter()))
        while True:     # 监听线程退出前刚接进来的连接还在队列里
            try:
                c, typ, *_ = self.q.get_nowait()
            except queue.Empty:
                break
            if typ == _ACCEPTED:
                self.alive.add(c)
        for c in self.alive:
            with contextlib.suppress(OSError):
                c.sock.shutdown(socket.SHUT_RDWR)
        left = int(self.acceptor.is_alive())
        for c in self.alive:
            if c.thread.ident is not None:
                c.thread.join(max(0.0, t_end - time.perf_counter()))
                left += int(c.thread.is_alive())
            with contextlib.suppress(OSError):
                c.sock.close()
        self.alive.clear()
        return left


class ActorInferServer:
    """一个推理进程的全部状态：网络、权重版本、套接字、凑批与统计。serve() 跑主循环。见模块说明。"""

    def __init__(self, cfg, device: str, weights_path: str, sock_path: str, wait_ms: float | None = None,
                 max_rows: int | None = None, log=print, reader_threads: int | None = None, pipeline: int | None = None):
        import torch

        from .features import dedup_mode, set_dedup
        from .model import PolicyValueNet, use_tf32
        self.torch = torch
        self.cfg = cfg
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.weights_path, self.sock_path = str(weights_path), str(sock_path)
        self.wait = (cfg.actor_infer_wait_ms if wait_ms is None else wait_ms) / 1000.0
        self.max_rows = max(1, int(cfg.actor_infer_max_rows if max_rows is None else max_rows))
        self.reader_threads = int(cfg.actor_infer_reader_threads if reader_threads is None else reader_threads)
        self.pipeline = int(getattr(cfg, "actor_infer_pipeline", 0) if pipeline is None else pipeline)
        self._net_lock = threading.Lock()       # 网络（前向、换权重）一次只给一个线程用；串行时没有竞争
        self.log = log
        if self.cuda:
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
            use_tf32()
        else:
            torch.set_num_threads(max(1, int(cfg.actor_threads)))
        if getattr(cfg, "actor_compile", False):
            if hasattr(torch._dynamo.config, "recompile_limit"):
                torch._dynamo.config.recompile_limit = 8
            if hasattr(torch._inductor.config.triton, "mix_order_reduction"):
                torch._inductor.config.triton.mix_order_reduction = False
        # 组批的动作去重与采集进程相同（采集进程按同一个配置算 dd，抽样只落在 dd 的代表候选上）
        self.dd = set_dedup(dedup_mode(cfg.action_dedup, cfg.action_dedup_scope))
        from .content import with_catalog
        self.net = with_catalog(PolicyValueNet(cfg.model), cfg.game_version).eval()     # 建网顺带设好 features 的组批开关（ATTEND、XMEM 等），同采集进程
        self.use_ema = getattr(cfg, "acting_weights", "y") == "sf_x"
        self.version, self.progress, self.shaping, self.combat_temp = -1, float(cfg.progress_init), 0.0, float("nan")
        self.extra: dict = {}
        self.poll_weights(force=True)
        self.net.to(self.device)
        self.net.fast = bool(getattr(cfg, "actor_fast", False)) and not bool(getattr(cfg, "actor_cudagraph", False)) and self.cuda
        self.lis = None
        self.st = {"batches": 0, "rows": 0, "reqs": 0, "t_wait": 0.0, "t_recv": 0.0, "t_collate": 0.0, "t_fwd": 0.0, "t_send": 0.0,
                   "reloads": 0, "errors": 0, "clients": 0, "t0": time.time(), "device": str(self.device), "max_rows": self.max_rows,
                   "wait_ms": self.wait * 1000.0, "rows_hist": {},
                   # t_pack：_to_device（已含在 t_collate 里）；后两项只在异步收包时有值：t_recv_thread 各收包线程收包 + 解码的合计，
                   # t_queue_wait 各请求解码完到主线程取走之间的合计；这时 t_recv 只剩主线程回权重信息、统计的时间
                   "t_pack": 0.0, "t_recv_thread": 0.0, "t_queue_wait": 0.0, "reader_threads": self.reader_threads,
                   # 组批与前向重叠（pipeline）：t_concat 为 Ragged.concat（两种方式都记），t_h2d 为拷上显卡（已含在 t_fwd 里），
                   # t_fwd_idle 前向线程等下一批的合计，t_slot_wait 主线程拼好一批后等前向线程腾位置的合计
                   "pipeline": self.pipeline, "t_concat": 0.0, "t_h2d": 0.0, "t_fwd_idle": 0.0, "t_slot_wait": 0.0}
        self._last_poll = time.perf_counter()

    # -- 权重
    def poll_weights(self, force: bool = False) -> bool:
        """查权重文件（同 actor.load_weights：修改时间没变不读）；换了返回真。force：不按时间节流。"""
        from .actor import load_weights
        now = time.perf_counter()
        if not force and now - getattr(self, "_last_poll", 0.0) < 0.05:
            return False
        self._last_poll = now
        v, p, sh = load_weights(self.net, self.weights_path, self.version, None, use_ema=self.use_ema, co=None, extra_out=self.extra)
        if p >= 0:
            self.progress, self.shaping = float(p), float(sh)
        self.combat_temp = float(self.extra.get("combat_temp", float("nan")))
        if v != self.version:
            changed = self.version >= 0
            self.version = v
            self.net.to(self.device)        # 权重载入在原参数上（load_state 原地拷贝），编译图、CUDA Graph 照常可用；这里只是保险
            if changed and hasattr(self, "st"):
                self.st["reloads"] += 1
            return True
        return False

    def meta(self) -> tuple[int, float, float, float]:
        return self.version, self.progress, self.shaping, self.combat_temp

    def _poll_idle(self, force: bool = False) -> bool:
        """主线程在两批之间、空闲时查权重：pipeline 时前向线程正在用网络就不查（它自己在两批之间查）。"""
        if not self._net_lock.acquire(blocking=False):
            return False
        try:
            return self.poll_weights(force=force)
        finally:
            self._net_lock.release()

    # -- 前向（组批在主机上做完，再拷上设备前向；串行时一个线程先后做，pipeline 时分给两个线程）
    def prepare(self, r: Ragged) -> tuple:
        """组批：collate_ragged，再把整批拼成每种数据类型一块（显卡时是锁页内存；unified_packed_meta 的下标一起拼进去）。不碰网络、不上显卡。"""
        from .features import collate_ragged
        t0 = time.perf_counter()
        bt = collate_ragged(r, dedup=self.dd)
        tp = time.perf_counter()
        if getattr(self.cfg, "actor_cudagraph", False):
            prep = ("dict", bt.to("cpu"))       # CUDAGraphActorRunner 自己在 CPU 上补齐再按数据类型一次拷
        elif self.cuda:
            from .infer import pack_host
            extra = None
            if self.net.fast and self.net.cfg.unified_cand:
                from .model import unified_packed_meta
                extra = unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step)
            ident = len(bt.groups) == 1 and np.array_equal(bt.groups[0][0], np.arange(len(bt.core_idx)))
            prep = ("packed", pack_host(bt, pin=True, extra=extra), ident)
        else:
            batch = bt.to(self.device)
            if self.net.fast and self.net.cfg.unified_cand:     # CPU 上 fast 恒为假；留着与采集进程本地推理的写法一致
                from .model import unified_packed_meta
                upk = unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step)
                batch.update({k: (self.torch.from_numpy(v).to(self.device) if isinstance(v, np.ndarray) else v) for k, v in upk.items()})
            prep = ("dict", batch)
        t1 = time.perf_counter()
        self.st["t_pack"] += t1 - tp
        self.st["t_collate"] += t1 - t0
        return prep

    def run(self, prep: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """prepare 的结果 → 拷上设备、前向 → (对数几率 f32[N, W], 价值 f32[N], 牌组打分对数几率 f32[N])（numpy）。"""
        from .actor import infer_phi
        torch = self.torch
        t1 = time.perf_counter()
        if prep[0] == "packed":
            from .infer import unpack_device
            batch = unpack_device(*prep[1], self.device)        # 每种数据类型一次拷到显卡（不等）；锁页内存由 prep 留到前向结束
            if prep[2]:
                batch["identity_group_idx"] = batch["groups"][0][0]     # 同 Batch.to：单组恒等顺序免得前向里等显卡
        else:
            batch = prep[1]
        t2 = time.perf_counter()
        with torch.no_grad():
            logits, values, z = infer_phi(self.net, batch, self.cfg, self.device)
            out = logits.float().cpu().numpy(), values.float().cpu().numpy(), z.float().cpu().numpy()
        self.st["t_h2d"] += t2 - t1
        self.st["t_fwd"] += time.perf_counter() - t1
        return out

    def forward(self, r: Ragged) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """一批 Ragged → (对数几率 f32[N, W], 价值 f32[N], 牌组打分对数几率 f32[N])，同采集进程本地的组批与 infer_phi。"""
        return self.run(self.prepare(r))

    # -- 套接字
    def bind(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.sock_path)
        lis = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        lis.bind(self.sock_path)
        lis.listen(512)
        lis.setblocking(False)
        self.lis = lis

    def stats(self) -> dict:
        s = dict(self.st)
        b, q = max(1, s["batches"]), max(1, s["reqs"])
        s.update(version=self.version, uptime=time.time() - s["t0"], avg_batch_rows=s["rows"] / b, avg_batch_reqs=s["reqs"] / b,
                 collate_ms=1000 * s["t_collate"] / b, fwd_ms=1000 * s["t_fwd"] / b, send_ms=1000 * s["t_send"] / b,
                 pack_ms=1000 * s["t_pack"] / b, recv_thread_ms=1000 * s["t_recv_thread"] / q, queue_wait_ms=1000 * s["t_queue_wait"] / q,
                 concat_ms=1000 * s["t_concat"] / b, h2d_ms=1000 * s["t_h2d"] / b, compiled_frames=self.compiled_frames())
        return s

    def compiled_frames(self) -> int:
        """actor_compile 时 Dynamo 已编译的帧数（本进程只编译采集前向）：一直涨、到了 recompile_limit（8）附近，说明批的形状种类太多，
        之后没命中的批不编译、即时执行（前向毫秒数会明显变大）。没开编译为 0。"""
        if not getattr(self.cfg, "actor_compile", False):
            return 0
        try:
            from torch._dynamo.utils import counters
            return int(counters["frames"].get("ok", 0))
        except Exception:
            return -1

    def stats_line(self) -> str:
        s = self.stats()
        rd = (f"收包线程 {s['recv_thread_ms']:.2f} 毫秒、排队 {s['queue_wait_ms']:.2f} 毫秒每请求，" if self.reader_threads > 0
              else f"收包 {s['t_recv']:.1f} 秒，")
        if s["compiled_frames"]:
            rd = f"编译图 {s['compiled_frames']} 张，" + rd
        pl = (f"，重叠：前向线程空等 {s['t_fwd_idle']:.1f} 秒、主线程等位置 {s['t_slot_wait']:.1f} 秒" if self.pipeline > 0 else "")
        return (f"推理进程 {s['device']}：第 {s['version']} 版，{s['clients']} 个采集进程，{s['batches']} 批 {s['rows']} 帧"
                f"（每批 {s['avg_batch_rows']:.1f} 帧 / {s['avg_batch_reqs']:.1f} 个请求），拼接 {s['concat_ms']:.2f} 毫秒、组批 {s['collate_ms']:.2f} 毫秒（其中装箱 {s['pack_ms']:.2f}）、"
                f"前向 {s['fwd_ms']:.2f} 毫秒（其中上卡 {s['h2d_ms']:.2f}）、回复 {s['send_ms']:.2f} 毫秒每批，{rd}等请求共 {s['t_wait']:.1f} 秒，换权重 {s['reloads']} 次，出错 {s['errors']} 次{pl}")

    def serve(self, stop=None, stats_every: float = 60.0) -> dict:
        """主循环，直到 stop() 为真或学习进程退出。凑批规则见模块说明。返回统计。"""
        if self.lis is None:
            self.bind()
        parent = os.getppid()
        sel = selectors.DefaultSelector()
        readers = _Readers(self.lis) if self.reader_threads > 0 else None       # None：本线程自己收包（原来的路径）
        if readers is None:
            sel.register(self.lis, selectors.EVENT_READ, None)
        conns: dict[int, _Conn] = {}
        pending: list[tuple[_Conn, Ragged, float]] = []
        st = self.st
        last_log = time.time()
        # 组批与前向重叠（pipeline）：slot 放主线程拼好、等前向线程取的那一批（最多一批）；inflight 为已交给前向线程、还没回复的请求数；
        # dead 为前向线程回复时发现已断开的连接（连接表、选择器只有主线程碰，由主线程关）；前向线程取走一批、发现断开时叫醒主线程
        pipe = self.pipeline > 0
        slot: queue.Queue = queue.Queue(maxsize=1)
        inflight, fl_lock, dead = [0], threading.Lock(), deque()
        wake_r = wake_w = None
        if pipe and readers is None:
            wake_r, wake_w = socket.socketpair()
            wake_r.setblocking(False); wake_w.setblocking(False)
            sel.register(wake_r, selectors.EVENT_READ, "wake")

        def wake():
            if readers is not None:
                readers.q.put((None, _WAKE, None, 0.0, 0.0))
            elif wake_w is not None:
                with contextlib.suppress(OSError):      # 缓冲满了说明主线程已经有的是叫醒没处理
                    wake_w.send(b"\0")

        def close(c: _Conn):
            if readers is not None:     # 收包线程还在读：只 shutdown 叫醒它，收到它的断开标记再关（drain）
                with contextlib.suppress(OSError):
                    c.sock.shutdown(socket.SHUT_RDWR)
            else:
                with contextlib.suppress(Exception):
                    sel.unregister(c.sock)
                with contextlib.suppress(Exception):
                    c.sock.close()
            conns.pop(id(c), None)
            st["clients"] = len(conns)

        def meta_bytes() -> bytes:
            return _META.pack(*self.meta())

        def handle(c: _Conn, typ: int, body, t_arr: float | None = None):
            """处理一条收到的消息（两种收包方式共用；只在主线程调用）。t_arr 给出时 body 已由收包线程解码。"""
            try:
                if typ == T_INFER:
                    pending.append((c, decode_request(body), time.perf_counter()) if t_arr is None else (c, body, t_arr))
                elif typ == T_META:
                    if self.version < 0:
                        self._poll_idle(force=True)
                    _send(c.sock, T_META, [meta_bytes()])
                elif typ == T_STATS:
                    _send(c.sock, T_STATS, [json.dumps(self.stats()).encode()])
                elif typ == _BAD_REQUEST:
                    st["errors"] += 1
                    _send(c.sock, T_ERROR, [body.encode()])
                else:
                    _send(c.sock, T_ERROR, [f"不认识的消息类型 {typ}".encode()])
            except OSError:
                close(c)
            except Exception:
                st["errors"] += 1
                with contextlib.suppress(OSError):
                    _send(c.sock, T_ERROR, [traceback.format_exc().encode()])

        def drain(timeout: float):
            """异步收包：等第一条消息（最多 timeout 秒），再把队列里已有的都取出来。"""
            tw = time.perf_counter()
            try:
                msg = readers.q.get(timeout=timeout)
            except queue.Empty:
                msg = None
            st["t_wait"] += time.perf_counter() - tw
            while msg is not None:
                c, typ, body, t_arr, dt = msg
                now = time.perf_counter()
                if typ == _WAKE:
                    pass
                elif typ == _ACCEPTED:
                    readers.alive.add(c)
                    conns[id(c)] = c
                    st["clients"] = len(conns)
                elif typ is None:       # 收包线程已退出：现在才真正关套接字
                    readers.alive.discard(c)
                    close(c)
                    with contextlib.suppress(OSError):
                        c.sock.close()
                else:
                    st["t_recv_thread"] += dt
                    if id(c) in conns:      # 回复时发现对端已断、刚关掉的连接：之前收下的消息不用再算
                        if typ == T_INFER:
                            st["t_queue_wait"] += now - t_arr
                        handle(c, typ, body, t_arr)
                        if typ != T_INFER:
                            st["t_recv"] += time.perf_counter() - now
                try:
                    msg = readers.q.get_nowait()
                except queue.Empty:
                    msg = None

        def concat(reqs) -> Ragged:
            tc = time.perf_counter()
            r = reqs[0][1] if len(reqs) == 1 else Ragged.concat([q for _, q, _ in reqs])
            st["t_concat"] += time.perf_counter() - tc
            return r

        def failed() -> str:
            err = traceback.format_exc()
            st["errors"] += 1
            self.log(f"推理进程出错：{err}")
            return err

        def send_replies(reqs, out, err, hdr_meta, on_dead) -> None:
            # 批数、帧数先记再回复：客户端收到回复后马上问统计时（pipeline 下回复由前向线程发）已包含这一批
            rows = sum(len(q) for _, q, _ in reqs)
            st["batches"] += 1; st["rows"] += rows; st["reqs"] += len(reqs)
            k = str(1 << max(0, (rows - 1).bit_length()))
            st["rows_hist"][k] = st["rows_hist"].get(k, 0) + 1
            t2 = time.perf_counter()
            i = 0
            for c, q, _ in reqs:
                n = len(q)
                try:
                    if err is not None:
                        _send(c.sock, T_ERROR, [err.encode()])
                    else:
                        logits, values, z = out
                        w = max(1, int(np.diff(q.cand_off).max(initial=0)))
                        zz = z[i:i + n]
                        zk = 0 if zz.ndim == 1 else int(np.prod(zz.shape[1:]))
                        _send(c.sock, T_INFER, [_RESP.pack(n, w, zk, 0, *hdr_meta), np.ascontiguousarray(logits[i:i + n, :w], np.float32),
                                                np.ascontiguousarray(values[i:i + n], np.float32), np.ascontiguousarray(zz, np.float32)])
                except OSError:
                    on_dead(c)
                i += n
            st["t_send"] += time.perf_counter() - t2

        def fwd_loop() -> None:
            """前向线程（pipeline）：取主线程拼好的批，前向、回复。当前设备是按线程记的，这里再设一次。"""
            if self.cuda and self.device.index is not None:
                self.torch.cuda.set_device(self.device)
            while True:
                ti = time.perf_counter()
                item = slot.get()
                tg = time.perf_counter()
                st["t_fwd_idle"] += tg - ti
                if item is None:
                    return
                reqs, prep, err, t_put = item
                del item
                st["t_slot_wait"] += tg - t_put
                wake()      # 位置空出来了：主线程可以给下一批组批
                try:
                    out = None
                    with self._net_lock:        # 两批之间换权重：这一批整批用同一个版本
                        self.poll_weights()
                        if err is None:
                            try:
                                out = self.run(prep)
                            except Exception:
                                err = failed()
                        hdr_meta = self.meta()
                    send_replies(reqs, out, err, hdr_meta, dead.append)
                except Exception:       # 前向的错上面已接住；这里只防回复途中的意外，线程不能死
                    st["errors"] += 1
                    self.log(f"推理进程前向线程出错：{traceback.format_exc()}")
                finally:
                    with fl_lock:
                        inflight[0] -= len(reqs)
                    del reqs, prep
                    if dead:
                        wake()

        def launch():
            nonlocal pending
            take, rows = 0, 0
            while take < len(pending) and (take == 0 or rows + len(pending[take][1]) <= self.max_rows):
                rows += len(pending[take][1]); take += 1
            reqs, pending = pending[:take], pending[take:]
            if not pipe:        # 串行（原来的路径）：换权重、拼接、组批、前向、回复都在本线程
                self.poll_weights()     # 两批之间换权重：这一批整批用同一个版本
                out = err = None
                try:
                    out = self.forward(concat(reqs))
                except Exception:
                    err = failed()
                send_replies(reqs, out, err, self.meta(), close)
                return
            prep = err = None
            try:        # 拼接 + 组批在主线程（不碰网络），前向交给前向线程
                prep = self.prepare(concat(reqs))
            except Exception:
                err = failed()
            with fl_lock:
                inflight[0] += len(reqs)
            slot.put((reqs, prep, err, time.perf_counter()))        # 只在位置空着时才 launch，不会阻塞

        fwd_thread = None
        if pipe:
            fwd_thread = threading.Thread(target=fwd_loop, daemon=True, name="ais-forward")
            fwd_thread.start()
        try:
            while stop is None or not stop():
                now = time.perf_counter()
                if pending and self.version >= 0 and not (pipe and slot.full()):
                    timeout = max(0.0, pending[0][2] + self.wait - now)
                else:       # 没有请求、还没有权重，或（pipeline）拼好的上一批还没被取走：等消息或前向线程叫醒
                    timeout = 0.05 if pending else 0.2
                if readers is not None:
                    drain(timeout)
                    events = ()
                else:
                    tw = time.perf_counter()
                    events = sel.select(timeout)
                    st["t_wait"] += time.perf_counter() - tw
                for key, _ in events:
                    if key.data is None:
                        while True:
                            try:
                                s, _ = self.lis.accept()
                            except (BlockingIOError, InterruptedError):
                                break
                            s.setblocking(True)
                            c = _Conn(s, f"c{len(conns)}")
                            conns[id(c)] = c
                            sel.register(s, selectors.EVENT_READ, c)
                            st["clients"] = len(conns)
                        continue
                    if key.data == "wake":
                        with contextlib.suppress(OSError):
                            wake_r.recv(4096)
                        continue
                    c = key.data
                    tr = time.perf_counter()
                    try:
                        typ, body = _recv_msg(c.sock)
                    except (ConnectionError, OSError):
                        close(c)
                        continue
                    handle(c, typ, body)
                    st["t_recv"] += time.perf_counter() - tr
                while dead:     # 前向线程回复时发现断开的连接
                    c = dead.popleft()
                    if id(c) in conns:
                        close(c)
                if self.version < 0:
                    self._poll_idle()
                if pending and self.version >= 0:
                    # 凑批：所有没有请求在途的采集进程都在等（各自一个请求；串行时在途恒为 0），或凑满最大帧数，或最早的请求等满 wait。
                    # pipeline 时还要前向线程已取走上一批（位置空着）
                    while pending and not (pipe and slot.full()) and (
                            len(pending) >= len(conns) - inflight[0] or sum(len(q) for _, q, _ in pending) >= self.max_rows
                            or time.perf_counter() >= pending[0][2] + self.wait):
                        launch()
                elif not pending:
                    self._poll_idle()     # 空闲时也换，下一批不用等读文件
                if stats_every and time.time() - last_log >= stats_every:
                    last_log = time.time()
                    self.log(self.stats_line())
                if os.getppid() != parent:      # 学习进程已退出（含被强行终止）
                    break
        finally:
            if fwd_thread is not None:      # 让前向线程做完手里的批再退出（等不到就算了：守护线程）
                t_end = time.perf_counter() + _JOIN_TIMEOUT
                while fwd_thread.is_alive() and time.perf_counter() < t_end:
                    try:
                        slot.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        pass
                fwd_thread.join(max(0.0, t_end - time.perf_counter()))
                if fwd_thread.is_alive():
                    self.log(f"推理进程退出：前向线程 {_JOIN_TIMEOUT:.0f} 秒内没有退出")
            for w in (wake_r, wake_w):
                if w is not None:
                    with contextlib.suppress(Exception):
                        if w is wake_r:
                            sel.unregister(w)
                        w.close()
            sel.close()
            if readers is not None and (left := readers.close()):
                self.log(f"推理进程退出：{left} 个收包线程 {_JOIN_TIMEOUT:.0f} 秒内没有退出")
            for c in list(conns.values()):
                with contextlib.suppress(Exception):
                    c.sock.close()
            self.close()
        return self.stats()

    def close(self) -> None:
        if self.lis is not None:
            with contextlib.suppress(Exception):
                self.lis.close()
            self.lis = None
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.sock_path)


def run_actor_infer_server(server_idx: int, device_str: str, cfg, weights_path: str, sock_path: str, ready_conn, stop_event,
                           reader_threads: int | None = None, pipeline: int | None = None) -> None:
    """推理进程入口（spawn 子进程）：建网、载入权重、监听 sock_path，就绪后经 ready_conn 回 ("ok", sock_path)（出错回 ("error", 堆栈)），
    一直服务到 stop_event 置位或学习进程退出；退出时删掉套接字文件。"""
    def log(msg):
        print(f"[推理进程 {server_idx}] {msg}", flush=True)
    srv = None
    try:
        tuned = tune_malloc()
        srv = ActorInferServer(cfg, device_str, weights_path, sock_path, log=log, reader_threads=reader_threads, pipeline=pipeline)
        srv.bind()
        log(f"就绪：{sock_path}（{device_str}，第 {srv.version} 版，凑批最多等 {srv.wait * 1000:.2f} 毫秒、最多 {srv.max_rows} 帧，收包线程 {'每连接一个' if srv.reader_threads > 0 else '关'}，组批与前向重叠 {'开' if srv.pipeline > 0 else '关'}，malloc 调优 {'开' if tuned else '关'}，"
            f"bf16={bool(cfg.actor_bf16)} fast={srv.net.fast} compile={bool(cfg.actor_compile)} cudagraph={bool(cfg.actor_cudagraph)}）")
        ready_conn.send(("ok", sock_path))
        ready_conn.close()
        srv.serve(stop=stop_event.is_set)
        log("退出：" + srv.stats_line())
    except Exception:
        tb = traceback.format_exc()
        log(f"出错退出：{tb}")
        with contextlib.suppress(Exception):
            ready_conn.send(("error", tb))
    finally:
        if srv is not None:
            srv.close()
        else:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(sock_path)


def start_servers(cfg, ctx, weights_path, stop_event, timeout: float = 600.0, reader_threads: int | None = None) -> tuple[list, list[str]]:
    """按 actor_device 开推理进程（spawn），等它们都在监听。返回 (进程表, 套接字路径表)；采集进程 rank 用第 rank % 个数 个套接字。
    套接字放在权重文件旁边：<权重文件名去后缀>_ais<i>.sock（/dev/shm 下，学习进程退出时按这个名字清理）。"""
    if (why := unsupported_reason(cfg)) is not None:
        raise ValueError(f"actor_infer_server 还不支持：{why}")
    devs = server_devices(cfg.actor_device)
    wp = str(weights_path)
    base = os.path.splitext(wp)[0]
    procs, socks, conns = [], [], []
    try:
        for i, dev in enumerate(devs):
            path = f"{base}_ais{i}.sock"
            rx, tx = ctx.Pipe(duplex=False)
            p = ctx.Process(target=run_actor_infer_server, args=(i, dev, cfg, wp, path, tx, stop_event, reader_threads), daemon=True,
                            name=f"actor-infer-{i}")
            p.start()
            tx.close()
            procs.append(p); socks.append(path); conns.append(rx)
        t_end = time.time() + timeout
        for i, (p, rx) in enumerate(zip(procs, conns)):
            while not rx.poll(0.5):
                if not p.is_alive():
                    raise RuntimeError(f"推理进程 {i}（{devs[i]}）启动时退出了（退出码 {p.exitcode}）")
                if time.time() > t_end:
                    raise RuntimeError(f"推理进程 {i}（{devs[i]}）{timeout:.0f} 秒内没有就绪")
            try:
                status, info = rx.recv()
            except EOFError:
                raise RuntimeError(f"推理进程 {i}（{devs[i]}）启动时退出了（退出码 {p.exitcode}）") from None
            if status != "ok":
                raise RuntimeError(f"推理进程 {i}（{devs[i]}）启动失败：\n{info}")
    except BaseException:
        for p in procs:
            with contextlib.suppress(Exception):
                p.kill()
        for s in socks:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(s)
        raise
    finally:
        for rx in conns:
            with contextlib.suppress(Exception):
                rx.close()
    print(f"采集推理：{len(procs)} 个推理进程（{', '.join(devs)}），采集进程不占显卡、不建 CUDA 上下文", flush=True)
    return procs, socks


# ---------------------------------------------------------------- 客户端（采集进程）

class ActorInferClient:
    """采集进程的客户端（同步：一次一个请求）。不建网络、不读权重文件、不碰 CUDA（只用 numpy 与套接字）。
    infer(r) → (对数几率 f32[N, W], 价值 f32[N], 牌组打分对数几率 f32[N], 权重版本)；last_meta 为这次回复带的
    (版本, progress, shaping, combat_temp)。"""

    def __init__(self, path: str, timeout: float = 120.0, stop_event=None):
        self.path = path
        t_end = time.time() + timeout
        while True:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                self.sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                self.sock.close()
                if time.time() > t_end or (stop_event is not None and stop_event.is_set()):
                    raise
                time.sleep(0.1)
        self.last_meta: tuple[int, float, float, float] = (-1, -1.0, 0.0, float("nan"))
        self.n_req = self.n_rows = 0
        self.t_wait = 0.0

    def _call(self, typ: int, parts: list) -> tuple[int, bytearray]:
        _send(self.sock, typ, parts)
        rt, body = _recv_msg(self.sock)
        if rt == T_ERROR:
            raise RuntimeError("采集推理进程出错：" + bytes(body).decode("utf-8", "replace"))
        if rt != typ:
            raise RuntimeError(f"采集推理进程回复类型 {rt}，应为 {typ}")
        return rt, body

    def infer(self, r: Ragged) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        t0 = time.perf_counter()
        _, body = self._call(T_INFER, encode_request(r))
        n, w, zk, _z, version, progress, shaping, ctemp = _RESP.unpack_from(body, 0)
        off = _RESP.size
        logits = np.frombuffer(body, np.float32, n * w, off).reshape(n, w); off += 4 * n * w
        values = np.frombuffer(body, np.float32, n, off); off += 4 * n
        zc = max(1, zk)
        z = np.frombuffer(body, np.float32, n * zc, off)
        z = z if zk == 0 else z.reshape(n, zk)
        self.last_meta = (int(version), float(progress), float(shaping), float(ctemp))
        self.t_wait += time.perf_counter() - t0
        self.n_req += 1; self.n_rows += n
        return logits, values, z, int(version)

    def meta(self) -> tuple[int, float, float, float]:
        """(权重版本（还没有为 −1）, progress, shaping, combat_temp（没有为 NaN）)。"""
        _, body = self._call(T_META, [])
        self.last_meta = tuple(_META.unpack_from(body, 0))
        self.last_meta = (int(self.last_meta[0]), *map(float, self.last_meta[1:]))
        return self.last_meta

    def apply_meta(self, extra_out: dict | None = None) -> tuple[int, float, float]:
        """last_meta → (版本, progress, shaping)，combat_temp 有就写进 extra_out（同 actor.load_weights 的 extra_out）。"""
        v, p, sh, ct = self.last_meta
        if extra_out is not None:
            if math.isnan(ct):
                extra_out.pop("combat_temp", None)
            else:
                extra_out["combat_temp"] = ct
        return v, p, sh

    def stats(self) -> dict:
        _, body = self._call(T_STATS, [])
        return json.loads(bytes(body))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.sock.close()
