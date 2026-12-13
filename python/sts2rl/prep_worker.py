from __future__ import annotations

import gc
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .actor import MODE_RUN
from .features import Ragged, set_dedup
from .prep import Feeder, PrepCancelled, PrepState, PreparedBatch, collect_and_prep, intake_stats
from .resources import cpu_thread_budget
from .shm_batch import SHM_MIN_BYTES, SHM_PREFIX, _BatchArena, _shm_release, _shm_restore, _shm_unlink_name, pack_fields


# ---------------------------------------------------------------- 组批进程（config.async_prep_proc）
# 线程组批（async_prep）把收集 + 组批的 15.5 秒全藏到 PPO 后面，但与 PPO 主线程争 GIL，PPO 从 18.3 秒拖到 27.7 秒（Vast 4×4090 run7b）。
# 这里把 collect_and_prep 挪进单独的进程：大数组（> SHM_MIN_BYTES）整批放进一块 /dev/shm 共享内存，结果队列上只传清单（偏移、形状、类型）
# 和瘦身后的统计字段，主进程按清单直接建 numpy 视图，不拷贝、不反序列化大数组，也就不再与 PPO 争 GIL。


# 主线程从 trajs 读的逐步数组（value_probe.observe 与 remote_used）与标量字段；其余（ragged、动作、概率……）已拼进 PreparedBatch
TRAJ_STEP_KEYS = ("values", "vers", "macro", "anc", "fresh")
TRAJ_FLAG_KEYS = ("remote", "segment", "stuck")
_pipe_seq = 0


def slim_summary(t: dict) -> dict:
    """ended / run_items 里的一局送回主进程时只留主线程读的东西：去掉逐步数组（ragged、values、rewards、actions、logp、vers、fresh、forced、
    macro、nv、det、logp_mu……）与胜率势能样本 wp（另在 new_wp 里），vers 只留最后一个（记录里的 lag 用 t["vers"][-1]），
    phi_label 只留幕（标签本身另在 phi_fresh 里）。其余标量、小字典（choices、cards、bosses……）原样保留，主线程的统计照旧。"""
    # 键与短字符串值驻留（sys.intern）：各局共用同一个字符串对象，序列化时只写一次、其余是 2 字节的引用（上万局的战斗练习也只有几 MB）
    out = {(sys.intern(k) if type(k) is str else k): (sys.intern(v) if type(v) is str and len(v) < 64 else v)
           for k, v in t.items() if k != "wp" and not isinstance(v, (np.ndarray, Ragged))}
    if isinstance(t.get("vers"), np.ndarray):
        out["vers"] = np.array(t["vers"][-1:])
    if t.get("phi_label"):
        out["phi_label"] = {"act": t["phi_label"]["act"]}
    return out


def slim_traj(t: dict) -> dict:
    """trajs 里的一局在主进程里的样子：主线程（value_probe.observe、remote_used）读的标量与逐步数组（共享内存里的视图）。"""
    out = {"len": int(t["len"]), "mode": int(t["mode"]), **{k: bool(t.get(k)) for k in TRAJ_FLAG_KEYS}}
    for k in ("probe_terminated", "value_probe", "slot_id", "game_mode_id"):
        if k in t:
            out[k] = t[k]
    for k in TRAJ_STEP_KEYS:
        v = t.get(k)
        if isinstance(v, np.ndarray) and len(v) == t["len"]:
            out[k] = v
    return out


def _encode_trajs(trajs: list[dict]) -> dict:
    """trajs 按列编码：每列一个数组（各局拼接），稀有字段按局号存字典。比逐局的字典小得多（26 万步约 1.6 万局）。"""
    n = len(trajs)
    lens = np.fromiter((t["len"] for t in trajs), np.int64, n)
    enc = {"len": lens, "mode": np.fromiter((t["mode"] for t in trajs), np.int64, n),
           **{k: np.fromiter((bool(t.get(k)) for t in trajs), bool, n) for k in TRAJ_FLAG_KEYS},
           "extra": {i: {k: t[k] for k in ("probe_terminated", "value_probe") if k in t}
                     for i, t in enumerate(trajs) if "probe_terminated" in t or "value_probe" in t}}
    for key in ("slot_id", "game_mode_id"):
        if n and key in trajs[0]:
            enc[key] = np.fromiter((t[key] for t in trajs), np.int32, n)
    for k in TRAJ_STEP_KEYS:
        has = np.fromiter((isinstance(t.get(k), np.ndarray) and len(t[k]) == t["len"] for t in trajs), bool, n)
        parts = [t[k] for t, h in zip(trajs, has) if h]
        enc["step_" + k] = (has, np.concatenate(parts) if parts else np.zeros(0, np.float32))
    return enc


class TrajSummaries:
    """组批进程送回的 trajs（_encode_trajs）：按需逐局还原成 slim_traj 的字典（逐步数组是共享内存里的视图）。
    只有 value_probe 打开时才会整份遍历，所以不在取批时就建 1.6 万个字典。"""

    def __init__(self, enc: dict):
        self.enc = enc
        self.n = len(enc["len"])
        self.start = np.concatenate([[0], np.cumsum(enc["len"])]).astype(np.int64)
        self.step = {}
        for k in TRAJ_STEP_KEYS:      # 各列里第 i 局的起点（没有这一列的局跳过）
            has, arr = enc["step_" + k]
            lens = np.where(has, enc["len"], 0)
            self.step[k] = (has, np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), arr)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        if i < 0:
            i += self.n
        if not 0 <= i < self.n:
            raise IndexError(i)
        e = self.enc; n_i = int(e["len"][i])
        out = {"len": n_i, "mode": int(e["mode"][i]), **{k: bool(e[k][i]) for k in TRAJ_FLAG_KEYS}, **e["extra"].get(i, {})}
        for key in ("slot_id", "game_mode_id"):
            if key in e:
                out[key] = int(e[key][i])
        for k in TRAJ_STEP_KEYS:
            has, off, arr = self.step[k]
            if has[i]:
                out[k] = arr[off[i]:off[i] + n_i]
        return out

    def __iter__(self):
        return (self[i] for i in range(self.n))


def pack_batch(B: PreparedBatch, name: str, min_bytes=SHM_MIN_BYTES, *, pool=None, arena=None, profile=None) -> tuple[dict, object]:
    """组批进程里：把一批的大数组拷进一块新建的共享内存，返回 (清单, 共享内存句柄)。清单只含小东西，可直接放进结果队列。
    trajs 按列编码（_encode_trajs），ended / run_items 瘦身（slim_summary），局外入训统计与远程步数在这里算好（主线程拿不到整份轨迹）。"""
    start = time.perf_counter()
    runs = [t for t in B.ended if t["mode"] == MODE_RUN and not t.get("start_act")]
    fields = {k: getattr(B, k) for k in PreparedBatch.__dataclass_fields__}
    fields["intake"] = intake_stats(B.run_items, runs)
    fields["remote_used"] = int(sum(int(t["fresh"].sum()) for t in B.trajs if t.get("remote")))
    fields["ended"] = [slim_summary(t) for t in B.ended]
    fields["run_items"] = [slim_summary(t) for t in B.run_items]
    fields["trajs"] = _encode_trajs(B.trajs)
    if profile is not None:
        profile["summaries"] = time.perf_counter() - start
    return pack_fields(fields, name, min_bytes, pool=pool, arena=arena)


def unpack_batch(meta: dict, *, keep_manifest=False) -> PreparedBatch:
    """主进程里：按清单在共享内存上建视图（不拷贝），还原成 PreparedBatch；用完调 B.release()。"""
    from multiprocessing import shared_memory
    h = shared_memory.SharedMemory(name=meta["shm"]) if meta["shm"] else None
    buf = h.buf if h is not None else None
    try:
        views: dict = {}
        f = {k: _shm_restore(v, buf, meta["offs"], views) for k, v in meta["fields"].items()}
        f["trajs"] = TrajSummaries(f["trajs"])
        B = PreparedBatch(**f)
    except BaseException:
        if h is not None:
            del buf; _shm_release(h)
        raise
    if h is not None:
        if keep_manifest:
            keys = ("data", "per_step", "use") + (("new_surv",) if isinstance(B.new_surv, dict) else ())
            B._manifest = {**meta, "fields": {k: meta["fields"][k] for k in keys}}
        B._shm = h
    return B


def _prep_proc_main(src, cfg, kw: dict, req, res, stop, prefetch_items: int, tag: str, fn, ready=None) -> None:
    """组批进程的主函数：等主进程的请求 (批序号, version_ref)，跑 fn（默认 collect_and_prep）、打包进共享内存，把清单放进结果队列。
    出错时把异常（能序列化就原样，否则只带调用栈文字）交回主进程后退出；收到停止信号（stop 或 SIGTERM）就在下一次查信号时退出。"""
    import traceback
    import pickle
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl-C 由主进程处理（它会通知这里停下）
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    if ready is not None:
        ready.set()     # 信号处理已装好（启动、导入 torch 要一两秒，这之前收到 SIGTERM 按默认处理直接结束）
    set_dedup(kw.get("dd", "off"))
    st = PrepState()
    feeder = Feeder(src, prefetch_items) if prefetch_items > 0 else None
    threads = cpu_thread_budget(cfg.prep_threads)
    pool = ThreadPoolExecutor(threads) if threads > 1 else None
    fn = fn or collect_and_prep
    try:
        while not stop.is_set():
            try:
                msg = req.get(timeout=0.5)
            except queue.Empty:
                continue
            if msg is None or stop.is_set():
                return
            seq, version_ref, submitted = msg
            profile = {"request": time.perf_counter() - submitted}
            if feeder:
                activity = feeder.activity
            name = f"{tag}_{seq}"
            arena = _BatchArena(name, pool) if fn is collect_and_prep and os.name == "posix" else None
            h = None
            try:
                options = dict(arena=arena, profile=profile) if fn is collect_and_prep else {}
                B = fn(st, feeder or src, version_ref, cfg, stop=stop, **options, **kw)
                if isinstance(B, PreparedBatch):
                    start = time.perf_counter()
                    meta, h = pack_batch(B, name, 1 if "," in cfg.learner_device else SHM_MIN_BYTES,
                                         pool=pool, arena=arena, profile=profile)
                    profile["pack"] = time.perf_counter() - start
                    start = time.perf_counter()
                    del B
                    profile["drop_batch"] = time.perf_counter() - start
                    out = ("ok", seq, meta)
                else:
                    out = ("val", seq, B)
            except PrepCancelled:
                return
            except BaseException as e:
                tb = traceback.format_exc()
                try:
                    pickle.loads(pickle.dumps(e)); exc = e
                except Exception:
                    exc = None
                if h is not None:
                    h.close(); h.unlink(); h = None
                res.send_bytes(pickle.dumps(("err", seq, exc, tb), protocol=5))
                res.send({})
                return
            finally:
                close_start = time.perf_counter()
                if arena is not None:
                    arena.close()
                    if arena.handle is not None and h is None:
                        _shm_unlink_name(name)
            if h is not None:
                h.close()       # 组批进程这边不再要这块；名字留着，由主进程取走后解除（主进程退出时没取走的由 close() 删）
            profile["close_mappings"] = time.perf_counter() - close_start
            if feeder:
                for key, begin, end in zip(("feeder_items", "feeder_get", "feeder_put"), activity, feeder.activity):
                    profile[key] = end - begin
            try:        # 自己先序列化：队列的后台线程序列化失败只会打印，主进程就一直等下去了
                start = time.perf_counter()
                raw = pickle.dumps(out, protocol=5)
                profile["pickle"] = time.perf_counter() - start
            except BaseException:
                if h is not None:
                    _shm_unlink_name(h.name)
                res.send_bytes(pickle.dumps(("err", seq, None, traceback.format_exc()), protocol=5))
                res.send({})
                return
            ready_at = time.perf_counter()
            profile["submit_to_ready"] = ready_at - submitted
            res.send_bytes(raw)
            profile["result_send"] = time.perf_counter() - ready_at
            res.send(profile)
    finally:
        res.close()
        if pool is not None:
            pool.shutdown()
        if feeder is not None:
            feeder.stop.set()
            feeder.thread.join()


class PrepProcessPipeline:
    """1 深的收集 + 组批流水线，组批在单独的进程里（config.async_prep_proc）。接口与 PrepPipeline 相同（submit / result / pending / close），
    result() 交回的 PreparedBatch 的大数组是共享内存上的视图：主线程用完这一批（PPO 与记录之后、换下一批之前）要调 B.release()。
    src 为采集队列（multiprocessing 队列，或可序列化的替身）；prefetch_items > 0 时组批进程里另开取数线程（Feeder）。
    双机协同（bridge_port）要在主进程里放远程轨迹，不能和组批进程一起用（train.main 里直接报错）。"""

    def __init__(self, src, cfg, *, dd: str = "off", run_dir: Path | None = None, want_wp: bool = False, want_fh: bool = False,
                 want_co: bool = False, prefetch_items: int = 0, ctx=None, fn=None, name: str = "prep-proc"):
        global _pipe_seq
        _pipe_seq += 1
        ctx = ctx or mp.get_context("spawn")
        self.keep_manifest = "," in cfg.learner_device
        self.tag = f"{SHM_PREFIX}_{os.getpid()}_{_pipe_seq}"
        self.stop = ctx.Event(); self.ready = ctx.Event(); self.req = ctx.Queue()
        self.res, writer = ctx.Pipe(duplex=False)
        self.pending = False; self.n_sub = 0; self.n_got = 0; self.closed = False; self.last_payload_bytes = 0
        kw = dict(dd=dd, run_dir=run_dir, want_wp=want_wp, want_fh=want_fh, want_co=want_co)
        self.proc = ctx.Process(target=_prep_proc_main, args=(src, cfg, kw, self.req, writer, self.stop, prefetch_items, self.tag, fn, self.ready),
                                daemon=True, name=name)
        try:
            self.proc.start()
        finally:
            writer.close()

        # Drain bytes while PPO runs. Only the learner thread unpickles the manifest.
        self.inbox = queue.SimpleQueue()
        self.reader = threading.Thread(target=self._read_results, name=f"{name}-results", daemon=True)
        self.reader.start()

    def _read_results(self):
        try:
            while True:
                raw = self.res.recv_bytes()
                profile = self.res.recv()
                self.inbox.put((raw, profile, time.perf_counter()))
        except (EOFError, OSError):
            self.inbox.put(None)
        finally:
            self.res.close()

    def submit(self, version_ref: int) -> None:
        if self.pending:
            raise RuntimeError("组批流水线只有 1 深：上一批还没取走")
        if self.closed or not self.proc.is_alive():
            raise RuntimeError("组批进程已退出")
        self.submitted = time.perf_counter()
        self.req.put((self.n_sub, version_ref, self.submitted)); self.n_sub += 1; self.pending = True

    def _get(self):
        import pickle
        received = self.inbox.get()
        if received is None:
            self.pending = False
            raise RuntimeError(f"组批进程意外退出（退出码 {self.proc.exitcode}），没有交回结果")
        raw, self.profile, arrival = received
        self.last_payload_bytes = len(raw)
        start = time.perf_counter()
        gc_on = gc.isenabled()
        gc.disable()        # L2-a：几千条轨迹摘要的反序列化途中不触发 gen-2 回收（原来每 4 版一次、约 1 秒）
        try:
            msg = pickle.loads(raw)
        finally:
            if gc_on:
                gc.enable()
        if msg[0] == "ok":
            self.profile["unpickle"] = time.perf_counter() - start
            self.profile["delivery"] = arrival - self.submitted - self.profile["submit_to_ready"]
            self.profile["inbox_age"] = start - arrival
        return msg

    def result(self):
        if not self.pending:
            raise RuntimeError("没有在做的批")
        requested = time.perf_counter()
        msg = self._get()
        self.pending = False; self.n_got += 1
        if msg[0] == "err":
            _, _, exc, tb = msg
            if exc is None:
                raise RuntimeError(f"组批进程出错：\n{tb}")
            exc.add_note(f"（组批进程里的调用栈）\n{tb}")
            raise exc
        if msg[0] == "val":
            return msg[2]
        start = time.perf_counter()
        batch = unpack_batch(msg[2], keep_manifest=self.keep_manifest)
        self.profile["before_result"] = requested - self.submitted
        self.profile["unpack"] = time.perf_counter() - start
        self.profile["submit_to_result"] = time.perf_counter() - self.submitted
        return batch

    def close(self, timeout: float = 30.0) -> bool:
        """停下组批进程并清掉没取走的共享内存块；返回组批进程是否在 timeout 内自己退出（没退出就强行结束）。"""
        if self.closed:
            return True
        self.closed = True
        self.stop.set()
        try:
            self.req.put_nowait(None)
        except Exception:
            pass
        self.proc.join(timeout)
        ok = not self.proc.is_alive()
        if not ok:
            self.proc.terminate(); self.proc.join(5)
            if self.proc.is_alive():
                self.proc.kill(); self.proc.join(5)
        self.reader.join()
        while not self.inbox.empty():
            self.inbox.get()
        for seq in range(self.n_got, self.n_sub):       # 建了块、还没交出就被停下的（强行结束时），按名字删
            _shm_unlink_name(f"{self.tag}_{seq}")
        self.req.close()
        self.req.join_thread()
        return ok
