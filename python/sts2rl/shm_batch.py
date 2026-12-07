from __future__ import annotations

import os
import time
from concurrent.futures import wait

import numpy as np

from .features import Ragged


SHM_MIN_BYTES = 4096        # 不小于这么大的数组放进共享内存，更小的随清单直接序列化
SHM_ALIGN = 64
SHM_PREFIX = "sts2prep"     # /dev/shm 里的块名：sts2prep_<主进程 pid>_<流水线序号>_<批序号>


class _ShmRef(tuple):
    """清单里代替大数组的占位：(第几块, 形状, dtype.str)。"""
    __slots__ = ()


def _shm_collect(x, arrs: list, seen: dict | None = None, min_bytes=SHM_MIN_BYTES):
    """把 x 里不小于 SHM_MIN_BYTES 的数组换成 _ShmRef（Ragged 的各字段、字典逐层），数组本身记进 arrs。列表、元组不展开（都是小东西）。
    seen（id → arrs 下标）：同一个 ndarray 对象出现在几处（如 actions 与 per_step["ppo_a"]）只记一次、拷一次。只认对象本身（id 相同且 is），
    不同的数组对象哪怕是同一块内存的视图也各记各的。arrs 一直引用着记下的数组，收集期间 id 不会被别的对象复用。"""
    if seen is None:
        seen = {}
    if isinstance(x, np.ndarray):
        if x.nbytes >= min_bytes and not x.dtype.hasobject:
            i = seen.get(id(x))
            if i is None or arrs[i] is not x:
                arrs.append(x); i = seen[id(x)] = len(arrs) - 1
            return _ShmRef((i, x.shape, x.dtype.str))
        return x
    if isinstance(x, Ragged):
        r = Ragged.__new__(Ragged)
        r.__dict__.update({k: _shm_collect(v, arrs, seen, min_bytes) for k, v in x.__dict__.items()})
        return r
    if isinstance(x, dict):
        return {k: _shm_collect(v, arrs, seen, min_bytes) for k, v in x.items()}
    if isinstance(x, tuple) and type(x) is tuple:
        return tuple(_shm_collect(v, arrs, seen, min_bytes) for v in x)
    return x


def _shm_restore(x, buf, offs: list[int], views: dict | None = None):
    """_shm_collect 的反向：按 _ShmRef 在 buf 上建视图。views（下标 → 视图）让同一块（打包时是同一个数组对象）还原成同一个视图对象。"""
    if views is None:
        views = {}
    if isinstance(x, _ShmRef):
        i, shape, dt = x
        v = views.get(i)
        if v is None:
            v = views[i] = np.ndarray(shape, np.dtype(dt), buffer=buf, offset=offs[i])
        return v
    if isinstance(x, Ragged):
        r = Ragged.__new__(Ragged)
        r.__dict__.update({k: _shm_restore(v, buf, offs, views) for k, v in x.__dict__.items()})
        return r
    if isinstance(x, dict):
        return {k: _shm_restore(v, buf, offs, views) for k, v in x.items()}
    if isinstance(x, tuple) and type(x) is tuple:
        return tuple(_shm_restore(v, buf, offs, views) for v in x)
    return x


def _shm_unlink_name(name: str) -> bool:
    """按名字删掉一块共享内存（主进程收尾：组批进程建了块、还没交出就被停下）。返回块是否还在。"""
    from multiprocessing import shared_memory
    try:
        h = shared_memory.SharedMemory(name=name)
    except FileNotFoundError:
        return False
    h.close(); h.unlink()
    return True


def _shm_release(h) -> None:
    """解除名字（/dev/shm 里立即消失）并放下这块的映射。注意不能 h.close()：numpy 2.x 在共享内存上建的视图只引用 mmap 对象、不占缓冲区导出，
    close() 会照样 munmap，之后主线程的局部变量（data、actions……）或组批线程再读视图就是段错误（实测）。所以这里只放下句柄自己的引用、关掉
    文件描述符；mmap 对象由视图引用着，最后一个视图释放时（下一轮局部变量换成新批）由引用计数自动 munmap，物理内存随之归还。"""
    try:
        h.unlink()
    except FileNotFoundError:
        pass
    if h._buf is not None:
        h._buf.release()        # 句柄自己的 memoryview（视图不经过它）
    h._buf = None; h._mmap = None
    h.close()       # 只剩关文件描述符


def _write_columns(fd, offset, arrays):
    """Write contiguous source buffers to tmpfs without faulting a writable page mapping."""
    limit = os.sysconf("SC_IOV_MAX")
    views = [memoryview(a).cast("B") for a in arrays if a.nbytes]
    for i in range(0, len(views), limit):
        block = views[i:i + limit]
        remaining = sum(map(len, block))
        while remaining:
            written = os.pwritev(fd, block, offset)
            if not written:
                raise OSError("short shared memory write")
            offset += written
            remaining -= written
            if remaining:
                while written >= len(block[0]):
                    written -= len(block.pop(0))
                block[0] = block[0][written:]


class _BatchArena:
    """Write ragged columns into their final POSIX shm offsets before preparing labels."""

    def __init__(self, name, pool):
        self.name = name
        self.pool = pool
        self.handle = None
        self.offsets = {}
        self.task = None
        self.copy_seconds = 0.0

    def join_columns(self, columns):
        from multiprocessing.shared_memory import SharedMemory
        start = time.perf_counter()
        layout = {}
        size = 0
        for key, parts in columns.items():
            shape = (sum(len(a) for a in parts), *parts[0].shape[1:])
            dtype = np.result_type(*{a.dtype for a in parts})
            layout[key] = (shape, dtype, size)
            size += _aligned(int(np.prod(shape)) * dtype.itemsize)
        self.handle = SharedMemory(name=self.name, create=True, size=max(1, size))
        arrays = {}
        for key, (shape, dtype, offset) in layout.items():
            arr = arrays[key] = np.ndarray(shape, dtype, self.handle.buf, offset)
            self.offsets[id(arr)] = (arr, offset)
        def copy(key):
            parts = columns[key]
            dst = arrays[key]
            if hasattr(os, "pwritev") and all(a.flags.c_contiguous and a.dtype == dst.dtype and
                                               a.shape[1:] == dst.shape[1:] for a in parts):
                _write_columns(self.handle._fd, layout[key][2], parts)
            else:
                np.concatenate(parts, out=dst)
        _copy_jobs(copy, columns, self.pool)
        self.copy_seconds = time.perf_counter() - start
        return arrays

    def close(self):
        if self.task is not None:
            wait([self.task])
            self.task = None
        self.offsets.clear()
        if self.handle is not None:
            self.handle.close()


def _aligned(size):
    return -(-size // SHM_ALIGN) * SHM_ALIGN


def _copy_jobs(copy, jobs, pool):
    if pool is None:
        for job in jobs:
            copy(job)
        return
    futures = [pool.submit(copy, job) for job in jobs]
    wait(futures)  # Every writer must finish before a failed mapping can be closed.
    for future in futures:
        future.result()


def pack_fields(fields, name, min_bytes=1, *, pool=None, arena=None):
    from multiprocessing import shared_memory
    arrs: list[np.ndarray] = []; seen: dict = {}
    packed = {k: _shm_collect(v, arrs, seen, 1 if arena and k == "data" else min_bytes)
              if isinstance(v, (np.ndarray, Ragged, dict)) else v for k, v in fields.items()}
    existing = arena.handle if arena else None
    offs, total = [], existing.size if existing else 0
    copies = []
    for a in arrs:
        direct = arena.offsets.get(id(a)) if existing else None
        if direct is not None:
            offs.append(direct[1])
        else:
            offs.append(total)
            copies.append((a, total))
            total += _aligned(a.nbytes)
    h = None
    if total:
        if existing:
            os.ftruncate(existing._fd, total)
            h = shared_memory.SharedMemory(name=name)
        else:
            h = shared_memory.SharedMemory(name=name, create=True, size=total)
        try:
            def copy(job):
                a, offset = job
                np.copyto(np.ndarray(a.shape, a.dtype, h.buf, offset), a)
            _copy_jobs(copy, copies, pool)
        except BaseException:
            h.close(); h.unlink()
            raise
    return {"shm": h.name if h is not None else None, "size": total, "offs": offs, "fields": packed}, h
