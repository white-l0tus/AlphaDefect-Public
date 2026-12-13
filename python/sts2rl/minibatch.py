from __future__ import annotations

import contextlib
import queue
import threading
import time

import numpy as np
import torch

from .features import Ragged, collate_ragged
from .model import (
    ModelConfig, batch_tensors, batch_to, cand_attn_meta, packed_learner_layout,
    packed_meta, unified_packed_meta,
)


def batch_needs(mcfg: ModelConfig, teacher_cfg: ModelConfig | None = None) -> dict:
    """minibatches / SearchKL 组批时要附的下标（2026-12-03 run8_v2 剖析第 4 节）：按读这一批的全部网络（学生，及活着的老师 teacher_cfg）合起来。
    need_pk：有读 pk_* 的网络（打包时 unified_cand 关的）；need_upk：有读 upk_* 的网络（unified_cand 开的）；
    cand_attn_cross：候选桶要不要按核心记录数分、带 core_idx / core_mask（有打开 cand_attn 且 cand_attn_cross 的网络）。
    只在 packed（打包注意力）时 pk / upk 才有用；ca_groups 是否附上仍按学生的 cand_attn。"""
    cfgs = [mcfg] + ([teacher_cfg] if teacher_cfg is not None else [])
    return {"need_pk": any(not c.unified_cand for c in cfgs), "need_upk": any(c.unified_cand for c in cfgs),
            "cand_attn_cross": any(c.cand_attn and c.cand_attn_cross for c in cfgs)}


HOST_ONLY_KEYS = ("gain_any",)     # per_step 里只在主机上用的列（L1-d）：不切进小批、不拷到显卡


def minibatches(data: Ragged, perm: np.ndarray, size: int, device, timing: dict | None = None, per_step: dict | None = None, packed: bool = False,
                workers: int = 1, cand_attn: bool = False, unified_cand: bool = False, need_pk: bool | None = None, need_upk: bool | None = None,
                cand_attn_cross: bool = True, shard_rank=None, world_size=2, host_cols=None, gain_any=None):
    """后台线程组批并拷到显卡，与当前小批的计算重叠（组批约占学习时间的 12%）。
    timing["wait"] 累计主线程等组批的时间：明显大于 0 说明组批跟不上显卡。
    per_step：逐步的数组（动作、旧对数概率、优势等），按同样的下标切好随整批一起送；packed：附上打包注意力的偏移（model.packed_meta）；
    cand_attn：附上候选注意力头的分桶下标（model.cand_attn_meta，"ca_groups"），学习端的 _cand_attn 按桶算，不再整批铺到最宽。
    unified_cand：packed 时另附架构 1 的打包下标（model.unified_packed_meta 的 upk_*）。
    need_pk / need_upk（2026-12-03）：packed 时分别是否附 pk_* / upk_*（batch_needs 按读这一批的全部网络给）；None 时按原来的行为：
    pk_* 总附上、upk_* 跟 unified_cand。没人读的那份不算、不拷（B = 4096 时 pk_* ≈ 1.9 MB、≈ 1.7 ms CPU）。
    cand_attn_cross：cand_attn_meta 的 cross（False 时只按候选数分桶、不带 core_idx / core_mask）。
    显卡上（2026-10-28，决策记录 158）：先拷进锁页内存，在单独的拷贝流上异步拷，主线程用事件等它拷完，不占计算流、不让主机等显卡。
    workers > 1 时几个线程轮流组批（第 j 个小批归第 j % workers 个线程），主线程按原顺序取：去同步之后学习快了，单线程组批跟不上。
    分片时（shard_rank，2026-12-07 L1-d / L1-e）：host_cols（ddp.host_count_columns）给出时按整个小批的全局下标在组批线程里算好 batch_counts，
    作为 "_counts" 随批拷上去；gain_any（ddp.gain_any_steps）给出时 "_gain_mask" 为各进程分片有没有遗物交换选项记录的位掩码（Python 整数）。
    主线程在前向之前把这两项 pop 掉。per_step 里 HOST_ONLY_KEYS 的列（如 gain_any）只在主机上用，不切进批。"""
    starts = list(range(0, len(perm), size))
    workers = max(1, min(workers, len(starts)))
    qs = [queue.Queue(maxsize=2) for _ in range(workers)]
    cuda = device.type == "cuda"
    want_pk = packed and (True if need_pk is None else bool(need_pk))
    want_upk = packed and (bool(unified_cand) if need_upk is None else bool(need_upk))

    def to_dev(v: np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(v))
        return t.pin_memory().to(device, non_blocking=True) if cuda else t.to(device)

    cancelled = threading.Event()

    def enqueue(q, item):
        while not cancelled.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def work(w: int):
        q = qs[w]
        try:
            if cuda and shard_rank is not None:
                torch.cuda.set_device(device)
            stream = torch.cuda.Stream(device) if cuda else None
            for s in starts[w::workers]:
                if cancelled.is_set():
                    break
                idx = perm[s:s + size]
                extra = {}
                if shard_rank is not None:
                    from .ddp import gain_rank_mask, host_batch_counts, shard_indices
                    if per_step is not None and "_anchor_mask" in per_step:
                        extra["_anchor_n"] = np.array([per_step["_anchor_mask"][idx].sum()], np.float32)
                    if host_cols is not None:
                        extra["_counts"] = host_batch_counts(host_cols, idx)
                    if gain_any is not None:
                        extra["_gain_mask"] = gain_rank_mask(gain_any, idx, world_size)
                    idx = shard_indices(idx, shard_rank, world_size)
                    if len(idx) == 0:
                        enqueue(q, (idx, None, None))
                        continue
                bt = collate_ragged(data.select(idx), dense_candidates=not cand_attn)
                d = dict(bt.__dict__)
                if want_pk:     # 打包时 unified_cand 关的网络（旧架构学生、旧架构老师）读 pk_*
                    d.update(packed_meta(bt.core_idx, bt.core_mask))
                if want_upk:    # 架构 1（model.unified_cand）：候选也进打包序列，读 upk_*
                    d.update(unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step))
                if cand_attn:
                    d.update(cand_attn_meta(bt.core_idx, bt.core_mask, bt.cand_step, bt.cand_slot, bt.width, cross=cand_attn_cross))
                    del d["ca_dense_flat"], d["ca_dense_W"]
                if packed and cuda:
                    packed_learner_layout(d, cand_attn_cross)
                for k, v in (per_step or {}).items():
                    if k not in HOST_ONLY_KEYS:
                        d[k] = v[idx]
                d.update(extra)
                with torch.cuda.stream(stream) if cuda else contextlib.nullcontext():
                    out = {k: batch_to(k, v, to_dev) for k, v in d.items()}
                    ev = None
                    if cuda:
                        ev = torch.cuda.Event(); ev.record(stream)
                enqueue(q, (idx, out, ev))
        except Exception as e:      # 交给主线程抛出
            enqueue(q, e)
    threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in range(workers)]
    for thread in threads:
        thread.start()
    try:
        for j in range(len(starts)):
            t0 = time.time(); item = qs[j % workers].get()
            if timing is not None:
                timing["wait"] = timing.get("wait", 0.0) + time.time() - t0
            if isinstance(item, Exception):
                raise item
            idx, b, ev = item
            if ev is not None:      # 计算流等拷贝完成；张量是在拷贝流上分配的，记一下在计算流上用过，免得被缓存分配器提前回收
                cur = torch.cuda.current_stream(device); cur.wait_event(ev)
                for v in b.values():
                    for t in batch_tensors(v):
                        t.record_stream(cur)
            yield idx, b
    finally:
        cancelled.set()
        for thread in threads:
            thread.join()
