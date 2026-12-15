"""Single-host, multi-rank learner communication. Actors never join this group."""

import contextlib
import io
import mmap
import multiprocessing as mp
import os
import signal
import tempfile
import threading
from collections import namedtuple
from multiprocessing.connection import wait
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from sts2env.protocol import DecisionKind

from .shm_batch import _shm_restore, pack_fields


class FlatGradSync:
    def __init__(self, params, grad_dtype=None):
        self.params = [p for p in params if p.requires_grad]
        device = self.params[0].device
        sizes = [p.numel() for p in self.params]
        if grad_dtype is None:
            grad_dtype = (torch.bfloat16 if device.type == "cuda" and dist.get_backend() == "nccl"
                          and torch.cuda.is_bf16_supported() else torch.float32)
        self.flat = torch.empty(sum(sizes), device=device, dtype=grad_dtype)
        self.flags = torch.empty(len(sizes), device=device, dtype=torch.int32)
        self.slots = [slot.view_as(p) for slot, p in zip(self.flat.split(sizes), self.params)]
        self.n_tolist = 0       # flags.tolist()（等显卡）发动的次数：L1-d 之后应接近 0（ppo_profile 记录用）
        self._scratch = None    # neutralize 用的缓冲（梯度精度与 flat 不同时才另建）

    @torch.no_grad()
    def sync(self, host_counts=None):
        """host_counts（L1-d，2026-12-07）：{参数: 这一步有梯度的进程数}，由主机按输入数据算好（如 gain_gate：分片里有没有遗物交换选项记录）。
        本进程梯度为 None 的参数全部在 host_counts 里时不再 flags.tolist()（等显卡），按主机的数决定要不要接收别的进程的梯度，结果相同；
        有一个不在里面的就照原来读 flags（保证正确）。两次 all_reduce 总是都做（各进程对称）。"""
        active_slots, local_grads, unused_slots, unused = [], [], [], []
        for slot, p in zip(self.slots, self.params):
            if p.grad is None:
                unused_slots.append(slot)
                unused.append((p, slot))
            else:
                active_slots.append(slot)
                local_grads.append(p.grad)
        if unused_slots:
            self.flags.copy_(torch.tensor([p.grad is not None for p in self.params]), non_blocking=True)
            torch._foreach_zero_(unused_slots)
        else:
            self.flags.fill_(1)
        if active_slots:
            torch._foreach_copy_(active_slots, local_grads)
        dist.all_reduce(self.flat, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.flags, op=dist.ReduceOp.SUM)
        self.flat.mul_(1 / dist.get_world_size())
        if active_slots:
            torch._foreach_copy_(local_grads, active_slots)
        if unused:
            if host_counts is not None and all(p in host_counts for p, _ in unused):
                for p, slot in unused:
                    if host_counts[p] > 0:
                        p.grad = torch.empty_like(p)
                        p.grad.copy_(slot)
                return
            self.n_tolist += 1
            for p, slot, count in zip(self.params, self.slots, self.flags.tolist()):
                if p.grad is None and count:
                    p.grad = torch.empty_like(p)
                    p.grad.copy_(slot)

    @torch.no_grad()
    def neutralize(self, grads, bad):
        """L1-c（2026-12-07）：免调度 Adam 不再按 bad.item() 跳过整步，改为 bad > 0 时把它的梯度置 0 再照常走一步（主机不等显卡）。
        grads 为这一步要交给免调度 Adam 的梯度（已裁剪）：拷进一张平铺缓冲，masked_fill_ 置 0（NaN 也能清掉，乘 0 不行），再拷回。
        bad 为 0 时拷出拷回不改任何一位。缓冲优先借 flat（sync 之后已用完，精度相同时），否则另建一张同精度的。"""
        if not grads:
            return
        dtype, device = grads[0].dtype, grads[0].device
        if any(g.dtype != dtype or g.device != device for g in grads):
            for g in grads:
                g.masked_fill_(bad > 0, 0.0)
            return
        sizes = [g.numel() for g in grads]
        total = sum(sizes)
        if self.flat.dtype == dtype and self.flat.device == device and self.flat.numel() >= total:
            buf = self.flat[:total]
        else:
            if self._scratch is None or self._scratch.dtype != dtype or self._scratch.numel() < total:
                self._scratch = torch.empty(total, dtype=dtype, device=device)
            buf = self._scratch[:total]
        views = [v.view_as(g) for v, g in zip(buf.split(sizes), grads)]
        torch._foreach_copy_(views, grads)
        buf.masked_fill_(bad > 0, 0.0)
        torch._foreach_copy_(grads, views)


def learner_devices(spec):
    parts = spec.split(",")
    if 2 <= len(parts) <= 8:
        if all(part == "cpu" for part in parts):
            return [torch.device("cpu")] * len(parts)
        if parts[0].startswith("cuda:"):
            indices = [parts[0][5:], *parts[1:]]
            if all(i.isascii() and i.isdecimal() for i in indices):
                devices = [torch.device("cuda", int(i)) for i in indices]
                if len(set(devices)) != len(devices):
                    raise ValueError("learner GPUs must be distinct")
                return devices
    raise ValueError(f"expected 2–8 CUDA indices or CPUs, got {spec}")


class PeerPipes:
    def __init__(self):
        self.connections = []
        self.stopping = threading.Event()

    def send(self, message):
        if message is None:
            self.stopping.set()
        for pipe in self.connections:
            pipe.send(message)

    def send_bytes(self, data):
        for pipe in self.connections:
            pipe.send_bytes(data)

    def close(self):
        self.stopping.set()
        for pipe in self.connections:
            pipe.close()


def _run(cfg, rank, devices, rendezvous, pipe):
    from .train import main

    dev = devices[rank]
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    backend = "gloo" if dev.type == "cpu" else cfg.ddp_backend
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=len(devices))
    try:
        with contextlib.ExitStack() as stack:
            if rank:
                stack.enter_context(contextlib.redirect_stdout(stack.enter_context(open(os.devnull, "w"))))
            main(cfg=cfg, device=dev, rank=rank, pipe=pipe)
    finally:
        pipe.close()
        dist.destroy_process_group()


def launch(cfg):
    devices = learner_devices(cfg.learner_device)
    ctx = mp.get_context("spawn")
    parents = PeerPipes()
    peers = []

    failed_rank = None

    def watch_peers():
        nonlocal failed_rank
        sentinels = {peer.sentinel: rank for rank, peer in enumerate(peers, 1)}
        while not parents.stopping.is_set():
            ready = wait(sentinels, timeout=0.1)
            if ready:
                if not parents.stopping.is_set():
                    failed_rank = sentinels[ready[0]]
                    os.kill(os.getpid(), signal.SIGUSR1)
                return

    def peer_failed(*_):
        raise RuntimeError(f"learner rank {failed_rank} exited unexpectedly")

    def terminate(*_):
        raise SystemExit(0)

    watcher = None
    with tempfile.TemporaryDirectory() as tmp:
        url = (Path(tmp) / "rendezvous").as_uri()
        previous_failure = signal.signal(signal.SIGUSR1, peer_failed)
        previous_term = signal.signal(signal.SIGTERM, terminate)
        try:
            for rank in range(1, len(devices)):
                parent, child = ctx.Pipe()
                parents.connections.append(parent)
                peer = ctx.Process(name=f"learner-rank-{rank}", target=_run, args=(cfg, rank, devices, url, child))
                try:
                    peer.start()
                    peers.append(peer)
                finally:
                    child.close()
            watcher = threading.Thread(target=watch_peers, daemon=True)
            watcher.start()
            _run(cfg, 0, devices, url, parents)
        finally:
            parents.stopping.set()
            if watcher is not None:
                watcher.join()
            signal.signal(signal.SIGUSR1, previous_failure)
            parents.close()
            for peer in peers:
                peer.join(5)
                if peer.is_alive():
                    peer.terminate()
                    peer.join(5)
                if peer.is_alive():
                    peer.kill()
                    peer.join()
            signal.signal(signal.SIGTERM, previous_term)
        for rank, peer in enumerate(peers, 1):
            if peer.exitcode:
                raise RuntimeError(f"learner rank {rank} exited with status {peer.exitcode}")


def shard_bounds(n, rank, world_size):
    base, extra = divmod(n, world_size)
    start = rank * base + min(rank, extra)
    return start, start + base + (rank < extra)


def shard_indices(indices, rank, world_size):
    return indices[slice(*shard_bounds(len(indices), rank, world_size))]


def total(t):
    out = t.detach().clone()
    dist.all_reduce(out)
    return out


@torch.no_grad()
def broadcast_module(module):
    for tensor in (*module.parameters(), *module.buffers()):
        dist.broadcast(tensor.detach(), src=0)


def read_fields(meta):
    buf = None
    if meta["shm"] is not None:
        with open(Path("/dev/shm") / meta["shm"], "rb") as f:
            if os.fstat(f.fileno()).st_size != meta["size"]:
                raise ValueError("shared batch size changed")
            buf = mmap.mmap(f.fileno(), meta["size"], access=mmap.ACCESS_READ)
    views = {}
    return {k: _shm_restore(v, buf, meta["offs"], views) for k, v in meta["fields"].items()}


def share_batch(batch):
    keys = ("data", "per_step", "use")
    if isinstance(getattr(batch, "new_surv", None), dict):
        keys += ("new_surv",)
    if hasattr(batch, "_manifest"):
        return batch._manifest
    meta, batch._shm = pack_fields(
        {k: getattr(batch, k) for k in keys}, f"sts2ddp_{os.getpid()}_{batch.version_ref}_data"
    )
    return meta


def side_updates(pipe, rank, net, opt, muon, device, full=False, phi=False, surv=False):
    """Only non-PPO writes require copying optimizer state. Detached phi/surv have their own Adam."""
    if rank == 0:
        pipe.send((full, phi, surv))
    else:
        full, phi, surv = pipe.recv()
    if full:
        if rank == 0:
            buf = io.BytesIO()
            torch.save((opt.state_dict(), muon.state_dict() if muon else None), buf)
            pipe.send_bytes(buf.getbuffer())
        else:
            main, momentum = torch.load(
                io.BytesIO(pipe.recv_bytes()), map_location=device, weights_only=False
            )
            opt.load_state_dict(main)
            if muon:
                muon.load_state_dict(momentum)
    if full or phi:
        for p in (net if full else net.phi_mlp).parameters():
            dist.broadcast(p.detach(), 0)
    if surv and not full:
        for p in net.surv_head.parameters():
            dist.broadcast(p.detach(), 0)
        if hasattr(net, "surv_head_m"):
            for p in net.surv_head_m.parameters():
                dist.broadcast(p.detach(), 0)
    if net.cfg.value_hl:
        dist.broadcast(net.hl_beta, 0)


def co_inputs(g, per_step, global_idx, rank):
    """Collect only labelled embeddings in original minibatch order on rank zero."""
    shards = [shard_indices(global_idx, r, dist.get_world_size()) for r in range(dist.get_world_size())]
    masks = [per_step["co_m"][idx].astype(bool) for idx in shards]
    if rank:
        if masks[rank].any():
            dist.send(g.detach().float()[masks[rank]].contiguous(), dst=0)
        return None, None
    g = g.detach().float()
    pieces = [g[masks[0]]]
    for peer_rank, mask in enumerate(masks[1:], 1):
        if mask.any():
            peer = g.new_empty((int(mask.sum()), g.shape[-1]))
            dist.recv(peer, src=peer_rank)
            pieces.append(peer)
    embeddings = torch.cat(pieces)
    selected = np.concatenate([idx[mask] for idx, mask in zip(shards, masks)])
    labels = {
        key: torch.as_tensor(per_step[key][selected], device=g.device)
        for key in ("co_m", "co_hp", "co_vid", "co_y")
    }
    return embeddings, labels


class BatchCounts(NamedTuple):
    weight: torch.Tensor
    keep: torch.Tensor
    macro: torch.Tensor
    map_rows: torch.Tensor
    aux: torch.Tensor
    rows: torch.Tensor
    vw: torch.Tensor        # 제안 5 K 암(ipw_all): 이 미니배치 전역 ppo_vw(역확률 가중) 합. 꺼져 있으면 행 수와 같다(가중 1)

    def anchor(self, scope):
        if scope == "macro":
            return self.macro
        if scope == "combat":
            return self.rows - self.macro
        return self.rows


class V5BatchCounts(namedtuple("V5BatchCounts", (*BatchCounts._fields, "risk", "room"))):
    """기존 7열 경로는 유지하고 v5 학습에서만 두 레이블 수를 함께 전송한다."""
    __slots__ = ()
    anchor = BatchCounts.anchor


class HpDistBatchCounts(namedtuple("HpDistBatchCounts", (*V5BatchCounts._fields, "hp_dist"))):
    """combat_hp_dist 학습에서만 쓴다. V5 열 뒤에 종료 HP 라벨이 있는 행 수를 붙인다."""
    __slots__ = ()
    anchor = BatchCounts.anchor


def batch_counts(b, device, *, v5=False, hp_dist=False):
    layout = HpDistBatchCounts if hp_dist else V5BatchCounts if v5 else BatchCounts
    if b is None:
        counts = torch.zeros(len(layout._fields), device=device)
        dist.all_reduce(counts)
        return layout(*counts.unbind())
    weight = b["ppo_w"]
    extra = tuple((b[k][:, 0] > 0).sum() if k in b else weight.new_zeros(())
                  for k in ("risk_y", "room_y")) if v5 or hp_dist else ()
    if hp_dist:
        extra += ((b["hp_end_y"] >= 0).sum(),)
    counts = torch.stack(
        (
            weight.sum(),
            b["ppo_klw"].sum(),
            b["macro"].sum(),
            (b["decision"] == int(DecisionKind.MAP)).sum(),
            b["aux_m"].sum() if "aux_m" in b else weight.new_zeros(()),
            # L1-b：new_tensor(Python 数) 要从主机拷一次（等显卡），torch.full 只发一个填充内核，值相同
            torch.full((), float(len(weight)), dtype=weight.dtype, device=weight.device),
            b["ppo_vw"].sum() if "ppo_vw" in b else torch.full((), float(len(weight)), dtype=weight.dtype, device=weight.device),
            *extra,
        )
    )
    dist.all_reduce(counts)
    return layout(*counts.unbind())


def host_count_columns(data, per_step):
    """L1-e（2026-12-07）：batch_counts 的前五项（ppo_w、ppo_klw、局外、地图、aux_m 之和）加 vw（ppo_vw 之和，K 암，缺省全 1）按步的 [N, 6] 列，主机上按小批的全局下标求和，
    省掉小批开头的一次 all_reduce。只在这几列都是整数值时用（0/1 权重：macro_pi_coef = 1.0 等）：整数之和（小于 2^24）在 fp32 里
    与原来按分片求和再 all_reduce 的结果逐位相同；有非整数值（求和次序会影响舍入）时返回 None，照原来在显卡上算。"""
    from .features import _pad_header, macro_rows

    header = _pad_header(data.header)
    n = len(header)
    cols = [per_step["ppo_w"], per_step["ppo_klw"], macro_rows(header, data.modes()),
            header[:, 1] == int(DecisionKind.MAP), per_step["aux_m"] if "aux_m" in per_step else np.zeros(n, np.float32),
            per_step["ppo_vw"] if "ppo_vw" in per_step else np.ones(n, np.float32)]
    if "risk_y" in per_step or "room_y" in per_step or "hp_end_y" in per_step:
        cols.extend(per_step[k][:, 0] > 0 if k in per_step else np.zeros(n, bool)
                    for k in ("risk_y", "room_y"))
    if "hp_end_y" in per_step:
        cols.append(per_step["hp_end_y"] >= 0)
    out = np.empty((n, len(cols)), np.float64)
    for j, c in enumerate(cols):
        c = np.asarray(c)
        if len(c) != n:
            return None
        out[:, j] = c
    if not np.array_equal(out, np.rint(out)) or n and float(np.abs(out).max(initial=0.0)) * n >= 2 ** 24:
        return None
    return out


def host_batch_counts(cols, global_idx):
    """host_count_columns 的列按这一小批的全局下标求和，加上行数：[6] float32（numpy），顺序同 BatchCounts。"""
    out = np.empty(cols.shape[1] + 1, np.float32)
    sums = cols[global_idx].sum(0)
    out[:5] = sums[:5]
    out[5] = len(global_idx)
    out[6:] = sums[5:]
    return out


def gain_any_steps(data):
    """L1-d（2026-12-07）：每步有没有遗物交换选项记录（类型 OPTION、特征 15 > 0；即 collate_ragged 的 gain_tok）。[N] bool，没有记录的步为 False。
    model 只在 gain_tok 非空时用到 gain_gate，所以一个分片有没有它的梯度就是这一列在分片上的 any()。"""
    from sts2env.protocol import TokenKind

    n = len(data.tok_off) - 1
    hit = np.flatnonzero((data.tok_ints[:, 0] == TokenKind.OPTION) & (data.tok_feats[:, 15] > 0))
    out = np.zeros(n, bool)
    if len(hit):
        out[np.searchsorted(data.tok_off, hit, side="right") - 1] = True
    return out


def gain_rank_mask(gain_any, global_idx, world_size):
    """这一小批里各进程分片有没有遗物交换选项记录：第 r 位为进程 r。"""
    mask = 0
    for r in range(world_size):
        if gain_any[shard_indices(global_idx, r, world_size)].any():
            mask |= 1 << r
    return mask


def check_layout(net, own_clip):
    groups = {id(p): i for i, group in enumerate(own_clip or [], 1) for p in group}
    layout = [
        (name, tuple(p.shape), str(p.dtype), p.requires_grad, groups.get(id(p), 0))
        for name, p in net.named_parameters()
    ]
    layouts = [None] * dist.get_world_size()
    dist.all_gather_object(layouts, layout)
    if any(layout != layouts[0] for layout in layouts[1:]):
        raise ValueError("learners have different parameter or clipping layouts")
