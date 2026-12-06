"""Single-host, multi-rank learner communication. Actors never join this group."""

import contextlib
import io
import mmap
import multiprocessing as mp
import os
import signal
import tempfile
import threading
from multiprocessing.connection import wait
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from sts2env.protocol import DecisionKind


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

    @torch.no_grad()
    def sync(self):
        active_slots, local_grads, unused_slots = [], [], []
        for slot, p in zip(self.slots, self.params):
            if p.grad is None:
                unused_slots.append(slot)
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
        if unused_slots:
            for p, slot, count in zip(self.params, self.slots, self.flags.tolist()):
                if p.grad is None and count:
                    p.grad = torch.empty_like(p)
                    p.grad.copy_(slot)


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
    from .train import _shm_restore

    buf = None
    if meta["shm"] is not None:
        with open(Path("/dev/shm") / meta["shm"], "rb") as f:
            if os.fstat(f.fileno()).st_size != meta["size"]:
                raise ValueError("shared batch size changed")
            buf = mmap.mmap(f.fileno(), meta["size"], access=mmap.ACCESS_READ)
    views = {}
    return {k: _shm_restore(v, buf, meta["offs"], views) for k, v in meta["fields"].items()}


def share_batch(batch):
    from .train import pack_fields

    keys = ("data", "per_step", "use")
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

    def anchor(self, scope):
        if scope == "macro":
            return self.macro
        if scope == "combat":
            return self.rows - self.macro
        return self.rows


def batch_counts(b, device):
    if b is None:
        counts = torch.zeros(len(BatchCounts._fields), device=device)
        dist.all_reduce(counts)
        return BatchCounts(*counts.unbind())
    weight = b["ppo_w"]
    counts = torch.stack(
        (
            weight.sum(),
            b["ppo_klw"].sum(),
            b["macro"].sum(),
            (b["decision"] == int(DecisionKind.MAP)).sum(),
            b["aux_m"].sum() if "aux_m" in b else weight.new_zeros(()),
            weight.new_tensor(len(weight)),
        )
    )
    dist.all_reduce(counts)
    return BatchCounts(*counts.unbind())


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
