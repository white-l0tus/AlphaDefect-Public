import hashlib
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_async_prep import ROOT, SMOKE_ARGS, _log_lines, _smoke_env, needs_engine
from test_cand_attn import batch_of, varied_frame

from sts2rl import ddp
from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig, PolicyValueNet, batch_to, cand_attn_meta
from sts2rl.muon import Muon, select
from sts2rl.schedulefree import AdamScheduleFree
from sts2rl.train import guarded_step, save_checkpoint, skip_step


def digest(state):
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, dict):
            for k, v in sorted(x.items(), key=lambda kv: str(kv[0])):
                visit(k)
                visit(v)
        elif isinstance(x, (tuple, list)):
            for v in x:
                visit(v)
        elif isinstance(x, torch.Tensor):
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.detach().contiguous().numpy().tobytes())
        else:
            h.update(repr(x).encode() + b"\0")

    visit(state)
    return h.hexdigest()


class Learner:
    def __init__(self):
        torch.manual_seed(1234)
        self.net = PolicyValueNet(
            ModelConfig(
                d=64,
                layers=2,
                heads=4,
                ff_mult=4,
                cand_attn=True,
                cand_attn_cross=False,
                cand_edge_bias=True,
                cand_zero_sum=True,
                unified_cand=True,
                combat_aux=True,
                future_head=True,
            )
        ).train()
        self.mu = Muon(select(self.net), lr=0.0001, sf=True)
        self.fh = [p for n, p in self.net.named_parameters() if n.startswith("fh_")]
        self.main = [p for n, p in self.net.named_parameters() if not n.startswith("fh_")]
        self.ad = AdamScheduleFree(self.main, lr=0.0001)
        self.ad.muon = self.mu
        self.fa = torch.optim.Adam(self.fh, lr=0.0001, eps=1e-5)
        self.ema = {n: p.detach().clone() for n, p in self.net.named_parameters()}

    def state(self):
        return (
            self.net.state_dict(),
            self.mu.state_dict(),
            self.ad.state_dict(),
            self.fa.state_dict(),
            self.ema,
        )

    def backward(self, indices, step, distributed):
        b = batch_of([varied_frame(3 + i % 4, 100 * step + i) for i in indices], [i % 2 for i in indices])
        meta = cand_attn_meta(
            *(b[k].numpy() for k in ("core_idx", "core_mask", "cand_step", "cand_slot")),
            int(b["width"]),
            cross=False,
        )
        b["ca_groups"] = batch_to("ca_groups", meta["ca_groups"], torch.from_numpy)
        self.net.zero_grad(set_to_none=True)
        lg, v, _phi, ex = self.net.forward_all(b)
        policy = torch.distributions.Categorical(logits=lg)
        i = torch.tensor(indices)
        lp = policy.log_prob(i % 3)
        keep = (i % 3 != 0).float()
        w = (i % 5).float() / 4
        ratio = (lp + 1.5).exp()
        adv = (i - 15.0) / 10
        counts = torch.stack([w.sum(), keep.sum()])
        scale = dist.get_world_size() if distributed else 1
        if distributed:
            dist.all_reduce(counts)
        loss = -scale * (w * torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)).sum() / counts[0]
        loss += (((v - adv) ** 2).mean() - 0.01 * policy.entropy().mean()) * (scale * len(i) / 32)
        # Auxiliary labels occur only on the second shard. phi is globally unused.
        if int(i.max()) >= 16:
            mask = i >= 16
            loss += scale * ex["aux"][mask].square().sum() / 32
            rows = mask[b["cand_step"]]
            loss += scale * ex["fh"][rows].square().sum() / 1024
        loss.backward()
        kl = scale * ((ratio.detach() - 1 - lp.detach() - 1.5) * keep).sum() / counts[1]
        if distributed:
            dist.all_reduce(kl)
            kl.div_(scale)
        return kl.item()

    def advance(self, distributed, sync=None, zero_step=False):
        """sync：分布式路径（L1-c）——免调度 Adam 不按 bad.item() 跳过，非有限步改为梯度 0 的一步。
        zero_step：单卡对照照这个新语义补走那一步（跳过后把有梯度的参数的梯度清 0 再 step）。"""
        bad = guarded_step(self.net, self.ad, 0.5, [self.fh], distributed=distributed, sync=sync)
        skip_step(self.fa, bad, guarded_step.last_bad_host)
        if zero_step and bool(bad):
            for p in self.main:
                if p.grad is not None:
                    p.grad = torch.zeros_like(p)
            self.ad.step()
        if not bool(bad):
            for name, p in self.net.named_parameters():
                self.ema[name].lerp_(p.detach(), 0.01)
        return not bool(bad)


def worker(rank, path, ws):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=path)
    try:
        a = Learner()
        sync = ddp.FlatGradSync(a.net.parameters())
        ref = Learner() if rank == 0 else None
        for step in range(3):
            kl = a.backward(list(ddp.shard_indices(range(32), rank, ws)), step, True)
            if ref:
                klref = ref.backward(list(range(32)), step, False)
            if step == 1 and rank == ws - 1:
                next(p.grad for p in a.main if p.grad is not None).flatten()[0] = float("nan")
            sync.sync()
            if ref and step != 1:
                grad = 0.0
                for p, q in zip(a.net.parameters(), ref.net.parameters()):
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        grad = max(grad, (p.grad - q.grad).abs().max().item())
            if ref and step == 1:
                next(p.grad for p in ref.main if p.grad is not None).flatten()[0] = float("nan")
            ok = a.advance(True, sync)
            assert ok == (step != 1)
            h = digest(a.state())
            hashes = [None] * ws
            dist.all_gather_object(hashes, h)
            assert len(set(hashes)) == 1
            if ref:
                # 2026-12-07 L1-c：分布式的免调度 Adam 在非有限步走“梯度为 0 的一步”（不再整步跳过），单卡对照补同一步
                assert ref.advance(False, zero_step=True) == ok
                dy = max(
                    (p - q).detach().abs().max().item()
                    for p, q in zip(a.net.parameters(), ref.net.parameters())
                )
                assert dy < 5e-5 and (not ok or grad < 5e-5) and abs(kl - klref) < 1e-5
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3, 4])
def test_training_parity(tmp_path, ws):
    mp.spawn(worker, args=((tmp_path / "init").as_uri(), ws), nprocs=ws)


def save(path, learner):
    cfg = TrainConfig()
    cfg.model = learner.net.cfg
    save_checkpoint(
        path,
        learner.net,
        learner.ad,
        cfg,
        3,
        0.1,
        96,
        extra={
            "opt_sf": learner.ad.state_dict(),
            "muon": learner.mu.state_dict(),
            "fh_opt": learner.fa.state_dict(),
            "ema": learner.ema,
        },
    )


def load(path):
    learner = Learner()
    blob = torch.load(path, map_location="cpu", weights_only=False)
    learner.net.load_state_dict(blob["state"], strict=True)
    learner.ad.load_state_dict(blob["opt_sf"])
    learner.mu.load_state_dict(blob["muon"])
    learner.fa.load_state_dict(blob["fh_opt"])
    learner.ema = blob["ema"]
    return learner


def checkpoint_rank(rank, directory, expected, ws):
    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=(directory / "init").as_uri())
    try:
        learner = load(directory / "single.pt")
        assert digest(learner.state()) == expected
        if rank == 0:
            save(directory / "latest.pt", learner)
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3, 4])
def test_checkpoint_roundtrip(tmp_path, ws):
    learner = Learner()
    learner.backward(list(range(32)), 0, False)
    learner.advance(False)
    save(tmp_path / "single.pt", learner)
    expected = digest(learner.state())
    mp.spawn(checkpoint_rank, args=(tmp_path, expected, ws), nprocs=ws)
    assert digest(load(tmp_path / "latest.pt").state()) == expected
    blobs = [torch.load(tmp_path / name, weights_only=False) for name in ("single.pt", "latest.pt")]
    assert digest(blobs[0]) == digest(blobs[1])


@pytest.mark.integration
def test_shm_read_only_and_cleanup():
    import numpy as np

    from sts2rl.train import _shm_release, pack_fields

    data = np.arange(4096)
    meta, owner = pack_fields({"use": data}, None)
    try:
        view = ddp.read_fields(meta)["use"]
        assert not view.flags.writeable
        np.testing.assert_array_equal(view, data)
    finally:
        _shm_release(owner)
    assert not (Path("/dev/shm") / meta["shm"]).exists()


@pytest.mark.e2e
@needs_engine
def test_train_main_early_stop_and_resume(tmp_path):
    import json
    import subprocess
    import sys

    cfg = {
        "learner_device": "cpu,cpu",
        "learner_threads": 1,
        "optimizer": "muon",
        "sf_adam": True,
        "sf_muon": True,
        "ema_decay": 0.9,
        "co_heads": True,
        "target_kl": 1e-12,
        "model": {
            "d": 64,
            "layers": 1,
            "heads": 4,
            "future_head": True,
            "unified_cand": True,
            "cand_attn": True,
            "cand_attn_cross": False,
            "cand_edge_bias": True,
            "cand_zero_sum": True,
        },
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    run_dir = tmp_path / "run"
    args = [
        sys.executable,
        "-m",
        "sts2rl.train",
        "--config",
        str(config),
        *SMOKE_ARGS,
        "--run-dir",
        str(run_dir),
        "--epochs",
        "3",
        "--minibatch",
        "67",
    ]
    env = _smoke_env(tmp_path)
    total = 0
    for device, prep in [("cpu", "false"), ("cpu,cpu", "true"), ("cpu,cpu", "false"), ("cpu", "false")]:
        result = subprocess.run(
            [*args, "--learner-device", device, "--async-prep-proc", prep, "--total-steps", str(total + 1)],
            capture_output=True,
            check=False,
            text=True,
            env=env,
            timeout=180,
            cwd=ROOT / "python",
        )
        assert result.returncode == 0, (result.stdout + result.stderr)[-8000:]
        logs = _log_lines(run_dir)
        assert logs[-1]["total_steps"] > total
        assert logs[-1]["epochs"] == 1
        total = logs[-1]["total_steps"]
        assert torch.load(run_dir / "latest.pt", weights_only=False)["total_steps"] == total
    assert len(logs) == 4


@pytest.mark.e2e
@needs_engine
def test_sigterm_releases_shared_batch(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    run_dir = tmp_path / "run"
    args = [
        sys.executable,
        "-m",
        "sts2rl.train",
        *SMOKE_ARGS,
        "--run-dir",
        str(run_dir),
        "--learner-device",
        "cpu,cpu",
        "--learner-threads",
        "1",
        "--total-steps",
        "1000000",
        "--minibatch",
        "31",
        "--model-d",
        "64",
        "--model-heads",
        "4",
        "--model-layers",
        "1",
    ]
    shm = Path("/dev/shm")
    with (tmp_path / "train.log").open("w") as log:
        proc = subprocess.Popen(args, cwd=ROOT / "python", env=_smoke_env(tmp_path), stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 120
            while not list(shm.glob(f"sts2ddp_{proc.pid}_*_perm")):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=90) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=90)
    blob = torch.load(run_dir / "latest.pt", weights_only=False)
    assert blob["version"] == _log_lines(run_dir)[-1]["version"] >= 1
    assert not list(shm.glob(f"sts2ddp_{proc.pid}_*"))
    assert not list(shm.glob(f"sts2prep_{proc.pid}_*"))
    assert not (shm / f"sts2rl_{proc.pid}.pt").exists()


@pytest.mark.integration
@pytest.mark.parametrize(("ws", "tail"), [(w, t) for w in (2, 3, 4) for t in range(1, w)])
def test_fixed_ppo_batch_with_singleton_tail(tmp_path, monkeypatch, ws, tail):
    """Replay the actual learner with unequal shard sizes, masks and a one-row tail."""
    import json
    import signal

    import numpy as np
    from test_async_prep import ListSource, _common

    from sts2rl import train
    from sts2rl.features import Ragged

    collect = train.collect_and_prep
    n = 33 + tail

    def replay(st, src, version, cfg, **kwargs):
        rng = np.random.default_rng(49)
        modes = np.full(n, train.MODE_COMBAT)
        item = {
            "mode": train.MODE_COMBAT,
            "slot": None,
            "stuck": 0,
            "win": True,
            "ragged": Ragged.from_obs([varied_frame(2 + i % 5, i) for i in range(n)], modes),
            "macro": np.zeros(n, bool),
            "hp_delta": -0.2,
        }
        _common(rng, item, n, version, cfg.model.fh_dims)
        item["vers"].fill(version)
        item["forced"].fill(False)
        item.pop("det", None)
        item["fh_m"][:] = np.arange(n) % 3 != 0
        item.pop("phi_label", None)
        return collect(st, ListSource([("traj", 0, item)]), version, cfg, **kwargs)

    monkeypatch.setattr(train, "collect_and_prep", replay)
    monkeypatch.setattr(train, "start_sampler", lambda *args: None)
    config = {
        "actors": 0,
        "eval_runs": 0,
        "learner_threads": 1,
        "batch_steps": n,
        "total_steps": n,
        "minibatch": 33,
        "grad_accum": 2,
        "epochs": 3,
        "target_kl": 0.01,
        "sf_adam": True,
        "sf_muon": True,
        "optimizer": "muon",
        "muon_lr": 1e-4,
        "lr": 1e-4,
        "fh_coef": 0.2,
        "fh_lr": 1e-4,
        "co_heads": True,
        "model": {
            "d": 64,
            "heads": 4,
            "layers": 1,
            "unified_cand": True,
            "cand_attn": True,
            "cand_attn_cross": False,
            "cand_edge_bias": True,
            "cand_zero_sum": True,
            "combat_aux": True,
            "future_head": True,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    blobs = []
    logs = []
    handler = signal.getsignal(signal.SIGTERM)
    rng_state = np.random.get_state()
    try:
        for device in ["cpu", ",".join(["cpu"] * ws)]:
            run_dir = tmp_path / device
            np.random.seed(9876)
            train.main(["--config", str(path), "--learner-device", device, "--run-dir", str(run_dir)])
            logs.append(_log_lines(run_dir)[-1])
            assert logs[-1]["nan_skipped"] == 0 and logs[-1]["epochs"] == 1
            blobs.append(torch.load(run_dir / "latest.pt", weights_only=False))
    finally:
        signal.signal(signal.SIGTERM, handler)
        np.random.set_state(rng_state)
    for metric in ("approx_kl", "co_hp_loss", "co_pot_loss", "co_pot_n", "fh_loss", "aux_win_loss"):
        assert abs(logs[0][metric] - logs[1][metric]) <= 1e-4
    assert blobs[0]["total_steps"] == blobs[1]["total_steps"] == n
    torch.testing.assert_close(blobs[0]["fh_sd"], blobs[1]["fh_sd"], rtol=0, atol=0)
    for key in blobs[0]["state"]:
        if ws > 2 and key == "fh_res.2.bias":
            # All rows here are combat decisions. This common offset cancels in
            # zero-sum logits. Adam's 1e-8 epsilon magnifies FP32 cancellation
            # noise, so also check the pre-Adam gradient of this scalar.
            for blob in blobs:
                group, = blob["fh_opt"]["param_groups"]
                names = [name for name in blob["state"] if name.startswith(("fh_pred.", "fh_res."))]
                param = group["params"][names.index(key)]
                grad = blob["fh_opt"]["state"][param]["exp_avg"] / (1 - group["betas"][0])
                torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=1e-8)
            torch.testing.assert_close(blobs[0]["state"][key], blobs[1]["state"][key], rtol=0, atol=1e-4)
            continue
        torch.testing.assert_close(blobs[0]["state"][key], blobs[1]["state"][key], rtol=0, atol=5e-5)


def sync_cases(rank, path, ws, pipes):
    from sts2rl.train import future_label_stats

    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=path)
    try:
        params = [torch.nn.Parameter(torch.zeros(3)) for _ in range(2)]
        sync = ddp.FlatGradSync(params, grad_dtype=torch.bfloat16)
        assert sync.flat.dtype == torch.bfloat16 and sync.flags.dtype == torch.int32
        for missing in ((), (1,), tuple(range(ws))):
            for i, p in enumerate(params):
                p.grad = None if rank in missing and i == 1 else torch.full_like(p, rank + 1)
            original = [p.grad for p in params]
            sync.sync()
            for i, (p, grad) in enumerate(zip(params, original)):
                if grad is not None:
                    assert grad is p.grad
                if i == 1 and len(missing) == ws:
                    assert p.grad is None
                else:
                    expected = sum(r + 1 for r in range(ws) if i != 1 or r not in missing) / ws
                    expected = torch.tensor(expected, dtype=torch.bfloat16).item()
                    torch.testing.assert_close(p.grad, torch.full_like(p, expected))

        if rank:
            pipe = pipes[rank - 1][1]
        else:
            pipe = ddp.PeerPipes()
            pipe.connections = [parent for parent, _ in pipes]
        check_collectives(rank, ws, pipe)

        values = torch.arange(48).reshape(24, 2).float() + 1e7
        for mask in (torch.ones(24), (torch.arange(24) > 11).float(), torch.zeros(24)):
            shard = slice(*ddp.shard_bounds(24, rank, ws))
            count, sd = future_label_stats(values[shard], mask[shard], True)
            assert count == mask.sum()
            ref = values[mask.bool()].double()
            expected = ref.std(0, unbiased=False).float() if len(ref) else torch.full((2,), 1e-3)
            torch.testing.assert_close(sd, expected)
            _, local = future_label_stats(values, mask, False)
            torch.testing.assert_close(local, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3, 4])
def test_grad_storage_and_label_stats(tmp_path, ws):
    pipes = [mp.get_context("spawn").Pipe() for _ in range(ws - 1)]
    try:
        mp.spawn(sync_cases, args=((tmp_path / "init").as_uri(), ws, pipes), nprocs=ws)
    finally:
        for parent, child in pipes:
            parent.close()
            child.close()


@pytest.mark.unit
@pytest.mark.parametrize("ws", [2, 3, 4])
def test_device_config(ws):
    cpus = ",".join(["cpu"] * ws)
    cuda = "cuda:" + ",".join(map(str, range(ws)))
    assert ddp.learner_devices(cpus) == [torch.device("cpu")] * ws
    assert ddp.learner_devices(cuda) == [torch.device("cuda", i) for i in range(ws)]
    with pytest.raises(ValueError):
        ddp.learner_devices(cuda + ",0")
    with pytest.raises(ValueError):
        ddp.learner_devices(cpus + ",0")


@pytest.mark.unit
def test_env_backend_alias(tmp_path):
    import json

    cfg = TrainConfig(engine="rust")
    assert cfg.engine == cfg.to_dict()["env_backend"] == "rust"
    assert "engine" not in cfg.to_dict()
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"engine": "rust"}))
    assert TrainConfig.from_args(["--config", str(path)]).env_backend == "rust"
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--config", str(path), "--env-backend", "csharp"])


def check_collectives(rank, ws, pipe):
    import numpy as np

    n = 2 * ws + 1
    perm = np.arange(n)[::-1].copy()
    local = ddp.shard_indices(perm, rank, ws)
    steps = {key: np.arange(n) for key in ("co_hp", "co_vid", "co_y")}
    steps["co_m"] = np.arange(n) % 3 != 0
    g, labels = ddp.co_inputs(torch.tensor(local[:, None]), steps, perm, rank)
    if rank == 0:
        selected = perm[steps["co_m"][perm]]
        assert g[:, 0].tolist() == selected.tolist()
        assert labels["co_vid"].tolist() == selected.tolist()
    for size in range(1, ws + 2):
        rows = torch.arange(size)
        part = ddp.shard_indices(rows, rank, ws)
        from sts2env.protocol import DecisionKind
        def fields(ids):
            return dict(ppo_w=ids.float() / 2, ppo_klw=ids % 2, macro=ids % 3 == 0,
                        decision=torch.full_like(ids, int(DecisionKind.MAP)), aux_m=ids > 1)
        counts = ddp.batch_counts(fields(part) if len(part) else None, torch.device("cpu"))
        expected = (rows.sum() / 2, (rows % 2).sum(), (rows % 3 == 0).sum(), size, (rows > 1).sum(), size, size)     # 마지막은 vw(ppo_vw 없으면 행 수)
        assert tuple(t.item() for t in counts) == expected

    learner = Learner()
    with torch.no_grad():
        next(learner.net.parameters()).add_(rank)
        next(learner.net.phi_mlp.parameters()).add_(rank)
    learner.ad.param_groups[0]["lr"] += rank
    for full, phi in [(False, True), (True, False)]:
        ddp.side_updates(pipe, rank, learner.net, learner.ad, learner.mu, "cpu", full, phi)
        hashes = [None] * ws
        state = learner.state() if full else learner.net.phi_mlp.state_dict()
        dist.all_gather_object(hashes, digest(state))
        assert len(set(hashes)) == 1
    ddp.check_layout(learner.net, [])
    with pytest.raises(ValueError):
        ddp.check_layout(learner.net, [learner.fh] if rank == ws - 1 else [])


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["peer", "prep"])
def test_launch_failure_preserves_checkpoint(tmp_path, monkeypatch, failure):
    import multiprocessing
    import os
    import signal
    import time
    from sts2rl import train

    args = ["--run-dir", str(tmp_path), "--actors", "0", "--learner-threads", "1",
            "--model-d", "64", "--model-heads", "4", "--model-layers", "1"]
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(train, "start_sampler", lambda *args: None)
    checkpoint = tmp_path / "latest.pt"
    try:
        train.main([*args, "--total-steps", "0"])
        before = hashlib.sha256(checkpoint.read_bytes()).digest()

        def fail(*args, **kwargs):
            if failure == "prep":
                raise RuntimeError("prep failure")
            peer, = (p for p in multiprocessing.active_children() if p.name == "learner-rank-2")
            peer.kill()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                time.sleep(0.05)
            pytest.fail("peer death did not interrupt the learner")

        monkeypatch.setattr(train, "collect_and_prep", fail)
        with pytest.raises(RuntimeError, match="learner rank 2|prep failure"):
            train.main([*args, "--learner-device", "cpu,cpu,cpu", "--total-steps", "1"])
        assert not any(p.name.startswith("learner-rank-") for p in multiprocessing.active_children())
        assert hashlib.sha256(checkpoint.read_bytes()).digest() == before
        assert not list(Path("/dev/shm").glob(f"sts2ddp_{os.getpid()}_*"))
    finally:
        signal.signal(signal.SIGTERM, previous)
