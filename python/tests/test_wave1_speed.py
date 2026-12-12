"""Fable 5.2 训练提速报告（2026-12-07）Wave 1 + L3-a + 附录 D.1 的测试（CPU，不需要引擎、不需要显卡）。

  python -m pytest -q python/tests/test_wave1_speed.py

  - L1-a：hl_target 传主机常数与原来现读 edges 逐位相同
  - L1-c：FlatGradSync.neutralize 正常步逐位不变、非有限步（含 NaN）全部清 0；guarded_step 分布式免调度 Adam 不再 .item()
  - L1-d：gain_any_steps 与 collate_ragged 的 gain_tok 一致；sync(host_counts) 与读 flags 的结果逐位相同、不发动 tolist
  - L1-e：minibatches 在组批线程里算的 _counts 与 ddp.batch_counts（显卡求和 + all_reduce）逐位相同
  - L1 + L3-a 前后：DDP（gloo）与单进程，新路径（host_counts、neutralize、Muon 合并）与旧路径（读 flags、bad.item()、逐组）正常步状态逐位相同
  （L3-a 本身见 test_muon_merge.py）
  - 附录 D.1：opt.no_step_params 里的参数在主优化器（免调度 Adam）这一步不动、状态不前进
  - L2-b：_Releaser 在后台线程里放掉最后的引用
"""
from __future__ import annotations

import copy
import gc
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env.protocol import DecisionKind, TokenKind  # noqa: E402
from sts2rl import ddp  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
from sts2rl.train import _Releaser, guarded_step, hl_consts, hl_target, minibatches, skip_step  # noqa: E402
from test_cand_attn import mixed_obs, varied_frame  # noqa: E402
from test_ddp import Learner, digest  # noqa: E402


def bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.dtype == torch.bool else a, b)


# ---------------------------------------------------------------- L1-a

@pytest.mark.unit
def test_hl_target_host_consts_bitwise():
    torch.manual_seed(0)
    for lo, hi, n in ((-1.0, 1.0, 51), (-0.3, 1.7, 101), (0.0, 1.0, 64)):
        edges = torch.linspace(lo, hi, n + 1)
        r = torch.cat([torch.randn(4096) * (hi - lo), torch.tensor([lo - 5, hi + 5, lo, hi])])
        for sigma in (0.75, 0.5, 2.0):
            a = hl_target(r, edges, sigma)
            b = hl_target(r, edges, sigma, hl_consts(edges))
            assert torch.equal(a, b) and float((a - b).abs().max()) == 0.0


# ---------------------------------------------------------------- L1-c

@pytest.mark.unit
def test_neutralize_bitwise_and_nan_safe():
    params = [nn.Parameter(torch.zeros(s)) for s in ((7, 3), (11,), (2, 2, 5))]
    for dtype in (torch.float32, torch.bfloat16):      # flat 同精度借 flat，不同精度另建缓冲
        sync = ddp.FlatGradSync(params, grad_dtype=dtype)
        g = torch.Generator().manual_seed(1)
        for p in params:
            p.grad = torch.randn(p.shape, generator=g)
        before = [p.grad.clone() for p in params]
        ptrs = [p.grad.data_ptr() for p in params]
        sync.neutralize([p.grad for p in params], torch.zeros(()))
        assert all(bits(p.grad, b) for p, b in zip(params, before))
        assert [p.grad.data_ptr() for p in params] == ptrs       # 原地：免调度 Adam 拿到的就是这些张量
        params[0].grad[1, 2] = float("nan"); params[1].grad[3] = float("inf"); params[2].grad[0, 1, 4] = float("-inf")
        sync.neutralize([p.grad for p in params], torch.ones(()))
        assert all(torch.equal(p.grad, torch.zeros_like(p)) for p in params)


def _sf_pair(seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 3))
    return net, AdamScheduleFree(net.parameters(), lr=0.01)


@pytest.mark.integration
def test_guarded_step_distributed_schedulefree_no_item(monkeypatch, tmp_path):
    """分布式 + 免调度 Adam + sync：不调 bad.item()；正常步与原来逐位相同，非有限步走“梯度为 0 的一步”。用单进程 gloo 组。"""
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=(tmp_path / "init").as_uri())
    try:
        net_a, opt_a = _sf_pair(); net_b, opt_b = _sf_pair()
        sync = ddp.FlatGradSync(net_a.parameters(), grad_dtype=torch.float32)
        calls = []
        real_item = torch.Tensor.item

        def spy(t):
            calls.append(1)
            return real_item(t)

        for step in range(4):
            g = torch.Generator().manual_seed(100 + step)
            grads = [torch.randn(p.shape, generator=g) for p in net_a.parameters()]
            if step == 2:
                grads[0][0, 0] = float("nan")
            for net in (net_a, net_b):
                for p, gr in zip(net.parameters(), grads):
                    p.grad = gr.clone()
            monkeypatch.setattr(torch.Tensor, "item", spy)
            bad_a = guarded_step(net_a, opt_a, 0.5, distributed=True, sync=sync)
            monkeypatch.setattr(torch.Tensor, "item", real_item)
            assert not calls and guarded_step.last_bad_host is None
            bad_b = guarded_step(net_b, opt_b, 0.5, distributed=True)      # 旧路径：bad.item() 决定跳不跳
            assert float(bad_a) == float(bad_b) == float(step == 2)
            if step == 2:       # 旧路径的对照：跳过之后补一步“梯度为 0”的免调度步
                for p in net_b.parameters():
                    p.grad = torch.zeros_like(p)
                opt_b.step()
            for p, q in zip(net_a.parameters(), net_b.parameters()):
                assert bits(p.detach(), q.detach())
            assert digest(opt_a.state_dict()) == digest(opt_b.state_dict())
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------- 附录 D.1

@pytest.mark.integration
def test_no_step_params_hold_schedulefree():
    torch.manual_seed(3)
    net = nn.ModuleDict({"body": nn.Linear(5, 5), "surv_head": nn.Linear(5, 4)})
    opt = AdamScheduleFree(net.parameters(), lr=0.05)
    surv = list(net["surv_head"].parameters())
    opt.no_step_params = surv
    for step in range(3):       # 前两步是 0 梯度（编译路径的形状），第三步给真梯度：都不动
        for n, p in net.named_parameters():
            p.grad = torch.randn(p.shape) if n.startswith("body") or step == 2 else torch.zeros_like(p)
        before = [p.detach().clone() for p in surv]
        body = [p.detach().clone() for p in net["body"].parameters()]
        guarded_step(net, opt, 10.0)
        assert all(bits(p.detach(), b) for p, b in zip(surv, before))
        assert all(p.grad is None for p in surv)
        assert not any(bits(p.detach(), b) for p, b in zip(net["body"].parameters(), body))
        assert all(p not in opt.state or not opt.state[p] for p in surv)
    sd = opt.state_dict()
    assert len(sd["param_groups"]) == 1 and len(sd["param_groups"][0]["params"]) == 4
    # 对照：不设 no_step_params 时 0 梯度也会把 y 往 z 拉（附录 D.1 的现象本身）
    del opt.no_step_params
    for p in net.parameters():
        p.grad = torch.randn(p.shape)
    guarded_step(net, opt, 10.0)                 # 生存头建起免调度状态（z）
    with torch.no_grad():
        net["surv_head"].weight.add_(1.0)        # 模拟 opt_surv 把 y 挪开
    w = net["surv_head"].weight.detach().clone()
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    guarded_step(net, opt, 10.0)
    assert not bits(net["surv_head"].weight.detach(), w)


# ---------------------------------------------------------------- L1-d / L1-e 数据侧

def _data(n_frames=40, seed=0):
    obs, modes = [], []
    base, base_modes = mixed_obs()
    for i in range(n_frames):
        if i % 3 == 0:
            obs.append(varied_frame(3 + i % 4, seed * 1000 + i)); modes.append(0)
        else:
            obs.append(base[i % len(base)]); modes.append(int(base_modes[i % len(base)]))
    r = Ragged.from_obs(obs, np.asarray(modes))
    rng = np.random.default_rng(seed)
    hit = rng.choice(len(r.tok_ints), size=max(1, len(r.tok_ints) // 25), replace=False)
    r.tok_ints[hit, 0] = int(TokenKind.OPTION)
    r.tok_feats[hit, 15] = rng.integers(1, 50, len(hit))
    other = np.setdiff1d(np.flatnonzero(r.tok_ints[:, 0] == int(TokenKind.OPTION)), hit)
    r.tok_feats[other, 15] = 0
    return r


@pytest.mark.integration
def test_gain_any_matches_collate():
    r = _data()
    ga = ddp.gain_any_steps(r)
    assert ga.dtype == bool and len(ga) == len(r) and 0 < ga.sum() < len(r)
    rng = np.random.default_rng(1)
    for _ in range(40):
        idx = np.sort(rng.choice(len(r), size=rng.integers(1, 6), replace=False))
        assert bool(ga[idx].any()) == bool(collate_ragged(r.select(idx)).gain_tok.size)
    # 没有记录的步（空步）安全
    empty = Ragged(r.header[:3], r.tok_ints[:0], r.tok_feats[:0], r.tok_priv[:0], np.zeros(4, np.int64),
                   r.cand_ints[:0], r.cand_feats[:0], np.zeros(4, np.int64), r.modes()[:3])
    assert not ddp.gain_any_steps(empty).any()


def _per_step(r, seed=0, frac=False):
    rng = np.random.default_rng(seed)
    n = len(r)
    w = (rng.random(n) < 0.8).astype(np.float32)
    if frac:
        w = w * rng.random(n).astype(np.float32)
    return {"ppo_w": w, "ppo_klw": (rng.random(n) < 0.7).astype(np.float32), "aux_m": (rng.random(n) < 0.4).astype(np.float32),
            "ppo_a": np.zeros(n, np.int64)}


@pytest.mark.unit
def test_host_count_columns_rejects_fractional():
    r = _data()
    assert ddp.host_count_columns(r, _per_step(r)) is not None
    assert ddp.host_count_columns(r, _per_step(r, frac=True)) is None


@pytest.mark.integration
def test_minibatches_skip_host_only_keys():
    r = _data()
    ps = _per_step(r)
    ps["gain_any"] = ddp.gain_any_steps(r)
    for _, b in minibatches(r, np.arange(len(r)), 16, torch.device("cpu"), per_step=ps):
        assert "gain_any" not in b and "_counts" not in b and "_gain_mask" not in b and "ppo_w" in b


# ---------------------------------------------------------------- 分布式（gloo）

def _host_side_worker(rank, path, ws):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=path)
    try:
        r = _data(n_frames=53, seed=2)
        ps = _per_step(r, seed=3)
        cols = ddp.host_count_columns(r, ps)
        ga = ddp.gain_any_steps(r)
        perm = np.random.default_rng(7).permutation(len(r))
        for size in (16, 7):
            for idx, b in minibatches(r, perm, size, torch.device("cpu"), per_step=ps, shard_rank=rank, world_size=ws,
                                      host_cols=cols, gain_any=ga):
                if b is None:       # 空分片：原来的 batch_counts(None) 也要参与 all_reduce
                    ref = ddp.batch_counts(None, torch.device("cpu"))
                    continue
                host = b.pop("_counts")
                mask = b.pop("_gain_mask")
                ref = ddp.batch_counts(b, torch.device("cpu"))
                assert bits(host, torch.stack(list(ref))), (host, ref)
                # 位掩码与各进程实际组出的 gain_tok 一致
                has = torch.tensor([int(b["gain_tok"].numel() > 0)])
                every = [torch.zeros(1, dtype=torch.int64) for _ in range(ws)]
                dist.all_gather(every, has)
                assert mask == sum(int(e) << i for i, e in enumerate(every))
    finally:
        dist.destroy_process_group()


@pytest.mark.unit
@pytest.mark.parametrize("ws", [2, 3])
def test_host_counts_and_gain_mask(tmp_path, ws):
    mp.spawn(_host_side_worker, args=((tmp_path / "init").as_uri(), ws), nprocs=ws)


def _sync_worker(rank, path, ws):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=path)
    try:
        params = [nn.Parameter(torch.zeros(3, 2)) for _ in range(4)]
        sync_a = ddp.FlatGradSync(params, grad_dtype=torch.float32)
        sync_b = ddp.FlatGradSync(params, grad_dtype=torch.float32)
        # 参数 1：只有进程 0 有梯度；参数 2：谁都没有；参数 3：除最后一个进程外都有
        for case in range(3):
            def setup():
                for i, p in enumerate(params):
                    have = i == 0 or (i == 1 and rank == 0) or (i == 3 and rank != ws - 1)
                    p.grad = torch.full_like(p, rank + 1.0 + i + case) if have else None
            known = {params[1]: 1, params[2]: 0, params[3]: ws - 1}
            setup(); sync_b.sync(); ref = [None if p.grad is None else p.grad.clone() for p in params]
            setup(); sync_a.sync(host_counts=known if case < 2 else {params[1]: 1})
            got = [None if p.grad is None else p.grad.clone() for p in params]
            assert all((x is None) == (y is None) and (x is None or bits(x, y)) for x, y in zip(got, ref))
        assert sync_a.n_tolist == 1     # 前两种全靠主机的数；第三种缺参数 2 的数：退回 tolist
        assert sync_b.n_tolist == 3
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3])
def test_sync_host_counts_bitwise(tmp_path, ws):
    mp.spawn(_sync_worker, args=((tmp_path / "init").as_uri(), ws), nprocs=ws)


def _parity_worker(rank, path, ws):
    """同一个 Learner（test_ddp 的模型：cand_attn、unified_cand、combat_aux、future_head、免调度 Adam + 免调度 Muon，含 (256, 64) / (64, 256) 组）
    各进程两份：新路径（host_counts、guarded_step(sync=…) 的 neutralize、Muon 合并）与旧路径（读 flags、bad.item()、逐组）。
    正常步之后两份状态逐位相同、各进程相同，新路径不发动 tolist、不调 bad.item()。"""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("gloo", rank=rank, world_size=ws, init_method=path)
    try:
        new, old = Learner(), Learner()
        old.mu.merge_ns = False
        assert digest(new.state()) == digest(old.state())
        s_new = ddp.FlatGradSync(new.net.parameters())
        s_old = ddp.FlatGradSync(old.net.parameters())
        for step in range(3):
            shard = list(ddp.shard_indices(range(32), rank, ws))
            new.backward(shard, step, True)
            old.backward(shard, step, True)
            # 主机侧的 host_counts：这里用 all_gather 求“各参数有梯度的进程数”（运行时由数据算出，见 test_host_counts_and_gain_mask）
            have = torch.tensor([p.grad is not None for p in new.net.parameters()], dtype=torch.int64)
            every = [torch.zeros_like(have) for _ in range(ws)]
            dist.all_gather(every, have)
            counts = sum(every)
            known = {p: int(c) for p, c in zip(new.net.parameters(), counts) if p.grad is None}
            s_new.sync(host_counts=known)
            s_old.sync()
            bad_new = guarded_step(new.net, new.ad, 0.5, [new.fh], distributed=True, sync=s_new)
            skip_step(new.fa, bad_new, guarded_step.last_bad_host)
            bad_old = guarded_step(old.net, old.ad, 0.5, [old.fh], distributed=True)
            skip_step(old.fa, bad_old, guarded_step.last_bad_host)
            assert float(bad_new) == float(bad_old) == 0.0
            h_new, h_old = digest(new.state()), digest(old.state())
            assert h_new == h_old, step
            hashes = [None] * ws
            dist.all_gather_object(hashes, h_new)
            assert len(set(hashes)) == 1
        assert s_new.n_tolist == 0 and s_old.n_tolist == 3
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.parametrize("ws", [2, 3])
def test_wave1_ddp_normal_step_parity(tmp_path, ws):
    mp.spawn(_parity_worker, args=((tmp_path / "init").as_uri(), ws), nprocs=ws)


@pytest.mark.integration
def test_wave1_single_normal_step_parity():
    """单进程：Muon 合并 + 附录 D.1 之外的单卡路径与原来逐位相同（单卡仍走 bad.item()）。"""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        new, old = Learner(), Learner()
        old.mu.merge_ns = False
        for step in range(3):
            new.backward(list(range(32)), step, False)
            old.backward(list(range(32)), step, False)
            assert new.advance(False) and old.advance(False)
            assert digest(new.state()) == digest(old.state()), step
    finally:
        torch.use_deterministic_algorithms(False)


# ---------------------------------------------------------------- L2-b

@pytest.mark.integration
def test_releaser_frees_in_background():
    class Big:
        pass
    rel = _Releaser()
    obj = Big()
    ref = weakref.ref(obj)
    bag = [obj]
    obj = None
    rel.drop(bag)
    del bag
    rel.close()
    gc.collect()
    assert ref() is None and not rel.thread.is_alive()
