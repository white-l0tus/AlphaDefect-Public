"""Muon 分组整步、逐组裁剪单次同步、采集端 bf16 推理的对照测试（2026-12-03，Vast 4×4090 CUDA 事件吞吐分析）。

  python -m pytest -q python/tests/integration/test_muon_opt.py

_RefMuon、_ref_guarded_step / _ref_skip_step 是改动之前 muon.Muon 与 train.guarded_step / skip_step 的原样照抄，两边喂同样的梯度逐步对照：
  - Muon.step：免调度开 / 关、Nesterov 开 / 关；同一形状组里混注意力 in_proj（切 3 块）与普通线性层；梯度含 NaN / ±inf；
    ok=0（跳过）的步；组里只有一部分有梯度（退回逐参数）与整组没有梯度的步。CPU 单线程逐位相同，显卡（有就测）< 1e-5
  - state_dict 键、值、计数相同且各张量独立（不是分组张量的视图）；torch.save 往返后新旧两边互相载入接着走仍逐位相同；
    init_from_adam、x_of、restart_average 相同；真实规模（FOOL 检查点配置的网络，44 个二维权重）逐位相同
  - 裁剪：主组 + 三个单独裁剪的组（含空组、NaN、inf、混合精度与组间重叠时的退回）梯度、last_gn、bad 与原来逐位相同；
    免调度 Adam 跳过时 k / weight_sum / lr_max 不动；guarded_step + 读数头 skip_step 每小批至多一次 .item()
  - actor_bf16：关（及 CPU 设备）时与 net.forward_phi 逐位相同（同一张量）；开时输出 fp32、-inf 位置不变、logp / 价值在 bf16 容差内；命令行解析
"""
from __future__ import annotations

import contextlib
import copy
import io

import pytest
import torch

from tests.support.muon_opt import (
    SCHED,
    _RefMuon,
    _ref_guarded_step,
    _ref_skip_step,
    clip_case,
    compare_muon,
    gen_grads,
    make_pair,
    one_thread,
    put_grads,
    run_sched,
    same,
)


from sts2rl import actor as A  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from sts2rl.muon import Muon, select as muon_select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.integration
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("sf", [False, True])
def test_muon_state_dict_roundtrip(dev, sf):
    with one_thread():
        net, ref, net2, new = make_pair(dev, sf, True)
        run_sched(net, ref, net2, new, dev, SCHED[:4])
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert sd_r.keys() == sd_n.keys() and sd_r["buf"].keys() == sd_n["buf"].keys()
        for n in sd_r["buf"]:
            b = sd_n["buf"][n]
            same(sd_r["buf"][n], b)
            assert b.device.type == "cpu" and b.untyped_storage().nbytes() == b.numel() * b.element_size()     # 独立张量，不带整组存储
        if sf:
            assert {k: v for k, v in sd_r["sf"].items() if k != "z"} == {k: v for k, v in sd_n["sf"].items() if k != "z"}
            assert type(sd_n["sf"]["k"]) is int and type(sd_n["sf"]["weight_sum"]) is float
            for n in sd_r["sf"]["z"]:
                same(sd_r["sf"]["z"][n], sd_n["sf"]["z"][n])
                assert sd_n["sf"]["z"][n].untyped_storage().nbytes() == sd_n["sf"]["z"][n].numel() * 4
        # 状态字典与活的状态不共享：之后再走不改它
        snap = {n: b.clone() for n, b in sd_n["buf"].items()}
        run_sched(net, ref, net2, new, dev, SCHED[:1], start=50)
        assert all(torch.equal(snap[n], sd_n["buf"][n]) for n in snap)

        def roundtrip(sd):
            f = io.BytesIO(); torch.save(sd, f); f.seek(0)
            return torch.load(f, weights_only=False)

        # 交叉载入：旧实现存的给新实现、新实现存的给旧实现，同一起点接着走
        sd_r, sd_n = roundtrip(ref.state_dict()), roundtrip(new.state_dict())
        net_a, net_b = copy.deepcopy(net), copy.deepcopy(net)
        kw = dict(lr=0.02, momentum=0.95, nesterov=True, sf=sf, sf_warmup=3, sf_r=0.5)
        ref2, new2 = _RefMuon(muon_select(net_a), **kw), Muon(muon_select(net_b), **kw)
        assert ref2.load_state_dict(sd_n) == new2.load_state_dict(sd_r) == len(new.items)
        compare_muon(net_a, ref2, net_b, new2, dev)
        run_sched(net_a, ref2, net_b, new2, dev, SCHED, start=100)


@pytest.mark.integration
@pytest.mark.parametrize("sf", [False, True])
def test_muon_init_from_adam_x_of_restart(sf):
    with one_thread():
        net, ref, net2, new = make_pair("cpu", sf, True)
        opts = []
        for m in (net, net2):
            o = torch.optim.Adam(m.parameters(), lr=1e-3)
            put_grads(m, gen_grads(m, 0, 3, "cpu")); o.step()
            opts.append(o)
        assert ref.init_from_adam(opts[0]) == new.init_from_adam(opts[1]) == len(new.items)
        compare_muon(net, ref, net2, new, "cpu")
        run_sched(net, ref, net2, new, "cpu", SCHED[:3])
        for (n, p, _), (_, p2, _) in zip(ref.items, new.items):
            same(ref.x_of(n, p), new.x_of(n, p2))
        assert ref.restart_average() == new.restart_average()
        compare_muon(net, ref, net2, new, "cpu")
        run_sched(net, ref, net2, new, "cpu", SCHED[3:6], start=20)


def _real_net():
    mc = dict(vocab_size=4096, d=256, layers=6, heads=4, ff_mult=4, content_enchant=True, content_upgrade=True, obs_v16=True, obs_v17=True,
              obs_v18=True, obs_v19=True, obs_v26=True, obs_v27=True, future_content=True, value_hl=True, hl_bins=128, combat_aux=True, future_head=True)
    return PolicyValueNet(ModelConfig(**{k: v for k, v in mc.items() if k in ModelConfig.__dataclass_fields__}))


@pytest.mark.integration
@pytest.mark.slow
def test_muon_real_scale_parity():
    """FOOL 检查点（fool_ema_v24181）同配置的网络：44 个二维权重、9 个形状组，免调度 + Nesterov，两步（第二步跳过）逐位相同。"""
    with one_thread():
        net, ref, net2, new = make_pair("cpu", True, True, net_fn=_real_net)
        assert len(new.items) == 44 and len(new._stk) == 9
        run_sched(net, ref, net2, new, "cpu", [(True, 1.0, ()), (False, 0.0, ())])


@pytest.mark.integration
@pytest.mark.parametrize("bad_kind", ["finite", "inf_main"])
def test_guarded_step_schedulefree_with_muon(bad_kind):
    """免调度 Adam + Muon + 读数头 Adam：与原实现逐位相同；跳过时 k / weight_sum / lr_max 不动；每小批只 .item() 一次。"""
    def build():
        net, own = clip_case(bad_kind, "cpu")
        items = [("body.2.weight", net.body[2].weight, 1)]
        muon_ids = {id(net.body[2].weight)}
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        opt, _ = AdamScheduleFree.from_adam(opt, lr=1e-3, warmup_steps=2, exclude=muon_ids)
        opt.muon = Muon(items, 0.02, sf=True, sf_warmup=2)
        fh = list(net.fh.parameters())
        fh_opt = torch.optim.Adam(fh, lr=1e-3)
        return net, own, opt, fh_opt

    with one_thread():
        net_a, own_a, opt_a, fh_a = build()
        ra = _RefMuon(opt_a.muon.items, 0.02, sf=True, sf_warmup=2)       # 原实现的 Muon（同一组参数）
        opt_a.muon = ra
        net_b, own_b, opt_b, fh_b = build()
        k0 = [(g["k"], g["weight_sum"], g["lr_max"]) for g in opt_b.param_groups]
        bad_a = _ref_guarded_step(net_a, opt_a, 1.0, own_a)
        _ref_skip_step(fh_a, bad_a)

        seen = []
        orig_item = torch.Tensor.item

        def counting_item(self):
            seen.append(self)
            return orig_item(self)

        torch.Tensor.item = counting_item
        try:
            bad_b = T.guarded_step(net_b, opt_b, 1.0, own_b)
            T.skip_step(fh_b, bad_b, T.guarded_step.last_bad_host)
        finally:
            torch.Tensor.item = orig_item
        # 不融合的 torch.optim.Adam 自己对 CPU 上的 step 计数 .item()（显卡上也在 CPU，不是同步）：除去它们，其余只能有 bad 的一次
        steps = {id(st["step"]) for o in (fh_b,) for st in o.state.values() if "step" in st}
        syncs = [t for t in seen if id(t) not in steps]
        assert len(syncs) == 1 and syncs[0] is bad_b, len(syncs)      # 免调度 Adam 一次同步判断，读数头 Adam 用它的值不再同步
        assert torch.equal(bad_a, bad_b)
        for (n, pa), (_, pb) in zip(net_a.named_parameters(), net_b.named_parameters()):
            assert torch.equal(pa.detach(), pb.detach()), n
        k1 = [(g["k"], g["weight_sum"], g["lr_max"]) for g in opt_b.param_groups]
        if bad_kind == "finite":
            assert k1 != k0 and [g["k"] for g in opt_b.param_groups] == [g["k"] for g in opt_a.param_groups]
        else:
            assert k1 == k0
        sa, sb = opt_a.state_dict(), opt_b.state_dict()
        assert sa["param_groups"] == sb["param_groups"]
        for i in sa["state"]:
            for k, v in sa["state"][i].items():
                assert (torch.equal(v, sb["state"][i][k]) if torch.is_tensor(v) else v == sb["state"][i][k])
        assert (ra.sf_k, ra.sf_weight_sum) == (opt_b.muon.sf_k, opt_b.muon.sf_weight_sum)
        same(ra.buf["body.2.weight"], opt_b.muon.buf["body.2.weight"])
        for i, st in fh_a.state_dict()["state"].items():
            for k, v in st.items():
                assert torch.equal(v, fh_b.state_dict()["state"][i][k])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要显卡")
def test_guarded_step_fused_no_sync():
    net, own = clip_case("finite", "cuda")
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, fused=True)
    T.guarded_step(net, opt, 1.0, own)
    assert T.guarded_step.last_bad_host is None


# ---------------------------------------------------------------- 采集端 bf16 推理

def _actor_batch():
    from tests.support.models import batch_of, make_net, mixed_obs
    obs, modes = mixed_obs()
    net = make_net(0, randomize=True, value_hl=True, combat_aux=True, future_head=True)
    return net, batch_of(obs, modes)


@pytest.mark.integration
def test_actor_bf16_off_bitwise():
    net, b = _actor_batch()
    with torch.no_grad():
        ref = net.forward_phi(b)
        for flag in (False, True):      # CPU 设备上开了也不起作用
            cfg = TrainConfig(); cfg.actor_bf16 = flag
            out = A.infer_phi(net, b, cfg, torch.device("cpu"))
            for r, o in zip(ref, out):
                assert o.dtype == torch.float32 and torch.equal(r, o)
    cfg = TrainConfig()
    assert cfg.actor_bf16 is False
    assert isinstance(A.infer_autocast(cfg, torch.device("cpu")), contextlib.nullcontext)


def _check_bf16(net, b, dev, monkeypatch):
    if dev == "cpu":
        monkeypatch.setattr(A, "_BF16_DEVICES", ("cuda", "cpu"))
    net = net.to(dev)
    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    cfg = TrainConfig(); cfg.actor_bf16 = True
    with torch.no_grad():
        lf, vf, zf = net.forward_phi(b)
        lb, vb, zb = A.infer_phi(net, b, cfg, torch.device(dev))
        assert lb.dtype == vb.dtype == zb.dtype == torch.float32
        assert torch.equal(torch.isneginf(lf), torch.isneginf(lb)) and torch.isfinite(vb).all() and torch.isfinite(zb).all()
        assert not torch.equal(lf, lb)       # 确实走了 bf16
        torch.manual_seed(0)
        dist = torch.distributions.Categorical(logits=lb)
        acts = dist.sample()
        lp_b = dist.log_prob(acts)
        lp_f = torch.distributions.Categorical(logits=lf).log_prob(acts)
        assert lp_b.dtype == torch.float32
        fin = torch.isfinite(lf)
        assert (lf[fin] - lb[fin]).abs().max() < 0.05
        assert (lp_f - lp_b).abs().max() < 0.05
        assert (vf - vb).abs().max() < 0.05 and (zf - zb).abs().max() < 0.05
        assert torch.allclose(torch.log_softmax(lb, -1).exp().sum(-1), torch.ones(lb.shape[0], device=dev), atol=1e-5)


@pytest.mark.integration
@pytest.mark.parametrize("dev", DEVICES)
def test_actor_bf16_on_close(dev, monkeypatch):
    net, b = _actor_batch()
    _check_bf16(net, b, dev, monkeypatch)


@pytest.mark.integration
def test_actor_bf16_cli_and_call_sites():
    assert TrainConfig.from_args([]).actor_bf16 is False
    assert TrainConfig.from_args(["--actor-bf16", "true"]).actor_bf16 is True
    assert TrainConfig.from_args(["--actor-bf16", "0"]).actor_bf16 is False
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--actor-bf16", "maybe"])
    import inspect
    src = inspect.getsource(A._actor_loop)
    assert "net.forward_phi(" not in src and "infer_phi(net, batch, cfg, device)" in src
    i = src.index("net.forward_all(bt)")
    assert "with infer_autocast(cfg, device):" in src[i - 200:i]
