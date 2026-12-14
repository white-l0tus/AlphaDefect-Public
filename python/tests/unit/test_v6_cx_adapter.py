"""v6 캐릭터 어댑터의 경로, 소유권, 재개 및 공개 추론 계약."""
import dataclasses
import json
from pathlib import Path

import pytest
import torch

from sts2eval import export_aoti as aoti
from sts2eval.policy import load_policy
from sts2rl import optim_setup as optim
from sts2rl.catalog import Catalog
from sts2rl.ckpt_io import load_resume, save_checkpoint
from sts2rl.config import TrainConfig
from sts2rl.content import with_catalog
from sts2rl.model import PolicyValueNet
from sts2rl.optim_step import guarded_step
from sts2rl.transfer import init_weights
from tests.support.architecture import A1, batch, net_of, packed_cpu, rich_combat_frame
from tests.support.checkpoints import write_ckpt
from tests.support.tactical_calc import _restore_globals  # noqa: F401

pytestmark = pytest.mark.unit
VERSION = "v0.115.0"
CAT = Catalog(VERSION)
IDS = [CAT.entities["CHARACTER." + name]["id"]
       for name in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")]
CPU = torch.device("cpu")


def _policy(tmp_path, fmt, weights="state"):
    net = with_catalog(net_of(**(A1 | dict(layers=1, xmem_layers=(0,), char_adapter=32,
                                           tactical_calc=2, domain_calc=True))), VERSION)
    path = tmp_path / "latest.pt"
    blob = write_ckpt(path, net, kind="full", vocab_n=CAT.vocab_size, game_version=VERSION, action_dedup=True)
    blob.update(obs_format=fmt, catalog_version=VERSION)
    torch.save(blob, path)
    policy = load_policy(path, weights=weights)
    assert policy.net.cfg.char_adapter == 32
    assert policy.net.char_lut[IDS].tolist() == list(range(1, 7))
    assert torch.equal(policy.net.cx.up[0].weight, blob[weights]["cx.up.0.weight"])
    return policy


@pytest.mark.parametrize("weights", ["state", "sf_x", "ema"])
def test_policy(tmp_path, weights):
    _policy(tmp_path, 27, weights)


@pytest.mark.slow
@pytest.mark.parametrize("fmt", [27, 28])
def test_cpu_aoti(tmp_path, fmt):
    policy = _policy(tmp_path, fmt)
    dims = (2, 16, 16, 32, 8)
    aoti.export(policy, tmp_path, [dims])
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert (m["obs_format"], m["tactical_calc"]) == (fmt, 2)
    package = torch._inductor.aoti_load_package(str(tmp_path / m["buckets"][0]["file"]))
    _, _, stage = aoti.example(policy.contract, dims, "cpu")
    b = stage.inputs
    b["tok_ints"][b["glob_tok"][:2], 1] = torch.tensor([IDS[-1], IDS[1]])
    assert not policy.net.cx.routing(b, policy.net.char_lut)[-1].any()
    wrapper = aoti.PublicExport(policy.net, b, skip_aux=True).eval()
    args = tuple(b[k] for k in wrapper.inputs)
    with torch.no_grad():
        expected = wrapper(*args)
        actual = package(*args)
    torch.testing.assert_close(tuple(actual), expected, atol=1e-5, rtol=0)


def _batch(ids):
    b = batch([rich_combat_frame() for _ in ids], [1] * len(ids), domain_calc=False, tactical_calc=False)
    b["tok_ints"][b["glob_tok"], 1] = torch.tensor(ids)
    return b


def _grouped(b):
    rows = torch.arange(len(b["core_idx"]))
    return dict(b, groups=[(idx, b["core_idx"].shape[1]) for idx in (rows[1::2], rows[::2])])


@pytest.mark.parametrize("width", [32, 64])
def test_initial_parity(width):
    u0 = net_of(randomize=False, **A1)
    rng = torch.get_rng_state()
    assert not hasattr(u0, "cx") and not hasattr(u0, "char_lut")
    u1 = net_of(randomize=False, char_adapter=width, **A1)
    assert torch.equal(rng, torch.get_rng_state())
    assert "char_lut" not in u1.state_dict() and "cx.mask" not in u1.state_dict()
    for k, v in u0.state_dict().items():
        assert torch.equal(v, u1.state_dict()[k])
    b = _batch(IDS)
    for inp in (b, _grouped(b)):
        torch.testing.assert_close(u0.forward_all(inp), u1.forward_all(inp), rtol=0, atol=0)
    torch.testing.assert_close(packed_cpu(u0).forward_all(b), packed_cpu(u1).forward_all(b), rtol=0, atol=0)


def test_gate_config_and_counts():
    path = Path(__file__).resolve().parents[3] / "configs/v115_v6_gate1_fool_silent_u1_m32.json"
    cfg = TrainConfig.from_json(path)
    assert (cfg.model.char_adapter, cfg.cx_lr_mult, cfg.cx_weight_decay) == (32, 0.4, 0)
    assert cfg.to_dict()["model"]["char_adapter"] == 32
    assert "char_adapter" not in TrainConfig().to_dict()["model"]
    for width, count in [(32, 792064), (64, 1580032)]:
        net = PolicyValueNet(dataclasses.replace(cfg.model, char_adapter=width))
        assert sum(p.numel() for p in net.cx.parameters()) == count
        assert net.cx.mask.shape == (7, 6 * width)
        assert net.char_lut.count_nonzero() == 6
        assert optim.plan_ownership(net, cfg).group_names()[-2:] == ("cand_room", "cx")


@pytest.mark.parametrize("cid", [0, 2, 6])
def test_gradient_isolation(cid):
    net = net_of(**A1, char_adapter=32).train()  # up에도 값을 넣어 down까지 검사한다.
    b = _batch([IDS[cid - 1] if cid else 0] * 3)
    logits, value, _, _ = net.forward_all(b)
    (logits.sum() + value.sum()).backward()
    for down, up in zip(net.cx.down, net.cx.up):
        for grad in (down.weight.grad, down.bias.grad, up.weight.grad.T):
            active = grad.reshape(6, -1).ne(0).any(1)
            assert torch.equal(active, torch.arange(1, 7) == cid)
    if not cid:
        assert all(torch.count_nonzero(p.grad) == 0 for p in net.cx.parameters())


@pytest.mark.parametrize("xm", [False, True])
def test_active_paths(xm):
    net = net_of(char_adapter=32, **(A1 | dict(xmem_attn=xm)))
    b = _batch(IDS)
    mixed = net.forward_all(b)
    for i, vid in enumerate(IDS):
        single = net.forward_all(_batch([vid]))
        for j in range(3):
            torch.testing.assert_close(mixed[j][i], single[j][0], atol=1e-5, rtol=0)
    torch.testing.assert_close(mixed, net.forward_all(_grouped(b)), atol=1e-5, rtol=0)
    torch.testing.assert_close(mixed, packed_cpu(net).forward_all(b), atol=1e-5, rtol=0)


@pytest.mark.slow
def test_compile_mixed():
    from torch._dynamo.testing import CompileCounter
    net = net_of(**A1, char_adapter=32).train()
    counter = CompileCounter()
    with torch._dynamo.config.patch(recompile_limit=8):
        run = torch.compile(net.forward_all, dynamic=True, fullgraph=True, backend=counter)
        for ids in (IDS + IDS[:5], [IDS[-1]] * 5, IDS[:3] * 3, [IDS[1]] * 7, IDS):
            b = _batch(ids)
            b["dense_width_ref"] = torch.empty(b["ca_dense_W"], 0)
            net.zero_grad(set_to_none=True)
            logits, value, _, _ = run(b, ppo=True)
            (logits.mean() + value.mean()).backward()
            assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
            assert net.cx.up[0].weight.grad.abs().sum() > 0
    assert counter.frame_count == 1


def _setup(net, cfg, path):
    plan = optim.plan_ownership(net, cfg)
    groups = plan.param_groups(net)
    opt, phi = optim.build_adam(net, cfg, plan, CPU)
    rs = load_resume(net, opt, groups, cfg, path, CPU, CAT.vocab_size)
    if rs.blob:
        torch.testing.assert_close(opt.state_dict()["state"], rs.blob["opt"]["state"], atol=0, rtol=0)
    opt, muon, _, _ = optim.finish_optimizers(net, opt, cfg, plan, groups, plan.group(net, "ca"), rs.blob)
    opt.no_step_params = plan.no_step(net)
    optim.verify_ownership(plan, net, opt, muon=muon, opt_phi=phi, fh_opt=optim.build_fh_opt(net, cfg, plan, CPU),
                           opt_surv=optim.build_opt_surv(net, plan), own_clip=plan.clip_groups(net))
    if cfg.model.char_adapter:
        group = opt.param_groups[-1]
        assert group["name"] == plan.group_names()[-1] == "cx"
        assert set(group["params"]) == set(net.cx.parameters())
        assert set(muon.params).isdisjoint(group["params"])
        assert group["lr"] == pytest.approx(((cfg.sf_lr or cfg.lr) if cfg.sf_adam else cfg.lr) * cfg.cx_lr_mult)
    return plan, opt, rs


def _ppo(net, b, cfg, opt, plan, steps):
    old = net.forward_all(b, ppo=True)[0].detach().log_softmax(-1)[:, 0]
    adv = torch.tensor([1., -1.])
    before = optim.snapshot_steps(opt)
    for _ in range(steps):
        net.zero_grad(set_to_none=True)
        logits, value, _, _ = net.forward_all(b, ppo=True)
        ratio = (logits.log_softmax(-1)[:, 0] - old).exp()
        loss = value.square().mean() - torch.minimum(ratio * adv, ratio.clamp(1-cfg.clip, 1+cfg.clip) * adv).mean()
        loss.backward()
        assert guarded_step(net, opt, cfg.max_grad_norm, plan.clip_groups(net)) == 0
        assert all(p.isfinite().all() for p in net.parameters())
    stepped = optim.audit_first_version(plan, net, opt, before)
    if cfg.model.char_adapter:
        assert "cx.up.0.weight" in stepped and net.cx.up[0].weight.count_nonzero() > 0


@pytest.mark.parametrize("sf", [False, True])
def test_resume_and_transfer(tmp_path, sf):
    u0 = net_of(**A1, d=64, combat_aux_v5=True, cand_room_head=True).train()
    cfg = TrainConfig(model=u0.cfg, optimizer="muon", sf_adam=sf, sf_muon=sf, sf_lr=6e-4, opt_warmup=10)
    path = tmp_path / "latest.pt"
    plan, opt, _ = _setup(u0, cfg, path)
    b = _batch([IDS[-1], IDS[1]])
    _ppo(u0, b, cfg, opt, plan, 1)
    expected = u0.forward_all(b)
    extra = dict(muon=opt.muon.state_dict(), ema=u0.state_dict())
    if sf:
        extra["opt_sf"] = opt.state_dict()
    save_checkpoint(path, u0, opt, cfg, 70, .1, 200, vocab_n=CAT.vocab_size, extra=extra)
    cfg.model = dataclasses.replace(cfg.model, char_adapter=32)
    u1 = PolicyValueNet(cfg.model).train()
    plan, resumed, rs = _setup(u1, cfg, path)
    torch.testing.assert_close(rs.ema_loaded, u0.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(resumed.muon.state_dict(), opt.muon.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(resumed.state_dict()["state"], opt.state_dict()["state"], atol=0, rtol=0)
    torch.testing.assert_close(resumed.state_dict()["param_groups"][:-1], opt.state_dict()["param_groups"], atol=0, rtol=0)
    torch.testing.assert_close(u1.forward_all(b), expected, atol=0, rtol=0)
    group = resumed.param_groups[-1]
    assert group["cx_start"] == 70
    for version, scale in ((70, .1), (75, .55), (80, 1.), (90, 1.)):
        optim.warmup_v5(resumed, cfg, version, cfg.lr / 2)
        assert group["lr"] == pytest.approx((cfg.sf_lr if sf else cfg.lr) * .4 * scale / 2)
    assert "cx_start" not in group
    _ppo(u1, b, cfg, resumed, plan, 3)
    warm = PolicyValueNet(cfg.model).train()
    cfg.init_weights_from = str(path)
    init_weights(warm, cfg)
    torch.testing.assert_close(warm.forward_all(b), expected, atol=0, rtol=0)


def test_decay_and_warmup_resume(tmp_path):
    net = net_of(char_adapter=32, d=64, **A1)
    cfg = TrainConfig(model=net.cfg, optimizer="muon", sf_adam=True, sf_muon=True, sf_warmup=0,
                      cx_weight_decay=.5, cx_start=10, opt_warmup=20)
    path = tmp_path / "latest.pt"
    _, opt, _ = _setup(net, cfg, path)
    optim.warmup_v5(opt, cfg, 15, cfg.lr)
    group = opt.param_groups[-1]
    p = net.cx.down[0].weight
    assert p not in set(optim.value_side_params(net)[2])
    before = p.detach().clone()
    p.grad = torch.zeros_like(p)
    opt.step()
    torch.testing.assert_close(p, before * (1 - group["lr"] * cfg.cx_weight_decay), rtol=1e-6, atol=0)
    assert not opt.state[p]["exp_avg_sq"].any()
    save_checkpoint(path, net, opt, cfg, 16, .1, 300, vocab_n=CAT.vocab_size,
                    extra=dict(opt_sf=opt.state_dict(), muon=opt.muon.state_dict()))
    cfg.cx_start = -1
    _, resumed, _ = _setup(PolicyValueNet(net.cfg), cfg, path)
    assert resumed.param_groups[-1]["cx_start"] == 10
    optim.warmup_v5(resumed, cfg, 16, cfg.lr)
    assert resumed.param_groups[-1]["lr"] == pytest.approx((cfg.sf_lr or cfg.lr) * .4 * .37)


def test_bf16_trunk(tmp_path):
    policy = _policy(tmp_path, 28)
    net = with_catalog(aoti._MixedNet(policy.net.cfg), VERSION).eval()
    net.load_state_dict(policy.net.state_dict())
    _, _, stage = aoti.example(policy.contract, (2, 16, 16, 32, 8), "cpu")
    b = stage.inputs
    b["tok_ints"][b["glob_tok"][:2], 1] = torch.tensor([IDS[1], IDS[-1]])
    seen = []
    net.cx.up[0].register_forward_hook(lambda _, args, out: seen.append((args[0].dtype, out.dtype)))
    with aoti._precision("cpu", True), torch.no_grad():
        logits, v, _, _ = net.forward_all(b, export_public=True, skip_aux=True)
    assert seen == [(torch.bfloat16, torch.bfloat16)]
    assert v.dtype == torch.float32 and v.isfinite().all() and not logits.isnan().any()
