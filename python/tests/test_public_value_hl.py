import pytest
import torch

from sts2rl.config import TrainConfig
from sts2rl.ddp_learner import public_hl_loss
from sts2rl.muon import Muon, select
from sts2rl.schedulefree import AdamScheduleFree
from sts2rl.train import (align_opt_groups, hl_target, load_resume_weights,
                          save_checkpoint, switch_groups_of)
from test_cand_attn import _train_groups, batch_of, make_net, mixed_obs

pytestmark = pytest.mark.integration


def network(enabled=True):
    return make_net(d=64, value_hl=True, public_value_head=True, public_value_hl=enabled,
                    pub_val_stop_grad=True).train()


def test_private_invariance():
    net = network()
    obs, modes = mixed_obs()
    for o in obs:
        o.tok_priv.fill(0)
    before = net.forward_all(batch_of(obs, modes))[3]["v_pub_hl"]
    for o in obs:
        o.tok_priv[:] = torch.rand(o.tok_priv.shape).numpy()
    after = net.forward_all(batch_of(obs, modes))[3]["v_pub_hl"]
    assert (before - after).abs().max().item() == 0.0


def test_gradient_isolation():
    net = network()
    logits = net.forward_all(batch_of(*mixed_obs()))[3]["v_pub_hl_logits"]
    assert logits.shape[1] == 128
    targets = hl_target(torch.zeros(len(logits)), net.hl_edges, TrainConfig().hl_sigma)
    public_hl_loss(logits, targets).mean().backward()
    for name, param in net.named_parameters():
        active = param.grad is not None and bool(param.grad.count_nonzero())
        assert active == name.startswith("value_pub_hl."), name


def assert_identical(before, after):
    """중첩된 옵티마이저 상태에서 텐서의 부호 비트와 카운터까지 비교한다."""
    if isinstance(before, torch.Tensor):
        assert before.shape == after.shape and before.dtype == after.dtype
        assert torch.equal(before.contiguous().reshape(-1).view(torch.uint8),
                           after.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            assert_identical(before[key], after[key])
    elif isinstance(before, (list, tuple)):
        for a, b in zip(before, after, strict=True):
            assert_identical(a, b)
    else:
        assert before == after


@pytest.mark.parametrize("schedule_free", [False, True])
def test_lossless_hot_restart(tmp_path, schedule_free):
    old = network(False)
    cfg = TrainConfig(model=old.cfg, lr=0.001, optimizer="muon", sf_adam=schedule_free,
                      sf_muon=schedule_free)

    def optimizers(net, blob=None):
        groups = _train_groups(net, net.cfg)["groups"]
        adam = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr)
        def align(key, **kwargs):
            return align_opt_groups(blob[key], switch_groups_of(blob["config"]["model"]),
                                    switch_groups_of(vars(net.cfg)), list(map(len, groups)), **kwargs)
        if blob:
            adam.load_state_dict(align("opt"))
        if schedule_free:
            sf = align("opt_sf", fresh=dict(k=0, weight_sum=0., lr_max=-1.)) if blob else None
            adam, _ = AdamScheduleFree.from_adam(adam, cfg.lr, sf_state=sf)
        muon = Muon(select(net), cfg.lr, sf=schedule_free)
        if blob:
            assert muon.load_state_dict(blob["muon"]) == len(muon.params)
        assert muon.params
        return adam, muon

    batch = batch_of(*mixed_obs())
    opt, muon = optimizers(old)
    def step(net, opt, muon):
        opt.zero_grad(set_to_none=True)
        _, v, _, ex = net.forward_all(batch)
        target = hl_target(torch.ones_like(v), net.hl_edges, cfg.hl_sigma)
        if "v_pub_hl_logits" in ex:
            loss = public_hl_loss(ex["v_pub_hl_logits"], target).mean()
        else:
            loss = (v - 1).square().mean() + (ex["v_pub"] - 1).square().mean()
            # 이 배치에서 호출되지 않는 선택적 레이어에도 옵티마이저 상태를 만든다.
            loss = loss + 1e-4 * sum(p.mean() for p in net.parameters())
        loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
        muon.step(torch.ones(()))
        for p in muon.params:
            p.grad = None
        opt.step()
        return loss.item()

    for _ in range(2):
        step(old, opt, muon)
    path = tmp_path / "latest.pt"
    save_checkpoint(path, old, opt, cfg, 2, 0., 2, extra={
        "muon": muon.state_dict(), **({"opt_sf": opt.state_dict()} if schedule_free else {})})
    blob = torch.load(path, weights_only=False)
    new = network()
    cfg.model = new.cfg
    load_resume_weights(new, blob)
    restored, restored_muon = optimizers(new, blob)
    # Dict keys include every buffer, per-parameter counter and group hyperparameter.
    assert len(opt.state) + len(muon.params) == len(list(old.parameters()))
    assert any(buf.count_nonzero() for buf in muon.buf.values())
    new_params = dict(new.named_parameters())
    for name, p in old.named_parameters():
        assert torch.equal(p, new_params[name])
        assert_identical(opt.state.get(p), restored.state.get(new_params[name]))
    new_state = new.state_dict()
    assert_identical(old.state_dict(), {k: new_state[k] for k in old.state_dict()})
    assert_identical(opt.state_dict()["param_groups"], restored.state_dict()["param_groups"][:-1])
    assert_identical(muon.state_dict(), restored_muon.state_dict())
    for invalid in ({k: v for k, v in blob["state"].items() if k != "value_pub.2.bias"},
                    {**blob["state"], "unexpected": torch.zeros(1)}):
        with pytest.raises(RuntimeError, match="체크포인트 불일치"):
            load_resume_weights(new, {**blob, "state": invalid})
    first = step(new, restored, restored_muon)
    assert step(new, restored, restored_muon) < first
