import dataclasses
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch

from sts2rl import ckpt_io as ck
from sts2rl import optim_setup as opt
from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.optim_step import guarded_step
from sts2rl.ppo_step import risk_loss
from tests.support.architecture import A1, RUN9, SMALL, batch, v4_obs
from tests.support.tactical_calc import attach_tc
from tests.support.value import assert_identical

pytestmark = pytest.mark.integration
CPU = torch.device("cpu")


def test_off_bitwise_against_v4(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    source = subprocess.run(["git", "show", "40f3e7b:python/sts2rl/model.py"], cwd=root, capture_output=True)
    if source.returncode:
        pytest.skip("v4 커밋이 없는 체크아웃")
    v4 = types.ModuleType("sts2rl._model_v4")
    v4.__package__ = "sts2rl"
    monkeypatch.setitem(sys.modules, v4.__name__, v4)
    exec(compile(source.stdout, "model_v4.py", "exec"), v4.__dict__)
    results = []
    for model, config in ((v4.PolicyValueNet, v4.ModelConfig), (PolicyValueNet, ModelConfig)):
        torch.manual_seed(37)
        net = model(config(**SMALL, **RUN9, **A1))
        logits, value, _, ex = net.forward_all(batch(*v4_obs()))
        outputs = (logits, value, ex["v_pub"], ex["aux"], ex["surv"])
        sum(x[x.isfinite()].square().mean() for x in outputs).backward()
        results.append((net.state_dict(), outputs, {n: p.grad for n, p in net.named_parameters()}))
    assert_identical(*results)


def build(net, cfg, path):
    plan = opt.plan_ownership(net, cfg)
    groups = plan.param_groups(net)
    adam, _ = opt.build_adam(net, cfg, plan, CPU)
    rs = ck.load_resume(net, adam, groups, cfg, path, CPU, 0)
    main, muon, _, _ = opt.finish_optimizers(net, adam, cfg, plan, groups, plan.group(net, "ca"), rs.blob, rs.cn_remap)
    main.no_step_params = plan.no_step(net)
    surv = opt.build_opt_surv(net, plan)
    ck.restore_surv(net, surv, rs.blob)
    return plan, main, muon, surv, rs


def test_lossless_full(tmp_path):
    path = tmp_path / "latest.pt"
    mc = ModelConfig(**dict(SMALL, **RUN9, **A1, domain_calc=True, tactical_calc=1) | {"d": 64})
    cfg = TrainConfig(model=mc, optimizer="muon", sf_adam=True, sf_muon=True, survival_coef=.1, opt_warmup=150)
    old = PolicyValueNet(mc)
    _, main, muon, surv, _ = build(old, cfg, path)
    sum(p.mean() for p in old.parameters()).backward()
    assert not guarded_step(old, main, cfg.max_grad_norm)
    old.surv_head(torch.randn(3, mc.d)).square().mean().backward()
    surv.step()
    ema = {n: p.detach() * .99 for n, p in old.named_parameters()}
    ck.save_checkpoint(path, old, main, cfg, 10000, 1., 10000, extra=dict(
        ema_state=ema, opt_sf=main.state_dict(), muon=muon.state_dict(), opt_surv=surv.state_dict()))
    check_transition(path, old, cfg)


@pytest.mark.skipif(not os.getenv("V5_FULL"), reason="V5_FULL에 실제 풀 체크포인트 경로 지정")
def test_real_v10000():
    path = Path(os.environ["V5_FULL"])
    blob = torch.load(path, weights_only=False, map_location=CPU)
    raw = dict(blob["config"])
    cfg = TrainConfig(model=ModelConfig(**raw.pop("model")), **raw)
    old = PolicyValueNet(cfg.model)
    old.load_state_dict(blob["state"])
    check_transition(path, old, cfg)


def check_transition(path, old, cfg):
    cfg.model = dataclasses.replace(old.cfg, survival_mode="hazard", combat_aux_v5=True, cand_room_head=True)
    net = PolicyValueNet(cfg.model)
    plan, main, muon, surv, rs = build(net, cfg, path)
    blob = torch.load(path, weights_only=False, map_location=CPU)
    assert plan.group_names()[-2:] == ("aux_v5", "cand_room")
    assert not any(n.startswith(("cand_room.", "value_aux_v5.")) for n in plan.names(opt.MUON))
    assert_identical(blob["muon"], muon.state_dict())
    assert_identical(blob["opt_sf"]["state"], main.state_dict()["state"])
    assert_identical(blob["opt_sf"]["param_groups"], main.state_dict()["param_groups"][:-2])
    for before, after in [(blob["state"], net.state_dict()), (blob.get("ema", blob.get("ema_state")), rs.ema_loaded)]:
        for k, v in before.items():
            if k.startswith("surv_head.2."):
                assert_identical(v[:4], after[k][:4])
                assert (after[k][4:] == (0 if k.endswith("weight") else -4.6)).all()
            else:
                assert_identical(v, after[k])
    if "opt_surv" in blob:
        expected = blob["opt_surv"]
        for idx in expected["param_groups"][0]["params"][-2:]:
            for key in ("exp_avg", "exp_avg_sq"):
                expected["state"][idx][key][4:] = 0
        assert_identical(expected, surv.state_dict())
    obs, modes = v4_obs()
    b = batch(attach_tc(obs), modes)
    with torch.no_grad():
        lg, v, _, ex = old.forward_all(b)
        lg2, v2, _, ex2 = net.forward_all(b)
        assert_identical((lg, v, ex["v_pub"], ex["aux"], ex["surv"][:, :4]),
                         (lg2, v2, ex2["v_pub"], ex2["aux"], ex2["surv"][:, :4]))
    for step in range(3):
        opt.warmup_v5(main, cfg, rs.version + step, cfg.lr)
        assert all(g["lr"] == pytest.approx((cfg.sf_lr or cfg.lr) * (.1 + .9*(step+1)/cfg.opt_warmup))
                   for g in main.param_groups[-2:])
        main.zero_grad(set_to_none=True)
        ex = net.forward_all(b)[3]
        loss = sum(risk_loss(ex[k], torch.ones(len(ex[k]), width)) for k, width in (("aux_v5", 3), ("cand_room", 4)))
        assert loss.isfinite()
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for group in main.param_groups[-2:] for p in group["params"])
        main.step()
    for head in (net.value_aux_v5, net.cand_room):
        assert head[-1].weight.count_nonzero()


def test_sts2eval_optional_heads(tmp_path):
    from sts2eval.policy import PolicyRunner
    from tests.support.checkpoints import mixed, small_net, write_ckpt

    path = tmp_path / "risk.pt"
    net = small_net(public_value_head=True, survival_head=True, survival_mode="hazard",
                    cand_room_head=True, combat_aux_v5=True)
    write_ckpt(path, net)
    runner = PolicyRunner.from_checkpoint(path)
    obs, kinds = mixed()
    plain = runner.forward(obs, kinds)
    full = runner.forward(obs, kinds, want=("surv", "aux_v5", "cand_room"))
    assert (plain.logits == full.logits).all() and (plain.value == full.value).all()
    assert full.extras["aux_v5"].shape == (len(obs), 2)
    assert full.extras["cand_room"].shape == (sum(len(o.cand_ints) for o in obs), 4)
    assert full.extras["surv"].shape == (len(obs), 60)


def test_onnx_public_only(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from sts2eval.export_onnx import export_onnx
    from sts2rl.actor_cg import StaticBatch
    from tests.support.architecture import net_of

    net = net_of(**A1, combat_aux_v5=True, cand_room_head=True, survival_mode="hazard")
    obs, modes = v4_obs()
    b = batch(obs[:2], modes[:2])
    static = StaticBatch(b, (2, 64, 128, 512, 32), CPU)
    static.copy(b)
    path = tmp_path / "public.onnx"
    export_onnx(net, static.inputs, path)
    assert not any("value_pub_hl" in w.name or "phi_mlp" in w.name for w in onnx.load(path).graph.initializer)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    assert model.get_modelmeta().custom_metadata_map["surv_mode"] == "hazard"
    assert [x.name for x in model.get_outputs()] == ["logits", "v_pub", "surv", "aux_v5", "cand_room"]
    inputs = {i.name: static.inputs[i.name].numpy() for i in model.get_inputs()}
    assert not any(k.startswith(("draw_", "priv_", "fut_")) for k in inputs)
    lg, v, _, ex = net.forward_all(static.inputs)
    expected = [lg, v, ex["surv"], ex["aux_v5"], ex["cand_room"]]
    for a, y in zip(model.run(None, inputs), expected, strict=True):
        torch.testing.assert_close(torch.from_numpy(a), y, atol=1e-5, rtol=0)


@pytest.mark.skipif(not os.getenv("V5_HAZARD_FULL"), reason="V5_HAZARD_FULL에 기존 hazard 풀 체크포인트 경로 지정")
@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("combat_detach", [True, False])
def test_real_hazard_resume(detach, combat_detach):
    from sts2rl.content import with_catalog

    path = Path(os.environ["V5_HAZARD_FULL"])
    blob = torch.load(path, map_location=CPU, weights_only=False)
    raw = dict(blob["config"])
    cfg = TrainConfig(model=ModelConfig(**raw.pop("model")), **raw)
    assert cfg.model.survival_mode == "hazard" and cfg.model.cand_room_head
    cfg.model.cand_room_detach = detach
    cfg.model.combat_aux_v5_detach = combat_detach
    net = with_catalog(PolicyValueNet(cfg.model), cfg.game_version)
    net.load_state_dict(blob["state"], strict=True)
    _, main, muon, surv, rs = build(net, cfg, path)
    assert rs.version == blob["version"]
    assert_identical(blob["state"], net.state_dict())
    assert_identical(blob["ema"], rs.ema_loaded)
    assert_identical(blob["opt_sf"]["state"], main.state_dict()["state"])
    assert_identical(blob["muon"], muon.state_dict())
    assert_identical(blob["opt_surv"], surv.state_dict())


@pytest.mark.parametrize("combat_detach,room_detach", [(True, False), (False, True), (False, False)])
def test_v5_joint_three_ppo_steps(tmp_path, monkeypatch, combat_detach, room_detach):
    import json
    from sts2rl import train
    from tests.support import synthetic_train as synth

    def replay(*args, **kwargs):
        prepared = synth.replay_batch(*args, **kwargs)
        prepared.per_step["risk_y"][:] = [1., 1., .3]
        prepared.per_step["room_y"][:] = [1., 1., .3, 0.]
        return prepared

    monkeypatch.setattr(train, "collect_and_prep", replay)
    cfg = dict(actors=0, eval_runs=0, learner_threads=1, batch_steps=32, total_steps=96,
               minibatch=32, epochs=1, phi_coef=0, survival_coef=.1,
               model=dict(d=32, heads=2, layers=1, unified_cand=True, survival_head=True,
                          survival_mode="hazard", cand_room_head=True, cand_room_detach=room_detach,
                          combat_aux_v5=True, combat_aux_v5_detach=combat_detach))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    run = tmp_path / "run"
    with synth.training_session(monkeypatch):
        train.main(["--config", str(path), "--learner-device", "cpu", "--run-dir", str(run)])
    logs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(logs) == 3
    assert all(not row["nan_skipped"] and row["cand_room_n"] == row["aux_v5_n"] == 32 for row in logs)
    blob = torch.load(run / "latest.pt", map_location=CPU, weights_only=False)
    model = blob["config"]["model"]
    assert model.get("cand_room_detach", True) is room_detach
    assert model.get("combat_aux_v5_detach", True) is combat_detach
    assert blob["state"]["value_aux_v5.2.weight"].count_nonzero()
    assert blob["state"]["cand_room.2.weight"].count_nonzero()
    assert all(t.isfinite().all() for t in blob["state"].values())
