"""전투 종료 HP 분포 헤드: 무손실 웜스타트, 추론 체크포인트·러너·내보내기, 실제 학습 루프."""
import dataclasses
import json

import numpy as np
import pytest
import torch

from sts2eval.contract import ContractError, EvalContract
from sts2eval.export_onnx import PublicExport, export_onnx
from sts2eval.policy import PolicyRunner, Precision
from sts2rl import ckpt_io as ck
from sts2rl import optim_setup as opt
from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig, PolicyValueNet, decode_hp_dist
from sts2rl.optim_step import guarded_step
from sts2rl.ppo_step import hp_dist_loss
from sts2rl.transfer import init_weights
from tests.support.architecture import A1, RUN9, SMALL, batch, net_of, rich_combat_frame, v4_obs
from tests.support.checkpoints import mixed, small_net, write_ckpt
from tests.support.value import assert_identical

pytestmark = pytest.mark.integration
CPU = torch.device("cpu")


def build(net, cfg, path):
    """train.main의 M3–M5: 계획 → Adam → 재개 → SF-Adam·Muon → 소유권 단언."""
    plan = opt.plan_ownership(net, cfg)
    groups = plan.param_groups(net)
    adam, phi = opt.build_adam(net, cfg, plan, CPU)
    rs = ck.load_resume(net, adam, groups, cfg, path, CPU, 0)
    main, muon, _, _ = opt.finish_optimizers(net, adam, cfg, plan, groups, plan.group(net, "ca"), rs.blob, rs.cn_remap)
    del adam
    main.no_step_params = plan.no_step(net)
    surv = opt.build_opt_surv(net, plan)
    ck.restore_surv(net, surv, rs.blob)
    opt.verify_ownership(plan, net, main, muon=muon, opt_phi=phi, opt_surv=surv, fh_opt=opt.build_fh_opt(net, cfg, plan, CPU),
                         own_clip=plan.clip_groups(net))
    return plan, main, muon, surv, rs


def step(net, main, plan, cfg, b, hp_y=None):
    main.zero_grad(set_to_none=True)
    lg, v, _, ex = net.forward_all(b, ppo=True)
    loss = -lg.log_softmax(-1)[:, 0].mean() + v.square().mean() + ex["v_pub"].square().mean() + .1 * ex["aux_v5"].square().mean()
    if hp_y is not None:
        loss = loss + cfg.combat_hp_dist_coef * hp_dist_loss(ex["hp_dist"], hp_y, sigma=cfg.combat_hp_dist_sigma)
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    assert not guarded_step(net, main, cfg.max_grad_norm, plan.clip_groups(net))
    assert all(p.isfinite().all() for p in net.parameters())


@pytest.mark.parametrize("sf", [True, False])
@pytest.mark.parametrize("cx", [0, 16])
def test_lossless_warmstart(tmp_path, sf, cx):
    """V5 검사점(꺼짐) → 켬. cx가 있으면 새 그룹이 cx 앞에 끼어드는 경로다."""
    path = tmp_path / "latest.pt"
    mc = ModelConfig(**dict(SMALL, **RUN9, **A1, survival_mode="hazard", combat_aux_v5=True, cand_room_head=True, char_adapter=cx) | {"d": 64})
    cfg = TrainConfig(model=mc, optimizer="muon", sf_adam=sf, sf_muon=sf, survival_coef=.1, opt_warmup=20)
    b = batch([rich_combat_frame(i) for i in range(3)], [0, 1, 1]) if cx else batch(*v4_obs())      # cx는 모든 행에 캐릭터 기록이 있어야 한다
    torch.manual_seed(1)
    old = PolicyValueNet(mc).train()
    plan0, main0, muon0, surv0, _ = build(old, cfg, path)
    for _ in range(2):
        step(old, main0, plan0, cfg, b)
    old.surv_head(torch.randn(3, mc.d)).square().mean().backward()
    surv0.step()
    ema = {n: p.detach() * .99 for n, p in old.named_parameters()}
    ck.save_checkpoint(path, old, main0, cfg, 10000, 1., 10000, extra=dict(
        ema=ema, muon=muon0.state_dict(), opt_surv=surv0.state_dict(), **({"opt_sf": main0.state_dict()} if sf else {})))
    blob = torch.load(path, map_location=CPU, weights_only=False)
    assert "hp_dist" not in json.dumps(blob["config"])

    cfg.model = dataclasses.replace(mc, combat_hp_dist=True)
    torch.manual_seed(999)      # 새 망의 초기값이 달라도 검사점 값이 그대로 들어와야 한다
    net = PolicyValueNet(cfg.model).train()
    plan, main, muon, surv, rs = build(net, cfg, path)
    names = plan.group_names()
    at = names.index("hp_dist")
    assert names == plan0.group_names()[:at] + ("hp_dist",) + plan0.group_names()[at:]
    assert names[-1] == ("cx" if cx else "hp_dist")

    # 가중치, EMA, 옵티마이저 상태(이름 기준)가 비트 단위로 같다
    state = net.state_dict()
    assert_identical(blob["state"], {k: state[k] for k in blob["state"]})
    assert {k for k in state if k not in blob["state"]} == {f"hp_dist_head.{i}.{k}" for i in (0, 2) for k in ("weight", "bias")}
    assert_identical(blob["ema"], rs.ema_loaded)
    assert_identical(blob["muon"], muon.state_dict())
    assert_identical(blob["opt_surv"], surv.state_dict())
    params0, params = dict(old.named_parameters()), dict(net.named_parameters())
    for n in params0:
        assert_identical(main0.state.get(params0[n], {}), main.state.get(params[n], {}))
    new = main.param_groups[at]
    assert not any(p in main.state and main.state[p] and main.state[p].get("sf_steps", 0) for p in new["params"])
    assert new["v5_start"] == 10000
    if sf:
        assert new["k"] == 0 and new["weight_sum"] == 0
        kept = [g for i, g in enumerate(main.state_dict()["param_groups"]) if i != at]
        for g0, g in zip(blob["opt_sf"]["param_groups"], kept, strict=True):
            assert_identical({k: v for k, v in g0.items() if k != "params"}, {k: v for k, v in g.items() if k != "params"})

    # 첫 스텝 전 정책·가치·기존 헤드 출력 차이 0.0
    with torch.no_grad():
        x, y = old.forward_all(b), net.forward_all(b)
    assert not y[3].pop("hp_dist").any()
    assert_identical(x, y)

    hp_y = torch.tensor(([0, 12, 80, 255, -1, 41] * 4)[:len(y[0])])
    before = net.hp_dist_head[0].weight.detach().clone()
    for i in range(2):
        opt.warmup_v5(main, cfg, rs.version + i, cfg.lr)
        base = (cfg.sf_lr or cfg.lr) if sf else cfg.lr
        assert new["lr"] == pytest.approx(base * (.1 + .9 * (i + 1) / cfg.opt_warmup))
        step(net, main, plan, cfg, b, hp_y)
        assert all(p.grad is not None for p in new["params"])
    assert net.hp_dist_head[2].weight.any() and not torch.equal(before, net.hp_dist_head[0].weight)

    # 켠 상태로 저장하고 다시 이어도 그대로다
    ck.save_checkpoint(path, net, main, cfg, 10002, 1., 10000, extra=dict(
        muon=muon.state_dict(), opt_surv=surv.state_dict(), **({"opt_sf": main.state_dict()} if sf else {})))
    again = PolicyValueNet(cfg.model).train()
    _, main2, muon2, _, _ = build(again, cfg, path)
    assert_identical(net.state_dict(), again.state_dict())
    assert_identical(main.state_dict()["state"], main2.state_dict()["state"])
    assert_identical(muon.state_dict(), muon2.state_dict())


def test_transfer_and_load_state_allow_missing_head(tmp_path, capsys):
    from sts2rl.model_state import load_state

    old = net_of(**A1, combat_aux_v5=True, cand_room_head=True)
    cfg = TrainConfig(model=old.cfg)
    path = tmp_path / "init.pt"
    torch.save(dict(state=old.state_dict(), config=cfg.to_dict(), content_names=list(old.content_names)), path)
    cfg = TrainConfig(model=dataclasses.replace(old.cfg, combat_hp_dist=True), init_weights_from=str(path))
    b = batch(*v4_obs())
    for load in (lambda net: init_weights(net, cfg), lambda net: load_state(net, old.state_dict(), old.content_names)):
        net = PolicyValueNet(cfg.model).eval()
        load(net)
        with torch.no_grad():
            x, y = old.forward_all(b), net.forward_all(b)
        assert not y[3].pop("hp_dist").any()
        assert_identical(x, y)
    assert "'hp_dist_head': '신규'" in capsys.readouterr().out


def test_extract_runner_and_export(tmp_path):
    net = small_net(public_value_head=True, combat_hp_dist=True)
    blob = write_ckpt(tmp_path / "full.pt", net, kind="full")
    out = ck.extract_infer_checkpoint(blob, weights="sf_x")
    assert "opt" not in out and "hp_dist" in EvalContract.from_checkpoint(out).heads
    for k in ("hp_dist_head.0.weight", "hp_dist_head.0.bias", "hp_dist_head.2.weight", "hp_dist_head.2.bias"):
        assert torch.equal(out["state"][k], blob["sf_x"][k])
    path = tmp_path / "infer.pt"
    torch.save(out, path)
    runner = PolicyRunner.from_checkpoint(path)
    obs, kinds = mixed()
    plain = runner.forward(obs, kinds)
    full = runner.forward(obs, kinds, want=("v_pub", "hp_dist"))
    assert (plain.logits == full.logits).all() and (plain.value == full.value).all() and "hp_dist" not in plain.extras
    z = full.extras["hp_dist"]
    assert z.shape == (len(obs), 256) and z.dtype == np.float32 and full.extras["v_pub"].shape == (len(obs),)
    p_die, hp, _ = decode_hp_dist(torch.from_numpy(z))
    assert ((0 < p_die) & (p_die < 1)).all() and ((1 <= hp) & (hp <= 255)).all()

    from sts2rl.features import Ragged, collate_ragged
    b = collate_ragged(Ragged.from_obs(obs, np.array([int(k) for k in kinds])), **runner.contract.collate_kwargs()).to("cpu")
    wrapper = PublicExport(runner.net, b).eval()
    assert wrapper.outputs == ["logits", "v_pub", "hp_dist"]
    with torch.inference_mode():
        lg, v, hp_dist = wrapper(*(b[k] for k in wrapper.inputs))
    np.testing.assert_array_equal(lg.numpy(), full.logits)
    np.testing.assert_array_equal(hp_dist.numpy(), z)

    # bf16 트렁크에서도 분포 헤드는 fp32로 계산한다
    mixed_out = PolicyRunner.from_checkpoint(path, precision=Precision.BF16_TRUNK).forward(obs, kinds, want=("hp_dist",)).extras["hp_dist"]
    grid = torch.from_numpy(mixed_out)
    assert (grid.bfloat16().float() == grid).float().mean() < .5
    np.testing.assert_allclose(mixed_out, z, atol=.05)

    write_ckpt(path, small_net(public_value_head=True))
    with pytest.raises(ContractError, match="hp_dist"):
        PolicyRunner.from_checkpoint(path).forward(obs, kinds, want=("hp_dist",))


def test_onnx(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from sts2rl.actor_cg import StaticBatch

    net = net_of(**A1, survival_mode="hazard", combat_hp_dist=True)
    obs, modes = v4_obs()
    b = batch(obs[:2], modes[:2])
    static = StaticBatch(b, (2, 64, 128, 512, 32), CPU)
    static.copy(b)
    path = tmp_path / "public.onnx"
    export_onnx(net, static.inputs, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    assert [x.name for x in model.get_outputs()] == ["logits", "v_pub", "surv", "hp_dist"]
    got = model.run(None, {i.name: static.inputs[i.name].numpy() for i in model.get_inputs()})
    lg, v, _, ex = net.forward_all(static.inputs)
    for a, y in zip(got, (lg, v, ex["surv"], ex["hp_dist"]), strict=True):
        torch.testing.assert_close(torch.from_numpy(a), y.detach(), atol=1e-5, rtol=0)


def _train(tmp_path, monkeypatch, name, devices, versions, labels=None, **model):
    from sts2rl import train
    from tests.support import synthetic_train as synth

    def replay(*args, **kwargs):
        prepared = synth.replay_batch(*args, **kwargs)
        assert ("hp_end_y" in prepared.per_step) == bool(model.get("combat_hp_dist"))
        if labels is not None:
            col = prepared.per_step["hp_end_y"]
            assert col.dtype == np.int16 and (col == -1).all()      # 라벨 없는 옛 수집 항목의 기본값
            col[:] = np.resize(labels, len(col))
        return prepared

    monkeypatch.setattr(train, "collect_and_prep", replay)
    n = 34
    cfg = dict(actors=0, eval_runs=0, learner_threads=1, batch_steps=n, total_steps=n * versions, minibatch=17, epochs=1, phi_coef=0,
               combat_hp_dist_coef=.5, model=dict(d=32, heads=2, layers=1, unified_cand=True, **model))
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(cfg))
    run = tmp_path / name
    np.random.seed(9876)
    with synth.training_session(monkeypatch):
        train.main(["--config", str(path), "--learner-device", devices, "--run-dir", str(run)])
    return run, [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]


KEYS = ("hp_dist_n", "loss_hp_dist", "hp_dist_mae", "hp_dist_die_p", "hp_dist_die_y")
LABELS = np.array([0, 40, -1, 90, 255, -1, 12], np.int16)


def test_train_main_metrics_and_learning(tmp_path, monkeypatch):
    _, logs = _train(tmp_path, monkeypatch, "off", "cpu", 1)
    assert not any(k in logs[0] for k in KEYS)
    run, logs = _train(tmp_path, monkeypatch, "on", "cpu", 4, LABELS, combat_hp_dist=True)
    y = np.resize(LABELS, 34)
    assert len(logs) == 4
    for row in logs:
        assert not row["nan_skipped"] and all(np.isfinite(row[k]) for k in KEYS)
        assert row["hp_dist_n"] == (y >= 0).sum()
        assert row["hp_dist_die_y"] == pytest.approx((y == 0).sum() / (y >= 0).sum(), abs=1e-4)
    # 첫 버전의 첫 소배치는 균등 분포에서 시작한다
    assert logs[0]["loss_hp_dist"] == pytest.approx(np.log(256), abs=.05)
    assert logs[0]["hp_dist_mae"] == pytest.approx(np.abs(y[y > 0] - 128.).mean(), abs=2)
    assert logs[-1]["loss_hp_dist"] < logs[0]["loss_hp_dist"]
    blob = torch.load(run / "latest.pt", map_location=CPU, weights_only=False)
    assert blob["config"]["model"]["combat_hp_dist"] and blob["state"]["hp_dist_head.2.weight"].any()


@pytest.mark.slow
def test_two_rank_training_matches_single(tmp_path, monkeypatch):
    from tests.support.processes import use_cpu_workers

    use_cpu_workers(monkeypatch)
    results = [_train(tmp_path, monkeypatch, name, devices, 1, LABELS, combat_hp_dist=True)
               for name, devices in (("one", "cpu"), ("two", "cpu,cpu"))]
    one, two = (torch.load(run / "latest.pt", map_location=CPU, weights_only=False)["state"] for run, _ in results)
    for k in KEYS:
        assert results[0][1][0][k] == pytest.approx(results[1][1][0][k], rel=2e-3, abs=1e-4), k
    for k, v in one.items():
        if k.startswith("hp_dist_head."):
            torch.testing.assert_close(v, two[k], atol=1e-5, rtol=0)
