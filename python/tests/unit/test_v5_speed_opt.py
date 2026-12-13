"""v5 학습 전용 경로와 변경 전 커밋의 출력·기울기·재개 비교. -s -m perf 로 CPU 시간 출력."""
import copy
import subprocess
import sys
import types
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pytest
import torch

from sts2rl import aux_phases, ckpt_io, ddp, optim_setup, ppo_step
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.model import ModelConfig, PolicyValueNet, _risk_head
from tests.support.architecture import A1, RUN9, SMALL, batch, net_of, no_cand_frame, rich_combat_frame
from tests.support.tactical_calc import _restore_globals  # noqa: F401

pytestmark = pytest.mark.unit
CPU = torch.device("cpu")
V5 = dict(**A1, combat_aux_v5=True, cand_room_head=True, survival_mode="hazard")


def previous(monkeypatch, name, commit="9735820"):
    root = Path(__file__).resolve().parents[3]
    src = subprocess.run(["git", "show", f"{commit}:python/sts2rl/{name}.py"], cwd=root, capture_output=True)
    if src.returncode:
        pytest.skip(f"{commit} 이력이 없는 체크아웃")
    mod = types.ModuleType(f"sts2rl._{name}_{commit}")
    mod.__package__ = "sts2rl"
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(src.stdout, mod.__name__ + ".py", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("empty", [False, True])
def test_selected_room_and_risk_gradients(monkeypatch, empty):
    prev = previous(monkeypatch, "ppo_step")
    net = net_of(**V5).train()
    obs = [no_cand_frame()] * 3 if empty else [rich_combat_frame(), no_cand_frame(), rich_combat_frame(2)]
    b = batch(obs, [1] * 3)
    a = torch.tensor([2, 0, 1])
    b["room_y"] = torch.tensor([[1., 1., .3, 0.], [1., 0., .4, 1.], [-1., 1., .5, 1.]])
    risk = torch.tensor([[1., 0., .3], [0., 1., .4], [1., 1., .2]])
    rows = ppo_step.chosen_cand_rows(b["cand_step"], a, len(a))
    ref = net.forward_all(b)[3]
    out = net.forward_all(b, ppo=True, room_rows=rows)[3]
    assert "surv" in ref and "surv" not in out
    old = prev.room_predictions(ref["cand_room"], b, a)
    new = ppo_step.room_predictions(out["cand_room"], b, a, selected_rows=rows)
    torch.testing.assert_close(new, old, atol=1e-6, rtol=0)
    params = [*net.cand_room.parameters(), *net.value_aux_v5.parameters()]
    for den in (None, torch.tensor(2 / 3)):
        x = prev.risk_loss(*old, den) + prev.risk_loss(ref["aux_v5"], risk, den)
        y = ppo_step.risk_loss(*new, den) + ppo_step.risk_loss(out["aux_v5"], risk, den)
        torch.testing.assert_close(x, y, atol=1e-6, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(x, params, retain_graph=True),
                                   torch.autograd.grad(y, params, retain_graph=True), atol=1e-6, rtol=0)


@pytest.mark.parametrize("keys", [("risk_y",), ("room_y",), ("risk_y", "room_y")])
def test_counts_host_and_collective(monkeypatch, keys):
    rag = Ragged.from_obs([rich_combat_frame()] * 5, np.ones(5, np.int32))
    ps = dict(ppo_w=np.ones(5, np.float32), ppo_klw=np.ones(5, np.float32))
    for k in keys:
        ps[k] = np.array([1, -1, 0, 1, 1] if k == "room_y" else [-1, 1, 1, 0, 0], np.float32)[:, None]
    idx = np.array([4, 3, 0, 1])
    host = ddp.host_batch_counts(ddp.host_count_columns(rag, ps), idx)
    calls = []
    monkeypatch.setattr(ddp.dist, "all_reduce", calls.append)
    for shard in (idx[:2], idx[2:], idx[:0]):
        b = {k: torch.from_numpy(v[shard]) for k, v in ps.items()}
        b.update(macro=torch.zeros(len(shard)), decision=torch.from_numpy(rag.header[shard, 1]))
        ddp.batch_counts(b if len(shard) else None, CPU, v5=True)
    assert len(calls) == 3
    np.testing.assert_array_equal(sum(calls).numpy(), host)
    assert tuple(host[-2:]) == (int("risk_y" in keys), 3 * int("room_y" in keys))


def hazard_case(n):
    net = net_of(randomize=False, **V5).train()
    cfg = TrainConfig(model=net.cfg, survival_coef=.1)
    opt = optim_setup.build_opt_surv(net, optim_setup.plan_ownership(net, cfg))
    frames = [Ragged.from_obs([rich_combat_frame(j) for j in range(i)], np.ones(i, np.int32)) for i in (1, 2)]
    items = [(frames[i % 2], np.ones(4) if i % 3 == 0 else np.zeros(4), 49 if i % 3 == 0 else 22, i % 3 != 0) for i in range(n)]
    return net, opt, items, cfg, CPU


def test_hazard_chunks_optimizer_and_convergence(monkeypatch):
    prev = previous(monkeypatch, "aux_phases")
    z = torch.randn(5, 60, requires_grad=True)
    args = (z, torch.arange(5), torch.arange(5) * 10, torch.ones(5))
    x, y = prev.hazard_loss(*args), aux_phases.hazard_loss(*args)
    assert torch.equal(x, y) and torch.equal(torch.autograd.grad(x, z)[0], torch.autograd.grad(y, z)[0])
    # 승리 라벨 손실은 바뀌었으므로 양쪽에서 동일한 손실로 인코딩·갱신만 비교한다.
    prev.hazard_loss = aux_phases.hazard_loss
    case = hazard_case(97)
    original = copy.deepcopy(case)
    ref = prev.surv_update(*original)
    cur = aux_phases.hazard_update(*case, max_frames=71)
    assert cur == pytest.approx(ref, abs=1e-6)
    assert cur["surv_n"] == 145 and cur["surv_buf"] == 97
    torch.testing.assert_close(case[0].surv_head.state_dict(), original[0].surv_head.state_dict(), atol=1e-6, rtol=0)
    torch.testing.assert_close(case[1].state_dict(), original[1].state_dict(), atol=1e-6, rtol=0)
    assert all(s["step"] == 4 for s in case[1].state.values())
    for _ in range(3):
        final = aux_phases.surv_update(*case)
    assert all(final[k] < cur[k] for k in ("loss_surv_floor", "loss_surv_ms"))


@pytest.mark.parametrize("combat_detach,room_detach", [(True, True), (False, True), (False, False)])
def test_v5_full_and_ema_resume(tmp_path, monkeypatch, combat_detach, room_detach):
    old = previous(monkeypatch, "model")
    mc = ModelConfig(**SMALL, **RUN9, **V5)
    cfg = TrainConfig(model=mc, survival_coef=.1)
    net = old.PolicyValueNet(old.ModelConfig(**cfg.to_dict()["model"]))
    plan = optim_setup.plan_ownership(net, cfg)
    main, _ = optim_setup.build_adam(net, cfg, plan, CPU)
    opt = optim_setup.build_opt_surv(net, plan)
    net.surv_head(torch.randn(3, mc.d)).sum().backward()
    opt.step()
    main.zero_grad(set_to_none=True)
    net.value_aux_v5(torch.randn(4, mc.d)).sum().backward()
    main.step()
    path = tmp_path / "v10400_full.pt"
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    ckpt_io.save_checkpoint(path, net, main, cfg, 10400, .1, 10000,
                            extra=dict(opt_surv=opt.state_dict(), ema_state=ema))
    mc.combat_aux_v5_detach = combat_detach
    mc.cand_room_detach = room_detach
    new = PolicyValueNet(mc)
    new.load_state_dict(net.state_dict(), strict=True)
    plan = optim_setup.plan_ownership(new, cfg)
    adam, _ = optim_setup.build_adam(new, cfg, plan, CPU)
    surv = optim_setup.build_opt_surv(new, plan)
    rs = ckpt_io.load_resume(new, adam, plan.param_groups(new), cfg, path, CPU, 0)
    ckpt_io.restore_surv(new, surv, rs.blob)
    assert rs.version == 10400
    for a, b in ((net, new), (main, adam), (opt, surv)):
        torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
    new.load_state_dict(rs.blob["ema_state"], strict=True)


@pytest.mark.slow
@pytest.mark.parametrize("detach", [True, False])
@pytest.mark.parametrize("combat_detach", [True, False])
def test_compile_graph_breaks(monkeypatch, detach, combat_detach):
    v4 = previous(monkeypatch, "model", "40f3e7b")
    nets = [v4.PolicyValueNet(v4.ModelConfig(**SMALL, **RUN9, **A1)),
            net_of(**V5, cand_room_detach=detach, combat_aux_v5_detach=combat_detach).train()]
    b = batch([rich_combat_frame(i) for i in range(3)], [1] * 3)
    b["dense_width_ref"] = torch.empty(b["ca_dense_W"], 0)
    b["cand_feats"][:, :4] = .25
    rows = torch.tensor([0, 5, 10])
    breaks = []
    for net, kw in zip(nets, [{}, dict(ppo=True, room_rows=rows)]):
        report = torch._dynamo.explain(net.forward_all)(b, **kw)
        assert report.graph_count > 0
        breaks.append(report.graph_break_count)
    print("Dynamo graph breaks v4/v5", breaks)
    assert breaks[1] == 0
    run = torch.compile(nets[1].forward_all, dynamic=True, fullgraph=True, backend="eager")
    result = run(b, ppo=True, room_rows=rows)[3]
    torch.testing.assert_close(result["cand_room"], nets[1].forward_all(b)[3]["cand_room"][rows])
    result["aux_v5"].sum().backward(retain_graph=True)
    grads = [p.grad for p in nets[1].encoder.parameters()]
    if combat_detach:
        assert all(g is None for g in grads)
    else:
        assert any(g is not None and g.abs().sum() > 0 for g in grads)
    nets[1].zero_grad(set_to_none=True)
    result["cand_room"].sum().backward()
    grad = nets[1].cand_feat.weight.grad
    if detach:
        assert grad is None
    else:
        assert grad is not None and grad.abs().sum() > 0


@pytest.mark.slow
@pytest.mark.perf
def test_cpu_microbench(monkeypatch):
    old = previous(monkeypatch, "aux_phases")
    prev = previous(monkeypatch, "ppo_step")
    case = hazard_case(512)
    before = copy.deepcopy(case)

    def compare(name, baseline, optimized):
        times = [[], []]
        for i in range(6):
            for j in (i % 2, 1 - i % 2):
                t = perf_counter()
                (baseline, optimized)[j]()
                if i:
                    times[j].append((perf_counter() - t) * 1000)
        a, b = map(median, times)
        print(f"{name} {a:.3f} ms -> {b:.3f} ms ({a/b:.3f}x)")

    compare("hazard 512 segments / 768 frames", lambda: old.surv_update(*before), lambda: aux_phases.surv_update(*case))
    n, d, width = 1024, 256, 10
    zc = torch.randn(n * width, 4 * d)
    g = torch.randn(n, d)
    room, risk = _risk_head(2 * d, 4), _risk_head(d, 2)
    a = torch.randint(width, (n,))
    b = dict(cand_step=torch.arange(n).repeat_interleave(width), cand_slot=torch.arange(width).repeat(n),
             width=width, room_y=torch.rand(n, 4), risk_y=torch.rand(n, 3))
    b["room_y"][:, 0] = (torch.arange(n) % 10 == 0)
    idx = np.arange(n)
    labels = [b[k].numpy() for k in ("risk_y", "room_y")]
    cols = np.ones((n, 8))
    cols[:, 6:] = np.stack([y[:, 0] > 0 for y in labels], axis=1)

    def step(fast):
        room.zero_grad(set_to_none=True)
        risk.zero_grad(set_to_none=True)
        rows = ppo_step.chosen_cand_rows(b["cand_step"], a, n)
        counts = ddp.host_batch_counts(cols if fast else cols[:, :6], idx)
        if fast:
            feat = zc.detach()[:, 2*d:].index_select(0, rows.clamp_min(0))
            pred = room(torch.cat((feat[:, d:], feat[:, :d]), -1))
            args = ppo_step.room_predictions(pred, b, a, selected_rows=rows)
            nr, nm = torch.from_numpy(counts[7:]).clamp_min(1)
        else:
            pred = room(torch.cat((zc[:, 3*d:], zc[:, 2*d:3*d]), -1).detach())
            args = prev.room_predictions(pred, b, a)
            nr, nm = (max(1, np.count_nonzero(y[idx, 0] > 0)) for y in labels)
        loss = ppo_step.risk_loss(risk(g), b["risk_y"], nr) + ppo_step.risk_loss(*args, nm)
        loss.backward()
        return loss.detach()

    torch.testing.assert_close(step(False), step(True))
    compare("room+risk fwd+bwd 1024x10 d256", lambda: step(False), lambda: step(True))


@pytest.mark.slow
def test_three_rank_hazard_and_ppo(tmp_path, monkeypatch):
    import json
    from sts2rl import train
    from tests.support import synthetic_train as synth
    from tests.support.processes import use_cpu_workers

    use_cpu_workers(monkeypatch)

    packed = aux_phases.pack_hazard(hazard_case(35)[2])

    def replay(*args, **kwargs):
        batch = synth.replay_batch(*args, **kwargs)
        batch.new_surv = packed
        for k in ("room_y", "risk_y"):
            batch.per_step[k][:, 0] = np.arange(batch.N) % 3 == 0
        return batch

    monkeypatch.setattr(train, "collect_and_prep", replay)
    config = dict(actors=0, eval_runs=0, learner_threads=1, batch_steps=34, total_steps=34, minibatch=33,
                  grad_accum=2, epochs=1, phi_coef=0, survival_coef=.1, fh_coef=.2,
                  model=dict(d=32, heads=2, layers=1, unified_cand=True, future_head=True, survival_head=True,
                             survival_mode="hazard", combat_aux_v5=True, cand_room_head=True))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    results = []
    with synth.training_session(monkeypatch):
        for devices in ("cpu", "cpu,cpu,cpu"):
            np.random.seed(9876)
            run = tmp_path / devices
            train.main(["--config", str(path), "--learner-device", devices, "--run-dir", str(run)])
            log = json.loads((run / "log.jsonl").read_text().splitlines()[-1])
            assert log["surv_n"] == 52 and log["surv_buf"] == 35 and not log["nan_skipped"]
            results.append(torch.load(run / "latest.pt", weights_only=False))
    torch.testing.assert_close(results[0]["opt_surv"], results[1]["opt_surv"], atol=1e-5, rtol=0)
    for k, v in results[0]["state"].items():
        if k.startswith(("surv_head.", "cand_room.", "value_aux_v5.")):
            torch.testing.assert_close(v, results[1]["state"][k], atol=1e-5, rtol=0)


def test_hazard_shared_manifest_only_completed_runs():
    import os
    from sts2rl import prep, prep_worker
    from tests.support.batches import ListSource, make_cfg, make_items

    items = make_items(n_groups=12, n_combat=10)
    runs = [x for _, _, x in items if x["mode"] == prep.MODE_RUN]
    first = runs[0]
    for x in runs[:6]:
        x.update(segment=False, surv_ragged=x["ragged"])
    first.update(start_act=2, win=True, floor=51)
    runs[1].update(segment=True)
    runs[2].update(stuck=True)
    runs[3].update(win=False, floor=50, final_act=2)
    runs[4].update(win=True, floor=99)
    runs[5].update(win=False, floor=-1)
    first["vers"].fill(0)
    first["ragged"].header[:, 7] = 42
    cfg = make_cfg(batch_steps=150, survival_coef=.1, long_keep_steps=0, macro_cross_segment=False)
    cfg.model.survival_head = True
    cfg.model.survival_mode = "hazard"
    batch = prep.collect_and_prep(prep.PrepState(), ListSource(items), 10, cfg)
    np.testing.assert_array_equal(batch.new_surv["ends"], [[51, 0], [50, 1], [54, 0], [0, 1]])
    np.testing.assert_array_equal(batch.new_surv["targets"][:2], [[-1, -1, 1, 1], [1, 1, 0, 0]])
    assert 42 not in batch.data.header[batch.use, 7]
    assert 42 in batch.new_surv["rag"].header[:, 7]
    meta, owner = prep_worker.pack_batch(batch, f"sts2_v5_test_{os.getpid()}", min_bytes=1)
    try:
        restored = prep_worker.unpack_batch(meta, keep_manifest=True)
        try:
            shared = ddp.read_fields(ddp.share_batch(restored))["new_surv"]
            for key in ("sizes", "targets", "ends"):
                np.testing.assert_array_equal(shared[key], batch.new_surv[key])
            np.testing.assert_array_equal(shared["rag"].header, batch.new_surv["rag"].header)
        finally:
            restored.release()
    finally:
        owner.close()


@pytest.mark.parametrize("died", [False, True])
def test_hazard_small_batch_fallback(died):
    net, opt, items, cfg, device = hazard_case(1)
    cfg.ppg_every = cfg.phi_coef = 0
    rag = items[0][0]
    buf = aux_phases.pack_hazard([(rag, np.ones(4), 51, died)])
    for rank in range(3):
        assert aux_phases.distributed_hazard_features(net, buf, cfg, device, rank, 3) is None
        assert aux_phases.distributed_hazard_features(net, [], cfg, device, rank, 3) is None
    assert aux_phases.hazard_update(net, opt, [], cfg, device) == {}
    stats = aux_phases.hazard_update(net, opt, buf, cfg, device)
    assert stats["surv_n"] == 1 and np.isfinite(stats["loss_surv_floor"])
    assert (net.surv_head[-1].bias.grad[-1] == 0).item() == died


def test_cand_room_detach_config(monkeypatch, tmp_path):
    import json
    old = previous(monkeypatch, "model", "3d8e541")
    old_cfg = previous(monkeypatch, "config", "3d8e541")
    for kw in ({}, V5):
        cfg = TrainConfig(model=ModelConfig(**kw))
        before = old_cfg.TrainConfig(model=old.ModelConfig(**kw))
        assert cfg.model.cand_room_detach
        assert json.dumps(cfg.to_dict()) == json.dumps(before.to_dict())
    for flag in ("--cand-room-detach", "--model-cand-room-detach"):
        cfg = TrainConfig.from_args(["--cand-room-head", flag, "false"])
        assert cfg.to_dict()["model"]["cand_room_detach"] is False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert not TrainConfig.from_args(["--config", str(path)]).model.cand_room_detach
    assert TrainConfig.from_args(["--config", str(path), "--cand-room-detach"]).model.cand_room_detach


def test_cand_room_detach_gradients(monkeypatch):
    from tests.support.value import assert_identical

    old = previous(monkeypatch, "model", "3d8e541")
    net = net_of(**V5).train()
    ref = old.PolicyValueNet(old.ModelConfig(**SMALL, **RUN9, **V5))
    ref.load_state_dict(net.state_dict(), strict=True)
    b = batch([rich_combat_frame(i) for i in range(3)], [1] * 3)
    b["cand_feats"][:, :4] = .25
    rows = torch.tensor([0, 5, 10])

    def step(model):
        model.zero_grad(set_to_none=True)
        lg, v, _, ex = model.forward_all(b, ppo=True, room_rows=rows)
        room = ex["cand_room"]
        ppo_step.risk_loss(room, torch.ones_like(room)).backward()
        return (lg, v, room), {n: p.grad for n, p in model.named_parameters()}

    before = step(ref)
    out, grads = step(net)
    assert_identical(before, (out, grads))
    assert all(g is None for n, g in grads.items() if not n.startswith("cand_room."))
    net.cfg.cand_room_detach = False
    joint, grads = step(net)
    assert_identical(out, joint)
    for prefix in ("encoder.", "cand_feat.", "cand_room."):
        assert any(g is not None and g.abs().sum() > 0 for n, g in grads.items() if n.startswith(prefix))


@pytest.mark.parametrize("room_detach", [True, False])
def test_combat_aux_v5_detach_parity(monkeypatch, room_detach):
    import json
    from tests.support.value import assert_identical

    old = previous(monkeypatch, "model", "425bbad")
    old_cfg = previous(monkeypatch, "config", "425bbad")
    for kw in ({}, dict(**V5, cand_room_detach=room_detach)):
        cfg = TrainConfig(model=ModelConfig(**kw))
        before = old_cfg.TrainConfig(model=old.ModelConfig(**kw))
        assert cfg.model.combat_aux_v5_detach
        assert json.dumps(cfg.to_dict()) == json.dumps(before.to_dict())

    net = net_of(**V5, cand_room_detach=room_detach).train()
    ref = old.PolicyValueNet(old.ModelConfig(**TrainConfig(model=net.cfg).to_dict()["model"]))
    ref.load_state_dict(net.state_dict(), strict=True)
    b = batch([rich_combat_frame(i) for i in range(3)], [1] * 3)

    def step(model):
        outputs = model.forward_all(b, ppo=True)
        outputs[3]["aux_v5"].sum().backward()
        return outputs, {n: p.grad for n, p in model.named_parameters()}

    assert_identical(step(ref), step(net))
