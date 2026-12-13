from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2eval.export_onnx import PublicExport
from sts2eval.policy import Precision
from sts2eval.policy_batch import BatchPolicy
from sts2rl.actor_cg import CUDAGraphActorRunner
from sts2rl.actor_labels import risk_labels
from sts2rl.advantage import macro_defer
from sts2rl.aux_phases import hazard_loss, surv_update
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.model import decode_surv_hazard, decode_surv_hazard_expected_floor, decode_surv_softmax_renorm
from sts2rl.optim_setup import build_opt_surv, plan_ownership
from sts2rl.ppo_step import risk_loss, room_predictions
from tests.support.architecture import A1, batch, net_of, rich_combat_frame
from tests.support.tactical_calc import _restore_globals

pytestmark = pytest.mark.unit


def test_hazard_mask_and_decode():
    z = torch.zeros(3, 60, requires_grad=True)
    floor = torch.tensor([2, 53, 55])
    loss = hazard_loss(z, floor, torch.tensor([4, 53, 54]), torch.tensor([1, 0, 1]))
    assert loss.item() == pytest.approx(1.25 * np.log(2))
    loss.backward()
    expected = torch.zeros_like(z)
    expected[0, 6:9] = torch.tensor([.1, .1, -.1])
    expected[1, 57:59] = .1
    expected[1, -1] = .25 * (.5 - .8)
    torch.testing.assert_close(z.grad, expected)
    s, die = decode_surv_hazard(z, floor)
    assert s[0, :5].tolist() == [1, 1, .5, .25, .125]
    assert die.tolist() == [.5, .5, 0]
    z = z.detach()
    z[0, 4] = 1000
    torch.testing.assert_close(decode_surv_softmax_renorm(z, floor), torch.tensor([1/54, 1/3, 0.]))


def test_risk_loss_and_chosen_sparse_slot():
    b = dict(cand_step=torch.tensor([0, 0, 1]), cand_slot=torch.tensor([0, 3, 0]), width=4,
             room_y=torch.tensor([[1., 1., .2, 0.], [-1., 0., 0., 0.]]))
    p = torch.zeros(3, 4, requires_grad=True)
    loss = risk_loss(*room_predictions(p, b, torch.tensor([3, 0])))
    assert loss.item() == pytest.approx(2*np.log(2) + .175 + .18)
    loss.backward()
    torch.testing.assert_close(p.grad[1], torch.tensor([-.5, -1., -.9, .5]))
    assert not p.grad[[0, 2]].any()
    assert risk_loss(torch.tensor([[0., .3]]), torch.tensor([[1., 0., .2]])).item() == pytest.approx(np.log(2) + .01)


def frame(combat, hp, pots):
    o = rich_combat_frame()
    o.header[8:10] = hp, 100
    o.header[11] = combat
    o.tok_ints[o.tok_ints[:, 0] == 6, 0] = 1
    o.tok_ints[:pots, 0] = 6
    return o


def test_next_combat_and_cross_segment_coverage():
    o, a, b, end = frame(False, 90, 2), frame(True, 80, 2), frame(True, 68, 1), frame(False, 60, 1)
    y = risk_labels([o, o, a, b, end], None)
    np.testing.assert_allclose(y["risk_y"][2:4], [[1, 1, .2], [1, 0, .08]])
    np.testing.assert_allclose(y["room_y"][:2], [[1, 0, .2, 1]] * 2)
    assert y["room_y"][-1, 0] < 0
    assert not risk_labels([o, a], b)["room_y"].any()
    pending = {}

    def release(obs, after, segment):
        n = len(obs)
        item = dict(mode=1, gid="x", segment=segment, macro=np.array([not x.header[11] for x in obs]),
                    ragged=Ragged.from_obs(obs, np.ones(n, np.int32)), len=n, fresh=np.ones(n, bool),
                    **{k: np.zeros(n) for k in ("values", "rewards", "actions", "vers", "logp")},
                    **risk_labels(obs, after))
        return macro_defer(item, pending, 0, TrainConfig())
    assert release([o, o], o, True) is None
    rooms = release([o, a, b, end], None, False)["room_y"]
    assert (rooms[:, 0] > 0).mean() == .75
    np.testing.assert_allclose(rooms[:3], [[1, 0, .2, 1]] * 3)
    end.header[4:6] = 1, 0
    np.testing.assert_allclose(risk_labels([o, a], end)["room_y"][0], [1, 1, .8, 1])


def test_hazard_completed_runs_across_chunks():
    net = net_of(randomize=False, **A1, survival_mode="hazard")
    cfg = TrainConfig(model=net.cfg, survival_coef=.1)
    opt = build_opt_surv(net, plan_ownership(net, cfg))
    rag = Ragged.from_obs([rich_combat_frame()], np.ones(1, np.int32))
    items = [(rag, np.zeros(4), 50, True)] * 32 + [(rag, np.ones(4), 54, False)]
    stats = surv_update(net, opt, items, cfg, torch.device("cpu"))
    assert stats["surv_n"] == 33 and stats["loss_surv_ms"] > 0
    assert net.surv_head[-1].bias.grad[-1] < 0
    assert all(p.grad is None for n, p in net.named_parameters() if not n.startswith("surv_head."))


@pytest.mark.parametrize("unified", [False, True])
def test_actor_batch_and_public_export(unified):
    cfg = TrainConfig.from_args(["--combat-aux-v5", "--cand-room-head", "--survival-mode", "hazard"])
    assert cfg.model.combat_aux_v5 and cfg.model.cand_room_head and cfg.model.survival_mode == "hazard"
    net = net_of(randomize=False, **A1, combat_aux_v5=True, cand_room_head=True, unified_cand=unified, survival_mode="hazard")
    b = batch([rich_combat_frame()], [1])
    lg, v, _, ex = net.forward_all(b)
    assert ex["aux_v5"].shape == (1, 2) and ex["cand_room"].shape == (len(b["cand_step"]), 4)
    assert not ex["aux_v5"].any() and not ex["cand_room"].any()
    (ex["aux_v5"].sum() + ex["cand_room"].sum() + ex["surv"].sum()).backward()
    assert all(p.grad is None for n, p in net.named_parameters() if not n.startswith(("surv_head.", "value_aux_v5.", "cand_room.")))
    policy = SimpleNamespace(net=net, precision=Precision.FP32_STRICT, contract=SimpleNamespace(value_head="v_pub"))
    buckets = [(2, 64, 128, 512, 32)]
    called = []
    for head in (net.value_aux_v5, net.cand_room):
        head.register_forward_hook(lambda *args: called.append(True))
    torch.testing.assert_close(CUDAGraphActorRunner(net, buckets)(b)[0], lg, atol=1e-5, rtol=0)
    out = BatchPolicy(policy, buckets=buckets).runner(b)
    assert len(out) == 5
    torch.testing.assert_close(out[1], v, atol=1e-5, rtol=0)
    assert not called
    for head in (net.value_pub_hl, net.phi_mlp):
        head.register_forward_hook(lambda *args: pytest.fail("학습 전용 헤드 실행"))
    for skip in (True, False):
        export = PublicExport(net, b, skip_aux=skip)
        out = export(*(b[k] for k in export.inputs))
        assert len(out) == (2 if skip else 5)
        assert torch.equal(out[0], lg) and torch.equal(out[1], v)
        assert len(called) == (0 if skip else 2)


def test_expected_floor():
    z = torch.full((2, 3, 60), -1000.)
    z[..., -1] = torch.tensor([-1000., torch.logit(torch.tensor(.4)), -4.6])
    z[0, :, 4 + 32] = 1000.
    z[..., 4 + 7] = 1000.  # 현재 층보다 앞선 사망은 제외한다.
    exp, clear = decode_surv_hazard_expected_floor(z, 8)
    torch.testing.assert_close(clear, torch.tensor([[49., 51., 49.04976]]).expand(2, -1))
    torch.testing.assert_close(exp[0], torch.full((3,), 32.))
    torch.testing.assert_close(exp[1], clear[1])
    z[0, :, 4 + 32] = 0
    exp, _ = decode_surv_hazard_expected_floor(z, 8)
    torch.testing.assert_close(exp[0], (32 + clear[0]) / 2)


def test_hazard_calibration_mixed_clear_floors():
    # 각 집단 400런. 49층 20%, 연장 시 50층 25%, 51층 10%가 조건부로 사망한다.
    last = torch.tensor([49] * 400 + [49] * 80 + [50] * 80 + [51] * 240)
    died = torch.tensor([True] * 80 + [False] * 320 + [True] * 184 + [False] * 216)
    floor = torch.full_like(last, 49)
    x = torch.eye(2)
    head = torch.nn.Linear(2, 60, bias=False)
    torch.nn.init.zeros_(head.weight)
    opt = torch.optim.Adam(head.parameters(), lr=.25)
    for _ in range(200):
        opt.zero_grad()
        loss = hazard_loss(head(x).repeat_interleave(400, 0), floor, last, died)
        loss.backward()
        opt.step()
    logits = head(x).detach()
    h = logits[:, 4 + 49:-1].sigmoid()
    rates = torch.tensor([[.2, 0, 0, 0, 0, 0], [.2, .25, .1, 0, 0, 0]])
    cal = h[rates > 0] / rates[rates > 0]
    torch.testing.assert_close(cal, torch.ones_like(cal), atol=.1, rtol=0)
    assert h[rates == 0].max() < .01
    _, clear = decode_surv_hazard_expected_floor(logits, 49)
    torch.testing.assert_close(clear, torch.tensor([49., 51.]), atol=.05, rtol=0)
    print("cal", cal.tolist(), "clear", clear.tolist())


@pytest.mark.parametrize("room_detach", [True, False])
def test_combat_aux_v5_detach_gradients(room_detach):
    net = net_of(**A1, combat_aux_v5=True, cand_room_head=True, cand_room_detach=room_detach).train()
    b = batch([rich_combat_frame(i) for i in range(3)], [1] * 3)
    for detach in (True, False):
        net.cfg.combat_aux_v5_detach = detach
        net.zero_grad(set_to_none=True)
        pred = net.forward_all(b, ppo=True)[3]["aux_v5"]
        risk_loss(pred, torch.ones(3, 3)).backward()
        assert net.value_aux_v5[-1].weight.grad.abs().sum() > 0
        if detach:
            assert all(p.grad is None for n, p in net.named_parameters() if not n.startswith("value_aux_v5."))
        else:
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.encoder.parameters())


@pytest.mark.parametrize("flag", ["--combat-aux-v5-detach", "--model-combat-aux-v5-detach"])
def test_combat_aux_v5_detach_config(flag, tmp_path):
    import json

    cfg = TrainConfig.from_args(["--combat-aux-v5", flag, "false"])
    assert cfg.to_dict()["model"]["combat_aux_v5_detach"] is False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert not TrainConfig.from_args(["--config", str(path)]).model.combat_aux_v5_detach
    restored = TrainConfig.from_args(["--config", str(path), "--combat-aux-v5-detach"])
    assert "combat_aux_v5_detach" not in restored.to_dict()["model"]
