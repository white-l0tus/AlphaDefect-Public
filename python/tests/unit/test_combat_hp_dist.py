"""전투 종료 HP 분포 헤드(model.combat_hp_dist): 라벨, 목표 분포·손실·디코더, 그래디언트 경로, 설정, 꺼짐 동일성."""
import dataclasses
import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2eval.export_onnx import PublicExport
from sts2eval.policy import Precision
from sts2eval.policy_batch import BucketNet
from sts2rl import actor, ddp, optim_setup
from sts2rl.actor_cg import CUDAGraphActorRunner
from sts2rl.actor_labels import hp_dist_labels, risk_labels
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.model import HP_DIST_BINS, ModelConfig, PolicyValueNet, decode_hp_dist
from sts2rl.ppo_step import hp_dist_loss, hp_dist_stats, hp_dist_target
from sts2rl.traj_transport import decode_frame, encode
from tests.support.architecture import A1, RUN9, SMALL, batch, net_of, rich_combat_frame, v4_obs
from tests.support.tactical_calc import _restore_globals  # noqa: F401
from tests.support.value import assert_identical

pytestmark = pytest.mark.unit
CPU = torch.device("cpu")
BASE = "c567270"       # 이 헤드를 넣기 직전 커밋


def frame(combat, hp, *, floor=20, fight=0, done=False, win=False, stuck=False, max_hp=400):
    o = rich_combat_frame()
    h = o.header
    h[4], h[5], h[7], h[8], h[9], h[11], h[15], h[23] = done, win, floor, hp, max_hp, combat, stuck, fight
    return o


def previous(monkeypatch, name):
    root = Path(__file__).resolve().parents[3]
    src = subprocess.run(["git", "show", f"{BASE}:python/sts2rl/{name}.py"], cwd=root, capture_output=True)
    if src.returncode:
        pytest.skip(f"{BASE} 이력이 없는 체크아웃")
    mod = types.ModuleType(f"sts2rl._{name}_{BASE}")
    mod.__package__ = "sts2rl"
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(src.stdout, mod.__name__ + ".py", "exec"), mod.__dict__)
    return mod


# ---------------------------------------------------------------- 1. 라벨

@pytest.mark.parametrize("after,want", [
    (frame(0, 37), 37),                                     # 전투 뒤 비전투 프레임의 HP
    (frame(0, 80), 80),                                     # 전투 종료 회복: 지금 HP(60)보다 높다
    (frame(0, 254), 254), (frame(0, 255), 255), (frame(0, 399), 255),
    (frame(0, 0), 1),                                       # 생존은 사망 칸에 들어가지 않는다
    (frame(1, 33, floor=21), 33), (frame(1, 33, fight=1), 33),      # 층 또는 연속 전투 번호가 바뀌면 다른 전투
    (frame(0, 12, done=True), 0),                           # 패배: 프레임의 HP와 무관하게 0
    (frame(0, 0, done=True, win=True), 60),                 # 최종 승리 프레임의 HP는 연출값이라 마지막 결정 HP
    (None, -1), (frame(0, 37, stuck=True), -1), (frame(0, 0, done=True, stuck=True), -1), (frame(1, 37), -1),
])
def test_labels_fight_end(after, want):
    obs = [frame(0, 70), frame(1, 70), frame(1, 60)]
    y = hp_dist_labels(obs, after)
    assert y.dtype == np.int16 and y.nbytes == 2 * len(obs)
    assert y.tolist() == [-1, want, want]
    assert ((y >= 0) == (risk_labels(obs, after)["risk_y"][:, 0] > 0)).all()      # 유효 조건은 risk_labels와 같다


def test_labels_multi_fight_trajectory():
    obs = [frame(0, 70), frame(1, 70), frame(1, 66), frame(0, 72), frame(0, 72),          # 첫 전투 뒤 회복해 72
           frame(1, 72, floor=22), frame(1, 50, floor=22, fight=1), frame(1, 40, floor=22, fight=1),   # 연속 전투 둘
           frame(0, 41, floor=22), frame(1, 41, floor=23)]
    end = frame(0, 0, floor=23, done=True)
    assert hp_dist_labels(obs, end).tolist() == [-1, 72, 72, -1, -1, 50, 41, 41, -1, 0]
    assert hp_dist_labels(obs, None).tolist() == [-1, 72, 72, -1, -1, 50, 41, 41, -1, -1]
    assert ((hp_dist_labels(obs, end) >= 0) == (risk_labels(obs, end)["risk_y"][:, 0] > 0)).all()
    assert hp_dist_labels([], end).shape == (0,)


@pytest.mark.parametrize("on", [False, True])
def test_actor_item_and_transport(on):
    obs = [frame(1, 70), frame(1, 60)]
    t = actor.Trajectory(spec={"seed": "S"}, mode=actor.MODE_RUN, version=0)
    for o in obs:
        t.obs.append(o)
        for k in ("actions", "logp", "logp_mu", "values", "rewards", "phi", "vers", "nv", "sig"):
            getattr(t, k).append(0)
        for k in ("forced", "anc", "det"):
            getattr(t, k).append(False)
        t.temp.append(1.0)
    item = actor._steps(t, 0.0, frame(0, 55), ModelConfig(combat_hp_dist=on))
    assert ("hp_end_y" in item) is on
    if on:
        got = decode_frame(encode(("traj", 0, item)))[2]["hp_end_y"]
        assert got.dtype == np.int16 and got.tolist() == [55, 55]


# ---------------------------------------------------------------- 2. 목표 분포, 손실, 디코더

def test_target_atoms_and_normalization():
    y = torch.tensor([-1, 0, 1, 2, 60, 254, 255])
    for sigma in (1.0, .3, 4.0):
        q = hp_dist_target(y, sigma=sigma)
        assert q.shape == (7, HP_DIST_BINS) and (q >= 0).all()
        assert not q[0].any()
        assert torch.equal(q[1], torch.nn.functional.one_hot(torch.tensor(0), 256).float())
        assert (q[2:, 0] == 0).all()        # 생존 질량이 사망 칸으로 새지 않는다(정확히 0)
        torch.testing.assert_close(q[2:, 1:].sum(-1), torch.ones(5), atol=1e-6, rtol=0)
        assert q[2:].argmax(-1).tolist() == y[2:].tolist()
    assert torch.equal(hp_dist_target(y.view(1, 7).to(torch.int16)), hp_dist_target(y)[None])
    assert torch.equal(hp_dist_target(torch.tensor([300])), hp_dist_target(torch.tensor([255])))


@pytest.mark.parametrize("sigma", [0.0, -1.0])
def test_target_hard(sigma):
    y = torch.tensor([0, 1, 77, 255, -1])
    q = hp_dist_target(y, sigma=sigma)
    assert torch.equal(q[:4], torch.nn.functional.one_hot(y[:4], 256).float()) and not q[4].any()
    z = torch.randn(5, 256)
    torch.testing.assert_close(hp_dist_loss(z, y, sigma=sigma), torch.nn.functional.cross_entropy(z[:4], y[:4]))


def test_decode_recovers_mean_and_matches_formula():
    h = torch.arange(3, 253)
    p_die, hp, score = decode_hp_dist(hp_dist_target(h).clamp_min(1e-30).log())
    assert (hp - h).abs().max() < .05 and (score - h).abs().max() < .05 and p_die.max() < 1e-20
    z = torch.randn(4, 3, 256)
    p_die, hp, score = decode_hp_dist(z)
    p = z.softmax(-1)
    total = (p * torch.arange(256.)).sum(-1)
    torch.testing.assert_close(p_die, p[..., 0])
    torch.testing.assert_close(hp, total / (1 - p_die).clamp_min(1e-8))
    torch.testing.assert_close(score, -100 * p_die + total)
    # 사망 원자만 있을 때 -100점이고, 거의 확실한 사망에서도 조건부 HP가 생존 범위 안에 남는다
    sure = torch.zeros(1, 256); sure[0, 0] = 18.0
    p_die, hp, score = decode_hp_dist(sure)
    assert score.item() == pytest.approx(-100, abs=.01) and hp.item() == pytest.approx(128, abs=.01)


def test_loss_mask_denominator_and_gradients():
    y = torch.tensor([0, 30, -1, 200, -1], dtype=torch.int16)
    z = torch.randn(5, 256, requires_grad=True)
    loss = hp_dist_loss(z, y)
    rows = -(hp_dist_target(y) * z.log_softmax(-1)).sum(-1)
    torch.testing.assert_close(loss, rows[[0, 1, 3]].mean())
    loss.backward()
    assert not z.grad[[2, 4]].any() and z.grad[[0, 1, 3]].any(-1).all()
    # 라벨이 없는 샤드: 손실 0, 그래디언트는 0으로 연결
    z.grad = None
    empty = hp_dist_loss(z, torch.full((5,), -1))
    empty.backward()
    assert empty.item() == 0 and z.grad is not None and not z.grad.any()
    # 사망 행의 그래디언트는 생존 칸을 밀어내고 생존 행은 사망 칸을 밀어낸다
    z = torch.zeros(2, 256, requires_grad=True)
    hp_dist_loss(z, torch.tensor([0, 1])).backward()
    assert z.grad[0, 0] < 0 and (z.grad[0, 1:] > 0).all() and z.grad[1, 0] > 0


def test_ddp_denominator_matches_single_batch():
    """랭크별 (합 / (전역 라벨 수 / 랭크 수))의 그래디언트를 평균하면 한 배치의 그래디언트와 같다."""
    y = torch.tensor([5, -1, -1, 0, 90, 255, -1])
    z = torch.randn(7, 256, requires_grad=True)
    whole, = torch.autograd.grad(hp_dist_loss(z, y), z)
    parts = [ddp.shard_indices(np.arange(7), r, 3) for r in range(3)]
    den = (y >= 0).sum() / 3
    shards = sum(torch.autograd.grad(hp_dist_loss(z[i], y[i], den), z)[0] for i in map(torch.from_numpy, parts))
    torch.testing.assert_close(shards / 3, whole)


def test_count_columns_host_and_collective(monkeypatch):
    rag = Ragged.from_obs([rich_combat_frame()] * 5, np.ones(5, np.int32))
    ps = dict(ppo_w=np.ones(5, np.float32), ppo_klw=np.ones(5, np.float32), hp_end_y=np.array([0, -1, 7, 255, -1], np.int16))
    calls = []
    monkeypatch.setattr(ddp.dist, "all_reduce", calls.append)
    idx = np.array([4, 3, 0, 1])
    for extra in ({}, {"risk_y": np.ones((5, 3), np.float32), "room_y": np.ones((5, 4), np.float32)}):
        calls.clear()
        full = ps | extra
        host = ddp.host_batch_counts(ddp.host_count_columns(rag, full), idx)
        for shard in (idx[:2], idx[2:], idx[:0]):
            b = {k: torch.from_numpy(v[shard]) for k, v in full.items()}
            b.update(macro=torch.zeros(len(shard)), decision=torch.from_numpy(rag.header[shard, 1]))
            ddp.batch_counts(b if len(shard) else None, CPU, v5=bool(extra), hp_dist=True)
        np.testing.assert_array_equal(sum(calls).numpy(), host)
        counts = ddp.HpDistBatchCounts(*host)
        assert counts.hp_dist == 2 and counts.risk == counts.room == (4 if extra else 0)
        assert counts.anchor("all") == 4


def test_stats():
    y = torch.tensor([0, 10, -1])
    z = torch.full((3, 256), -50.0)
    z[0, 0] = z[1, 13] = z[2, 99] = 50.0
    assert hp_dist_stats(z, y, torch.tensor(2.5)).tolist() == pytest.approx([2, 2.5, 1, 3, 1, 1])


# ---------------------------------------------------------------- 3. 망

@pytest.mark.parametrize("detach", [False, True])
def test_gradient_reaches_trunk_only_without_detach(detach):
    net = net_of(**A1, combat_hp_dist=True, combat_hp_dist_detach=detach).train()
    ex = net.forward_all(batch(*v4_obs()), ppo=True)[3]
    hp_dist_loss(ex["hp_dist"], torch.arange(len(ex["hp_dist"])) * 20).backward()
    grads = {n: p.grad for n, p in net.named_parameters() if p.grad is not None and p.grad.any()}
    assert {n for n in grads if n.startswith("hp_dist_head.")} == {f"hp_dist_head.{i}.{k}" for i in (0, 2) for k in ("weight", "bias")}
    trunk = [n for n in grads if n.startswith("encoder.")]
    assert (not trunk and all(n.startswith("hp_dist_head.") for n in grads)) if detach else trunk
    assert not any(n.startswith(("priv_", "fut_", "value_", "cand_mlp")) for n in grads)


def test_public_input_only():
    """비공개 열(뽑을 더미 순서 등)을 바꾸어도 분포가 그대로다."""
    net = net_of(**A1, combat_hp_dist=True)
    obs, modes = v4_obs()
    with torch.no_grad():
        a = net.forward_all(batch(obs, modes), private_value=True)
        for o in obs:
            o.tok_priv[:] = np.random.default_rng(3).random(o.tok_priv.shape)
        b = net.forward_all(batch(obs, modes), private_value=True)
    assert torch.equal(a[3]["hp_dist"], b[3]["hp_dist"])


def test_actor_paths_skip_head_and_export_returns_it():
    net = net_of(**A1, combat_hp_dist=True)
    b = batch([rich_combat_frame()], [1])
    lg, v, _, ex = net.forward_all(b)
    calls = []
    net.hp_dist_head.register_forward_hook(lambda *_: calls.append(True))
    buckets = [(2, 64, 128, 512, 32)]
    net.forward_actor(b); net.forward_phi(b); net.forward_infer(b)
    CUDAGraphActorRunner(net, buckets)(b)
    policy = SimpleNamespace(net=net, precision=Precision.FP32_STRICT, contract=SimpleNamespace(value_head="v_pub"))
    out = BucketNet(policy, buckets)(b)
    assert len(out) == 6 and not calls
    skip = PublicExport(net, b, skip_aux=True)
    assert skip.outputs == ["logits", "v_pub"] and len(skip(*(b[k] for k in skip.inputs))) == 2 and not calls
    full = PublicExport(net, b)
    out = full(*(b[k] for k in full.inputs))
    assert full.outputs == ["logits", "v_pub", "surv", "hp_dist"] and len(calls) == 1
    assert torch.equal(out[0], lg) and torch.equal(out[1], v) and torch.equal(out[3], ex["hp_dist"])


@pytest.mark.parametrize("v5", [False, True])
def test_head_does_not_perturb_initialization_or_outputs(v5):
    kw = dict(**SMALL, **RUN9, **A1, char_adapter=8, **(dict(combat_aux_v5=True, cand_room_head=True) if v5 else {}))
    nets, rng = [], []
    for on in (False, True):
        torch.manual_seed(5)
        nets.append(PolicyValueNet(ModelConfig(**kw, combat_hp_dist=on)).eval())
        rng.append(torch.get_rng_state())
    assert torch.equal(*rng)
    off, on = nets
    state = on.state_dict()
    head = {k: state.pop(k) for k in list(state) if k.startswith("hp_dist_head.")}
    assert head["hp_dist_head.2.weight"].shape == (256, 64)
    assert not head["hp_dist_head.2.weight"].any() and not head["hp_dist_head.2.bias"].any()
    assert_identical(off.state_dict(), state)
    b = batch([rich_combat_frame(i) for i in range(3)], [0, 1, 1])
    a, c = off.forward_all(b), on.forward_all(b)
    assert not c[3].pop("hp_dist").any()
    assert_identical(a, c)


def test_bins_validation():
    with pytest.raises(ValueError, match="hp_dist_bins"):
        PolicyValueNet(ModelConfig(**SMALL, combat_hp_dist=True, hp_dist_bins=1))
    assert ModelConfig().hp_dist_bins == HP_DIST_BINS


def test_ownership_and_tail_order():
    net = net_of(d=64, **A1, combat_hp_dist=True, combat_aux_v5=True, cand_room_head=True, char_adapter=8)
    cfg = TrainConfig(model=net.cfg, optimizer="muon")
    plan = optim_setup.plan_ownership(net, cfg)
    assert plan.group_names()[-4:] == ("aux_v5", "cand_room", "hp_dist", "cx")
    head = {n for n in plan.order if n.startswith("hp_dist_head.")}
    assert set(dict(plan.layout)["hp_dist"]) == head and head <= set(plan.names(optim_setup.MAIN))
    assert any(set(g) == head for g in plan.own_clip)       # 헤드 기울기가 트렁크 클립 예산을 먹지 않는다


# ---------------------------------------------------------------- 4. 설정과 꺼짐 동일성

def test_config_roundtrip(tmp_path):
    off = TrainConfig()
    assert "hp_dist" not in json.dumps(off.to_dict())
    assert TrainConfig.from_args(["--combat-hp-dist", "false"]).to_dict() == off.to_dict()
    cfg = TrainConfig.from_args(["--combat-hp-dist", "--combat-hp-dist-detach", "--combat-hp-dist-coef", "0.2", "--combat-hp-dist-sigma", "0"])
    assert (cfg.model.combat_hp_dist, cfg.model.combat_hp_dist_detach) == (True, True)
    assert (cfg.combat_hp_dist_coef, cfg.combat_hp_dist_sigma) == (.2, 0.0)
    plain = TrainConfig.from_args(["--combat-hp-dist"])
    assert plain.model.combat_hp_dist_detach is False and plain.combat_hp_dist_coef == .05 and plain.combat_hp_dist_sigma == 1.0
    for i, c in enumerate((off, cfg, plain, TrainConfig(combat_hp_dist_coef=.3))):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(c.to_dict()))
        back = TrainConfig.from_json(path)
        assert json.dumps(dataclasses.asdict(back)) == json.dumps(dataclasses.asdict(c))


def test_off_bitwise_against_parent_commit(monkeypatch):
    old = previous(monkeypatch, "model")
    results = []
    for model, config in ((old.PolicyValueNet, old.ModelConfig), (PolicyValueNet, ModelConfig)):
        torch.manual_seed(37)
        net = model(config(**SMALL, **RUN9, **A1, survival_mode="hazard", combat_aux_v5=True, cand_room_head=True, char_adapter=8))
        logits, value, phi, ex = net.forward_all(batch([rich_combat_frame(i) for i in range(3)], [0, 1, 1]))
        outputs = (logits, value, phi, ex)
        sum(x[x.isfinite()].square().mean() for x in (logits, value, *(ex[k] for k in ("v_pub", "aux", "surv", "aux_v5", "cand_room")))).backward()
        results.append((net.state_dict(), outputs, {n: p.grad for n, p in net.named_parameters()}, torch.get_rng_state()))
    assert_identical(*results)
