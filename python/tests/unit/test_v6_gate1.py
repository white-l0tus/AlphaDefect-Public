"""Gate 1 U0·U1의 스키마, 슬롯, 교사, 이식과 실제 학습기 회귀 검사."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2env import protocol
from sts2eval.export_aoti import example
from sts2eval.policy import load_policy
from sts2rl import optim_setup, train
from sts2rl.actor import allocate_slots
from sts2rl.advantage import fight_end_center
from sts2rl.catalog import Catalog
from sts2rl.ckpt_io import SlotTeachers
from sts2rl.config import TrainConfig
from sts2rl.content import with_catalog
from sts2rl.model import ModelConfig, PolicyValueNet, load_state
from sts2rl.prep import slot_statistics
from sts2rl.tactical_calc import TacticalCalcProj, drop_frames
from sts2rl.transfer import build_merged_init_checkpoint, exclusive_ids, init_weights
from tests.support import synthetic_train as synth
from tests.support.optim_ownership import _build, _verify
from tests.support.tactical_calc import _restore_globals, attach_tc  # noqa: F401

pytestmark = pytest.mark.unit
CONFIG = Path(__file__).resolve().parents[3] / "configs/v115_v6_gate1_fool_silent_u0.json"


def test_schema():
    old, new = TacticalCalcProj(8), TacticalCalcProj(8, ver=2)
    with torch.no_grad():
        old.glob.weight.normal_()
        old.dom.weight[1:].normal_()
        new.glob.weight.copy_(old.glob.weight)
        new.dom.weight[:13].copy_(old.dom.weight)
    glob = torch.randn(14, 24)
    glob[:, 23] = torch.arange(14)
    glob[13, :23] = glob[0, :23]
    out = old.glob_add({"glob_tc": glob}, torch.float32)
    assert torch.equal(out[13], out[0])
    assert torch.equal(out, new.glob_add({"glob_tc": glob}, torch.float32))
    assert not new.gm.weight.any() and not new.dom.weight[13].any()
    with torch.no_grad():
        new.gm.weight[1].fill_(1)
    assert torch.equal(new.glob_add({"glob_tc": glob}, torch.float32)[1:], out[1:] + 1)
    g, c = drop_frames(glob.numpy(), np.ones((14, 16)), np.arange(15), .99, np.random.default_rng(1), ver=2)
    assert not g[:, :23].any() and not c.any()
    np.testing.assert_equal(g[:, 23], np.arange(14))
    protocol.parse_tac(dict(ver=2, g=g[0], c=c), 14, ver=2)


def test_slots():
    cfg = TrainConfig.from_args(["--config", str(CONFIG)])
    assert cfg.model.tactical_calc == 2 and cfg.batch_steps == 1048576
    assert np.bincount(allocate_slots(88, cfg.slot_mix)).tolist() == [35, 35, 9, 9]
    assert allocate_slots(4, cfg.slot_mix) == list(range(4))
    assert cfg.for_slot(3).character == "SILENT" and cfg.for_slot(3).mode_flags() == {"obs_format": 27}
    assert cfg.teacher_paths() == list(cfg.anchor_ckpts.values()) * 2
    cfg.anchor_ckpts[cfg.slot_mix[0]["name"]] = "override"
    assert cfg.teacher_paths()[0] == "override"
    assert not {"anchor_ckpts", "slot_mix"}.intersection(TrainConfig().to_dict())
    for slot in cfg.slot_mix:
        slot["obs_format"] = 28
    cfg.check_slots()
    assert [cfg.for_slot(i).mode_flags()["obs_format"] for i in range(len(cfg.slot_mix))] == [28] * len(cfg.slot_mix)
    for character in ("FOOL", "SILENT", "DEFECT", "REGENT"):
        cfg.slot_mix[0].update(character=character, obs_format=28)
        cfg.check_slots()
        assert cfg.for_slot(0).character == character and cfg.for_slot(0).obs_format == 28
        single = TrainConfig.from_args(["--config", str(CONFIG), "--character", character, "--obs-format", "28",
                                        "--env-backend", "rust"])
        assert (single.character, single.env_backend, single.obs_format) == (character, "rust", 28)
    for fmt in (22, 29):
        cfg.slot_mix[0]["obs_format"] = fmt
        with pytest.raises(ValueError):
            cfg.check_slots()
    cfg.slot_mix[0].update(character="FOOL", obs_format=27)
    stats = slot_statistics(cfg.slot_mix, [dict(slot_id=0, mode=1, win=True, floor=55, bosses=[("2:a", True)])],
                            {"ppo_slot": np.arange(4)}, np.ones(4, bool))
    assert stats["fool_dread"] == dict(episodes=1, steps=1, run_win_rate=1., run_floor_mean=55., boss3_win_rate=1.)


def test_fight_center():
    def center(modes, n=32):
        header = np.zeros((n + 1, 34), np.int32)
        header[:, 11] = 1
        header[:, 7] = np.arange(n + 1)
        trajs = [dict(mode=1, ragged=SimpleNamespace(header=header)) for _ in range(2)]
        if modes is not None:
            for t, mode in zip(trajs, modes):
                t["game_mode_id"] = mode
        adv = [np.full(n + 1, x, np.float32) for x in (1, 3)]
        ret = [a.copy() for a in adv]
        info = fight_end_center(trajs, adv, ret, [np.zeros(n + 1, bool)] * 2, .95)
        return info, np.stack(adv + ret)
    legacy, values = center(None)
    single, same = center([1, 1])
    assert legacy == single and values.tobytes() == same.tobytes()
    info, mixed = center([0, 1])
    assert info == {"0:0": [32, 1.0], "1:0": [32, 3.0]} and not mixed[:, :-1].any()
    assert center([0, 1], 31)[1][0, 0] == 1


def test_static_routing():
    class Teacher(torch.nn.Module):
        def __init__(self, sign):
            super().__init__()
            self.sign = sign

        def forward(self, b):
            return (b["x"] * self.sign,)

    from torch._dynamo.testing import CompileCounter
    counter = CompileCounter()
    router = SlotTeachers([Teacher(1), Teacher(-1)], [0, 1, 0, 1])
    compiled = torch.compile(router, fullgraph=True, backend=counter)
    x = torch.randn(4, 3, requires_grad=True)
    for slots in ([3, 1, 0, 2], [2, 2, 0, 0]):
        ids = torch.tensor(slots, dtype=torch.int32)
        lg = compiled({"ppo_slot": ids, "x": x})[0]
        assert torch.equal(lg, torch.where((ids % 2 == 0)[:, None], x, -x)) and not lg.requires_grad
        kl = torch.nn.functional.kl_div(x.log_softmax(-1), lg.softmax(-1), reduction="batchmean")
        kl.backward()
        assert torch.isfinite(kl) and torch.isfinite(x.grad).all()
    assert counter.frame_count == 1


@pytest.mark.parametrize("width", [0, 32])
def test_merge_and_ppo(tmp_path, monkeypatch, width):
    cfg = TrainConfig.from_args(["--config", str(CONFIG)])
    cfg.model = ModelConfig(d=32, heads=2, layers=1, unified_cand=True, shared_id_emb=True, shared_id_rows=2816,
                            future_content=True, survival_head=True, survival_mode="hazard", combat_aux_v5=True,
                            cand_room_head=True, tactical_calc=1, vocab_size=4096, n_zones=19)
    cat = Catalog(cfg.game_version)
    old = with_catalog(PolicyValueNet(cfg.model), cfg.game_version)
    state = old.state_dict()
    other = {k: t.clone() for k, t in state.items()}
    for k in ("sid_emb.weight", "fut_emb.weight"):
        other[k][1:] += 1
    other["tc.dom.weight"][1:] += 1
    other["content_proj.weight"][:, -1] = 2
    base = dict(config=cfg.to_dict(), state=state, content_names=old.content_names, obs_format=27)
    second = dict(base, opt={}, sf_x=other, content_names=old.content_names[::-1])
    left, right, dest = [tmp_path / name for name in ("base.pt", "other.pt", "merged.pt")]
    torch.save(base, left)
    torch.save(second, right)
    merged = build_merged_init_checkpoint(left, right, "FOOL", "SILENT")
    torch.save(merged, dest)
    assert not {"opt", "ema", "sf_x"}.intersection(merged)
    for k in ("sid_emb.weight", "fut_emb.weight"):
        for c, source in (("FOOL", state), ("SILENT", other)):
            ids = exclusive_ids(cat, c) + [cat.vocab.index(f"CHARACTER.{c}")]
            assert torch.equal(merged["state"][k][ids], source[k][ids])
    assert (merged["state"]["content_proj.weight"][:, 0] == 1).all()
    cfg.model.tactical_calc = 2
    cfg.model.char_adapter = width
    net = with_catalog(PolicyValueNet(cfg.model), cfg.game_version)
    load_state(net, state)
    assert not net.tc.gm.weight.any() and not net.tc.dom.weight[13].any()
    cfg.init_weights_from = str(left)
    init_weights(net, cfg)
    cfg.init_weights_from = str(dest)
    init_weights(net, cfg)
    assert (net.tc.dom.weight[1:13] == .5).all() and not net.tc.dom.weight[13].any()
    plan = optim_setup.plan_ownership(net, cfg)
    assert "tc.gm.weight" in dict(plan.layout)["tc"] and plan.stepper["tc.gm.weight"] == optim_setup.MAIN
    _verify(plan, net, _build(net, cfg, plan))
    policy = load_policy(dest)
    assert policy.contract.tactical_calc == 2
    example(policy.contract, (2, 16, 16, 32, 8), "cpu")

    def replay(st, src, version, config, **kwargs):
        items = []
        for i in range(4):
            frames = attach_tc([synth.varied_frame(3, j) for j in range(8)], dom=13 if i < 2 else 0)
            if width:
                vid = cat.entities["CHARACTER." + cfg.slot_mix[i]["character"]]["id"]
                for frame in frames:
                    frame.tok_ints[frame.tok_ints[:, 0] == protocol.TokenKind.GLOBAL, 1] = vid
            item = dict(mode=0, slot=None, slot_id=i, game_mode_id=int(i < 2), stuck=0, win=True,
                        ragged=synth.Ragged.from_obs(frames, np.zeros(8, int)), macro=np.zeros(8, bool), hp_delta=-.2)
            synth._common(np.random.default_rng(49), item, 8, version, config.model.fh_dims)
            item["vers"].fill(version)
            item["forced"].fill(False)
            item.pop("phi_label", None)
            items.append(("traj", i, item))
        b = synth.collect_and_prep(st, synth.ListSource(items), version, config, **kwargs)
        for col in ("ppo_slot", "ppo_game_mode"):
            assert b.per_step[col].dtype == np.int32
        return b

    monkeypatch.setattr(train, "collect_and_prep", replay)
    run = tmp_path / "run"
    smoke = TrainConfig(model=cfg.model, game_version=cfg.game_version, obs_format=27, env_backend="rust",
                        actors=0, eval_runs=0, learner_threads=1, batch_steps=32, total_steps=96, minibatch=32,
                        epochs=1, log_every=1, phi_coef=0, survival_coef=.1, slot_mix=cfg.slot_mix, init_weights_from=str(dest),
                        anchor_ckpts=dict(FOOL=str(left), SILENT=str(right)), combat_anchor_coef=1,
                        combat_anchor_rows="all", combat_anchor_until=250, run_dir=str(run), learner_device="cpu")
    with synth.training_session(monkeypatch):
        train.main(cfg=smoke, device=torch.device("cpu"))
    logs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert len(logs) == 3
    assert (run / "train.log").read_text().count("slot_stats=") == 3
    assert [row["anchor_coef"] for row in logs] == pytest.approx([1, .996, .992])
    for row in logs:
        assert not row["nan_skipped"] and np.isfinite(row["anchor_kl"])
        assert [s["steps"] for s in row["slot_stats"].values()] == [8] * 4
    saved = torch.load(run / "latest.pt", weights_only=False)
    assert all(t.isfinite().all() for t in saved["state"].values())
    if width:
        assert saved["config"]["model"]["char_adapter"] == width
        active = saved["state"]["cx.up.0.weight"].reshape(32, 6, width).ne(0).any((0, 2))
        assert active.tolist() == [False, True, False, False, False, True]


def test_actor_segments_and_summaries(tmp_path, monkeypatch):
    import threading
    from sts2rl import actor
    from sts2rl.prep_worker import TrajSummaries, _encode_trajs, slim_summary
    from tests.support.collector import _Queue, _RunEnv

    slots = TrainConfig.from_args(["--config", str(CONFIG)]).slot_mix
    cfg = TrainConfig(run_dir=str(tmp_path), env_backend="rust", slot_mix=slots, actors=4, envs_per_actor=1,
                      run_fraction=1., run_segment_steps=2, solver_share=0., game_version="v0.115.0",
                      model=ModelConfig(d=32, layers=1, heads=2, tactical_calc=2))
    monkeypatch.setattr(actor, "load_weights", lambda *args, **kwargs: (1, -1., 0.))

    class Frames(_RunEnv):
        def recv_ready(self, timeout=None):
            return [(i, attach_tc([obs], dom=13 if sid < 2 else 0)[0]) for i, obs in super().recv_ready(timeout)]

    for sid, slot in enumerate(slots):
        stop, queue = threading.Event(), _Queue()
        env = Frames(stop, 1)
        actor._actor_loop(sid, cfg, "", queue, stop, env)
        req, = env.resets
        assert req["character"] == slot["character"] and req["obs_format"] == 27
        assert req.get("game_mode", "standard") == slot["game_mode"]
        items = [item for _, _, item in queue.items]
        assert items[0]["segment"] and not items[-1].get("segment")
        for t in [*TrajSummaries(_encode_trajs(items)), slim_summary(items[-1])]:
            assert t["slot_id"] == sid and t["game_mode_id"] == int(sid < 2)


def test_eval_slots(tmp_path, monkeypatch):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from queue import Queue
    from sts2rl import evaluator

    cfg = TrainConfig.from_args(["--config", str(CONFIG), "--eval-runs", "1", "--eval-workers", "1"])
    cfg.best_keep = 0
    tasks = Queue()
    seen = []

    class Pool:
        def submit(self, fn, path, version, envs, slot):
            req, mode, kind = tasks.get_nowait()
            seen.append((req["character"], req.get("game_mode", "standard"), slot.obs_format))
            future = Future()
            future.set_result([dict(tag=req["tag"], kind=kind, floor=12, act=0, stuck=False, win=False, choices={})])
            return future

    alive = SimpleNamespace(is_set=lambda: (tmp_path / "eval.jsonl").exists())
    monkeypatch.setattr(evaluator, "load_weights", lambda *a, **k: (1, 0, 0))
    counters = {k: SimpleNamespace(get_lock=nullcontext) for k in ("run", "combat")}
    evaluator._eval_loop(cfg, "", tmp_path, alive, torch.nn.Linear(1, 1), tmp_path / "snapshot.pt", Pool(), tasks, counters)
    assert seen == [(s["character"], s["game_mode"], s["obs_format"]) for s in cfg.slot_mix]
    rec = json.loads((tmp_path / "eval.jsonl").read_text())
    assert all(rec["slot_stats"][s["name"]]["episodes"] == 1 for s in cfg.slot_mix)
