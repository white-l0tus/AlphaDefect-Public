from contextlib import closing
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from sts2env.env import EngineError
from sts2env.rust_collector import DEFAULT_BIN, RustCollector
from sts2rl.actor import run_actor
from sts2rl.config import TrainConfig
from sts2rl.features import collate_ragged, deck_view
from sts2rl.model import PolicyValueNet


@pytest.fixture
def cfg(tmp_path):
    binary = Path(os.environ.get("STS2_RUST_BIN", DEFAULT_BIN))
    if not binary.is_file():
        pytest.skip("Pillar 1 fool-envd release build required")
    cfg = TrainConfig(run_dir=str(tmp_path), env_backend="rust", rust_bin=str(binary), character="FOOL",
                      actors=1, envs_per_actor=8, run_fraction=0.5, run_segment_steps=8,
                      boss_fraction=1.0, solver_share=0.0, route_summary=True, eval_runs=0,
                      learner_threads=1, actor_threads=1, epochs=1, batch_steps=64, minibatch=32)
    cfg.model.d, cfg.model.heads, cfg.model.layers = 32, 4, 1
    cfg.model.n_zones = 19
    cfg.model.cand_attn = cfg.model.unified_cand = cfg.model.cand_edge_bias = True
    cfg.model.obs_v26 = cfg.model.obs_v27 = True
    cfg.model.future_head = cfg.model.future_content = cfg.model.combat_aux = True
    return cfg


@pytest.mark.integration
def test_unsupported_setting(cfg):
    cfg.luck_cv = True
    with pytest.raises(EngineError, match="luck_cv"):
        RustCollector(cfg, subprocess.DEVNULL)


@pytest.mark.e2e
def test_snapshot_boss_practice(cfg):
    with closing(RustCollector(cfg, subprocess.DEVNULL)) as env:
        env.send(0, dict(op="reset", mode="run", character="FOOL", ascension=10,
                         seed="snapshot", privileged=True, snapshots=True, future_content=True))
        for _ in range(64):
            (_, obs), = env.recv_ready(timeout=1)
            if obs.extra and "snapshot" in obs.extra:
                break
            env.send_step(0, 0)
        else:
            pytest.fail("지도 스냅샷을 받지 못했습니다")
        snap = obs.extra["snapshot"]
        view = deck_view(obs)
        assert json.loads(snap)["deck"] and view.num_actions == 0
        assert view.tok_priv.shape == (len(view.tok_ints), 2)
        spec = dict(character="FOOL", act=0, ascension=10, seed="boss",
                    encounter="boss", player_snapshot=snap)
        env.send(1, dict(op="reset", mode="combat", spec=spec, privileged=True))
        (_, practice), = env.recv_ready(timeout=1)
        assert practice.in_combat and practice.hp == obs.hp and practice.bosses[0] > 0


@pytest.mark.e2e
def test_actor_rollouts(tmp_path, cfg):
    weights = tmp_path / "weights.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        torch.save(dict(version=0, progress=0.5, shaping=0.1, state=PolicyValueNet(cfg.model).state_dict()), weights)
    ctx = mp.get_context("spawn")
    queue, stop = ctx.Queue(8), ctx.Event()
    actor = ctx.Process(target=run_actor, args=(0, cfg, str(weights), queue, stop))
    actor.start()
    seen = set()
    deadline = time.monotonic() + 100
    try:
        while seen != {"run", "boss", "enc", "roll", "aux", "future"}:
            kind, _, item = queue.get(timeout=max(0, deadline - time.monotonic()))
            assert kind == "traj", item
            r = item["ragged"]
            assert np.all(r.header[:, 0] == 27)
            for x in [r.tok_feats, r.cand_feats, r.tok_priv, item["values"], item["logp"], item["fh_y"]]:
                assert np.isfinite(x).all()
            if item.get("segment") and item["mode"] == 1:
                seen.add("run")
            if item.get("slot") == "boss":
                seen.add("boss")
            b = collate_ragged(r)
            assert b.priv_enc.shape == (len(r), 2)
            if b.priv_enc.any():
                seen.add("enc")
            if len(b.roll_tok):
                assert np.all(r.tok_priv[b.roll_tok, 1] > 0)
                seen.add("roll")
            for key, name in (("aux_m", "aux"), ("fh_m", "future")):
                assert item[key].shape == (len(r),)
                if item[key].any():
                    seen.add(name)
        children = Path(f"/proc/{actor.pid}/task/{actor.pid}/children").read_text().split()
        assert len(children) == 1
        server = Path("/proc") / children[0]
        assert (server / "exe").resolve() == Path(cfg.rust_bin).resolve()
        actor.terminate()
        deadline = time.monotonic() + 5
        actor.join(5)
        # 액터가 끝나도 서버의 종료와 /proc 정리가 뒤따를 수 있다.
        while server.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not server.exists()
    finally:
        stop.set()
        actor.join(8)
        if actor.is_alive():
            actor.terminate()
            actor.join(5)
        queue.close()
    assert actor.exitcode == 0


@pytest.mark.e2e
def test_three_rank_resume(tmp_path, cfg):
    path = tmp_path / "config.json"
    checkpoint = tmp_path / "latest.pt"
    cfg.total_steps = 0
    cfg.actors = 0
    path.write_text(json.dumps(cfg.to_dict()))
    cmd = [sys.executable, "-m", "sts2rl.train", "--config", str(path)]
    subprocess.run(cmd, check=True, timeout=90)
    assert torch.load(checkpoint, weights_only=False)["version"] == 0

    cfg.actors = 1
    cfg.learner_device = "cpu,cpu,cpu"
    cfg.batch_steps, cfg.total_steps = 192, 384
    path.write_text(json.dumps(cfg.to_dict()))
    subprocess.run(cmd, check=True, timeout=180)
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert state["version"] == 2 and state["total_steps"] >= cfg.total_steps
    assert all(t.isfinite().all() for t in state["state"].values())
    logs = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [row["version"] for row in logs] == [1, 2]
    for row in logs:
        assert row["nan_skipped"] == 0
        assert np.isfinite([row["loss_pi"], row["loss_v"], row["fh_loss"]]).all()
