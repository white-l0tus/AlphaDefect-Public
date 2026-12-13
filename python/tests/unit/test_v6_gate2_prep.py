"""Gate 2의 슬롯별 고정 교사, 버전 내 캐시 및 다중 전문가 초기화 회귀 검사."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from sts2env.rust_collector import supports_obs_format
from sts2rl.actor import allocate_slots
from sts2rl.catalog import Catalog
from sts2rl.ckpt_io import SlotTeachers
from sts2rl.config import TrainConfig
from sts2rl.content import with_catalog
from sts2rl.minibatch import minibatches
from sts2rl.model import ModelConfig, PolicyValueNet
from sts2rl.ppo_step import TeacherLogitCache, anchor_loss
from sts2rl.transfer import build_multi_expert_init_checkpoint, exclusive_ids
from tests.support import synthetic_train as synth

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/v115_v6_gate2_6char_u0.json"


def test_gate2_slots():
    from sts2rl.train import check_entry

    cfg = TrainConfig.from_json(CONFIG)
    check_entry(cfg)
    assert (cfg.game_version, cfg.obs_format, cfg.model.tactical_calc) == ("v0.115.0", 28, 2)
    assert (cfg.actors, cfg.batch_steps, cfg.combat_anchor_until) == (90, 1572864, 150)
    assert cfg.anchor_cache_epochs and cfg.epochs == 2
    assert not TrainConfig.from_args(["--anchor-cache-epochs", "false"]).anchor_cache_epochs
    assert [s["name"] for s in cfg.slot_mix] == [
        "fool_dread", "fool_std", "silent_dread", "silent_std",
        "regent_std", "defect_std", "necrobinder_std", "ironclad_std"]
    expected = [12, 3, 12, 3, 15, 15, 15, 15]
    assert [s["weight"] for s in cfg.slot_mix] == [n / 90 for n in expected]
    assert sum(s["weight"] for s in cfg.slot_mix) == pytest.approx(1)
    assert np.bincount(allocate_slots(cfg.actors, cfg.slot_mix)).tolist() == expected
    for i, slot in enumerate(cfg.slot_mix):
        assert cfg.for_slot(i).obs_format == 28 and supports_obs_format(slot["character"], 28)
        assert slot["game_mode"] == ("dread" if i in (0, 2) else "standard")
    assert list(map(bool, cfg.teacher_paths())) == [True] * 4 + [False] * 3 + [True]
    cfg.anchor_ckpts["DEFET"] = "bad"
    with pytest.raises(ValueError):
        cfg.check_slots()


class Teacher(torch.nn.Module):
    def __init__(self, sign):
        super().__init__()
        self.register_buffer("sign", torch.tensor(float(sign)))

    def forward(self, b):
        return ((b["x"] * self.sign).masked_fill(~b["valid"], -torch.inf),)


def test_partial_compile_and_mask(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    compile_fn = torch.compile
    counter = CompileCounter()
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_fn(fn, fullgraph=True, backend=counter, **kw))
    partial = SlotTeachers([Teacher(1), Teacher(-1)], [0, 1, -1], compile_each=True)
    full = SlotTeachers([Teacher(1), Teacher(-1)], [0, 1, 0])
    for slots in ([0, 1, 2, 2], [2, 2, 2], [1, 0, 0, 1, 0]):
        x = torch.randn(len(slots), 7)
        student = torch.randn_like(x, requires_grad=True)
        b = dict(ppo_slot=torch.tensor(slots), x=x, valid=torch.ones_like(x, dtype=torch.bool))
        mask = torch.from_numpy(partial.anchor_mask(None, np.array(slots), "all"))
        teacher = partial(b)[0]
        loss, agree, count = anchor_loss(student, teacher, mask)
        assert count == sum(i != 2 for i in slots)
        loss.backward()
        assert torch.isfinite(student.grad).all() and not student.grad[~mask].any()
        if count:
            expected = full(b)[0][mask]
            assert torch.equal(teacher[mask], expected)
            lp = expected.log_softmax(-1)
            ref = (lp.exp() * (lp - student[mask].log_softmax(-1))).sum(-1).mean()
            assert torch.equal(loss, ref)
            assert agree == (expected.argmax(-1) == student[mask].argmax(-1)).float().mean()
        else:
            assert loss == agree == 0
    assert counter.frame_count > 0


@pytest.mark.parametrize("multi", [False, True])
def test_epoch_cache(multi):
    # use에서 빠진 행, 다른 배치 폭, 중복 제거로 빈 후보 번호, 종료 행을 모두 포함한다.
    lengths = np.array([3, 9, 5, 0, 2, 4])
    use = np.array([0, 2, 3, 4, 5])
    slots = np.array([0, 1, 2, 1, 1, 0])
    cache = TeacherLogitCache(np.r_[0, lengths.cumsum()], use, "cpu")
    assert cache.values.numel() == lengths[use].sum()
    teacher = SlotTeachers([Teacher(1), Teacher(-1)], [0, 1, -1]) if multi else Teacher(1)
    features = torch.randn(len(lengths), 9)
    for epoch, batches in enumerate(([[4, 0, 3], [5, 2]], [[2, 3, 0], [4, 5]])):
        for idx in batches:
            width = max(lengths[idx])
            valid = torch.arange(width)[None] < torch.tensor(lengths[idx])[:, None]
            valid[:, 1] = False
            step, slot = valid.nonzero(as_tuple=True)
            has = valid.any(1)
            x = features[idx, :width].clone()
            valid[~has, 0] = True
            x[~has, 0] = 0
            b = dict(x=x, valid=valid, cand_step=step, cand_slot=slot, has_cand=has, ppo_slot=torch.tensor(slots[idx]))
            mask = torch.tensor(slots[idx] != 2) if multi else torch.ones_like(has)
            student = torch.randn_like(x).masked_fill(~valid, -torch.inf)
            got = cache.logits(teacher if not epoch else None, b, torch.tensor(cache.offsets[idx]), epoch, student)
            expected = teacher(b)[0]
            assert torch.equal(got, expected) and not got.requires_grad
            actual = anchor_loss(student, got, mask)
            reference = anchor_loss(student, expected, mask)
            torch.testing.assert_close(actual, reference, rtol=0, atol=1e-6)


def test_rank_global_mask():
    data = synth.Ragged.from_obs([synth.varied_frame(3, i) for i in range(5)], np.zeros(5, int))
    slots = np.array([0, 0, 1, 1, 1])
    router = SlotTeachers([Teacher(1)], [0, -1])
    mask = router.anchor_mask(data, slots, "combat")
    assert not router.anchor_mask(data, slots, "macro").any()
    for rank in range(2):
        [(idx, b)] = minibatches(data, np.arange(5), 5, torch.device("cpu"), per_step={"_anchor_mask": mask},
                                 shard_rank=rank, world_size=2)
        assert b["_anchor_n"].item() == 2
        assert b["_anchor_mask"].sum() == (2 if rank == 0 else 0)


def test_merge_three(tmp_path):
    cfg = TrainConfig.from_json(CONFIG)
    cfg.model = ModelConfig(d=32, heads=2, layers=1, shared_id_emb=True, shared_id_rows=2816,
                            future_content=True, tactical_calc=1, vocab_size=4096, n_zones=19)
    net = with_catalog(PolicyValueNet(cfg.model), cfg.game_version)
    cat = Catalog(cfg.game_version)
    weights = dict(FOOL=.4, SILENT=.4, IRONCLAD=.2)
    zero = ["REGENT", "DEFECT", "NECROBINDER"]
    tables = ("sid_emb.weight", "fut_emb.weight")
    experts = {}
    cmd = [sys.executable, str(ROOT / "scripts/make_v6_merge_init.py")]
    for i, (char, w) in enumerate(weights.items(), 1):
        state = {k: t.clone() for k, t in net.state_dict().items()}
        for name in (*tables, "content_proj.weight"):
            state[name].fill_(i)
        state["tc.dom.weight"][1:].fill_(i)
        experts[char] = dict(config=cfg.to_dict(), state=state, content_names=net.content_names, obs_format=27)
        path = tmp_path / f"{char}.pt"
        torch.save(experts[char], path)
        cmd += ["--expert", char, str(w), "auto", str(path)]
    merged = build_multi_expert_init_checkpoint(experts, weights, zero_chars=zero)
    out = tmp_path / "merged.pt"
    subprocess.run(cmd + ["--zero-chars", ",".join(zero), "--out", str(out)], check=True, timeout=60)
    assert merged["obs_format"] == merged["config"]["obs_format"] == 28
    assert merged["config"]["model"]["tactical_calc"] == 2
    assert merged["catalog_version"] == "v0.115.0"
    state = merged["state"]
    torch.testing.assert_close(torch.load(out, weights_only=True)["state"], state, atol=0, rtol=0)
    assert not state["tc.gm.weight"].any() and not state["tc.dom.weight"][13].any()
    for name in (*tables, "content_proj.weight"):
        expected = sum(w * experts[c]["state"][name] for c, w in weights.items())
        if name in tables:
            for c in [*weights, *zero]:
                ids = exclusive_ids(cat, c) + [cat.vocab.index(f"CHARACTER.{c}")]
                expected[ids] = 0 if c in zero else experts[c]["state"][name][ids]
        assert torch.equal(state[name], expected)
    with pytest.raises(ValueError):
        build_multi_expert_init_checkpoint(experts, weights, zero_chars=["FOOL"])


def test_two_rank_cached_ppo(tmp_path, monkeypatch):
    """두 번째 셔플의 랭크 이동 및 한 행짜리 마지막 미니배치까지 학습기에서 대조한다."""
    import json
    from sts2rl import train
    from tests.support.processes import use_cpu_workers

    use_cpu_workers(monkeypatch)
    slots = TrainConfig.from_json(CONFIG).slot_mix
    model = ModelConfig(d=32, heads=2, layers=1, unified_cand=True, n_zones=19)
    teachers = {}
    for c in ("FOOL", "SILENT"):
        path = tmp_path / f"{c}.pt"
        net = with_catalog(PolicyValueNet(model), "v0.115.0")
        torch.save(dict(config=TrainConfig(model=model, game_version="v0.115.0").to_dict(),
                        state=net.state_dict(), content_names=net.content_names), path)
        teachers[c] = str(path)

    def replay(st, src, version, cfg, **kwargs):
        items = []
        for i, n in ((0, 6), (2, 6), (4, 5)):
            frames = [synth.varied_frame(2 + j % 4, j) for j in range(n)]
            item = dict(mode=0, slot=None, slot_id=i, game_mode_id=int(i < 4), stuck=0, win=True,
                        ragged=synth.Ragged.from_obs(frames, np.zeros(n, int)), macro=np.zeros(n, bool), hp_delta=-.2)
            synth._common(np.random.default_rng(49), item, n, version, cfg.model.fh_dims)
            item["vers"].fill(version)
            item["forced"].fill(False)
            item.pop("phi_label", None)
            items.append(("traj", i, item))
        return synth.collect_and_prep(st, synth.ListSource(items), version, cfg, **kwargs)

    monkeypatch.setattr(train, "collect_and_prep", replay)
    cfg = TrainConfig(model=model, actors=0, eval_runs=0, learner_threads=1, batch_steps=17, total_steps=17,
                      minibatch=8, epochs=2, target_kl=100, phi_coef=0, log_every=1, game_version="v0.115.0",
                      env_backend="rust", obs_format=28, slot_mix=slots, anchor_ckpts=teachers,
                      combat_anchor_rows="all", combat_anchor_coef=1, learner_device="cpu,cpu")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    results = []
    with synth.training_session(monkeypatch):
        for enabled in ("false", "true"):
            np.random.seed(9876)
            run = tmp_path / enabled
            train.main(["--config", str(path), "--anchor-cache-epochs", enabled, "--run-dir", str(run)])
            log = json.loads((run / "log.jsonl").read_text().splitlines()[-1])
            assert log["epochs"] == 2 and not log["nan_skipped"] and log["anchor_kl"] > 0
            results.append((log["anchor_kl"], log["anchor_agree"],
                            torch.load(run / "latest.pt", weights_only=False)["state"]))
    torch.testing.assert_close(*results, atol=1e-6, rtol=0)
