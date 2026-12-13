"""캐릭터 전이 시 실물 가중치와 합성 PPO 갱신을 검사한다."""
import json
from pathlib import Path

import torch

from sts2env.rust_collector import decode_batch
from sts2rl import train
from sts2rl.catalog import Catalog
from sts2rl.optim_setup import VALUE_SIDE
from sts2rl.transfer import exclusive_ids, init_weights
from tests.support import synthetic_train as synth
from tests.support.models import varied_frame
from tests.support.tactical_calc import attach_tc, make_body

CPU = torch.device("cpu")


def check_v10400(cfg, tmp_path):
    source = torch.load(cfg.init_weights_from, map_location="cpu", weights_only=True)
    assert source["version"] == 10400 and source["obs_format"] == 27
    net, _ = train.build_net(cfg, CPU)
    plan = train.plan_ownership(net, cfg, 0)
    groups = plan.param_groups(net)
    adam, _ = train.build_adam(net, cfg, plan, CPU)
    cat = Catalog(cfg.game_version)
    rs = train.load_resume(net, adam, groups, cfg, tmp_path / "latest.pt", CPU, cat.vocab_size)
    assert rs.blob is None and rs.version == rs.total_steps == rs.phi_steps == 0
    assert not adam.state and rs.warmup_left == 150
    opt, muon, *_ = train.finish_optimizers(net, adam, cfg, plan, groups, plan.group(net, "ca"), rs.blob)
    assert not opt.state and muon.sf_k == 0 and all(g["k"] == 0 for g in opt.param_groups)
    assert not train.build_opt_surv(net, plan).state
    assert not train.restore_fh_opt(net, cfg, plan, rs.blob, CPU)[0].state
    ema = train.build_side_models(cfg, net, rs.blob, rs.ema_loaded, CPU, 0).ema
    ids = exclusive_ids(cat, cfg.character)
    assert {"sid_emb.weight", "fut_emb.weight"} <= net.state_dict().keys()
    for k, v in net.state_dict().items():
        ref = source["state"][k]
        if k in ("sid_emb.weight", "fut_emb.weight"):
            ref = ref.clone()
            ref[ids] = 0
        if k == "content_proj.weight":
            aligned = torch.zeros_like(v)
            aligned[:, [net.content_names.index(n) for n in source["content_names"]]] = ref
            ref = aligned
        assert v.dtype == ref.dtype and v.shape == ref.shape, k
        assert torch.equal(v.contiguous().view(-1).view(torch.uint8), ref.contiguous().view(-1).view(torch.uint8)), k
        if k != "hl_beta":
            assert torch.equal(ema[k], v) and ema[k].data_ptr() != v.data_ptr()


def check_ppo(cfg, tmp_path, monkeypatch, checkpoint=None):
    cfg.run_dir = str(tmp_path)
    cfg.init_weights_from = str(tmp_path / "source.pt")
    cfg.actors = 0
    cfg.learner_device = cfg.actor_device = "cpu"
    cfg.learner_threads = cfg.epochs = cfg.grad_accum = 1
    cfg.learner_compile = cfg.async_prep_proc = cfg.actor_infer_server = False
    cfg.batch_steps = cfg.minibatch = 16
    cfg.total_steps = 3 * cfg.batch_steps
    net, _ = train.build_net(cfg, CPU)
    if checkpoint is not None:
        Path(cfg.init_weights_from).symlink_to(checkpoint.resolve())
    else:
        torch.save({"ema": net.state_dict(), "version": 10400, "opt": {"invalid": True}}, cfg.init_weights_from)
    init_weights(net, cfg)
    initial = net.state_dict()

    def frame(n, seed):
        obs = attach_tc([varied_frame(n, seed)], seed)[0]
        body = make_body([obs], [0], section=(obs.tac_glob, obs.tac_cand), fmt=cfg.obs_format)
        return decode_batch(body, {0}, tactical_calc=True, obs_format=cfg.obs_format)[0][1]

    monkeypatch.setattr(synth, "varied_frame", frame)
    monkeypatch.setattr(train, "collect_and_prep", synth.replay_batch)
    latest = tmp_path / "latest.pt"
    with synth.training_session(monkeypatch):
        train.main(cfg=cfg, device=CPU)
        warm = torch.load(latest, map_location="cpu", weights_only=False)
        assert warm["transfer_warmup_left"] == 147
        assert warm["version"] == 3 and warm["obs_format"] == cfg.obs_format and warm["catalog_version"] == "v0.115.0"
        assert any(not torch.equal(v, initial[k]) for k, v in warm["state"].items() if k.startswith("value_"))
        for k, v in warm["state"].items():
            if k.split(".")[0] not in VALUE_SIDE and k != "hl_beta":
                assert torch.equal(v, initial[k]), k
        Path(cfg.init_weights_from).unlink()
        warm["version"] = cfg.value_warmup_until
        torch.save(warm, latest)
        cfg.total_steps *= 2
        train.main(cfg=cfg, device=CPU)
    full = torch.load(latest, map_location="cpu", weights_only=False)
    assert full["transfer_warmup_left"] == 144
    assert full["version"] == 53 and full["total_steps"] == cfg.total_steps
    for snapshot in (warm, full):
        assert all(torch.isfinite(t).all() for t in snapshot["state"].values())
    for prefix in ("encoder.", "uc_"):
        assert any(not torch.equal(v, warm["state"][k]) for k, v in full["state"].items() if k.startswith(prefix))
    latest.unlink()
    logs = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert len(logs) == 6 and all(row["nan_skipped"] == 0 for row in logs)
    assert [row.get("value_only", False) for row in logs] == [True] * 3 + [False] * 3
