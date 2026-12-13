"""네크로바인더 표준 A10 전이 설정, 수집 요청과 가치 워밍업을 검증한다."""
import json
import os
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from sts2env import protocol, rust_collector as rust
from sts2rl import actor
from sts2rl.catalog import Catalog, REPO
from sts2rl.config import TrainConfig, deck_size_ref
from sts2rl.content import content_table
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig, STARTING_DECK
from sts2rl.transfer import exclusive_ids
from tests.support.tactical_calc import attach_tc, combat_frame, make_body
from tests.support.transfer_init import check_ppo, check_v10400

pytestmark = pytest.mark.unit
TEMPLATE = REPO / "configs/v115_necrobinder_v5_std_from_v10400.json"
REAL = Path(os.getenv("STS2_NECROBINDER_CKPT", "/tmp/necro_init_test/v10400_ema.pt"))
requires_real = pytest.mark.skipif(not REAL.exists(), reason="STS2_NECROBINDER_CKPT에 실물 v10400_ema.pt 지정")


def config(*args):
    return TrainConfig.from_args(["--config", str(TEMPLATE), *args])


def small():
    return config("--model-d", "32", "--model-layers", "1", "--model-xmem-layers", "0")


def test_stage1():
    cfg = config()
    assert cfg.character == "NECROBINDER" and cfg.game_mode == "standard"
    assert cfg.game_version == "v0.115.0" and cfg.mode_flags() == {"obs_format": 28}
    assert cfg.init_weights_from == "/root/runs/v115_dread_v5/keep/v10400_ema.pt" and cfg.init_zero_char_emb
    assert (cfg.batch_steps, cfg.total_steps, cfg.value_warmup_until) == (524288, 524288000, 50)
    assert cfg.traj_transport == "sock" and cfg.actor_infer_pipeline == 1
    assert cfg.model.obs_v27 and cfg.model.domain_calc and cfg.model.tactical_calc == 1
    assert cfg.model.survival_head and cfg.model.combat_aux_v5 and cfg.model.cand_room_head
    assert cfg.model.survival_mode == "hazard" and cfg.model.cand_room_detach and cfg.model.combat_aux_v5_detach
    assert (cfg.actors, cfg.envs_per_actor) == (32, 48) and cfg.sf_adam and cfg.sf_muon
    assert cfg.deck_over_coef == 0 and len(deck_size_ref(cfg.character)) == 50


def test_format_28():
    cfg = config()
    assert protocol.FORMAT_BY_CHARACTER[cfg.character] == protocol.FORMAT_IRON2 == cfg.obs_format == 28
    assert protocol.tok_feats_n(27) == protocol.tok_feats_n(28) == 22
    assert protocol.CAND_FEATS_V28 == 14
    assert config("--character", "FOOL").mode_flags() == {"obs_format": 28}
    with pytest.raises(SystemExit):
        config("--obs-format", "22")
    obs = attach_tc([combat_frame(3, fmt=28)])[0]
    body = make_body([obs], [0], section=(obs.tac_glob, obs.tac_cand), fmt=28)
    with pytest.raises(rust.EngineError, match="format 27"):
        rust.decode_batch(body, {0}, tactical_calc=True)
    with patch.object(rust, "find_rust_envd"), patch.object(rust.subprocess, "Popen"), \
            patch.object(rust.RustCollector, "read", side_effect=[b"{}", body]), patch.object(rust.RustCollector, "write") as write:
        env = rust.RustCollector(cfg, None)
        assert write.call_args.args[0]["config"]["expected"]["format"] == 28
        env.send(0, dict(op="reset", mode="run"))
        assert env.pending[0]["obs_format"] == 28
        assert env.recv_ready(None)[0][1].header[0] == 28


@pytest.mark.parametrize("version", ["v0.114.0", "v0.115.0"])
def test_necrobinder_curriculum(version, tmp_path, monkeypatch):
    cfg = small()
    cfg.game_version = version
    cat = Catalog(version)
    assert set(cat.entities) <= set(cat.vocab)
    ids = exclusive_ids(cat, "NECROBINDER")
    names, table = content_table(cfg.model.vocab_size, version, enchant=True, upgrade=True)
    assert len(names) == len(set(names)) == (1199 if version == "v0.115.0" else 1196)
    assert len(ids) == len(set(ids)) == 102
    pools = {}
    for kind, count in (("CARD", 91), ("RELIC", 8), ("POTION", 3)):
        assert all(cat.vocab[e["id"]] == e["key"] for e in cat.of(kind))
        rows = [i for i in ids if cat.vocab[i].startswith(kind + ".")]
        assert len(set(rows)) == count
        assert (table[rows, names.index(f"pool:NECROBINDER_{kind}_POOL")] == 1).all()
        pools[kind] = {cat.vocab[i].split(".", 1)[1] for i in rows}

    cur = CombatCurriculum(cat, CurriculumConfig.for_character(cfg.character, game_mode=cfg.game_mode))
    starter = ["STRIKE_NECROBINDER"] * 4 + ["DEFEND_NECROBINDER"] * 4 + ["BODYGUARD", "UNLEASH"]
    assert STARTING_DECK["NECROBINDER"] == starter and set(starter) <= pools["CARD"]
    stats = json.loads((REPO / "engine/card_stats/codex_necrobinder_solo_a10_v0.111.0.json").read_text())
    assert stats["character"] == "NECROBINDER" and stats["rows"]
    cards = set(starter).union(*cur.cards.values(), (row["id"] for row in stats["rows"]))
    relics = set().union(*cur.relics.values())
    potions = set(cur.potions)
    assert all(cur.cards.values()) and set().union(*cur.cards.values()) <= pools["CARD"]
    assert relics & pools["RELIC"] and pools["POTION"] <= potions

    # 실제 액터에서 런과 전투를 한 슬롯씩 열고 엔진으로 보내기 직전에 요청을 수집한다.
    cfg.run_dir, cfg.actor_device, cfg.envs_per_actor = str(tmp_path), "cpu", 2
    monkeypatch.setattr(actor, "load_weights", lambda *a, **kw: (0, 0.0, 0.0))
    stop, env = Event(), Mock()
    env.send.side_effect = lambda i, req: stop.set() if i == 1 else None
    actor._actor_loop(0, cfg, "", None, stop, env)
    run, combat = [call.args[1] for call in env.send.call_args_list]
    assert (run["mode"], combat["mode"]) == ("run", "combat")
    assert run["obs_format"] == combat["obs_format"] == 28
    assert run["character"] == "NECROBINDER" and run["ascension"] == 10
    for spec in [combat["spec"]] + [cur.sample(i / 60, boss_fraction=i % 2) for i in range(60)]:
        assert spec["character"] == "NECROBINDER" and spec["ascension"] == 10
        cards.update(d["id"] for d in spec["deck"])
        relics.update(spec["relics"])
        potions.update(spec["potions"])
    for kind, pool in (("CHARACTER", [run["character"]]), ("CARD", cards), ("RELIC", relics), ("POTION", potions)):
        for name in pool:
            key = f"{kind}.{name}"
            assert cat.vocab[cat.entities[key]["id"]] == key


@requires_real
@pytest.mark.parametrize("version", ["v0.114.0", "v0.115.0"])
def test_v10400(tmp_path, version):
    cfg = config("--init-weights-from", str(REAL), "--init-zero-char-emb", "--game-version", version)
    check_v10400(cfg, tmp_path)


@pytest.mark.parametrize("checkpoint", [None, pytest.param(REAL, marks=[pytest.mark.slow, requires_real])])
def test_ppo_warmup_and_resume(tmp_path, monkeypatch, checkpoint):
    check_ppo(config() if checkpoint else small(), tmp_path, monkeypatch, checkpoint)
