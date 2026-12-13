"""사일런트 표준 A10 가중치 이식과 PPO의 가치 전용 구간을 확인한다."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sts2env import rust_collector as rust
from sts2env.protocol import format_for
from sts2rl import train
from sts2rl.catalog import Catalog, REPO
from sts2rl.config import TrainConfig, deck_size_ref
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig, STARTING_DECK
from sts2rl.transfer import exclusive_ids, init_weights
from tests.support.transfer_init import check_ppo, check_v10400

pytestmark = pytest.mark.unit
TEMPLATE = REPO / "configs/v115_silent_v5_std_from_v10400.json"
REAL = Path(os.getenv("STS2_SILENT_CKPT", "/tmp/silent_init_test/v10400_ema.pt"))
CPU = torch.device("cpu")


def config(*args):
    return TrainConfig.from_args(["--config", str(TEMPLATE), *args])


def test_config_and_wire(monkeypatch):
    monkeypatch.delenv("FOOL_GAME_VERSION", raising=False)
    default = TrainConfig(character="SILENT")
    assert not default.init_weights_from and not default.init_zero_char_emb
    assert default.obs_format == 0 and format_for(default.character) == 23
    assert default.mode_flags() == {}
    assert not {"obs_format", "game_version", "init_weights_from", "init_zero_char_emb"} & default.to_dict().keys()
    cfg = config("--init-weights-from", "source.pt", "--init-zero-char-emb")
    assert cfg.character == "SILENT" and cfg.game_mode == "standard"
    assert cfg.init_weights_from == "source.pt" and cfg.init_zero_char_emb
    assert cfg.mode_flags() == {"obs_format": 27}
    assert not config("--init-zero-char-emb", "false").init_zero_char_emb
    assert TrainConfig.from_args(["--obs-format", "27", "--game-version", "v0.115.0"]).mode_flags() == {"obs_format": 27}
    with pytest.raises(SystemExit):
        config("--obs-format", "23")
    for c, version in [(default, "v0.114.0"), (cfg, "v0.115.0")]:
        with patch.object(rust, "find_rust_envd"), patch.object(rust.subprocess, "Popen"), \
                patch.object(rust.RustCollector, "read", return_value=b"{}"), patch.object(rust.RustCollector, "write") as write:
            env = rust.RustCollector(c, None)
            expected = write.call_args.args[0]["config"]["expected"]
            assert expected["game_version"] == version and expected["format"] == 27
            for i, mode in enumerate(("run", "combat")):
                env.send(i, dict(op="reset", mode=mode))
                assert env.pending[i].get("obs_format") == (c.obs_format or None)


@pytest.mark.parametrize("version", ["v0.114.0", "v0.115.0"])
def test_silent_curriculum(version):
    cat = Catalog(version)
    ids = exclusive_ids(cat, "SILENT")
    assert [sum(cat.vocab[i].startswith(prefix) for i in ids) for prefix in ("CARD.", "RELIC.", "POTION.")] == [91, 8, 3]
    shared = cat.entities["POTION.GHOST_IN_A_JAR"]
    shared["pools"] = ["SILENT_POTION_POOL", "SHARED_POTION_POOL"]
    assert shared["id"] not in exclusive_ids(cat, "SILENT")
    shared["pools"] = ["SILENT_POTION_POOL"]
    cur = CombatCurriculum(cat, CurriculumConfig.for_character("SILENT"))
    stats = json.loads((REPO / "engine/card_stats/codex_silent_solo_a10_v0.111.0.json").read_text())
    assert stats["character"] == "SILENT" and stats["rows"] and len(deck_size_ref("SILENT")) == 50
    cards = set(STARTING_DECK["SILENT"]).union(*cur.cards.values(), (r["id"] for r in stats["rows"]))
    relics = set().union(*cur.relics.values())
    pots = set(cur.potions)
    for i in range(60):
        spec = cur.sample(i / 60, boss_fraction=i % 2)
        assert spec["character"] == "SILENT" and spec["ascension"] == 10
        cards.update(d["id"] for d in spec["deck"])
        relics.update(spec["relics"])
        pots.update(spec["potions"])
    for prefix, pool in (("CARD", cards), ("RELIC", relics), ("POTION", pots)):
        for name in pool:
            key = f"{prefix}.{name}"
            assert cat.vocab[cat.entities[key]["id"]] == key


def small():
    return config("--model-d", "32", "--model-layers", "1", "--model-xmem-layers", "0")


@pytest.mark.parametrize("source", ["ema", "model", "state"])
def test_precedence_strict_and_new_heads(tmp_path, source):
    cfg = small()
    cfg.init_weights_from = str(tmp_path / "source.pt")
    cfg.init_zero_char_emb = False
    net, _ = train.build_net(cfg, CPU)
    weights = {k: v for k, v in net.state_dict().items() if not k.startswith("cand_room.")}
    key = "encoder.layers.0.linear1.weight"
    weights[key] = torch.ones_like(weights[key])
    blob = {"state": {}, "model": {}, source: weights}
    if source != "state":
        blob["state"] = net.state_dict()
    if source == "ema":
        blob["model"] = net.state_dict()
    torch.save(blob, cfg.init_weights_from)
    init_weights(net, cfg)
    assert torch.equal(net.state_dict()[key], weights[key])
    weights[key] = weights[key][:1]
    torch.save(blob, cfg.init_weights_from)
    with pytest.raises(RuntimeError, match="size mismatch"):
        init_weights(net, cfg)
    blob["content_names"] = ["bad"]
    torch.save(blob, cfg.init_weights_from)
    with pytest.raises(ValueError, match="content_names"):
        init_weights(net, cfg)


@pytest.mark.skipif(not REAL.exists(), reason="STS2_SILENT_CKPT에 실물 v10400_ema.pt 지정")
def test_v10400(tmp_path):
    cfg = config("--init-weights-from", str(REAL))
    check_v10400(cfg, tmp_path)


@pytest.mark.parametrize("real", [False, pytest.param(True, marks=[pytest.mark.slow, pytest.mark.skipif(not REAL.exists(), reason="실물 검사점 없음")])])
def test_ppo_warmup_and_resume(tmp_path, monkeypatch, real):
    cfg = config() if real else small()
    check_ppo(cfg, tmp_path, monkeypatch, REAL if real else None)
