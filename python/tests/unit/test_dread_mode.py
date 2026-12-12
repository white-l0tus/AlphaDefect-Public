"""공포 모드(game_mode="dread") 배선과 초기 체크포인트 준비(tools/prep_dread_init.py).

표준 모드는 reset 요청·명세 지문·커리큘럼이 예전과 같아야 한다(game_mode 키가 아예 나가지 않는다).
"""
from __future__ import annotations
import json
import pytest
from sts2eval.contract import (CAPS_CSHARP, CAPS_RUST_ENVD, Cap, CapabilityError, ContractError, EpisodeKind, EvalContract,
                               ResetSpec)
from sts2eval.spec import SpecError, parse_spec
from sts2rl.catalog import Catalog
from sts2rl.config import TrainConfig
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig

from tests.support.dread_mode import _banes


# ---------------------------------------------------------------- 설정

@pytest.mark.unit
def test_config_game_mode_default_and_dread(tmp_path):
    d = TrainConfig.from_args([])
    assert d.game_mode == "standard" and d.mode_flags() == {}
    c = TrainConfig.from_args(["--game-mode", "dread"])
    assert c.mode_flags() == {"game_mode": "dread"} and c.to_dict()["game_mode"] == "dread"
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"game_mode": "dread", "env_backend": "csharp"}))
    assert TrainConfig.from_args(["--config", str(p)]).game_mode == "dread"


@pytest.mark.unit
@pytest.mark.parametrize("argv", [["--game-mode", "Dread"], ["--game-mode", "hard"]])
def test_config_game_mode_rejected(argv):
    with pytest.raises(SystemExit):
        TrainConfig.from_args(argv)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["standard", "dread"])
def test_curriculum_ascenders_bane_count(mode):
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character("FOOL", game_mode=mode), seed=5)
    seen = {"progress": set(), "boss": set(), "mix": set()}
    for _ in range(200):
        for name, spec in (("progress", cur.sample(1.0)), ("boss", cur.sample(1.0, boss_fraction=1.0)), ("mix", cur._mix(0.5))):
            assert _banes(spec) == (1 + spec["act"] if mode == "dread" else 1), (name, spec["act"])
            seen[name].add(spec["act"])
    assert all(acts == {0, 1, 2} for acts in seen.values())


@pytest.mark.unit
def test_curriculum_below_asc5_has_no_bane():
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character("FOOL", ascension=0), seed=5)
    assert all(_banes(cur.sample(1.0)) == 0 for _ in range(20))


# ---------------------------------------------------------------- sts2eval 명세·계약

RAW = {"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "state"}


@pytest.mark.unit
def test_spec_game_mode():
    std = parse_spec(RAW)
    assert std.game_mode == "standard" and "game_mode" not in std.as_dict()
    assert parse_spec({**RAW, "game_mode": "standard"}).fingerprint() == std.fingerprint()
    dread = parse_spec({**RAW, "game_mode": "dread"})
    assert dread.as_dict()["game_mode"] == "dread" and dread.fingerprint() != std.fingerprint()
    assert parse_spec({k: v for k, v in dread.as_dict().items() if v is not None}).fingerprint() == dread.fingerprint()


@pytest.mark.unit
@pytest.mark.parametrize("extra", [{"game_mode": "hard"}, {"game_mode": "dread", "ascension": 9}])
def test_spec_game_mode_rejected(extra):
    with pytest.raises(SpecError):
        parse_spec({**RAW, **extra})


@pytest.mark.unit
def test_reset_request_game_mode():
    c = EvalContract.from_checkpoint({"config": {"model": {}, "character": "FOOL"}, "obs_format": 27})
    std = c.reset_request(ResetSpec(EpisodeKind.RUN, "S"), CAPS_CSHARP)
    dread = c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_CSHARP)
    assert dread == {**std, "game_mode": "dread"} and "game_mode" not in std
    combat = c.reset_request(ResetSpec(EpisodeKind.COMBAT, combat_spec={"act": 1}, game_mode="dread"), CAPS_CSHARP)
    assert combat["game_mode"] == "dread"
    assert c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_RUST_ENVD) == dread       # rust-envd도 공포 모드를 지원한다
    with pytest.raises(CapabilityError):
        c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_CSHARP - {Cap.DREAD})
    with pytest.raises(ContractError):
        ResetSpec(EpisodeKind.RUN, "S", game_mode="hard")
    with pytest.raises(ContractError):
        ResetSpec(EpisodeKind.RUN, "S", ascension=0, game_mode="dread")


@pytest.mark.unit
def test_dread_rust_backend_accepted():
    cfg = TrainConfig.from_args(["--game-mode", "dread", "--env-backend", "rust"])
    assert cfg.game_mode == "dread" and cfg.env_backend == "rust"
    sp = parse_spec({**RAW, "game_mode": "dread", "backend": "rust-envd", "ascension": 10})
    assert sp.game_mode == "dread" and sp.backend == "rust-envd"
