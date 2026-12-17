import json
import numpy as np

from sts2rl.config import TrainConfig
from sts2rl.pkg_inject import (
    NECRO_3PKG,
    inject_package_into_snapshot,
    maybe_inject_combat_package,
)


def _sample_snap(use_dict: bool = True) -> str:
    cards = [
        "STRIKE_NECROBINDER", "STRIKE_NECROBINDER", "STRIKE_NECROBINDER", "STRIKE_NECROBINDER",
        "DEFEND_NECROBINDER", "DEFEND_NECROBINDER", "DEFEND_NECROBINDER", "DEFEND_NECROBINDER",
        "BODYGUARD", "UNLEASH", "DIRGE", "REAVE",
    ]
    if use_dict:
        deck = [{"id": c, "upgraded": False} for c in cards]
    else:
        deck = list(cards)
    return json.dumps({"hp": 60, "max_hp": 70, "deck": deck, "relics": ["BOUND_PHYLACTERY"]})


def test_config_default_omitted_from_to_dict():
    cfg = TrainConfig()
    d = cfg.to_dict()
    assert "combat_pkg_frac" not in d
    assert "combat_pkg_set" not in d

    cfg2 = TrainConfig(combat_pkg_frac=0.25)
    d2 = cfg2.to_dict()
    assert d2["combat_pkg_frac"] == 0.25


def test_inject_preserves_deck_size_and_replaces_fillers():
    for use_dict in (True, False):
        raw = _sample_snap(use_dict=use_dict)
        pkg = ["DANSE_MACABRE", "RIGHT_HAND_HAND", "MELANCHOLY", "PULL_AGGRO"]
        out = inject_package_into_snapshot(raw, pkg)
        assert out is not None
        d = json.loads(out)
        assert len(d["deck"]) == 12
        names = [e["id"] if isinstance(e, dict) else e for e in d["deck"]]
        for c in pkg:
            assert c in names
        assert "DIRGE" in names and "REAVE" in names
        assert names.count("STRIKE_NECROBINDER") == 0


def test_maybe_inject_respects_character_and_hits_all_packages():
    rng = np.random.default_rng(123)
    # Wrong character -> no-op
    spec_def = {"character": "DEFECT", "player_snapshot": _sample_snap()}
    assert maybe_inject_combat_package(spec_def, "necro_3pkg", "DEFECT", rng) is None
    assert "pkg_injected" not in spec_def

    seen = set()
    for _ in range(60):
        spec = {"character": "NECROBINDER", "player_snapshot": _sample_snap()}
        name = maybe_inject_combat_package(spec, "necro_3pkg", "NECROBINDER", rng)
        assert name is not None
        assert "pkg_injected" not in spec
        seen.add(name)
    assert seen == {name for name, _ in NECRO_3PKG}
