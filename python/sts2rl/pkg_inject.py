"""Goal-B Layer-1 combat-practice deck package injection.

Injects coherent off-meta card packages into `MODE_COMBAT` real `player_snapshot`
decks by replacing filler cards while preserving exact deck size, HP, relics,
potions, act, room, and encounter. Never touches `MODE_RUN` full-run drop rates.
"""
from __future__ import annotations

import copy
import json

import numpy as np

NECRO_FILLER_PRIORITY = (
    "STRIKE_NECROBINDER",
    "DEFEND_NECROBINDER",
    "UNLEASH",
    "BODYGUARD",
    "POKE",
    "FEAR",
    "DEFILE",
    "REAVE",
    "FLATTEN",
    "AFTERLIFE",
    "GRAVEBLAST",
    "GRAVE_WARDEN",
    "DEFY",
)

NECRO_3PKG: list[tuple[str, tuple[list[str], ...]]] = [
    (
        "Pkg1_2CostDanse",
        (
            ["DANSE_MACABRE", "RIGHT_HAND_HAND", "MELANCHOLY", "PULL_AGGRO"],
            ["DANSE_MACABRE", "RIGHT_HAND_HAND", "MELANCHOLY", "DEATHBRINGER"],
        ),
    ),
    (
        "Pkg2_SentrySqueeze",
        (
            ["SENTRY_MODE", "RIGHT_HAND_HAND", "SQUEEZE"],
        ),
    ),
    (
        "Pkg3_ReaperHighCost",
        (
            ["REAPER_FORM", "FRIENDSHIP", "DEATHBRINGER"],
        ),
    ),
]

PKG_SETS: dict[str, tuple[str, list[tuple[str, tuple[list[str], ...]]], tuple[str, ...]]] = {
    "necro_3pkg": ("NECROBINDER", NECRO_3PKG, NECRO_FILLER_PRIORITY),
}


def _norm_card(name: str) -> str:
    s = name.strip()
    if s.startswith("CARD."):
        s = s[5:]
    if s.endswith("_CARD"):
        base = s[:-5]
        if base in (
            "DANSE_MACABRE", "REAPER_FORM", "SENTRY_MODE", "FRIENDSHIP", "MELANCHOLY",
            "DEATHBRINGER", "PULL_AGGRO", "RIGHT_HAND_HAND", "SQUEEZE", "NECRO_MASTERY",
        ):
            return base
    return s


def inject_package_into_snapshot(
    snap_str: str,
    pkg_cards: list[str],
    filler_priority: tuple[str, ...] = NECRO_FILLER_PRIORITY,
) -> str | None:
    """Replace `len(pkg_cards)` filler cards in `player_snapshot` JSON deck with `pkg_cards`.

    Returns modified JSON string, or `None` if snapshot deck is missing/too small.
    """
    try:
        d = json.loads(snap_str)
    except Exception:
        return None
    deck = d.get("deck")
    if not isinstance(deck, list) or len(deck) < len(pkg_cards):
        return None

    sample = deck[0]
    if isinstance(sample, dict):
        id_key = "id" if "id" in sample else ("card_id" if "card_id" in sample else None)
        if id_key is None:
            return None
        uses_prefix = str(sample[id_key]).startswith("CARD.")

        def get_name(entry):
            return _norm_card(str(entry[id_key]))

        def make_entry(card_base: str):
            e = copy.deepcopy(sample)
            e[id_key] = f"CARD.{card_base}" if uses_prefix else card_base
            for k in ("upgraded", "upgrade_level", "upgrades"):
                if k in e:
                    e[k] = False if isinstance(e[k], bool) else 0
            for k in ("enchantment", "enchantments"):
                if k in e:
                    e[k] = None if not isinstance(e[k], list) else []
            return e
    elif isinstance(sample, str):
        uses_prefix = sample.startswith("CARD.")

        def get_name(entry):
            return _norm_card(entry)

        def make_entry(card_base: str):
            return f"CARD.{card_base}" if uses_prefix else card_base
    else:
        return None

    pkg_set = set(pkg_cards)
    chosen_idxs: list[int] = []
    used: set[int] = set()
    for target_filler in filler_priority:
        for idx, entry in enumerate(deck):
            if idx in used:
                continue
            if get_name(entry) == target_filler:
                chosen_idxs.append(idx)
                used.add(idx)
                if len(chosen_idxs) == len(pkg_cards):
                    break
        if len(chosen_idxs) == len(pkg_cards):
            break

    if len(chosen_idxs) < len(pkg_cards):
        for idx, entry in enumerate(deck):
            if idx in used:
                continue
            if get_name(entry) not in pkg_set:
                chosen_idxs.append(idx)
                used.add(idx)
                if len(chosen_idxs) == len(pkg_cards):
                    break

    if len(chosen_idxs) < len(pkg_cards):
        return None

    for idx, new_card in zip(chosen_idxs, pkg_cards):
        deck[idx] = make_entry(new_card)

    d["deck"] = deck
    return json.dumps(d, separators=(",", ":"))


def maybe_inject_combat_package(
    spec: dict,
    pkg_set_name: str,
    character: str,
    rng: np.random.Generator,
) -> str | None:
    """Mutate `spec["player_snapshot"]` in-place with a sampled package; returns package name or None."""
    entry = PKG_SETS.get(pkg_set_name)
    if entry is None:
        return None
    req_char, pkgs, fillers = entry
    spec_char = str(spec.get("character") or character or "").upper()
    if spec_char != req_char:
        return None
    snap = spec.get("player_snapshot")
    if not snap or not isinstance(snap, str):
        return None
    pkg_name, variants = pkgs[int(rng.integers(0, len(pkgs)))]
    pkg_cards = variants[int(rng.integers(0, len(variants)))]
    new_snap = inject_package_into_snapshot(snap, pkg_cards, filler_priority=fillers)
    if new_snap is None:
        return None
    spec["player_snapshot"] = new_snap
    return pkg_name
