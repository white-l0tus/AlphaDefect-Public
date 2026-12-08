"""사람이 읽는 JSON 덤프(설계서 부록 B의 형식)."""
from __future__ import annotations

import json

from . import dataset, ext as extmod, schema
from .index import outcome_name, room_name


def _enum(enum, v: int) -> str:
    return enum(v).name if v in enum._value2member_map_ else str(v)


def dump_record(rec: dataset.Record, *, actions: bool = False, ext: bool = True) -> dict:
    c = rec.core
    key = {"producer": rec.arm, "kind": _enum(schema.Kind, c.kind), "seed": c.seed, "ascension": c.ascension,
           "character": c.character}
    if c.tag:
        key["tag"] = json.loads(c.tag)
    origin: dict = {"kind": _enum(schema.OriginKind, c.origin.kind)}
    if c.origin.blob:
        origin["blob"] = c.origin.blob.hex()
    if c.origin.kind in (schema.OriginKind.PREFIX, schema.OriginKind.REF):
        origin.update(prefix_len=c.origin.prefix_len, own_from=c.origin.own_from)
    out: dict = {"key": key, "origin": origin, "result": _enum(schema.Result, c.result)}
    if c.cause:
        out["cause"] = _enum(schema.Cause, c.cause)
    for name in ("act", "floor", "floor_in_act", "boss_ord", "hp_start", "max_hp_start", "hp_end", "max_hp_end", "gold_end",
                 "deck_end", "relics_end", "potions_end", "potion_slots", "death_enc", "loop_cuts"):
        if (v := getattr(c, name)) is not None:
            out[name] = v
    out["steps"] = c.steps
    if c.seed_class:
        out["seed_class"] = _enum(schema.SeedClass, c.seed_class).lower()
    if c.flags:
        out["flags"] = [n for bit, n in schema.FLAG_NAMES.items() if c.flags & bit]
    if c.game_mode:
        out["game_mode"] = schema.GAME_MODES[c.game_mode] if c.game_mode < len(schema.GAME_MODES) else c.game_mode
    if c.dominion:
        out["dominion"] = c.dominion
    if c.err:
        out["err"] = c.err
    if c.n_enc:
        enc = {"floor": c.enc_floor, "act": c.enc_act, "room": [room_name(v) for v in c.enc_room],
               "id": [extmod.bare(i) for i in c.enc_id], "outcome": [outcome_name(v) for v in c.enc_outcome]}
        for short, name in (("step0", "enc_step0"), ("steps", "enc_steps"), ("turns", "enc_turns"), ("hp0", "enc_hp0"),
                            ("hp1", "enc_hp1"), ("max_hp", "enc_max_hp"), ("pots0", "enc_pots0"),
                            ("pots_used", "enc_pots_used"), ("deck", "enc_deck"), ("relics", "enc_relics"),
                            ("upgrades", "enc_upgrades")):
            enc[short] = getattr(c, name)
        out["enc"] = {k: v for k, v in enc.items() if v}
    if c.n_map:
        m = {"step": c.map_step, "floor": c.map_floor,
             "room": [_enum(schema.MapRoom, v) for v in c.map_room], "hp": c.map_hp}
        if c.map_fork_ok:
            m["fork_ok"] = [c.fork_ok(j) for j in range(c.n_map)]
        out["map"] = {k: v for k, v in m.items() if v}
    if rec.actions is not None:
        out["acts"] = [int(a) for a in rec.actions] if actions else f"{len(rec.actions)} steps"
    if rec.ctl:
        out["ctl"] = [x.to_json() for x in rec.ctl]
    for name in ("tape_hash", "chk_final"):
        if (v := getattr(c, name)) is not None:
            out[name] = schema.u64_hex(v)
    if ext and rec.ext_raw:
        out["ext"] = {ns: v.decode() if v.codec == schema.Codec.JSON else {"codec": int(v.codec), "bytes": len(v.data)}
                      for ns, v in rec.ext_raw.items()}
    return out
