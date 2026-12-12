"""sts2trace 코덱: 와이어·레코드·세그먼트 왕복, 끝 블록 절단·변조 복구(G1-2), 이어 쓰기."""
from __future__ import annotations

import random

import pytest


import sts2trace as st  # noqa: E402
from sts2eval import sink  # noqa: E402
from sts2trace import crc32c, schema, wire  # noqa: E402


class Strings(dict):
    """시험용 사전: intern과 id → 문자열."""

    def intern(self, s: str) -> int:
        for i, v in self.items():
            if v == s:
                return i
        i = self[len(self) + 1] = s
        return len(self)


def full_core() -> st.RunCore:
    return st.RunCore(
        key_hash=2**64 - 2, producer=3, iface=1, obs=2, kind=st.Kind.RUN, seed="JL5YZ9VYSL", ascension=10, character="FOOL",
        tag=b'{"a":1}', origin=st.Origin(kind=st.OriginKind.PREFIX, prefix_len=4, prefix_hash=7, own_from=4), parent_key=9,
        seed_class=2, result=2, cause=2, act=0, floor=17, floor_in_act=17, boss_ord=1, steps=3, hp_start=0, max_hp_start=70,
        hp_end=-1, max_hp_end=70, gold_end=0, deck_end=20, relics_end=5, potions_end=0, potion_slots=3, death_enc=-1,
        game_mode=1, dominion=["POWER.X", "", "POWER.Y"], flags=3, loop_cuts=0, err="오류",
        enc_step0=[5, 40, 200], enc_steps=[10, 20, 30], enc_turns=[1, 2, 3], enc_floor=[2, 7, 17], enc_act=[0, 0, 0],
        enc_room=[1, 2, 3], enc_id=["ENCOUNTER.A", "ENCOUNTER.B", "ENCOUNTER.A"], enc_outcome=[1, 1, 2], enc_hp0=[60, 50, 40],
        enc_hp1=[50, 40, 0], enc_max_hp=[70, 70, 70], enc_pots0=[0, 1, 2], enc_pots_used=[0, 1, 0], enc_deck=[10, 11, 12],
        enc_relics=[1, 2, 3], enc_upgrades=[0, 1, 1], map_step=[1, 30, 199], map_floor=[1, 2, 3], map_room=[1, 2, 7],
        map_hp=[70, 60, 40], map_fork_ok=b"\x05", tape_hash=0, chk_final=123, chk_map=b"abc", chk_kind=1, worker=0,
        t_start_ms=1_796_000_000_000, secs=1.5, policy_version=4800)


# ------------------------------------------------------------------ 와이어·레코드 ----

@pytest.mark.unit
def test_varint_and_zigzag():
    for n in (0, 1, 127, 128, 300, 2**32 - 1, 2**64 - 1):
        assert wire.get_varint(wire.varint(n), 0) == (n, len(wire.varint(n)))
    for n in (0, -1, 1, 2**31 - 1, -(2**31)):
        assert wire.unzigzag(wire.zigzag32(n)) == n
    with pytest.raises(wire.WireError):
        wire.get_varint(b"\x80\x00", 0)            # 최소 부호화가 아니다
    with pytest.raises(wire.WireError):
        wire.get_varint(b"\x80", 0)
    with pytest.raises(wire.WireError):
        wire.varint(-1)


@pytest.mark.unit
def test_runcore_roundtrip_every_field():
    s = Strings()
    core = full_core()
    buf = schema.encode_core(core, s.intern)
    back = schema.decode_core(buf, s)
    assert back == core
    assert schema.encode_core(back, s.intern) == buf


@pytest.mark.unit
def test_optional_zero_is_distinct_from_absent():
    s = Strings()
    zero = schema.decode_core(schema.encode_core(st.RunCore(hp_end=0, potions_end=0, tape_hash=0), s.intern), s)
    none = schema.decode_core(schema.encode_core(st.RunCore(), s.intern), s)
    assert (zero.hp_end, zero.potions_end, zero.tape_hash) == (0, 0, 0)
    assert (none.hp_end, none.potions_end, none.tape_hash) == (None, None, None)


@pytest.mark.unit
def test_absent_kind_is_combat():
    s = Strings()
    buf = schema.encode_core(st.RunCore(kind=st.Kind.COMBAT), s.intern)
    assert schema.decode_core(buf, s).kind == st.Kind.COMBAT
    assert schema.decode_core(b"", s).kind == st.Kind.COMBAT


@pytest.mark.unit
def test_unknown_fields_are_skipped_and_kept():
    s = Strings()
    extra = bytearray()
    wire.put_uint(extra, 200, 7)
    wire.put_bytes(extra, 201, b"future")
    wire.put_fixed64(extra, 202, 1)
    wire.put_float(extra, 203, 1.0)
    buf = schema.encode_core(st.RunCore(seed="X", floor=3), s.intern) + bytes(extra)
    core = schema.decode_core(buf, s)
    assert (core.seed, core.floor, core.unknown) == ("X", 3, bytes(extra))
    assert schema.encode_core(core, s.intern) == buf


@pytest.mark.unit
def test_unpacked_repeated_is_accepted():
    out = bytearray()
    for v in (5, 3, 0):                     # map_step 델타를 unpacked로
        wire.put_uint(out, 64, v)
    assert schema.decode_core(bytes(out), {}).map_step == [5, 8, 8]


@pytest.mark.unit
def test_parallel_array_lengths_are_checked():
    s = Strings()
    for bad in (st.RunCore(enc_floor=[1, 2], enc_act=[0]), st.RunCore(map_step=[1, 2], map_hp=[1]),
                st.RunCore(map_step=[1], map_fork_ok=b"\x01\x00")):
        with pytest.raises(ValueError):
            schema.encode_core(bad, s.intern)


@pytest.mark.unit
def test_acts_and_ctl_roundtrip():
    s = Strings()
    actions = [0, 1, 127, 128, 300, 0]
    ctl = (st.Ctl.reseed(0, 5, keep_top=True), st.Ctl.branch(2, 9), st.Ctl.reseed_ooc(2, 2**32 - 1),
           st.Ctl.resolve(6, 40, ["POTION.FIRE_POTION", "POTION.BLOCK_POTION"]), st.Ctl(6, 99, 1, blob=b"zz"))
    buf = schema.encode_acts(actions, ctl, s.intern)
    got, got_ctl = schema.decode_acts(buf, s)
    assert list(got) == actions and got_ctl == ctl
    assert schema.encode_acts(got, got_ctl, s.intern) == buf
    with pytest.raises(ValueError):
        schema.encode_acts([0], (st.Ctl.branch(2, 1),), s.intern)       # pos > 결정 수
    with pytest.raises(ValueError):
        schema.encode_acts([0, 0], (st.Ctl.branch(2, 1), st.Ctl.branch(1, 1)), s.intern)


@pytest.mark.unit
def test_tape_hash_matches_sink_and_ignores_dictionary():
    actions = [0, 3, 1, 200]
    assert schema.u64_hex(st.tape_hash(actions)) == sink.trace_hash(actions)
    assert schema.fingerprint({"b": 1, "a": "가"}) == sink.fingerprint({"b": 1, "a": "가"})
    ctl = (st.Ctl.resolve(1, 40, ["POTION.X"]),)
    assert st.tape_hash(actions, ctl) != st.tape_hash(actions)
    a, b = Strings(), Strings()
    b.intern("padding")                                              # 다른 세그먼트 사전
    for s in (a, b):
        _, back = schema.decode_acts(schema.encode_acts(actions, ctl, s.intern), s)
        assert st.tape_hash(actions, back) == st.tape_hash(actions, ctl)


@pytest.mark.unit
def test_fingerprints_split_replay_and_observation():
    engine = {"engine_commit": "e", "adapter_source_sha256": "a"}
    iface = {"kind": "ad_host/2", "character": "FOOL", "ascension": 10, "loop_cut": True, "stall_turns": 20}
    fp = st.compute_replay_fp(engine, iface)
    assert len(fp) == 16 and fp == st.compute_replay_fp(dict(engine, route_summary=True), dict(iface, obs_format=27))
    assert fp != st.compute_replay_fp(engine, dict(iface, stall_turns=8))
    assert st.compute_obs_fp({"obs_format": 27, "route_summary": True}) != st.compute_obs_fp({"obs_format": 27})


@pytest.mark.unit
def test_crc32c_known_values_and_vectorized_path():
    assert crc32c.crc32c(b"123456789") == 0xE3069283
    assert crc32c.crc32c(b"") == 0
    rng = random.Random(3)
    for n in (2047, 2048, 2049, 4096, 10_000, 65_539):
        data = rng.randbytes(n)
        assert crc32c.crc32c(data) == crc32c._raw(0xFFFFFFFF, data) ^ 0xFFFFFFFF
