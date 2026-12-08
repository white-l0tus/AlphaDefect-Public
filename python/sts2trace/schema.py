"""`sts2trace.v1` 레코드 스키마(설계서 부록 B)와 `ACTS`·`EXT` 레코드, 해시·지문.

메모리의 `RunCore`는 사전 부호화 필드(`character`, `enc_id`, `dominion`)를 문자열로 들고, 와이어에는 세그먼트 사전 id를 쓴다.
`enc_step0`, `map_step`, `map_floor`는 메모리에서 절댓값이고 와이어에서만 델타(첫 값은 절댓값, 이후 u32 차이)다.
바이트 규약 전문은 `sts2-trace` 크레이트의 `FORMAT.md`와 같다.
"""
from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields
from enum import IntEnum

from . import wire
from .wire import WireError

SCHEMA_DATASET = "sts2trace.dataset/1"
SCHEMA_META = "sts2trace.meta/1"


# ------------------------------------------------------------------ 코드 값 ----

class Kind(IntEnum):
    COMBAT = 0
    RUN = 1


class Result(IntEnum):
    RESULT_UNSET = 0
    WIN = 1
    LOSS = 2
    STUCK = 3
    TRUNCATED = 4
    ERROR = 5


class Cause(IntEnum):
    CAUSE_UNSET = 0
    VICTORY = 1
    DEATH_COMBAT = 2
    DEATH_OTHER = 3
    STALL_LOSS = 4
    ENGINE_STUCK = 5
    STEP_CAP = 6
    FIGHT_CAP = 7
    TIME_CAP = 8
    ENGINE_ERROR = 9


class OriginKind(IntEnum):
    SEED = 0
    PREFIX = 1
    REF = 2
    SNAPSHOT = 3
    COMBAT_SPEC = 4
    LIVE = 5


class SeedClass(IntEnum):
    UNSET = 0
    EVAL = 1
    TRAIN = 2
    SCOUT = 3
    PARITY = 4
    LABEL = 5
    LIVE = 6


class Room(IntEnum):
    """`enc_room`"""
    UNKNOWN = 0
    Monster = 1
    Elite = 2
    Boss = 3
    Event = 4


class Outcome(IntEnum):
    """`enc_outcome`"""
    UNKNOWN = 0
    WIN = 1
    DEATH = 2
    STALL_LOSS = 3
    INCOMPLETE = 4


class MapRoom(IntEnum):
    """`map_room` (지도에 표시된 노드 종류)"""
    UNKNOWN = 0
    Monster = 1
    Elite = 2
    Rest = 3
    Shop = 4
    Treasure = 5
    Question = 6
    Boss = 7
    Ancient = 8


F_HARD_CASE, F_HC_FALLBACK, F_NO_TAPE, F_EVAL_SEED, F_TAINTED = 1, 2, 4, 8, 16
FLAG_NAMES = {F_HARD_CASE: "hard_case", F_HC_FALLBACK: "hc_fallback", F_NO_TAPE: "no_tape", F_EVAL_SEED: "eval_seed",
              F_TAINTED: "tainted"}
GAME_MODES = ("standard", "dread")

CHK_NONE, CHK_RUN_HASH, CHK_PUB_HASH = 0, 1, 2


class Codec(IntEnum):
    RAW = 0
    JSON = 1
    CBOR = 2
    PROTOBUF = 3


class CtlOp(IntEnum):
    RESEED = 1
    BRANCH = 2
    RESEED_OOC = 3
    RESOLVE = 4


# ------------------------------------------------------------------ 해시 ----

def dumps(x: object) -> str:
    """정렬 압축 JSON. `sts2eval.sink`의 정규형과 같다."""
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest8(b: bytes) -> bytes:
    return hashlib.blake2b(b, digest_size=8).digest()


def hash_u64(b: bytes) -> int:
    """blake2b 8바이트를 리틀 엔디언 u64로. 와이어의 `fixed64` 바이트가 digest 바이트와 같아진다."""
    return int.from_bytes(digest8(b), "little")


def u64_hex(v: int) -> str:
    """`hash_u64`의 값을 digest 16진 문자열(`sink.trace_hash`·`sink.fingerprint`의 표기)로."""
    return v.to_bytes(8, "little").hex()


def hex_u64(s: str) -> int:
    b = bytes.fromhex(s)
    if len(b) != 8:
        raise ValueError(f"8바이트 해시가 아니다: {s!r}")
    return int.from_bytes(b, "little")


def fingerprint(x: object) -> str:
    return digest8(dumps(x).encode()).hex()


REPLAY_ENGINE_KEYS = ("engine_commit", "adapter_source_sha256", "vocab_sha256", "tables_sha256", "game_version", "target",
                      "headless_sha256", "sts2_sha256")
REPLAY_IFACE_KEYS = ("kind", "character", "ascension", "game_mode", "loop_cut", "stall_turns", "auto_gold", "auto_relics",
                     "auto_single", "bonus_hp", "host_profile")
OBS_KEYS = ("obs_format", "route_summary", "privileged", "future_content", "oracle")


def compute_replay_fp(engine: dict, iface: dict) -> str:
    """상태 전이와 후보 나열에 영향을 주는 것만 접는다(설계서 4.4절). 없는 값은 null."""
    x = {k: engine.get(k) for k in REPLAY_ENGINE_KEYS}
    x.update((k, iface.get(k)) for k in REPLAY_IFACE_KEYS)
    return fingerprint(x)


def compute_obs_fp(obs: dict) -> str:
    """관측에만 영향을 주는 옵션의 지문."""
    return fingerprint({k: obs.get(k) for k in OBS_KEYS})


# ------------------------------------------------------------------ 기원 ----

@dataclass
class Origin:
    kind: int = OriginKind.SEED
    blob: bytes = b""
    parent_dataset: int = 0
    parent_key: int = 0
    prefix_len: int = 0
    prefix_hash: int = 0
    own_from: int = 0
    unknown: bytes = b""

    @classmethod
    def seed(cls) -> "Origin":
        return cls()

    @classmethod
    def prefix(cls, actions: Sequence[int], own_from: int | None = None) -> "Origin":
        n = len(actions)
        return cls(kind=OriginKind.PREFIX, prefix_len=n, prefix_hash=tape_hash(actions), own_from=n if own_from is None else own_from)

    def encode(self) -> bytes:
        out = bytearray()
        if self.kind:
            wire.put_uint(out, 1, int(self.kind))
        if self.blob:
            wire.put_bytes(out, 2, self.blob)
        if self.parent_dataset:
            wire.put_fixed64(out, 3, self.parent_dataset)
        if self.parent_key:
            wire.put_fixed64(out, 4, self.parent_key)
        if self.prefix_len:
            wire.put_uint(out, 5, self.prefix_len)
        if self.prefix_hash:
            wire.put_fixed64(out, 6, self.prefix_hash)
        if self.own_from:
            wire.put_uint(out, 7, self.own_from)
        return bytes(out) + self.unknown

    @classmethod
    def decode(cls, buf: bytes) -> "Origin":
        o = cls()
        names = {1: ("kind", wire.VARINT), 2: ("blob", wire.LEN), 3: ("parent_dataset", wire.FIXED64),
                 4: ("parent_key", wire.FIXED64), 5: ("prefix_len", wire.VARINT), 6: ("prefix_hash", wire.FIXED64),
                 7: ("own_from", wire.VARINT)}
        unknown = bytearray()
        for num, wt, val, raw in wire.iter_fields(buf):
            spec = names.get(num)
            if spec is None:
                unknown += raw
            elif spec[1] != wt:
                raise WireError(f"Origin 필드 {num}의 와이어 형 {wt}")
            else:
                setattr(o, spec[0], val)
        o.unknown = bytes(unknown)
        return o


# ------------------------------------------------------------------ RunCore ----

@dataclass
class RunCore:
    # 신원
    key_hash: int = 0
    producer: int = 0
    iface: int = 0
    obs: int = 0
    kind: int = Kind.RUN
    seed: str = ""
    ascension: int = 0
    character: str = ""
    tag: bytes = b""
    origin: Origin = field(default_factory=Origin)
    parent_key: int = 0
    seed_class: int = SeedClass.UNSET
    # 결과와 종료 상태
    result: int = Result.RESULT_UNSET
    cause: int = Cause.CAUSE_UNSET
    act: int | None = None
    floor: int | None = None
    floor_in_act: int | None = None
    boss_ord: int | None = None
    steps: int = 0
    hp_start: int | None = None
    max_hp_start: int | None = None
    hp_end: int | None = None
    max_hp_end: int | None = None
    gold_end: int | None = None
    deck_end: int | None = None
    relics_end: int | None = None
    potions_end: int | None = None
    potion_slots: int | None = None
    death_enc: int | None = None
    game_mode: int = 0
    dominion: list[str] = field(default_factory=list)
    flags: int = 0
    loop_cuts: int | None = None
    err: str = ""
    # 전투별 병렬 배열
    enc_step0: list[int] = field(default_factory=list)
    enc_steps: list[int] = field(default_factory=list)
    enc_turns: list[int] = field(default_factory=list)
    enc_floor: list[int] = field(default_factory=list)
    enc_act: list[int] = field(default_factory=list)
    enc_room: list[int] = field(default_factory=list)
    enc_id: list[str] = field(default_factory=list)
    enc_outcome: list[int] = field(default_factory=list)
    enc_hp0: list[int] = field(default_factory=list)
    enc_hp1: list[int] = field(default_factory=list)
    enc_max_hp: list[int] = field(default_factory=list)
    enc_pots0: list[int] = field(default_factory=list)
    enc_pots_used: list[int] = field(default_factory=list)
    enc_deck: list[int] = field(default_factory=list)
    enc_relics: list[int] = field(default_factory=list)
    enc_upgrades: list[int] = field(default_factory=list)
    # 지도 결정별 병렬 배열
    map_step: list[int] = field(default_factory=list)
    map_floor: list[int] = field(default_factory=list)
    map_room: list[int] = field(default_factory=list)
    map_hp: list[int] = field(default_factory=list)
    map_fork_ok: bytes = b""
    # 무결성
    tape_hash: int | None = None
    chk_final: int | None = None
    chk_map: bytes = b""
    chk_kind: int = CHK_NONE
    # 운영(비결정, 다이제스트 제외)
    worker: int | None = None
    t_start_ms: int | None = None
    secs: float | None = None
    policy_version: int | None = None
    # 이 판이 모르는 필드의 원문(다시 쓸 때 보존한다)
    unknown: bytes = b""

    @property
    def n_enc(self) -> int:
        return max((len(getattr(self, n)) for n in ENC_FIELDS), default=0)

    @property
    def n_map(self) -> int:
        return max(len(self.map_step), len(self.map_floor), len(self.map_room), len(self.map_hp))

    def fork_ok(self, j: int) -> bool:
        """j번째 지도 결정이 분기 가능한가(`map_fork_ok` 비트셋, 바이트 안에서는 낮은 비트 먼저)."""
        return j // 8 < len(self.map_fork_ok) and bool(self.map_fork_ok[j // 8] >> (j % 8) & 1)


ENC_FIELDS = ("enc_step0", "enc_steps", "enc_turns", "enc_floor", "enc_act", "enc_room", "enc_id", "enc_outcome", "enc_hp0",
              "enc_hp1", "enc_max_hp", "enc_pots0", "enc_pots_used", "enc_deck", "enc_relics", "enc_upgrades")
MAP_FIELDS = ("map_step", "map_floor", "map_room", "map_hp")

# (필드 번호, 이름, 부호화). u=uint, ou=optional uint, os=optional sint32, f64, of64, of=optional float, dict=사전 id,
# p*=packed(pu uint, ps sint32, pd 델타, pdict 사전 id)
_CORE_FIELDS = (
    (1, "key_hash", "f64"), (2, "producer", "u"), (3, "iface", "u"), (4, "obs", "u"), (5, "kind", "u"), (6, "seed", "str"),
    (7, "ascension", "u"), (8, "character", "dict"), (9, "tag", "bytes"), (10, "origin", "origin"), (11, "parent_key", "f64"),
    (12, "seed_class", "u"),
    (16, "result", "u"), (17, "cause", "u"), (18, "act", "ou"), (19, "floor", "ou"), (20, "floor_in_act", "ou"),
    (21, "boss_ord", "ou"), (22, "steps", "u"), (23, "hp_start", "os"), (24, "max_hp_start", "os"), (25, "hp_end", "os"),
    (26, "max_hp_end", "os"), (27, "gold_end", "ou"), (28, "deck_end", "ou"), (29, "relics_end", "ou"), (30, "potions_end", "ou"),
    (31, "potion_slots", "ou"), (32, "death_enc", "os"), (33, "game_mode", "u"), (34, "dominion", "pdict"), (35, "flags", "u"),
    (36, "loop_cuts", "ou"), (37, "err", "str"),
    (48, "enc_step0", "pd"), (49, "enc_steps", "pu"), (50, "enc_turns", "pu"), (51, "enc_floor", "pu"), (52, "enc_act", "pu"),
    (53, "enc_room", "pu"), (54, "enc_id", "pdict"), (55, "enc_outcome", "pu"), (56, "enc_hp0", "ps"), (57, "enc_hp1", "ps"),
    (58, "enc_max_hp", "ps"), (59, "enc_pots0", "pu"), (60, "enc_pots_used", "pu"), (61, "enc_deck", "pu"),
    (62, "enc_relics", "pu"), (63, "enc_upgrades", "pu"),
    (64, "map_step", "pd"), (65, "map_floor", "pd"), (66, "map_room", "pu"), (67, "map_hp", "ps"), (68, "map_fork_ok", "bytes"),
    (80, "tape_hash", "of64"), (81, "chk_final", "of64"), (82, "chk_map", "bytes"), (83, "chk_kind", "u"),
    (96, "worker", "ou"), (97, "t_start_ms", "ou"), (98, "secs", "of"), (99, "policy_version", "ou"),
)
_BY_NUM = {n: (name, enc) for n, name, enc in _CORE_FIELDS}
assert [n for _, n, _ in _CORE_FIELDS] == [f.name for f in fields(RunCore) if f.name != "unknown"]
_U32_FIELDS_64 = {"t_start_ms"}       # uint64로 선언한 uint 필드


def _u32(name: str, v: int) -> int:
    v = int(v)
    if not 0 <= v <= (wire.U64_MAX if name in _U32_FIELDS_64 else wire.U32_MAX):
        raise WireError(f"{name}: 부호 없는 정수 범위 밖의 값 {v}")
    return v


def check_parallel(core: RunCore) -> None:
    """`enc_*`와 `map_*`의 빈 배열이 아닌 것들은 길이가 같아야 한다."""
    for group in (ENC_FIELDS, (*MAP_FIELDS, "chk_map")):
        sizes = {n: len(getattr(core, n)) for n in group if getattr(core, n)}
        if len(set(sizes.values())) > 1:
            raise ValueError(f"병렬 배열의 길이가 다르다: {sizes}")
    n_map = max(core.n_map, len(core.chk_map))
    if core.map_fork_ok and len(core.map_fork_ok) != (n_map + 7) // 8:
        raise ValueError(f"map_fork_ok는 지도 결정 {n_map}개의 비트셋({(n_map + 7) // 8}바이트)이어야 한다")


def encode_core(core: RunCore, intern: Callable[[str], int]) -> bytes:
    check_parallel(core)
    out = bytearray()
    for num, name, enc in _CORE_FIELDS:
        v = getattr(core, name)
        if enc == "u":
            if v:
                wire.put_uint(out, num, _u32(name, v))
        elif enc == "ou":
            if v is not None:
                wire.put_uint(out, num, _u32(name, v))
        elif enc == "os":
            if v is not None:
                wire.put_uint(out, num, wire.zigzag32(int(v)))
        elif enc == "f64":
            if v:
                wire.put_fixed64(out, num, v)
        elif enc == "of64":
            if v is not None:
                wire.put_fixed64(out, num, v)
        elif enc == "of":
            if v is not None:
                wire.put_float(out, num, v)
        elif enc == "str":
            if v:
                wire.put_bytes(out, num, v.encode())
        elif enc == "bytes":
            if v:
                wire.put_bytes(out, num, bytes(v))
        elif enc == "dict":
            if v:
                wire.put_uint(out, num, intern(v))
        elif enc == "origin":
            wire.put_bytes(out, num, v.encode())
        elif enc == "pu":
            wire.put_packed(out, num, [_u32(name, x) for x in v])
        elif enc == "ps":
            wire.put_packed(out, num, [wire.zigzag32(int(x)) for x in v])
        elif enc == "pd":
            prev, deltas = 0, []
            for x in v:
                x = _u32(name, x)
                deltas.append((x - prev) & wire.U32_MAX)
                prev = x
            wire.put_packed(out, num, deltas)
        else:                               # pdict
            wire.put_packed(out, num, [intern(s) if s else 0 for s in v])
    return bytes(out) + core.unknown


def _lookup(strings: dict[int, str], i: int) -> str:
    if not i:
        return ""
    s = strings.get(i)
    if s is None:
        raise WireError(f"세그먼트 사전에 없는 문자열 id {i}")
    return s


_PACKED = {"pu", "ps", "pd", "pdict"}
_SCALAR_WT = {"u": wire.VARINT, "ou": wire.VARINT, "os": wire.VARINT, "dict": wire.VARINT, "f64": wire.FIXED64,
              "of64": wire.FIXED64, "of": wire.FIXED32, "str": wire.LEN, "bytes": wire.LEN, "origin": wire.LEN}


def decode_core(buf: bytes, strings: dict[int, str]) -> RunCore:
    core = RunCore(kind=Kind.COMBAT)        # proto3: 없는 필드는 생성자 기본값(RUN)이 아니라 0이다
    raw_arrays: dict[str, list[int]] = {}
    unknown = bytearray()
    for num, wt, val, raw in wire.iter_fields(buf):
        spec = _BY_NUM.get(num)
        if spec is None:
            unknown += raw
            continue
        name, enc = spec
        if enc in _PACKED:                  # proto3 읽기는 packed와 unpacked를 모두 받는다
            if wt == wire.LEN:
                raw_arrays.setdefault(name, []).extend(wire.unpack_varints(val))
            elif wt == wire.VARINT:
                raw_arrays.setdefault(name, []).append(val)
            else:
                raise WireError(f"{name}: 와이어 형 {wt}")
            continue
        if wt != _SCALAR_WT[enc]:
            raise WireError(f"{name}: 와이어 형 {wt}")
        if enc in ("u", "ou", "f64", "of64", "bytes"):
            setattr(core, name, val)
        elif enc == "os":
            setattr(core, name, wire.unzigzag(val))
        elif enc == "of":
            setattr(core, name, struct.unpack("<f", val.to_bytes(4, "little"))[0])
        elif enc == "str":
            setattr(core, name, val.decode())
        elif enc == "dict":
            setattr(core, name, _lookup(strings, val))
        else:
            core.origin = Origin.decode(val)
    for name, values in raw_arrays.items():
        enc = next(e for _, n, e in _CORE_FIELDS if n == name)
        if enc == "ps":
            values = [wire.unzigzag(x) for x in values]
        elif enc == "pd":
            acc, absolute = 0, []
            for d in values:
                acc = (acc + d) & wire.U32_MAX
                absolute.append(acc)
            values = absolute
        elif enc == "pdict":
            values = [_lookup(strings, i) for i in values]
        setattr(core, name, values)
    core.unknown = bytes(unknown)
    return core


# ------------------------------------------------------------------ 행동·제어 ----

@dataclass(frozen=True)
class Ctl:
    """희소 제어 이벤트. `pos`는 "`acts[:pos]`를 밟고 멈춘 결정에서, `acts[pos]`를 밟기 전"이다."""
    pos: int
    op: int
    arg: int = 0                        # RESEED·RESEED_OOC: seed, BRANCH: salt, RESOLVE: hp
    keep_top: bool = False              # RESEED
    rewards: bool = False               # RESEED
    potions: tuple[str, ...] = ()       # RESOLVE
    blob: bytes = b""                   # 모르는 op의 원문 인자

    @classmethod
    def reseed(cls, pos: int, seed: int, *, keep_top: bool = False, rewards: bool = False) -> "Ctl":
        return cls(pos, CtlOp.RESEED, seed, keep_top=keep_top, rewards=rewards)

    @classmethod
    def branch(cls, pos: int, salt: int) -> "Ctl":
        return cls(pos, CtlOp.BRANCH, salt)

    @classmethod
    def reseed_ooc(cls, pos: int, seed: int) -> "Ctl":
        return cls(pos, CtlOp.RESEED_OOC, seed)

    @classmethod
    def resolve(cls, pos: int, hp: int, potions: Iterable[str] = ()) -> "Ctl":
        return cls(pos, CtlOp.RESOLVE, hp, potions=tuple(potions))

    def to_json(self) -> dict:
        d: dict = {"pos": self.pos, "op": CtlOp(self.op).name if self.op in CtlOp._value2member_map_ else self.op, "arg": self.arg}
        if self.op == CtlOp.RESEED:
            d.update(keep_top=self.keep_top, rewards=self.rewards)
        elif self.op == CtlOp.RESOLVE:
            d["potions"] = list(self.potions)
        elif self.blob:
            d["blob"] = self.blob.hex()
        return d


def _encode_ctl(ctl: Sequence[Ctl], potion_bytes: Callable[[str], bytes]) -> bytes:
    """`varint n_ctl` + 이벤트. `potion_bytes`가 `RESOLVE`의 포션 하나를 부호화한다(디스크: 사전 id, 해시: 문자열)."""
    out = bytearray()
    wire.put_varint(out, len(ctl))
    prev = 0
    for c in ctl:
        if c.pos < prev:
            raise ValueError("제어 이벤트는 pos 순서여야 한다")
        if c.op == CtlOp.RESEED:
            blob = bytes((int(c.keep_top), int(c.rewards)))
        elif c.op == CtlOp.RESOLVE:
            blob = wire.varint(len(c.potions)) + b"".join(map(potion_bytes, c.potions))
        elif c.op in (CtlOp.BRANCH, CtlOp.RESEED_OOC):
            blob = b""
        else:
            blob = c.blob
        for v in (c.pos - prev, int(c.op), c.arg, len(blob)):
            wire.put_varint(out, v)
        out += blob
        prev = c.pos
    return bytes(out)


def tape_hash(actions: Iterable[int], ctl: Sequence[Ctl] = ()) -> int:
    """행동을 부호 있는 32비트 리틀 엔디언으로 이어 붙인 blake2b-8(`sink.trace_hash`와 같다).
    `ctl`이 있으면 정규 바이트를 잇는다. 정규 바이트의 `RESOLVE` 포션은 사전 id가 아니라 문자열이라 세그먼트와 무관하다."""
    a = [int(x) for x in actions]
    buf = struct.pack(f"<{len(a)}i", *a)
    if ctl:
        def as_text(s: str) -> bytes:
            b = s.encode()
            return wire.varint(len(b)) + b
        buf += _encode_ctl(ctl, as_text)
    return hash_u64(buf)


def encode_acts(actions: Sequence[int], ctl: Sequence[Ctl], intern: Callable[[str], int]) -> bytes:
    n = len(actions)
    out = bytearray()
    wire.put_varint(out, n)
    values = actions.tolist() if hasattr(actions, "tolist") else list(actions)
    if values and (min(values) < 0):
        raise ValueError("행동 인덱스는 음수일 수 없다")
    if values and max(values) < 0x80:
        out += bytes(values)
    else:
        for a in values:
            wire.put_varint(out, int(a))
    if any(c.pos > n for c in ctl):
        raise ValueError("제어 이벤트의 pos가 결정 수를 넘는다")
    out += _encode_ctl(ctl, lambda s: wire.varint(intern(s)))
    return bytes(out)


def _actions_array(values):
    try:
        import numpy as np
    except ImportError:                     # numpy가 없는 장비(문서·점검용)에서는 표준 배열
        from array import array
        return array("I", values)
    if isinstance(values, bytes):
        return np.frombuffer(values, dtype=np.uint8).astype(np.uint16)
    return np.asarray(values, dtype=np.uint32 if values and max(values) > 0xFFFF else np.uint16)


def decode_acts(buf: bytes, strings: dict[int, str]):
    """(행동 배열(numpy uint16), 제어 이벤트 튜플)."""
    n, pos = wire.get_varint(buf, 0)
    head = buf[pos:pos + n]
    if len(head) == n and (not n or max(head) < 0x80):
        actions, pos = _actions_array(bytes(head)), pos + n
    else:
        values = []
        for _ in range(n):
            v, pos = wire.get_varint(buf, pos)
            values.append(v)
        actions = _actions_array(values)
    n_ctl, pos = wire.get_varint(buf, pos)
    ctl, at = [], 0
    for _ in range(n_ctl):
        delta, pos = wire.get_varint(buf, pos)
        op, pos = wire.get_varint(buf, pos)
        arg, pos = wire.get_varint(buf, pos)
        size, pos = wire.get_varint(buf, pos)
        blob = bytes(buf[pos:pos + size])
        if len(blob) != size:
            raise WireError("제어 이벤트 인자가 잘렸다")
        pos += size
        at += delta
        if op == CtlOp.RESEED:
            if size != 2:
                raise WireError("RESEED 인자는 2바이트다")
            ctl.append(Ctl.reseed(at, arg, keep_top=bool(blob[0]), rewards=bool(blob[1])))
        elif op == CtlOp.RESOLVE:
            k, p = wire.get_varint(blob, 0)
            potions = []
            for _ in range(k):
                i, p = wire.get_varint(blob, p)
                potions.append(_lookup(strings, i))
            ctl.append(Ctl.resolve(at, arg, potions))
        else:
            ctl.append(Ctl(at, op, arg, blob=blob))
    if pos != len(buf):
        raise WireError("ACTS 레코드 뒤에 남는 바이트가 있다")
    return actions, tuple(ctl)


# ------------------------------------------------------------------ 확장 ----

@dataclass(frozen=True)
class ExtValue:
    """`EXT` 항목 하나의 원문. 모르는 네임스페이스도 그대로 옮긴다(T-7)."""
    codec: int
    data: bytes

    @classmethod
    def of(cls, value: object) -> "ExtValue":
        if isinstance(value, ExtValue):
            return value
        if isinstance(value, (bytes, bytearray)):
            return cls(Codec.RAW, bytes(value))
        return cls(Codec.JSON, dumps(value).encode())

    def decode(self) -> object:
        return json.loads(self.data) if self.codec == Codec.JSON else self.data


def encode_ext(ext: dict[str, ExtValue], intern: Callable[[str], int]) -> bytes:
    out = bytearray()
    for ns in sorted(ext):
        v = ext[ns]
        wire.put_varint(out, intern(ns))
        out.append(v.codec)
        wire.put_varint(out, len(v.data))
        out += v.data
    return bytes(out)


def decode_ext(buf: bytes, strings: dict[int, str]) -> dict[str, ExtValue]:
    out: dict[str, ExtValue] = {}
    pos = 0
    while pos < len(buf):
        i, pos = wire.get_varint(buf, pos)
        if pos >= len(buf):
            raise WireError("EXT 항목이 잘렸다")
        codec = buf[pos]
        n, pos = wire.get_varint(buf, pos + 1)
        data = bytes(buf[pos:pos + n])
        if len(data) != n:
            raise WireError("EXT 항목이 잘렸다")
        pos += n
        ns = _lookup(strings, i)
        if not ns or ns in out:
            raise WireError(f"EXT 네임스페이스가 비었거나 중복이다: {ns!r}")
        out[ns] = ExtValue(codec, data)
    return out


# ------------------------------------------------------------------ 키 ----

def compute_key_hash(*, arm: str, seed: str, origin: Origin, asc: int, character: str, parent: str | None, tag: object,
                     kind: int) -> int:
    """중복 판정 키 `(producer, origin, asc, character, parent, tag, kind)`의 해시. 생산자는 번호가 아니라 arm 이름이다."""
    o: dict = {"kind": int(origin.kind), "seed": seed}
    if origin.kind != OriginKind.SEED:
        o.update(blob=origin.blob.hex() or None, prefix_len=origin.prefix_len, prefix_hash=origin.prefix_hash)
    return hash_u64(dumps({"arm": arm, "origin": o, "asc": asc, "character": character, "parent": parent, "tag": tag,
                           "kind": int(kind)}).encode())


def record_digest(core: RunCore, acts_actions, ctl: Sequence[Ctl], ext: dict[str, ExtValue]) -> str:
    """결정 필드만의 다이제스트(T-8: worker, 시각, 소요 시간, 정책 버전 제외). 세그먼트 사전과 무관하다."""
    d = {name: getattr(core, name) for _, name, _ in _CORE_FIELDS if name not in ("worker", "t_start_ms", "secs", "policy_version")}
    d = {k: v.hex() if isinstance(v, bytes) else v for k, v in d.items() if k != "origin"}
    d["origin"] = core.origin.encode().hex()
    d["acts"] = u64_hex(tape_hash(acts_actions, ctl))
    d["ext"] = {ns: [v.codec, v.data.hex()] for ns, v in sorted(ext.items())}
    return fingerprint(d)
