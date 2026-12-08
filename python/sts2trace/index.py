"""파생 색인(설계서 5.3절): 봉인된 세그먼트마다 `idx/<세그먼트>.runs.parquet`·`.enc.parquet`.

색인은 지워도 세그먼트에서 다시 만든다(T-1). 미봉인 세그먼트는 색인하지 않고 직접 훑어 합친다.
`pyarrow`가 없으면 색인 없이 세그먼트를 직접 훑는다(R-8). 이때 질의 결과는 `RowTable`이다.
"""
from __future__ import annotations

import operator
import os
from collections.abc import Sequence

from . import codec, schema

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as pads
    import pyarrow.parquet as pq
except ImportError:                 # pragma: no cover - 설치 여부에 따라
    pa = pc = pads = pq = None

TABLES = ("runs", "enc")

# (열, 형). "dict"는 사전 부호화 문자열
RUN_COLUMNS = (
    ("key_hash", "u64"), ("seg", "dict"), ("block_off", "i64"), ("rec_idx", "i32"), ("producer", "dict"), ("kind", "dict"),
    ("seed", "str"), ("ascension", "i32"), ("character", "dict"), ("seed_class", "dict"), ("result", "dict"), ("cause", "dict"),
    ("act", "i32"), ("floor", "i32"), ("floor_in_act", "i32"), ("boss_ord", "i32"), ("steps", "i32"), ("hp_start", "i32"),
    ("max_hp_start", "i32"), ("hp_end", "i32"), ("max_hp_end", "i32"), ("gold_end", "i32"), ("deck_end", "i32"),
    ("relics_end", "i32"), ("potions_end", "i32"), ("potion_slots", "i32"), ("death_enc", "i32"), ("game_mode", "dict"),
    ("flags", "i64"), ("eval_seed", "bool"), ("tainted", "bool"), ("no_tape", "bool"), ("loop_cuts", "i32"), ("err", "str"),
    ("n_enc", "i32"), ("tape_hash", "u64"), ("secs", "f32"), ("policy_version", "i64"),
    ("map_step", "li32"), ("map_floor", "li32"), ("map_room", "li32"), ("map_hp", "li32"), ("map_fork_ok", "lbool"),
)
ENC_COLUMNS = (
    ("key_hash", "u64"), ("seg", "dict"), ("block_off", "i64"), ("rec_idx", "i32"), ("producer", "dict"), ("seed", "str"),
    ("seed_class", "dict"), ("run_result", "dict"), ("enc_idx", "i32"), ("step0", "i32"), ("steps", "i32"), ("turns", "i32"),
    ("floor", "i32"), ("act", "i32"), ("room", "dict"), ("encounter", "dict"), ("outcome", "dict"), ("won", "bool"),
    ("boss_ord", "i32"), ("hp0", "i32"), ("hp1", "i32"), ("max_hp", "i32"), ("pots0", "i32"), ("pots_used", "i32"),
    ("deck", "i32"), ("relics", "i32"), ("upgrades", "i32"),
)
COLUMNS = {"runs": RUN_COLUMNS, "enc": ENC_COLUMNS}
_ENC_ARRAYS = (("step0", "enc_step0"), ("steps", "enc_steps"), ("turns", "enc_turns"), ("floor", "enc_floor"),
               ("act", "enc_act"), ("hp0", "enc_hp0"), ("hp1", "enc_hp1"), ("max_hp", "enc_max_hp"), ("pots0", "enc_pots0"),
               ("pots_used", "enc_pots_used"), ("deck", "enc_deck"), ("relics", "enc_relics"), ("upgrades", "enc_upgrades"))


def _name(enum, v: int) -> str | None:
    if not v:
        return None
    return enum(v).name if v in enum._value2member_map_ else str(v)


def room_name(v: int) -> str | None:
    return _name(schema.Room, v)


def outcome_name(v: int) -> str | None:
    n = _name(schema.Outcome, v)
    return n.lower() if n else None


# ------------------------------------------------------------------ 행 만들기 ----

def segment_rows(path) -> tuple[dict[str, list], dict[str, list]]:
    """세그먼트 하나의 (`runs` 열, `enc` 열)."""
    runs = {n: [] for n, _ in RUN_COLUMNS}
    enc = {n: [] for n, _ in ENC_COLUMNS}
    with codec.SegmentReader(path) as r:
        strings, meta, seg = r.strings, r.meta, os.path.basename(path)
        arms = {p.get("id"): p.get("arm") for p in meta.get("producers", ())}
        for offset, i, raw, _, _ in r.records(codec.CORE):
            c = schema.decode_core(raw, strings)
            result = _name(schema.Result, c.result)
            row = {
                "key_hash": c.key_hash, "seg": seg, "block_off": offset, "rec_idx": i, "producer": arms.get(c.producer),
                "kind": schema.Kind(c.kind).name, "seed": c.seed, "ascension": c.ascension, "character": c.character,
                "seed_class": (n := _name(schema.SeedClass, c.seed_class)) and n.lower(), "result": result,
                "cause": _name(schema.Cause, c.cause),
                "game_mode": schema.GAME_MODES[c.game_mode] if c.game_mode < len(schema.GAME_MODES) else str(c.game_mode),
                "flags": c.flags, "eval_seed": bool(c.flags & schema.F_EVAL_SEED), "tainted": bool(c.flags & schema.F_TAINTED),
                "no_tape": bool(c.flags & schema.F_NO_TAPE), "err": c.err or None, "n_enc": c.n_enc,
                "map_step": c.map_step, "map_floor": c.map_floor, "map_room": c.map_room, "map_hp": c.map_hp,
                "map_fork_ok": [c.fork_ok(j) for j in range(c.n_map)] if c.map_fork_ok else [],
            }
            for name, _ in RUN_COLUMNS:
                runs[name].append(row[name] if name in row else getattr(c, name))

            bosses: dict[int, int] = {}
            n = c.n_enc
            for j in range(n):
                room = c.enc_room[j] if c.enc_room else 0
                act = c.enc_act[j] if c.enc_act else 0
                outcome = c.enc_outcome[j] if c.enc_outcome else 0
                boss = 0
                if room == schema.Room.Boss:
                    boss = bosses[act] = bosses.get(act, 0) + 1
                row = {"key_hash": c.key_hash, "seg": seg, "block_off": offset, "rec_idx": i, "producer": arms.get(c.producer),
                       "seed": c.seed, "seed_class": runs["seed_class"][-1], "run_result": result, "enc_idx": j,
                       "room": room_name(room), "encounter": c.enc_id[j] or None if c.enc_id else None,
                       "outcome": outcome_name(outcome), "won": outcome == schema.Outcome.WIN if outcome else None,
                       "boss_ord": boss}
                for col_name, src in _ENC_ARRAYS:
                    values = getattr(c, src)
                    row[col_name] = values[j] if values else None
                for name, _ in ENC_COLUMNS:
                    enc[name].append(row[name])
    return runs, enc


# ------------------------------------------------------------------ 조건식 ----

class Expr:
    """`col("room") == "Boss"` 꼴의 조건식. pyarrow 식으로 바꾸거나 행 하나에 적용한다(null은 참이 아니다)."""

    def __init__(self, op: str, *args):
        self.op, self.args = op, args

    def __and__(self, other):
        return Expr("&", self, other)

    def __or__(self, other):
        return Expr("|", self, other)

    def __invert__(self):
        return Expr("~", self)

    def to_arrow(self):
        if self.op in ("&", "|"):
            a, b = (x.to_arrow() for x in self.args)
            return a & b if self.op == "&" else a | b
        if self.op == "~":
            return ~self.args[0].to_arrow()
        name, value = self.args
        f = pc.field(name)
        if self.op == "isin":
            return f.isin(value)
        return _OPS[self.op](f, value)

    def __call__(self, row: dict):
        if self.op in ("&", "|"):
            a, b = (x(row) for x in self.args)
            if self.op == "&":
                return False if a is False or b is False else None if a is None or b is None else True
            return True if a is True or b is True else None if a is None or b is None else False
        if self.op == "~":
            a = self.args[0](row)
            return None if a is None else not a
        name, value = self.args
        x = row[name]
        if self.op == "isin":
            return x in value
        return None if x is None else _OPS[self.op](x, value)


_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


class col:
    def __init__(self, name: str):
        self.name = name

    def __eq__(self, v):                      # type: ignore[override]
        return Expr("==", self.name, v)

    def __ne__(self, v):                      # type: ignore[override]
        return Expr("!=", self.name, v)

    def __lt__(self, v):
        return Expr("<", self.name, v)

    def __le__(self, v):
        return Expr("<=", self.name, v)

    def __gt__(self, v):
        return Expr(">", self.name, v)

    def __ge__(self, v):
        return Expr(">=", self.name, v)

    def isin(self, values):
        return Expr("isin", self.name, list(values))

    __hash__ = None


class RowTable:
    """pyarrow가 없을 때의 질의 결과(`pyarrow.Table`의 일부만 흉내낸다)."""

    def __init__(self, rows: list[dict], column_names: Sequence[str]):
        self.rows, self.column_names = rows, list(column_names)

    num_rows = property(lambda self: len(self.rows))

    def __len__(self) -> int:
        return len(self.rows)

    def to_pylist(self) -> list[dict]:
        return list(self.rows)

    def column(self, name: str) -> list:
        return [r[name] for r in self.rows]


# ------------------------------------------------------------------ Parquet ----

def _arrow_schema(table: str):
    types = {"u64": pa.uint64(), "i64": pa.int64(), "i32": pa.int32(), "f32": pa.float32(), "str": pa.string(),
             "bool": pa.bool_(), "dict": pa.dictionary(pa.int32(), pa.string()), "li32": pa.list_(pa.int32()),
             "lbool": pa.list_(pa.bool_())}
    return pa.schema([(n, types[t]) for n, t in COLUMNS[table]])


def _arrow_table(table: str, columns: dict[str, list]):
    s = _arrow_schema(table)
    arrays = []
    for f in s:
        if pa.types.is_dictionary(f.type):
            arrays.append(pa.array(columns[f.name], pa.string()).dictionary_encode())
        else:
            arrays.append(pa.array(columns[f.name], f.type))
    return pa.Table.from_arrays(arrays, schema=s)


def _part(ds, seg, table: str):
    return ds.dir / "idx" / f"{seg.stem}.{table}.parquet"


def _fresh(path, size: int) -> bool:
    try:
        return (pq.read_schema(path).metadata or {}).get(b"sts2trace.segment_size") == str(size).encode()
    except (OSError, pa.ArrowException):
        return False


def build(ds, *, force: bool = False) -> dict:
    """봉인된 세그먼트의 색인 파트를 만든다. 이미 있는 파트는 건너뛴다."""
    if pa is None:
        raise RuntimeError("색인에는 pyarrow가 필요하다(없으면 질의가 세그먼트를 직접 훑는다)")
    if ds.dir is None:
        raise ValueError("색인은 데이터셋 디렉터리에만 만든다")
    built, skipped = 0, []
    for seg in ds.segments():
        size = seg.stat().st_size
        if not force and all(_fresh(_part(ds, seg, t), size) for t in TABLES):
            continue
        with codec.SegmentReader(seg) as r:
            sealed = r.sealed
        if not sealed:
            skipped.append(seg.name)
            continue
        (ds.dir / "idx").mkdir(exist_ok=True)
        for table, columns in zip(TABLES, segment_rows(seg)):
            t = _arrow_table(table, columns).replace_schema_metadata({"sts2trace.segment_size": str(size)})
            out = _part(ds, seg, table)
            tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
            pq.write_table(t, tmp, compression="zstd")
            os.replace(tmp, out)
        built += 1
    return {"built": built, "unsealed": skipped}


def _sources(ds, table: str) -> list:
    """세그먼트 순서대로의 pyarrow 원천: 색인 파트 경로(봉인) 또는 메모리 표(미봉인·단일 파일)."""
    if ds.dir is not None:
        try:
            build(ds)
        except OSError:             # 읽기 전용 데이터셋: 메모리에서 만든다
            pass
    out = []
    for seg in ds.segments():
        part = _part(ds, seg, table) if ds.dir is not None else None
        if part is not None and _fresh(part, seg.stat().st_size):
            out.append(str(part))
        else:
            rows = dict(zip(TABLES, segment_rows(seg)))
            out.append(_arrow_table(table, rows[table]))
    return out


def _dataset(sources: list, table: str):
    s = _arrow_schema(table)
    paths = [x for x in sources if isinstance(x, str)]
    tables = [x for x in sources if not isinstance(x, str)]
    children = ([pads.dataset(paths, schema=s, format="parquet")] if paths else []) + [pads.dataset(t) for t in tables]
    if not children:
        return pads.dataset(_arrow_table(table, {n: [] for n, _ in COLUMNS[table]}))
    return children[0] if len(children) == 1 else pads.dataset(children)


def _shadowed(ds) -> set[tuple[str, int, int]]:
    """뒤에 다시 나온 중복 키의 위치자(이어 쓰기 뒤의 중복은 첫 기록만 센다). 보통은 빈 집합."""
    data = _dataset(_sources(ds, "runs"), "runs")
    keys = data.to_table(columns=["key_hash"])["key_hash"]
    if len(keys) == pc.count_distinct(keys).as_py():
        return set()
    t = data.to_table(columns=["key_hash", "seg", "block_off", "rec_idx"])
    seen, out = set(), set()
    for r in sorted(t.to_pylist(), key=lambda r: (r["seg"], r["block_off"], r["rec_idx"])):
        if r["key_hash"] in seen:
            out.add((r["seg"], r["block_off"], r["rec_idx"]))
        seen.add(r["key_hash"])
    return out


def query(ds, table: str, columns: Sequence[str] | None = None, where=None):
    """`runs`(런당 한 행) 또는 `enc`(전투당 한 행). pyarrow가 있으면 `pyarrow.Table`, 없으면 `RowTable`."""
    names = [n for n, _ in COLUMNS[table]]
    columns = list(columns) if columns is not None else names
    if unknown := [c for c in columns if c not in names]:
        raise KeyError(f"{table}에 없는 열: {unknown} (가능: {names})")
    if pa is None:
        return _scan_query(ds, table, columns, where)
    shadowed = _shadowed(ds)
    flt = where.to_arrow() if isinstance(where, Expr) else where
    data = _dataset(_sources(ds, table), table)
    if not shadowed:
        return data.to_table(columns=columns, filter=flt)
    locator = ["seg", "block_off", "rec_idx"]
    t = data.to_table(columns=list(dict.fromkeys(columns + locator)), filter=flt)
    keep = [loc not in shadowed for loc in zip(*(t[c].to_pylist() for c in locator))]
    return t.filter(pa.array(keep, pa.bool_())).select(columns)


def _scan_query(ds, table: str, columns: list[str], where) -> RowTable:
    if where is not None and not isinstance(where, Expr):
        raise TypeError("pyarrow가 없으면 where는 sts2trace.col 식이어야 한다")
    seen: set[int] = set()
    rows: list[dict] = []
    for seg in ds.segments():
        runs, enc = segment_rows(seg)
        shadow = set()
        for kh, off, i in zip(runs["key_hash"], runs["block_off"], runs["rec_idx"]):
            if kh in seen:
                shadow.add((off, i))
            seen.add(kh)
        data = runs if table == "runs" else enc
        names = list(data)
        for values in zip(*data.values()):
            row = dict(zip(names, values))
            if (row["block_off"], row["rec_idx"]) in shadow or (where is not None and where(row) is not True):
                continue
            rows.append({c: row[c] for c in columns})
    return RowTable(rows, columns)
