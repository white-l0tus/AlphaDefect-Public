"""데이터셋 디렉터리: `dataset.json` + `seg/*.s2t` + 파생 색인 `idx/`(설계서 3.2, 6.3절).

- 데이터셋 하나는 신원 하나다. 이어 쓰기는 `dataset.json`의 지문이 같을 때만 허용한다(I-10).
- 세그먼트당 작성자 하나. 블록은 64런, 원본 256 KiB, 첫 버퍼 이후 5초(다음 `add`에서 확인) 중 먼저 닿는 때 쓴다.
- 중복 판정은 `key_hash`다. 같은 키를 다시 쓰면 `DuplicateRecord`.
- 시드 가드: 목적이 `train`·`scout`면 평가 시드를 쓰는 순간 예외. 풀을 못 읽으면 `eval`이 아닌 목적은 열리지 않는다.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import time
import warnings
from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property
from pathlib import Path

from . import codec, ext as extmod, schema, seedguard
from .schema import ExtValue, Origin, RunCore, SeedClass

DATASET_FILE = "dataset.json"
TABLES = ("engines", "ifaces", "obs", "producers")


class ResumeMismatch(RuntimeError):
    """같은 디렉터리에 다른 조건으로 이어 쓰려 했다(I-10)."""


class DuplicateRecord(RuntimeError):
    """이미 기록된 키를 다시 쓰려 했다."""


def write_json_atomic(path: Path, obj: object) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


# Rust 리더가 형 검사하는 표 항목(FORMAT.md 4절). 값은 형이 맞거나 null이어야 한다
_TYPED = {int: ("engine", "ascension", "stall_turns", "obs_format", "bonus_hp"),
          bool: ("loop_cut", "auto_gold", "auto_relics", "route_summary", "privileged", "future_content")}
_REQUIRED = {"ifaces": (("engine", int), ("kind", str)), "producers": (("arm", str),)}


def check_tables(tables: dict) -> None:
    for table, rows in tables.items():
        for row in rows:
            for name, kind in _REQUIRED.get(table, ()):
                if type(row.get(name)) is not kind:
                    raise ValueError(f"{table}: {name}({kind.__name__})은 필수다: {row}")
            if table in ("ifaces", "obs"):
                for kind, names in _TYPED.items():
                    if bad := [n for n in names if row.get(n) is not None and type(row[n]) is not kind]:
                        raise ValueError(f"{table}: {bad}은 {kind.__name__} 또는 null이어야 한다: {row}")


def _numbered(rows: Sequence[dict]) -> list[dict]:
    out = [dict(r, id=r.get("id", i)) for i, r in enumerate(rows)]
    if len({r["id"] for r in out}) != len(out):
        raise ValueError("표의 id가 중복이다")
    return out


def _tables(engines, ifaces, obs, producers) -> dict:
    t = {"engines": _numbered(engines), "ifaces": _numbered(ifaces), "obs": _numbered(obs), "producers": _numbered(producers)}
    check_tables(t)
    by_id = {e["id"]: e for e in t["engines"]}
    for row in t["ifaces"]:
        row.setdefault("replay_fp", schema.compute_replay_fp(by_id.get(row.get("engine"), {}), row))
    for row in t["obs"]:
        row.setdefault("obs_fp", schema.compute_obs_fp(row))
    for row in t["producers"]:
        if "model_card" in row:
            extmod.check_model_card(row["model_card"])
    return t


class Writer:
    def __init__(self, out_dir: str | os.PathLike, *, purpose: str = "eval", identity: dict | None = None, shard: str = "w000",
                 name: str | None = None, engines: Sequence[dict] = (), ifaces: Sequence[dict] = (), obs: Sequence[dict] = (),
                 producers: Sequence[dict] = (), seed_policy: dict | None = None, lineage: Sequence[dict] = (),
                 extra: dict | None = None, seed_pool_dir: str | os.PathLike | None = None, block_runs: int = 64,
                 block_bytes: int = 256 * 1024, flush_s: float = 5.0, level: int = 3, seal_bytes: int = 64 << 20,
                 seal_runs: int = 100_000, fsync_s: float = 5.0):
        if not re.fullmatch(r"[A-Za-z0-9_]+", shard):
            raise ValueError(f"샤드 이름은 영문·숫자·밑줄만 쓴다: {shard!r}")
        self.dir, self.purpose, self.shard = Path(out_dir), purpose, shard
        self.guard = seedguard.open_guard(purpose, seed_pool_dir)
        self.block_runs, self.block_bytes, self.flush_s = block_runs, block_bytes, flush_s
        self.level, self.seal_bytes, self.seal_runs, self.fsync_s = level, seal_bytes, seal_runs, fsync_s
        self.tables = _tables(engines, ifaces, obs, producers)
        policy = {"class": purpose, **(seed_policy or {}), "guard": "strict"}
        self.lineage = list(lineage)
        self.tainted = any(p.get("tainted") for p in self.lineage)
        if self.tainted and purpose in seedguard.GUARDED_PURPOSES:
            raise seedguard.EvalSeedError(f"오염된 부모에서 파생한 데이터는 목적 {purpose!r}에 쓸 수 없다")
        self.identity = identity if identity is not None else {
            "purpose": purpose, "seed_policy": policy, "lineage": self.lineage,
            **{k: [{a: b for a, b in row.items() if a != "model_card"} for row in v] for k, v in self.tables.items()}}
        self.fingerprint = schema.fingerprint(self.identity)
        policy["evalpool_sha256"] = self.guard.pool_sha256 if self.guard else None

        (self.dir / "seg").mkdir(parents=True, exist_ok=True)
        mpath = self.dir / DATASET_FILE
        if mpath.exists():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            if manifest.get("fingerprint") != self.fingerprint:
                raise ResumeMismatch(f"{self.dir}: 데이터셋 지문이 다르다 ({manifest.get('fingerprint')} ≠ {self.fingerprint}). "
                                     "새 디렉터리를 쓴다(I-10)")
        else:
            manifest = {"schema": schema.SCHEMA_DATASET, "name": name or self.dir.name, "purpose": purpose,
                        "fingerprint": self.fingerprint, "identity": self.identity, "seed_policy": policy, **self.tables,
                        "lineage": self.lineage, "ext_registry": [], **(extra or {})}
            write_json_atomic(mpath, manifest)
        self.manifest = manifest
        self._meta = {"dataset_fingerprint": self.fingerprint, "purpose": purpose, "seed_policy": manifest["seed_policy"],
                      "lineage": self.lineage, **self.tables, **(extra or {})}

        own = sorted((self.dir / "seg").glob(f"{shard}-*.s2t"))
        self.repaired = sum(codec.repair_and_seal(p) for p in own)        # 자기 샤드의 잘린 꼬리만 고친다
        own = sorted((self.dir / "seg").glob(f"{shard}-*.s2t"))
        self._seq = 1 + max((int(p.stem.rsplit("-", 1)[1]) for p in own), default=-1)
        self.done: dict[int, int | None] = {}
        for p in sorted((self.dir / "seg").glob("*.s2t")):
            with codec.SegmentReader(p) as r:
                for _, _, raw, _, _ in r.records(codec.CORE):
                    c = schema.decode_core(raw, r.strings)
                    self.done[c.key_hash] = c.tape_hash
        self.resumed = len(self.done)
        self._seg: codec.SegmentWriter | None = None
        self._buf: list[tuple[bytes, bytes, bytes]] = []
        self._buf_bytes = 0
        self._buf_since = 0.0
        self.written = 0

    # -------------------------------------------------------------- 키 ----

    def _producer(self, arm: str) -> int:
        for row in self.tables["producers"]:
            if row.get("arm") == arm:
                return row["id"]
        row = {"id": 1 + max((r["id"] for r in self.tables["producers"]), default=-1), "arm": arm}
        self.tables["producers"].append(row)             # 세그먼트의 META가 생산자 표의 기준이다
        if self._seg:
            self._seg.update_meta({"producers": self.tables["producers"]})
        return row["id"]

    def key_hash(self, key: dict, origin: Origin | None = None) -> int:
        kind = key.get("kind", "run")
        kind = int(schema.Kind[kind.upper()]) if isinstance(kind, str) else int(kind)
        return schema.compute_key_hash(arm=key["arm"], seed=key["seed"], origin=origin or Origin(), asc=key.get("asc", 0),
                                       character=key.get("character", ""), parent=key.get("parent"), tag=key.get("tag"), kind=kind)

    def has(self, key: dict, origin: Origin | None = None) -> bool:
        return self.key_hash(key, origin) in self.done

    def _parent_hash(self, parent: str) -> int:
        """부모 키 문자열(`PyDriver`의 정렬 JSON)이면 부모 레코드의 `key_hash`, 아니면 문자열의 해시."""
        try:
            return self.key_hash(json.loads(parent))
        except (ValueError, KeyError, TypeError, AttributeError):
            return schema.hash_u64(parent.encode())

    # -------------------------------------------------------------- 쓰기 ----

    def add(self, *, key: dict, actions: Sequence[int] | None, core: RunCore | None = None, origin: Origin | None = None,
            ctl: Sequence[schema.Ctl] = (), ext: dict | None = None, iface: int = 0, obs: int = 0,
            blob: bytes | None = None) -> int:
        """런 하나. `key`는 `{arm, seed, asc, character, parent, tag, kind}`, 행동 열이 없으면 `actions=None`(`no_tape`).
        `core`에는 결과·요약만 채우면 되고 신원·해시·시드 등급은 여기서 채운다. `key_hash`를 돌려준다."""
        origin = dataclasses.replace(origin or (core.origin if core else Origin()))
        if blob is not None:
            origin.blob = codec.blob_hash(blob)
        kh = self.key_hash(key, origin)
        if kh in self.done:
            raise DuplicateRecord(f"이미 기록된 키: {schema.dumps(key)}")
        c = dataclasses.replace(core or RunCore())
        c.key_hash, c.origin = kh, origin
        c.producer, c.iface, c.obs = self._producer(key["arm"]), iface, obs
        kind = key.get("kind", "run")
        c.kind = int(schema.Kind[kind.upper()]) if isinstance(kind, str) else int(kind)
        c.seed, c.ascension, c.character = key["seed"], key.get("asc", 0), key.get("character", "")
        c.tag = b"" if key.get("tag") is None else schema.dumps(key["tag"]).encode()
        if not c.parent_key and key.get("parent"):
            c.parent_key = self._parent_hash(key["parent"])

        c.seed_class = int(seedguard.seed_class(c.seed, self.purpose, self.guard))
        if c.seed_class == SeedClass.EVAL or (self.guard and self.guard.is_eval(c.seed)):
            c.flags |= schema.F_EVAL_SEED
        if self.tainted:
            c.flags |= schema.F_TAINTED
        if self.purpose in seedguard.GUARDED_PURPOSES and c.flags & (schema.F_EVAL_SEED | schema.F_TAINTED):
            raise seedguard.EvalSeedError(f"오염 표시가 있는 런은 목적 {self.purpose!r}에 쓸 수 없다: {c.seed!r}")

        values: dict[str, ExtValue] = {}
        for ns, value in (ext or {}).items():
            values[ns] = ExtValue.of(value)
            if ns in extmod.CHECKS:
                extmod.CHECKS[ns](values[ns].decode())

        if actions is None:
            c.flags |= schema.F_NO_TAPE
            actions = ()
        else:
            if c.steps not in (0, len(actions)):
                raise ValueError(f"steps {c.steps}가 행동 수 {len(actions)}와 다르다")
            c.flags &= ~schema.F_NO_TAPE
            c.steps = len(actions)
            c.tape_hash = schema.tape_hash(actions, ctl)

        seg = self._segment()
        if blob is not None:
            seg.write_blobs([blob])
        row = seg.encode_run(c, actions, ctl, values)
        if not self._buf:
            self._buf_since = time.monotonic()
        self._buf.append(row)
        self._buf_bytes += sum(map(len, row))
        self.done[kh] = c.tape_hash
        self.written += 1
        if (len(self._buf) >= self.block_runs or self._buf_bytes >= self.block_bytes
                or time.monotonic() - self._buf_since >= self.flush_s):
            self.flush()
        return kh

    def _segment(self) -> codec.SegmentWriter:
        if self._seg is None:
            digits = "".join(ch for ch in self.shard if ch.isdigit())
            self._seg = codec.SegmentWriter(self.dir / "seg" / f"{self.shard}-{self._seq:06d}.s2t",
                                            dataset_fp=schema.hex_u64(self.fingerprint), writer=int(digits or 0) & 0xFFFFFFFF,
                                            seq=self._seq, meta=self._meta, level=self.level, fsync_s=self.fsync_s)
        return self._seg

    def flush(self) -> None:
        if not self._buf:
            return
        self._seg.write_encoded(self._buf)
        self._buf, self._buf_bytes = [], 0
        if self._seg.size >= self.seal_bytes or self._seg.n_runs >= self.seal_runs:
            self._seg.seal()
            self._seg, self._seq = None, self._seq + 1

    def close(self) -> None:
        self.flush()
        if self._seg is not None:
            self._seg.seal()
            self._seg, self._seq = None, self._seq + 1

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ------------------------------------------------------------------ 읽기 ----

class Record:
    """런 하나. `actions`는 numpy uint16 배열, `ext`는 JSON이면 풀어 준다."""

    def __init__(self, core: RunCore, actions, ctl: tuple, ext_raw: dict[str, ExtValue], meta: dict,
                 locator: tuple[str, int, int]):
        self.core, self.actions, self.ctl, self.ext_raw, self.meta, self.locator = core, actions, ctl, ext_raw, meta, locator

    @cached_property
    def ext(self) -> dict:
        return {ns: v.decode() for ns, v in self.ext_raw.items()}

    def _row(self, table: str, i: int) -> dict:
        return next((r for r in self.meta.get(table, ()) if r.get("id") == i), {})

    producer = property(lambda self: self._row("producers", self.core.producer))
    iface = property(lambda self: self._row("ifaces", self.core.iface))
    arm = property(lambda self: self.producer.get("arm", ""))

    def prefix(self, at_floor: int):
        """`at_floor` 층의 지도 결정 상태를 되살리는 행동 접두 `actions[:map_step]`."""
        for floor, step in zip(self.core.map_floor, self.core.map_step):
            if floor == at_floor:
                return self.actions[:step]
        raise KeyError(f"{at_floor}층의 지도 결정이 없다")

    def digest(self) -> str:
        return schema.record_digest(self.core, self.actions, self.ctl, self.ext_raw)


class Dataset:
    """데이터셋 디렉터리 또는 `.s2t` 파일 하나."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        if self.path.is_file():
            self.dir, self._segments = None, [self.path]
        elif (self.path / DATASET_FILE).is_file() or (self.path / "seg").is_dir():
            self.dir, self._segments = self.path, None
        else:
            raise FileNotFoundError(f"데이터셋이 아니다: {self.path}")

    @cached_property
    def manifest(self) -> dict:
        if self.dir and (self.dir / DATASET_FILE).is_file():
            return json.loads((self.dir / DATASET_FILE).read_text(encoding="utf-8"))
        with codec.SegmentReader(self.segments()[0]) as r:      # 세그먼트는 스스로를 설명한다
            return dict(r.meta, fingerprint=r.meta.get("dataset_fingerprint"))

    @property
    def fingerprint(self) -> str | None:
        return self.manifest.get("fingerprint")

    def segments(self) -> list[Path]:
        return list(self._segments) if self._segments is not None else sorted((self.dir / "seg").glob("*.s2t"))

    def iter(self, sections: Iterable[str] = ("core", "acts", "ext"), *, dedup: bool = True) -> Iterator[Record]:
        sections = set(sections)
        want = codec.CORE | (codec.ACTS if "acts" in sections else 0) | (codec.EXT if "ext" in sections else 0)
        seen: dict[int, int | None] = {}
        for p in self.segments():
            with codec.SegmentReader(p) as r:
                strings = r.strings
                for offset, i, raw, acts, ext in r.records(want):
                    c = schema.decode_core(raw, strings)
                    if dedup:
                        if c.key_hash in seen:
                            if seen[c.key_hash] != c.tape_hash:
                                warnings.warn(f"{p}: 키 {schema.u64_hex(c.key_hash)}({c.seed})의 중복 기록 궤적 해시가 다르다(비결정)",
                                              stacklevel=2)
                            continue
                        seen[c.key_hash] = c.tape_hash
                    actions, ctl = schema.decode_acts(acts, strings) if acts is not None else (None, ())
                    yield Record(c, actions, ctl, schema.decode_ext(ext, strings) if ext else {}, r.meta,
                                 (p.name, offset, i))

    __iter__ = iter

    def get(self, *, seed: str, producer: str | None = None) -> Record:
        for rec in self.iter():
            if rec.core.seed == seed and (producer is None or rec.arm == producer):
                return rec
        raise KeyError(f"런이 없다: seed={seed!r} producer={producer!r}")

    def at(self, locator: tuple[str, int, int]) -> Record:
        """색인의 위치자 `(세그먼트, 블록 오프셋, 블록 안 번호)`로 런 하나만 읽는다."""
        name, offset, i = locator
        path = next(p for p in self.segments() if p.name == name)
        with codec.SegmentReader(path) as r:
            core, acts, ext = r.read_frames(r.block_at(offset))
            strings = r.strings
            actions, ctl = schema.decode_acts(acts[i], strings) if acts else (None, ())
            return Record(schema.decode_core(core[i], strings), actions, ctl,
                          schema.decode_ext(ext[i], strings) if ext else {}, r.meta, locator)

    def runs(self, columns: Sequence[str] | None = None, where=None):
        from . import index
        return index.query(self, "runs", columns, where)

    def encounters(self, columns: Sequence[str] | None = None, where=None):
        from . import index
        return index.query(self, "enc", columns, where)

    def check(self) -> dict:
        """V0: 모든 세그먼트의 체크섬·레코드·스텝 수. 파손은 예외, 잘린 꼬리는 목록으로."""
        runs, tails, unsealed = 0, [], []
        for p in self.segments():
            with codec.SegmentReader(p) as r:
                runs += r.verify()
                if r.tail_error:
                    tails.append(f"{p.name}: {r.tail_error}")
                if not r.sealed:
                    unsealed.append(p.name)
        return {"segments": len(self.segments()), "runs": runs, "truncated_tails": tails, "unsealed": unsealed}


def open_dataset(path: str | os.PathLike) -> Dataset:
    return Dataset(path)
