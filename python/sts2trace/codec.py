"""세그먼트 `.s2t`의 바이트 배치(설계서 3.3–3.4절).

    segment := SKIP(FileHead) block* SKIP(Footer)?
    block   := SKIP(BlockHead) ZFRAME(CORE) ZFRAME(ACTS)? ZFRAME(EXT)?

- 파일 전체가 표준 zstd 스트림이다. 헤더·꼬리는 스키퍼블 프레임이고 마지막 4바이트가 CRC32C다.
- `BlockHead`는 압축된 본문 전체의 CRC32C도 담는다. zstd가 무시하는 헤더 비트까지 한 바이트 변조를 모두 잡는다.
- 복구: 잘리거나 틀린 첫 블록 뒤에 온전한 헤더가 하나도 없으면 끝 블록 손실로 보고 자른다. 있으면 `CorruptSegment`.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import zstandard

from . import schema, wire
from .crc32c import crc32c
from .wire import WireError

SKIP_HEAD, SKIP_BLOCK, SKIP_FOOTER = 0x184D2A50, 0x184D2A51, 0x184D2A52
MAGIC, FOOTER_MAGIC, VERSION = b"S2T1", b"S2TF", 1
RUNS, META, BLOB, SIDE = 1, 2, 3, 4
CORE, ACTS, EXT = 1, 2, 4
MAX_FRAME = 1 << 30                           # 프레임 원본 길이 상한
_HEAD = struct.Struct("<4sHHQIIQ")            # + crc
_BLOCK = struct.Struct("<BBHIQI6II")          # + crc
_FOOT_ENTRY = struct.Struct("<QIB3x")
HEAD_SIZE = 8 + _HEAD.size + 4                # 44
BLOCK_HEAD_SIZE = 8 + _BLOCK.size + 4         # 60


class CorruptSegment(RuntimeError):
    """끝 블록 손실이 아닌 파손."""


class _Bad(Exception):
    pass


@dataclass(frozen=True)
class FileHead:
    dataset_fp: int
    writer: int
    seq: int
    created_ms: int
    version: int = VERSION

    def pack(self) -> bytes:
        return _skippable(SKIP_HEAD, _with_crc(_HEAD.pack(MAGIC, self.version, 0, self.dataset_fp, self.writer, self.seq,
                                                          self.created_ms)))


@dataclass(frozen=True)
class BlockHead:
    kind: int
    frame_mask: int
    n_records: int
    first_ordinal: int
    dict_id: int
    sizes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]     # (압축, 원본) × CORE, ACTS, EXT
    body_crc: int

    @property
    def body_size(self) -> int:
        return sum(c for c, _ in self.sizes)

    def pack(self) -> bytes:
        flat = [v for pair in self.sizes for v in pair]
        return _skippable(SKIP_BLOCK, _with_crc(_BLOCK.pack(self.kind, self.frame_mask, 0, self.n_records, self.first_ordinal,
                                                            self.dict_id, *flat, self.body_crc)))


@dataclass(frozen=True)
class BlockRef:
    offset: int                  # BlockHead 스키퍼블 프레임의 파일 오프셋
    head: BlockHead

    @property
    def end(self) -> int:
        return self.offset + BLOCK_HEAD_SIZE + self.head.body_size


@dataclass(frozen=True)
class Footer:
    entries: tuple[tuple[int, int, int], ...]   # (블록 오프셋, 레코드 수, 종류)
    total_runs: int
    sealed_ms: int

    def pack(self) -> bytes:
        body = bytearray(FOOTER_MAGIC + struct.pack("<I", len(self.entries)))
        for e in self.entries:
            body += _FOOT_ENTRY.pack(*e)
        body += struct.pack("<QQ", self.total_runs, self.sealed_ms)
        return _skippable(SKIP_FOOTER, _with_crc(bytes(body)))


def _with_crc(body: bytes) -> bytes:
    return body + struct.pack("<I", crc32c(body))


def _skippable(magic: int, payload: bytes) -> bytes:
    return struct.pack("<II", magic, len(payload)) + payload


def _payload(buf, pos: int, magic: int, size: int | None = None) -> bytes:
    """`pos`의 스키퍼블 프레임 본문(CRC 검사 뒤 CRC를 뗀 것)."""
    if pos + 8 > len(buf):
        raise _Bad("프레임 머리가 잘렸다")
    got, n = struct.unpack_from("<II", buf, pos)
    if got != magic:
        raise _Bad(f"매직 {got:#x}")
    if size is not None and n != size or n < 4:
        raise _Bad(f"프레임 길이 {n}")
    if pos + 8 + n > len(buf):
        raise _Bad("프레임 본문이 잘렸다")
    data = bytes(buf[pos + 8:pos + 8 + n])
    if crc32c(data[:-4]) != struct.unpack("<I", data[-4:])[0]:
        raise _Bad("CRC32C 불일치")
    return data[:-4]


def _parse_block(buf, pos: int) -> BlockRef:
    v = _BLOCK.unpack(_payload(buf, pos, SKIP_BLOCK, _BLOCK.size + 4))
    kind, mask, _, n, first, dict_id = v[:6]
    sizes = ((v[6], v[7]), (v[8], v[9]), (v[10], v[11]))
    if any(raw > MAX_FRAME for _, raw in sizes):
        raise _Bad("프레임 원본 길이가 상한을 넘는다")
    ref = BlockRef(pos, BlockHead(kind, mask, n, first, dict_id, sizes, v[12]))
    if ref.end > len(buf):
        raise _Bad("블록 본문이 잘렸다")
    return ref


def _parse_footer(buf, pos: int) -> Footer:
    body = _payload(buf, pos, SKIP_FOOTER)
    if body[:4] != FOOTER_MAGIC or len(body) < 8:
        raise _Bad("Footer 매직")
    n = struct.unpack_from("<I", body, 4)[0]
    if len(body) != 8 + n * _FOOT_ENTRY.size + 16:
        raise _Bad("Footer 길이")
    entries = tuple(_FOOT_ENTRY.unpack_from(body, 8 + i * _FOOT_ENTRY.size) for i in range(n))
    return Footer(entries, *struct.unpack_from("<QQ", body, 8 + n * _FOOT_ENTRY.size))


def _later_header(buf, start: int) -> int | None:
    """`start` 뒤에서 CRC까지 맞는 블록 헤더나 Footer를 찾는다(중간 파손 판정용)."""
    for magic, parse in ((SKIP_BLOCK, lambda p: _payload(buf, p, SKIP_BLOCK, _BLOCK.size + 4)),
                         (SKIP_FOOTER, lambda p: _parse_footer(buf, p))):
        needle = struct.pack("<I", magic)
        pos = buf.find(needle, start)
        while pos >= 0:
            try:
                parse(pos)
                return pos
            except _Bad:
                pos = buf.find(needle, pos + 1)
    return None


@dataclass
class Scan:
    head: FileHead | None
    blocks: list[BlockRef]
    footer: Footer | None
    valid_end: int               # 여기까지가 온전하다
    size: int
    tail_error: str | None       # 잘라 낼 꼬리가 있으면 이유


def _body_ok(buf, ref: BlockRef) -> bool:
    return crc32c(buf[ref.offset + BLOCK_HEAD_SIZE:ref.end]) == ref.head.body_crc


def scan(buf) -> Scan:
    """헤더를 따라가며 블록 목록을 만든다. 본문 CRC는 미봉인 파일의 끝 블록만 여기서 보고 나머지는 읽을 때 본다."""
    size = len(buf)
    try:
        v = _HEAD.unpack(_payload(buf, 0, SKIP_HEAD, _HEAD.size + 4))
    except _Bad as e:
        prefix = struct.pack("<II", SKIP_HEAD, _HEAD.size + 4)
        if size < HEAD_SIZE and bytes(buf[:8]) == prefix[:min(size, 8)]:       # 헤더를 쓰다 죽었다
            return Scan(None, [], None, 0, size, "FileHead가 잘렸다" if size else "빈 파일")
        raise CorruptSegment(f"FileHead: {e}") from None
    if v[0] != MAGIC or v[1] != VERSION:
        raise CorruptSegment(f"지원하지 않는 컨테이너 {v[0]!r} 판 {v[1]}")
    head = FileHead(v[3], v[4], v[5], v[6], v[1])
    blocks: list[BlockRef] = []
    footer, error, pos, runs = None, None, HEAD_SIZE, 0
    while pos < size:
        try:
            magic = struct.unpack_from("<I", buf, pos)[0] if pos + 4 <= size else None
            if magic == SKIP_FOOTER:
                footer = _parse_footer(buf, pos)
                end = pos + 8 + struct.unpack_from("<I", buf, pos + 4)[0]
                if end != size:
                    raise CorruptSegment(f"offset {end}: Footer 뒤에 바이트가 있다")
                want = tuple((b.offset, b.head.n_records, b.head.kind) for b in blocks)
                if footer.entries != want or footer.total_runs != runs:
                    raise CorruptSegment("Footer의 블록 색인이 블록과 다르다")
                pos = end
                break
            ref = _parse_block(buf, pos)
            if ref.head.first_ordinal != runs:
                raise CorruptSegment(f"offset {pos}: 첫 레코드 서수 {ref.head.first_ordinal} ≠ {runs}")
        except _Bad as e:
            later = _later_header(buf, pos + 1)
            if later is not None:
                raise CorruptSegment(f"offset {pos}: {e} (뒤 offset {later}에 온전한 헤더가 있다: 중간 파손)") from None
            error = f"offset {pos}: {e}"
            break
        blocks.append(ref)
        if ref.head.kind == RUNS:
            runs += ref.head.n_records
        pos = ref.end
    if footer is None and error is None and blocks and not _body_ok(buf, blocks[-1]):
        bad = blocks.pop()
        pos, error = bad.offset, f"offset {bad.offset}: 끝 블록 본문 CRC32C 불일치"
    return Scan(head, blocks, footer, pos, size, error)


# ------------------------------------------------------------------ 프레임 ----

def compress(raw: bytes, level: int) -> bytes:
    return zstandard.ZstdCompressor(level=level, write_checksum=True, write_content_size=True).compress(raw)


def decompress(frame: bytes, raw_size: int) -> bytes:
    """프레임 하나를 정확히 `frame` 전부로 풀고 콘텐츠 체크섬을 검사한다."""
    try:
        if not zstandard.get_frame_parameters(frame).has_checksum:
            raise CorruptSegment("콘텐츠 체크섬이 없는 프레임")
        d = zstandard.ZstdDecompressor().decompressobj()
        raw = d.decompress(frame)
    except zstandard.ZstdError as e:
        raise CorruptSegment(f"zstd: {e}") from None
    if not d.eof or d.unused_data or len(raw) != raw_size:
        raise CorruptSegment("zstd 프레임 길이가 헤더와 다르다")
    return raw


def pack_records(records: Sequence[bytes]) -> bytes:
    """`u32 offsets[n+1]`(데이터 시작 기준) + 데이터."""
    offsets, at = [0], 0
    for r in records:
        at += len(r)
        offsets.append(at)
    return struct.pack(f"<{len(offsets)}I", *offsets) + b"".join(records)


def unpack_records(raw: bytes, n: int) -> list[bytes]:
    base = 4 * (n + 1)
    if len(raw) < base:
        raise CorruptSegment("레코드 오프셋 표가 잘렸다")
    offsets = struct.unpack_from(f"<{n + 1}I", raw)
    if offsets[0] != 0 or offsets[-1] != len(raw) - base or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise CorruptSegment("레코드 오프셋 표가 틀렸다")
    return [raw[base + a:base + b] for a, b in zip(offsets, offsets[1:])]


def build_block(kind: int, core: Sequence[bytes], acts: Sequence[bytes] | None = None, ext: Sequence[bytes] | None = None, *,
                first_ordinal: int, level: int = 3) -> tuple[BlockRef, bytes]:
    """블록 하나의 바이트(오프셋 0 기준 `BlockRef`와 함께)."""
    mask, sizes, frames = 0, [], []
    for bit, records in ((CORE, core), (ACTS, acts), (EXT, ext)):
        if records is None:
            sizes.append((0, 0))
            continue
        raw = pack_records(records)
        frame = compress(raw, level)
        mask |= bit
        sizes.append((len(frame), len(raw)))
        frames.append(frame)
    body = b"".join(frames)
    head = BlockHead(kind, mask, len(core), first_ordinal, 0, tuple(sizes), crc32c(body))
    return BlockRef(0, head), head.pack() + body


# ------------------------------------------------------------------ 읽기 ----

class SegmentReader:
    """세그먼트 하나의 읽기. 미봉인 파일의 잘린 끝 블록은 건너뛴다(`tail_error`)."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            self._buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if size else b""
        try:
            self.info = scan(self._buf)
        except CorruptSegment as e:
            raise CorruptSegment(f"{self.path}: {e}") from None
        self._meta: dict | None = None
        self._strings: dict[int, str] = {}

    head = property(lambda self: self.info.head)
    blocks = property(lambda self: self.info.blocks)
    sealed = property(lambda self: self.info.footer is not None)
    tail_error = property(lambda self: self.info.tail_error)

    @property
    def n_runs(self) -> int:
        return sum(b.head.n_records for b in self.blocks if b.head.kind == RUNS)

    def read_frames(self, ref: BlockRef, want: int = CORE | ACTS | EXT) -> list[list[bytes] | None]:
        """[CORE, ACTS, EXT] 레코드 목록. 청하지 않았거나 없는 프레임은 None."""
        if not _body_ok(self._buf, ref):
            raise CorruptSegment(f"{self.path}: offset {ref.offset}: 블록 본문 CRC32C 불일치")
        out: list[list[bytes] | None] = []
        at = ref.offset + BLOCK_HEAD_SIZE
        for bit, (comp, raw) in zip((CORE, ACTS, EXT), ref.head.sizes):
            if ref.head.frame_mask & bit and want & bit:
                try:
                    out.append(unpack_records(decompress(bytes(self._buf[at:at + comp]), raw), ref.head.n_records))
                except CorruptSegment as e:
                    raise CorruptSegment(f"{self.path}: offset {ref.offset}: {e}") from None
            else:
                out.append(None)
            at += comp
        return out

    def block_at(self, offset: int) -> BlockRef:
        for b in self.blocks:
            if b.offset == offset:
                return b
        raise KeyError(f"{self.path}: offset {offset}에 블록이 없다")

    @property
    def meta(self) -> dict:
        """모든 `META` 블록을 순서대로 합친 것. 문자열 사전은 합집합, 나머지 키는 뒤의 것이 대신한다."""
        if self._meta is None:
            meta: dict = {}
            strings: dict[int, str] = {}
            for ref in self.blocks:
                if ref.head.kind != META:
                    continue
                for rec in self.read_frames(ref, CORE)[0] or ():
                    doc = json.loads(rec)
                    for k, v in doc.pop("strings", {}).items():
                        i = int(k)
                        if i <= 0 or strings.get(i, v) != v:
                            raise CorruptSegment(f"{self.path}: 사전 id {i}가 잘못됐다")
                        strings[i] = v
                    meta.update(doc)
            self._meta, self._strings = meta, strings
        return self._meta

    @property
    def strings(self) -> dict[int, str]:
        self.meta                                # noqa: B018 - META를 읽는다
        return self._strings

    def records(self, want: int = CORE | ACTS | EXT) -> Iterator[tuple[int, int, bytes, bytes | None, bytes | None]]:
        """(블록 오프셋, 블록 안 번호, core, acts, ext)."""
        for ref in self.blocks:
            if ref.head.kind != RUNS:
                continue
            core, acts, ext = self.read_frames(ref, want | CORE)
            for i, c in enumerate(core or ()):
                yield ref.offset, i, c, acts[i] if acts else None, ext[i] if ext else None

    def side(self) -> Iterator[tuple[int, int, str, schema.ExtValue]]:
        """`SIDE` 블록의 (key_hash, step, 네임스페이스, 값)."""
        strings = self.strings
        for ref in self.blocks:
            if ref.head.kind != SIDE:
                continue
            for rec in self.read_frames(ref, CORE)[0] or ():
                step, pos = wire.get_varint(rec, 8)
                i, pos = wire.get_varint(rec, pos)
                n, at = wire.get_varint(rec, pos + 1)
                if len(rec) != at + n or i not in strings:
                    raise CorruptSegment(f"{self.path}: SIDE 레코드가 틀렸다")
                yield int.from_bytes(rec[:8], "little"), step, strings[i], schema.ExtValue(rec[pos], bytes(rec[at:]))

    def blobs(self) -> dict[bytes, bytes]:
        out = {}
        for ref in self.blocks:
            if ref.head.kind != BLOB:
                continue
            for rec in self.read_frames(ref, CORE)[0] or ():
                key, data = bytes(rec[:16]), bytes(rec[16:])
                if blob_hash(data) != key:
                    raise CorruptSegment(f"{self.path}: 블롭 내용이 해시와 다르다")
                out[key] = data
        return out

    def verify(self) -> int:
        """모든 블록을 풀고 레코드를 해석한다(V0). 확인한 런 수를 돌려준다."""
        strings, n = self.strings, 0
        self.blobs()
        for _ in self.side():
            pass
        for ref in self.blocks:
            self.read_frames(ref)
        for _, _, core, acts, ext in self.records():
            c = schema.decode_core(core, strings)
            actions, ctl = schema.decode_acts(acts, strings) if acts is not None else ((), ())
            if len(actions) and (c.flags & schema.F_NO_TAPE or len(actions) != c.steps):
                raise CorruptSegment(f"{self.path}: 행동 {len(actions)}개 ≠ steps {c.steps}")
            if len(actions) and c.tape_hash is not None and schema.tape_hash(actions, ctl) != c.tape_hash:
                raise CorruptSegment(f"{self.path}: tape_hash 불일치")
            if ext is not None:
                schema.decode_ext(ext, strings)
            n += 1
        return n

    def close(self) -> None:
        if isinstance(self._buf, mmap.mmap):
            self._buf.close()
        self._buf = b""

    def __enter__(self) -> "SegmentReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def blob_hash(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


# ------------------------------------------------------------------ 쓰기 ----

def now_ms() -> int:
    return int(time.time() * 1000)


class SegmentWriter:
    """세그먼트 하나를 이어 쓴다. 블록(과 그 앞의 `META`)은 `O_APPEND` 파일에 `write` 한 번으로 붙는다."""

    def __init__(self, path: str | os.PathLike, *, dataset_fp: int, writer: int = 0, seq: int = 0, meta: dict | None = None,
                 level: int = 3, fsync_s: float = 5.0, created_ms: int | None = None):
        self.path, self.level, self.fsync_s = Path(path), level, float(fsync_s)
        self.head = FileHead(dataset_fp, writer, seq, now_ms() if created_ms is None else created_ms)
        self._strings: dict[str, int] = {}
        self._new_strings: dict[int, str] = {}
        # 사본을 둔다: 호출자의 표를 공유하면 `update_meta`가 나중의 변화를 알아채지 못한다
        self._meta = json.loads(schema.dumps({"schema": schema.SCHEMA_META, **(meta or {})}))
        self._dirty = True
        self._entries: list[tuple[int, int, int]] = []
        self._blobs: set[bytes] = set()
        self.n_runs = 0
        self._fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL, 0o644)
        self.size = 0
        self._last_sync = time.monotonic()
        self._write(self.head.pack())

    def intern(self, s: str) -> int:
        i = self._strings.get(s)
        if i is None:
            i = self._strings[s] = len(self._strings) + 1
            self._new_strings[i] = s
        return i

    def update_meta(self, meta: dict) -> None:
        if any(self._meta.get(k) != v for k, v in meta.items()):
            self._meta.update(json.loads(schema.dumps(meta)))
            self._dirty = True

    def _write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(self._fd, view):]
        self.size += len(data)
        if time.monotonic() - self._last_sync >= self.fsync_s:
            self.sync()

    def sync(self) -> None:
        os.fsync(self._fd)
        self._last_sync = time.monotonic()

    def _emit(self, blocks: list[tuple[int, int, bytes]]) -> list[int]:
        """[(종류, 레코드 수, 바이트)]를 한 번에 붙이고 블록 오프셋들을 돌려준다."""
        offsets, at = [], self.size
        for kind, n, data in blocks:
            offsets.append(at)
            self._entries.append((at, n, kind))
            at += len(data)
        self._write(b"".join(data for _, _, data in blocks))
        return offsets

    def _meta_block(self) -> list[tuple[int, int, bytes]]:
        if not (self._dirty or self._new_strings):
            return []
        doc = dict(self._meta) if self._dirty else {"schema": schema.SCHEMA_META}
        if self._new_strings:
            doc["strings"] = {str(i): s for i, s in self._new_strings.items()}
        _, data = build_block(META, [schema.dumps(doc).encode()], first_ordinal=self.n_runs, level=self.level)
        self._new_strings, self._dirty = {}, False
        return [(META, 1, data)]

    def encode_run(self, core: schema.RunCore, actions, ctl=(), ext: dict | None = None) -> tuple[bytes, bytes, bytes]:
        """레코드 하나의 (CORE, ACTS, EXT) 바이트. 새 문자열은 다음 블록 앞의 `META`에 실린다."""
        return (schema.encode_core(core, self.intern), schema.encode_acts(actions, ctl, self.intern),
                schema.encode_ext(ext or {}, self.intern))

    def write_encoded(self, rows: Sequence[tuple[bytes, bytes, bytes]]) -> int:
        """`encode_run`의 결과들을 블록 하나로 쓴다. 블록 오프셋을 돌려준다."""
        if not rows:
            raise ValueError("빈 블록")
        core, acts, ext = (list(col) for col in zip(*rows))
        blocks = self._meta_block()
        _, data = build_block(RUNS, core, acts, ext if any(ext) else None, first_ordinal=self.n_runs, level=self.level)
        blocks.append((RUNS, len(rows), data))
        offset = self._emit(blocks)[-1]
        self.n_runs += len(rows)
        return offset

    def write_runs(self, records: Sequence[tuple]) -> int:
        """[(RunCore, actions, ctl, {ns: ExtValue})] 한 블록."""
        return self.write_encoded([self.encode_run(*r) for r in records])

    def write_blobs(self, blobs: Sequence[bytes]) -> list[bytes]:
        """내용 주소 블롭. 세그먼트 안에서 한 번만 쓴다. 해시 목록을 돌려준다."""
        keys = [blob_hash(b) for b in blobs]
        fresh = {k: b for k, b in zip(keys, blobs) if k not in self._blobs}
        if fresh:
            _, data = build_block(BLOB, [k + b for k, b in fresh.items()], first_ordinal=self.n_runs, level=self.level)
            self._emit(self._meta_block() + [(BLOB, len(fresh), data)])
            self._blobs |= fresh.keys()
        return keys

    def write_side(self, rows: Sequence[tuple[int, int, str, schema.ExtValue]]) -> None:
        """[(key_hash, step, 네임스페이스, 값)] 사이드카 블록."""
        records = []
        for key_hash, step, ns, v in rows:
            rec = bytearray(key_hash.to_bytes(8, "little"))
            wire.put_varint(rec, step)
            wire.put_varint(rec, self.intern(ns))
            rec.append(v.codec)
            wire.put_varint(rec, len(v.data))
            records.append(bytes(rec) + v.data)
        if records:
            blocks = self._meta_block()
            _, data = build_block(SIDE, records, first_ordinal=self.n_runs, level=self.level)
            self._emit(blocks + [(SIDE, len(records), data)])

    def seal(self, sealed_ms: int | None = None) -> None:
        if self._fd < 0:
            return
        if self._dirty or self._new_strings:          # 런 없이 닫아도 세그먼트는 스스로를 설명한다
            self._emit(self._meta_block())
        self._write(Footer(tuple(self._entries), self.n_runs, now_ms() if sealed_ms is None else sealed_ms).pack())
        self.close()

    def close(self) -> None:
        """봉인하지 않고 닫는다."""
        if self._fd >= 0:
            self.sync()
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "SegmentWriter":
        return self

    def __exit__(self, exc_type, *_) -> None:
        self.seal() if exc_type is None else self.close()


def repair_and_seal(path: str | os.PathLike) -> int:
    """미봉인 세그먼트의 잘린 꼬리를 자르고 Footer를 붙인다. 잘라 낸 바이트 수. 헤더도 없으면 파일을 지운다.
    자기 샤드에만 쓴다(다른 작성자가 쓰는 중인 파일을 건드리면 안 된다)."""
    path = Path(path)
    with SegmentReader(path) as r:
        info = r.info
    if info.footer is not None:
        return 0
    if info.head is None:
        path.unlink()
        return info.size
    runs = sum(b.head.n_records for b in info.blocks if b.head.kind == RUNS)
    footer = Footer(tuple((b.offset, b.head.n_records, b.head.kind) for b in info.blocks), runs, now_ms())
    with open(path, "r+b") as f:
        f.truncate(info.valid_end)
        f.seek(info.valid_end)
        f.write(footer.pack())
        f.flush()
        os.fsync(f.fileno())
    return info.size - info.valid_end


__all__ = ["ACTS", "BLOB", "CORE", "CorruptSegment", "EXT", "META", "RUNS", "SIDE", "SegmentReader", "SegmentWriter", "WireError",
           "blob_hash", "build_block", "repair_and_seal", "scan"]
