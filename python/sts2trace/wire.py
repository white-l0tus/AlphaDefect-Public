"""protobuf 호환 와이어 부호화: 최소 LEB128 varint, 지그재그, 필드 태그, packed repeated.

생성 코드 없이 쓰는 참조 구현이다(설계서 3.3절). 모르는 필드는 `iter_fields`가 원문 바이트까지 돌려주므로
읽는 쪽이 건너뛰거나 보존할 수 있다.
"""
from __future__ import annotations

import struct
from collections.abc import Iterator

VARINT, FIXED64, LEN, FIXED32 = 0, 1, 2, 5
U32_MAX, U64_MAX = (1 << 32) - 1, (1 << 64) - 1


class WireError(ValueError):
    """잘렸거나 형식에 맞지 않는 바이트열."""


def put_varint(out: bytearray, n: int) -> None:
    if not 0 <= n <= U64_MAX:
        raise WireError(f"varint 범위 밖의 값: {n}")
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)


def varint(n: int) -> bytes:
    out = bytearray()
    put_varint(out, n)
    return bytes(out)


def get_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """(값, 다음 위치). 최소 부호화가 아닌 varint(끝에 0 바이트)는 거부한다."""
    n = shift = 0
    end = len(buf)
    while True:
        if pos >= end:
            raise WireError("varint가 잘렸다")
        b = buf[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            if b == 0 and shift:
                raise WireError("최소 부호화가 아닌 varint")
            if n > U64_MAX:
                raise WireError("varint가 64비트를 넘는다")
            return n, pos
        shift += 7
        if shift > 63:
            raise WireError("varint가 10바이트를 넘는다")


def zigzag32(n: int) -> int:
    if not -(1 << 31) <= n < (1 << 31):
        raise WireError(f"sint32 범위 밖의 값: {n}")
    return (n << 1) ^ (n >> 31) if n < 0 else n << 1


def unzigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def put_tag(out: bytearray, field: int, wire_type: int) -> None:
    put_varint(out, field << 3 | wire_type)


def put_uint(out: bytearray, field: int, n: int) -> None:
    put_tag(out, field, VARINT)
    put_varint(out, n)


def put_fixed64(out: bytearray, field: int, n: int) -> None:
    if not 0 <= n <= U64_MAX:
        raise WireError(f"fixed64 범위 밖의 값: {n}")
    put_tag(out, field, FIXED64)
    out += struct.pack("<Q", n)


def put_float(out: bytearray, field: int, x: float) -> None:
    put_tag(out, field, FIXED32)
    out += struct.pack("<f", x)


def put_bytes(out: bytearray, field: int, b: bytes) -> None:
    put_tag(out, field, LEN)
    put_varint(out, len(b))
    out += b


def put_packed(out: bytearray, field: int, values) -> None:
    """packed repeated varint. 빈 배열은 아무것도 쓰지 않는다(proto3)."""
    if not values:
        return
    body = bytearray()
    for v in values:
        put_varint(body, v)
    put_bytes(out, field, bytes(body))


def unpack_varints(body: bytes) -> list[int]:
    if not body:
        return []
    if max(body) < 0x80:                    # 흔한 경우: 전부 1바이트
        return list(body)
    out, pos, end = [], 0, len(body)
    while pos < end:
        v, pos = get_varint(body, pos)
        out.append(v)
    return out


def iter_fields(buf: bytes) -> Iterator[tuple[int, int, object, bytes]]:
    """(필드 번호, 와이어 형, 값, 태그를 포함한 원문). VARINT·FIXED는 정수, LEN은 bytes."""
    pos, end = 0, len(buf)
    while pos < end:
        start = pos
        tag, pos = get_varint(buf, pos)
        field, wt = tag >> 3, tag & 7
        if not field:
            raise WireError("필드 번호 0")
        if wt == VARINT:
            val, pos = get_varint(buf, pos)
        elif wt == LEN:
            n, pos = get_varint(buf, pos)
            if pos + n > end:
                raise WireError("길이 필드가 잘렸다")
            val, pos = bytes(buf[pos:pos + n]), pos + n
        elif wt in (FIXED64, FIXED32):
            n = 8 if wt == FIXED64 else 4
            if pos + n > end:
                raise WireError("고정 길이 필드가 잘렸다")
            val, pos = int.from_bytes(buf[pos:pos + n], "little"), pos + n
        else:
            raise WireError(f"지원하지 않는 와이어 형 {wt} (필드 {field})")
        yield field, wt, val, bytes(buf[start:pos])
