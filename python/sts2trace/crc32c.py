"""CRC32C(Castagnoli). 외부 패키지 없이, numpy가 있으면 여러 갈래를 한꺼번에 계산해 빠르게 한다."""
from __future__ import annotations

_POLY = 0x82F63B78


def _byte_table() -> list[int]:
    out = []
    for n in range(256):
        c = n
        for _ in range(8):
            c = (c >> 1) ^ _POLY if c & 1 else c >> 1
        out.append(c)
    return out


_T0 = _byte_table()
_LANE = 512                      # 갈래 하나의 바이트 수(4의 배수)
_np = None                       # (numpy, 4바이트 슬라이스 표, 한 갈래만큼 0을 흘리는 표)


def _raw(crc: int, data) -> int:
    """반전 전후 처리를 하지 않은 갱신."""
    t = _T0
    for b in data:
        crc = t[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc


def _numpy_tables():
    global _np
    if _np is None:
        try:
            import numpy as np
        except ImportError:
            _np = False
            return _np
        tables = [_T0]
        for _ in range(3):
            tables.append([_T0[c & 0xFF] ^ (c >> 8) for c in tables[-1]])
        # 초기값의 각 바이트가 0 _LANE개를 지난 뒤의 값: raw(c, d) = shift(c) ^ raw(0, d)
        shift = [[_raw(n << (8 * k), bytes(_LANE)) for n in range(256)] for k in range(4)]
        _np = (np, np.array(tables, dtype=np.uint32), shift)
    return _np


def crc32c(data, value: int = 0) -> int:
    crc = value ^ 0xFFFFFFFF
    n = len(data)
    if n >= 4 * _LANE and (tables := _numpy_tables()):
        np, t, shift = tables
        lanes = n // _LANE
        words = np.frombuffer(data, dtype="<u4", count=lanes * _LANE // 4).reshape(lanes, _LANE // 4)
        c = np.zeros(lanes, dtype=np.uint32)
        for j in range(words.shape[1]):
            x = c ^ words[:, j]
            c = t[3][x & 0xFF] ^ t[2][(x >> 8) & 0xFF] ^ t[1][(x >> 16) & 0xFF] ^ t[0][x >> 24]
        s0, s1, s2, s3 = shift
        for part in c.tolist():
            crc = s0[crc & 0xFF] ^ s1[(crc >> 8) & 0xFF] ^ s2[(crc >> 16) & 0xFF] ^ s3[crc >> 24] ^ part
        data = memoryview(data)[lanes * _LANE:]
    return _raw(crc, data) ^ 0xFFFFFFFF
