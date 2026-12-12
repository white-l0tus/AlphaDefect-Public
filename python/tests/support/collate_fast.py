"""collate_fast 공용 테스트 도구."""
from __future__ import annotations


import numpy as np


def bits(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a).tobytes()
