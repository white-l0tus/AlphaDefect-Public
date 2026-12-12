"""refactor_gate 공용 테스트 도구."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))


def _ragged(n_steps, toks=(2, 3, 1), cands=(1, 2, 2)):
    from sts2rl.features import Ragged
    toks, cands = list(toks)[:n_steps], list(cands)[:n_steps]
    T, M = sum(toks), sum(cands)
    r = Ragged(np.arange(n_steps * 24, dtype=np.int32).reshape(n_steps, 24), np.arange(T * 5, dtype=np.int32).reshape(T, 5),
               np.arange(T * 16, dtype=np.float32).reshape(T, 16), np.zeros((T, 2), np.float32), np.cumsum([0] + toks),
               np.arange(M * 5, dtype=np.int32).reshape(M, 5), np.arange(M * 4, dtype=np.float32).reshape(M, 4), np.cumsum([0] + cands))
    r.mode = np.ones(n_steps, np.int64)
    return r
