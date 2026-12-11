"""`sts2trace`: S2T v1 통합 트레이스 포맷의 Python 참조 구현(설계서 docs/sts2_trace_format_design.md, Slice 1 묶음 B).

    import sts2trace as st
    ds = st.open(path)
    enc = ds.encounters(columns=["act", "encounter", "boss_ord", "won"], where=st.col("room") == "Boss")
    with st.Writer(out, purpose="eval", producers=[{"arm": "ad32_r2"}]) as w:
        w.add(key={"arm": "ad32_r2", "seed": seed, "asc": 10, "character": "FOOL"}, actions=acts, core=st.RunCore(...))

필수 의존성은 `zstandard`뿐이다. `numpy`가 있으면 행동 열을 배열로 주고, `pyarrow`가 있으면 Parquet 색인을 쓴다.
공개 심볼은 처음 접근할 때 해당 모듈을 임포트한다(PEP 562).
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "Writer": "dataset", "Dataset": "dataset", "Record": "dataset", "DuplicateRecord": "dataset", "ResumeMismatch": "dataset",
    "RunCore": "schema", "Origin": "schema", "Ctl": "schema", "ExtValue": "schema", "Kind": "schema", "Result": "schema",
    "Cause": "schema", "OriginKind": "schema", "SeedClass": "schema", "Room": "schema", "Outcome": "schema",
    "MapRoom": "schema", "compute_replay_fp": "schema", "compute_obs_fp": "schema", "compute_key_hash": "schema",
    "tape_hash": "schema",
    "SegmentReader": "codec", "SegmentWriter": "codec", "CorruptSegment": "codec",
    "SeedGuard": "seedguard", "SeedGuardError": "seedguard", "SeedPoolUnavailable": "seedguard", "EvalSeedError": "seedguard",
    "col": "index",
}
__all__ = ["open", *_EXPORTS]


def open(path) -> Any:                                   # noqa: A001 - 설계서 6.3의 API 이름
    """데이터셋 디렉터리 또는 `.s2t` 파일."""
    from .dataset import Dataset
    return Dataset(path)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
