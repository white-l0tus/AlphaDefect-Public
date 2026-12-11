"""평가 시드 가드(설계서 5.5절). 닫힘 실패: 풀을 읽을 수 없으면 통과가 아니라 예외다.

판정 규칙은 `sts2rl.hard_case`와 같다(접두사 `W1`·`RV1`·`VAL`·`CANARY`·`EVAL`, 저장소 `seeds/`의 고정 풀).
다른 점은 풀 디렉터리가 없거나 비어 있을 때 빈 집합으로 통과하지 않는다는 것이다(C-10 수정).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .schema import SeedClass

EVAL_SEED_PREFIXES = ("W1", "RV1", "VAL", "CANARY", "EVAL")
ENV_POOL_DIR = "STS2_SEED_POOL_DIR"
DEFAULT_POOL_DIR = Path(__file__).resolve().parents[2] / "seeds"
PURPOSES = ("eval", "train", "scout", "parity", "label", "live")
GUARDED_PURPOSES = ("train", "scout")          # 평가 시드를 아예 받지 않는 목적


class SeedGuardError(RuntimeError):
    pass


class SeedPoolUnavailable(SeedGuardError):
    """시드 풀을 읽을 수 없어 판정할 수 없다."""


class EvalSeedError(SeedGuardError):
    """평가 시드(또는 그 파생)가 학습 경로로 가려 했다."""


def has_eval_prefix(seed: str) -> bool:
    return seed.upper().startswith(EVAL_SEED_PREFIXES)


def load_pool(pool_dir: str | os.PathLike) -> frozenset[str]:
    """`seeds/*.json`·`*.txt`의 시드 전부(대문자). 디렉터리가 없거나, 파일이 없거나, 시드가 하나도 없는 파일이 있으면 예외."""
    root = Path(pool_dir)
    if not root.is_dir():
        raise SeedPoolUnavailable(f"평가 시드 풀 디렉터리가 없다: {root}")
    files = sorted(root.glob("*.json")) + sorted(root.glob("*.txt"))
    out: set[str] = set()
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
            if p.suffix == ".json":
                raw = json.loads(text)
                raw = raw["seeds"] if isinstance(raw, dict) else raw
                if not isinstance(raw, list):
                    raise ValueError("시드 배열이 아니다")
            else:
                raw = text.split()
        except (OSError, ValueError, KeyError) as e:
            raise SeedPoolUnavailable(f"평가 시드 풀 파일을 읽지 못했다: {p}: {e!r}") from None
        if not raw:
            raise SeedPoolUnavailable(f"빈 평가 시드 풀 파일: {p}")
        out.update(str(s).upper() for s in raw)
    if not out:
        raise SeedPoolUnavailable(f"평가 시드 풀이 비어 있다: {root}")
    return frozenset(out)


class SeedGuard:
    """읽어 들인 풀 하나로 판정한다. 만들 수 있었다면 풀은 비어 있지 않다."""

    def __init__(self, pool_dir: str | os.PathLike | None = None):
        self.pool_dir = Path(pool_dir or os.environ.get(ENV_POOL_DIR) or DEFAULT_POOL_DIR)
        self.pool = load_pool(self.pool_dir)
        self.pool_sha256 = hashlib.sha256("\n".join(sorted(self.pool)).encode()).hexdigest()

    def is_eval(self, seed: str) -> bool:
        return has_eval_prefix(seed) or seed.upper() in self.pool

    def check_not_eval(self, seed: str, what: str = "학습 경로") -> None:
        if self.is_eval(seed):
            raise EvalSeedError(f"평가 시드는 {what}에 쓸 수 없다: {seed!r}")


def open_guard(purpose: str, pool_dir: str | os.PathLike | None = None) -> SeedGuard | None:
    """목적에 맞는 가드. 목적이 `eval`이면 풀이 없어도 열고(None: 전부 평가 시드로 본다), 그 밖에는 풀이 있어야 한다."""
    if purpose not in PURPOSES:
        raise ValueError(f"알 수 없는 목적 {purpose!r} (가능: {', '.join(PURPOSES)})")
    try:
        return SeedGuard(pool_dir)
    except SeedPoolUnavailable:
        if purpose == "eval":
            return None
        raise


def seed_class(seed: str, purpose: str, guard: SeedGuard | None) -> SeedClass:
    """쓰기 시점의 `seed_class`. 평가 목적 데이터셋의 런은 모두 `eval`이다.
    목적이 `train`·`scout`인데 평가 시드면 예외. 가드가 없는데 목적이 `eval`이 아니어도 예외(닫힘 실패)."""
    if purpose == "eval":
        return SeedClass.EVAL
    if guard is None:
        raise SeedPoolUnavailable(f"목적 {purpose!r}은 평가 시드 풀 없이 쓸 수 없다")
    if guard.is_eval(seed):
        if purpose in GUARDED_PURPOSES:
            raise EvalSeedError(f"평가 시드는 목적 {purpose!r} 데이터셋에 쓸 수 없다: {seed!r}")
        return SeedClass.EVAL
    return SeedClass[purpose.upper()]
