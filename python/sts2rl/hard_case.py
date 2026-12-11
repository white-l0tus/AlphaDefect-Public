"""어려운 사례 은행(hard-case bank): 탐욕 정책이 진 런의 중간 지도 결정에서 학습 런을 다시 시작한다.

은행은 tools/hard_case_scout.py가 만드는 JSONL이다.
  1행   {"type": "header", "version": 1, "engine_commit", "adapter_source_sha256", "game_mode", "ascension", "character",
         "route_summary", "cut_flags", ...}
  이후  {"seed", "actions": [후보 번호...], "floor", "act"(0부터), "death_floor"}
fool-envd는 reset의 seed에 actions를 재생한 뒤 reseed_ooc로 숨은 정보를 다시 뽑는다. 재생에 실패하면 fallback_seed의 새 런을 열고
첫 프레임의 extra["hard_case"]["ok"]를 false로 보낸다.

평가 시드는 은행에 들어갈 수 없다: 평가 접두사와 저장소의 고정 시드 풀(seeds/)을 쓸 때와 읽을 때 모두 거부한다.
판정은 sts2trace.seedguard 한 구현이다(닫힘 실패): 풀을 읽을 수 없으면 통과가 아니라 HardCaseError다.
python/만 배포한 장비에서는 seeds/를 함께 두거나 STS2_SEED_POOL_DIR로 가리킨다.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from sts2trace import seedguard

BANK_VERSION = 1
ASCENSION = 10
COMPAT_KEYS = ("engine_commit", "adapter_source_sha256", "game_mode", "ascension", "character", "route_summary")
EVAL_SEED_PREFIXES = seedguard.EVAL_SEED_PREFIXES      # EVAL: 학습 중 평가(evaluator.py)의 시드
SEED_POOL_DIR = seedguard.DEFAULT_POOL_DIR              # W1·RV1 등의 실제 시드는 접두사가 없는 임의 10글자다


class HardCaseError(RuntimeError):
    """은행을 쓸 수 없다(형식, 엔진·설정 불일치, 평가 시드)."""


@lru_cache(maxsize=None)
def _load_pool(pool_dir: str) -> frozenset:
    try:
        return seedguard.load_pool(pool_dir)
    except seedguard.SeedPoolUnavailable as e:      # 예외는 캐시되지 않는다
        raise HardCaseError(f"{e} (평가 시드를 판정할 수 없다. {seedguard.ENV_POOL_DIR}로 seeds/를 가리킬 것)") from e


def eval_pool_seeds(pool_dir: str | os.PathLike | None = None) -> frozenset:
    """저장소의 고정 평가 시드 전부(seeds/*.json, *.txt, 대문자). 디렉터리가 없거나 비었거나 깨졌으면 HardCaseError."""
    return _load_pool(str(pool_dir or os.environ.get(seedguard.ENV_POOL_DIR) or SEED_POOL_DIR))


def check_not_eval_seed(seed: str) -> None:
    up = seed.upper()
    if seedguard.has_eval_prefix(seed):
        raise HardCaseError(f"평가 시드 접두사는 hard-case 은행에 쓸 수 없다: {seed!r} (금지: {', '.join(EVAL_SEED_PREFIXES)})")
    if up in eval_pool_seeds():
        raise HardCaseError(f"고정 평가 시드 풀(seeds/)의 시드는 hard-case 은행에 쓸 수 없다: {seed!r}")


def engine_hello(rust_bin: str = "") -> dict:
    """fool-envd의 hello 응답. engine_commit, adapter_source_sha256이 없으면 예외."""
    from sts2env.runtime import find_rust_envd, rust_fingerprint
    envd = find_rust_envd(rust_bin or None)
    hello = rust_fingerprint(envd)
    if not hello.get("engine_commit") or not hello.get("adapter_source_sha256"):
        raise HardCaseError(f"{envd}: hello에서 엔진 지문을 읽지 못했다: {hello}")
    return hello


def run_meta(hello: dict, *, game_mode: str, character: str, route_summary: bool) -> dict:
    """은행 헤더와 맞춰 볼 값(COMPAT_KEYS)."""
    return {"engine_commit": hello["engine_commit"], "adapter_source_sha256": hello["adapter_source_sha256"],
            "game_mode": game_mode, "ascension": ASCENSION, "character": character, "route_summary": bool(route_summary)}


def check_header(header: dict, expected: dict, path) -> None:
    if header.get("type") != "header" or header.get("version") != BANK_VERSION:
        raise HardCaseError(f"{path}: 첫 행이 version {BANK_VERSION} 헤더가 아니다")
    bad = [f"{k}: 은행 {header.get(k)!r} ≠ 현재 {expected[k]!r}" for k in COMPAT_KEYS if header.get(k) != expected[k]]
    if bad:
        raise HardCaseError(f"{path}: 현재 엔진·설정과 맞지 않는 hard-case 은행이다(tools/hard_case_scout.py로 다시 만들 것): " + "; ".join(bad))


def _check_entry(e, where: str) -> dict:
    ints = lambda *xs: all(type(x) is int and x >= 0 for x in xs)
    if not (isinstance(e, dict) and isinstance(e.get("seed"), str) and e["seed"] and isinstance(e.get("actions"), list)
            and ints(*e["actions"]) and ints(e.get("floor"), e.get("act"), e.get("death_floor")) and e["act"] <= 2):
        raise HardCaseError(f"{where}: 잘못된 은행 항목")
    check_not_eval_seed(e["seed"])
    return e


def read_bank(path) -> tuple[dict, list[dict]]:
    """(헤더, 항목들). 개행으로 끝나지 않은 마지막 행(쓰는 중)은 버린다. 완결된 행이 깨져 있으면 예외."""
    lines = Path(path).read_bytes().split(b"\n")[:-1]
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append((n, json.loads(line)))
        except ValueError as e:
            raise HardCaseError(f"{path}:{n}: JSON이 아니다: {e}") from None
    if not rows or not isinstance(rows[0][1], dict):
        raise HardCaseError(f"{path}: 헤더 행이 없다")
    return rows[0][1], [_check_entry(e, f"{path}:{n}") for n, e in rows[1:]]


def write_bank(path, header: dict, entries: list[dict]) -> None:
    """임시 파일에 쓰고 이름을 바꾼다(읽는 쪽은 이전 은행 아니면 새 은행만 본다)."""
    path = Path(path)
    for k, e in enumerate(entries):
        _check_entry(e, f"entry {k}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in [header, *entries]:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def replay_ok(extra: dict | None) -> bool:
    """hard-case reset의 첫 프레임: 재생에 성공했으면 True, 새 런으로 대체됐으면 False.
    표지가 아예 없으면 어느 쪽인지 알 수 없으므로(정규 런 통계가 오염될 수 있다) 예외."""
    info = (extra or {}).get("hard_case")
    if not isinstance(info, dict) or "ok" not in info:
        raise HardCaseError("hard-case reset의 첫 프레임에 extra.hard_case.ok가 없다: fool-envd가 hard-case 재생을 지원하는 빌드인지 확인할 것")
    return bool(info["ok"])


class HardCaseBank:
    """은행 읽기. 파일의 수정 시각(과 크기)이 바뀌면 다시 읽는다.
    처음 읽을 때의 문제는 예외다. 다시 읽을 때 문제가 있거나 맞지 않는 은행이면 받지 않고 이전 것을 계속 쓴다."""

    def __init__(self, path, expected: dict, cut_flags: dict | None = None, log=print):
        self.path, self.expected, self.cut_flags, self.log = str(path), dict(expected), cut_flags, log
        self.header: dict = {}
        self.entries: list[dict] = []
        self._sig = None
        self._load(os.stat(self.path))
        if not self.entries:
            self.log(f"hard-case 은행 {self.path}에 항목이 없다: 항목이 생기기 전까지는 모두 새 런이다")

    @classmethod
    def for_config(cls, cfg) -> "HardCaseBank":
        """TrainConfig의 은행(상대 경로는 run_dir 기준)을 현재 fool-envd·설정과 맞춰 연다."""
        path = cfg.hard_case_bank if os.path.isabs(cfg.hard_case_bank) else os.path.join(cfg.run_dir, cfg.hard_case_bank)
        expected = run_meta(engine_hello(cfg.rust_bin), game_mode=cfg.game_mode, character=cfg.character, route_summary=cfg.route_summary)
        return cls(path, expected, cfg.cut_flags(), log=lambda m: print(m, flush=True))

    def _load(self, st) -> None:
        header, entries = read_bank(self.path)
        check_header(header, self.expected, self.path)
        if self.entries and not entries:       # 제자리에서 다시 쓰는 중: 이전 것을 두고 다음에 다시 본다
            return
        if self.cut_flags is not None and header.get("cut_flags") != self.cut_flags:
            self.log(f"경고: hard-case 은행의 cut_flags {header.get('cut_flags')}가 학습 설정 {self.cut_flags}와 다르다(재생 실패가 늘 수 있다)")
        self.header, self.entries, self._sig = header, entries, (st.st_mtime_ns, st.st_size)

    def reload(self) -> bool:
        """바뀐 파일을 새로 받았으면 True."""
        try:
            st = os.stat(self.path)
        except OSError:
            return False
        if (st.st_mtime_ns, st.st_size) == self._sig:
            return False
        before = self._sig
        try:
            self._load(st)
        except (OSError, ValueError, HardCaseError) as e:
            self._sig = (st.st_mtime_ns, st.st_size)       # 같은 파일로 계속 알리지 않는다
            self.log(f"hard-case 은행을 다시 읽지 않는다(이전 {len(self.entries)}건 유지): {e}")
            return False
        if self._sig != before:
            self.log(f"hard-case 은행 다시 읽음: {len(self.entries)}건")
        return self._sig != before

    def __len__(self) -> int:
        return len(self.entries)

    def sample(self, rng) -> tuple[dict, int] | None:
        """(항목, 이번 재시작의 reseed_ooc uint32). 은행이 비었으면 None."""
        if not self.entries:
            return None
        entry = self.entries[int(rng.integers(len(self.entries)))]
        return entry, int(rng.integers(1, 2**31 - 1))
