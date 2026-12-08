"""실험 명세(TOML 한 장, 설계서 4.11절) 적재·검증. 조건문도 상속도 없다. 모르는 키는 예외다(조용히 무시하지 않는다).

```toml
name      = "val200"
backend   = "csharp"                    # "csharp" / "rust-envd" / "rust-eval"(2G RustEvalDriver)
seeds     = { prefix = "VAL", count = 200 }   # 또는 ["VAL0000", ...], {file = "시드.json", count = N[, start = I]}(명세 파일 기준 경로)
weights  = "ema"                       # 필수(I-6)
game_mode = "standard"                 # "standard"(기본) / "dread"(backend = "csharp", ascension = 10에서만)
precision = "fp32_strict"
arms      = ["greedy"]
envs      = 4                           # 워커당 엔진 수
workers   = 4
hooks     = ["diagnostics", "mypkg.mod:MyHook"]
trace     = "off"                       # "off"(기본) / "summary"(코어 요약·확장) / "full"(+ 행동 열): `.s2t`를 JSONL과 함께 쓴다
trace_out = "trace"                     # 트레이스 데이터셋(상대 경로는 --out 기준). 이것만 적으면 trace = "full"
[limits]                                # 없으면 계약 기본값. 있으면 사유 필수(I-5). preset = "ability_test_compat"도 된다
reason = "과거 ability_test 결과와 대조"
preset = "ability_test_compat"
[override]                              # 계약 재정의(절제 실험). 사유 필수
reason = "부정 대조"
route_summary = false
[tripwire]                              # 승률 인계철선(4.8절). expect가 없으면 체크포인트 사이드카에서 찾는다
expect = 0.83
[canary]
golden = "experiments/evalkit/golden/fool_v36500_canary.jsonl"
[rust]                                  # backend = "rust-eval"에서만. greedy 외 arm은 run_eval 인자를 반드시 적는다
binary = "/path/to/run_eval"            # 없으면 sts2env.runtime.find_rust_bin("run_eval")
model = "fool_v36500.onnx"              # run_eval --model(없으면 체크포인트 경로). 추론은 remote:소켓(sts2eval serve)
value_mode = "contract"
arm_args = { ad_search = ["--mode", "mcts", "--ad", "on"] }
```
"""
from __future__ import annotations

import dataclasses
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .contract import GAME_MODES, EvalContract, Limits
from .sink import TRACE_MODES, fingerprint

BACKENDS = ("csharp", "rust-envd", "rust-eval")
PY_ARMS = ("greedy", "merged")          # PyDriver가 직접 고르는 arm(그 밖의 arm은 rust-eval 드라이버 몫)
PRECISIONS = ("fp32_strict", "bf16_trunk")
PROFILES = ("quiet-cpu", "gpu-shared", "search")
PROFILE_NICE = {"quiet-cpu": 15, "gpu-shared": 10, "search": 15, None: 10}
KEYS = {"name", "backend", "seeds", "ascension", "arms", "weights", "precision", "profile", "device", "envs", "workers", "chunk",
        "hooks", "report", "limits", "override", "tripwire", "canary", "keep_actions", "ckpt", "rust", "game_mode", "trace",
        "trace_out"}
TABLES = {"limits": {"reason", "preset", "run_steps", "combat_steps", "fight_steps", "time_s", "kill_grace_s"},
          "override": None, "tripwire": {"expect", "margin", "min_runs", "arm"}, "canary": {"enabled", "golden"},
          "rust": {"binary", "model", "value_mode", "arm_args"}}
RUST_GREEDY_ARGS = ("--mode", "greedy")
RUST_TRACE = "rust-eval의 트레이스는 이 경로에서 쓰지 않는다(run_eval --trace-out 몫): trace를 끈다"


class SpecError(ValueError):
    """명세가 틀렸다(모르는 키, 빠진 필수값, 사유 없는 재정의, 허용되지 않는 조합)."""


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    backend: str
    seeds: tuple[str, ...]
    weights: str
    precision: str = "fp32_strict"
    ascension: int = 10
    arms: tuple[str, ...] = ("greedy",)
    profile: str | None = None
    device: str = "cpu"
    envs: int = 4
    workers: int = 1
    chunk: int = 8
    hooks: tuple[str, ...] = ()
    report: tuple[str, ...] = ()
    limits: dict | None = None          # {"reason", "preset" 또는 Limits 필드}
    override: dict | None = None        # {"reason", 계약 필드...}
    tripwire: dict = field(default_factory=dict)
    canary: dict = field(default_factory=dict)
    keep_actions: bool = False
    ckpt: str | None = None
    rust: dict | None = None            # rust-eval 전용 {"binary", "model", "value_mode", "arm_args": {arm: [인자...]}}
    source: str | None = None
    game_mode: str = "standard"
    trace: str = "off"                  # S2T 이중 기록(rust-eval 제외)
    trace_out: str | None = None        # 없으면 <out>/trace

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("source")
        if d["rust"] is None:           # rust-eval이 아닌 명세의 지문은 [rust] 도입 전과 같다
            d.pop("rust")
        if d["game_mode"] == "standard":    # 표준 모드 명세의 지문은 game_mode 도입 전과 같다
            d.pop("game_mode")
        if d["trace"] == "off":             # 트레이스를 끈 명세의 지문은 trace 도입 전과 같다
            d.pop("trace")
        if d["trace_out"] is None:
            d.pop("trace_out")
        return d

    def fingerprint(self) -> str:
        return fingerprint(self.as_dict())

    @property
    def nice(self) -> int:
        return PROFILE_NICE[self.profile]

    def tasks(self) -> list[dict]:
        """시드 우선·arm 안쪽 순서(같은 청크에 짝이 함께 들어가 CRN 짝비교가 일찍 쌓이고 인계철선 arm도 처음부터 돈다)."""
        return [{"arm": a, "seed": s, "asc": self.ascension} for s in self.seeds for a in self.arms]

    def rust_arm_args(self, arm: str) -> tuple[str, ...]:
        """rust-eval arm의 run_eval 인자. greedy는 기본 `--mode greedy`, 그 밖의 arm은 명세에 있어야 한다(parse_spec이 검사)."""
        args = ((self.rust or {}).get("arm_args") or {}).get(arm)
        return tuple(args) if args is not None else RUST_GREEDY_ARGS

    def limits_obj(self, base: Limits) -> Limits:
        if not self.limits:
            return base
        lim = dict(self.limits)
        lim.pop("reason")
        if lim.pop("preset", None) == "ability_test_compat":
            return dataclasses.replace(Limits.ability_test_compat(), **lim)
        return dataclasses.replace(base, **lim)

    def with_trace(self, trace_out: str | None) -> "ExperimentSpec":
        """명령줄 `--trace-out`: 명세가 꺼 두었으면 "full"로 켠다."""
        if trace_out is None:
            return self
        if self.backend == "rust-eval":
            raise SpecError(RUST_TRACE)
        return dataclasses.replace(self, trace_out=trace_out, trace="full" if self.trace == "off" else self.trace)

    def trace_dir(self, out: str | Path) -> Path:
        p = Path(self.trace_out or "trace")
        return p if p.is_absolute() else Path(out) / p

    def apply(self, contract: EvalContract) -> EvalContract:
        """명세의 계약 재정의와 한도를 사유와 함께 계약에 얹는다(매니페스트·지문에 남는다)."""
        c = contract
        if self.override:
            ov = dict(self.override)
            c = c.with_override(reason=ov.pop("reason"), **ov)
        if self.limits:
            lim = self.limits_obj(c.limits)
            if lim != c.limits:
                c = c.with_override(reason=self.limits["reason"], limits=lim)
        return c


def _seed_file(v: dict, source: str | None) -> tuple[str, ...]:
    """시드 풀 JSON(`{"seeds": [...]}` 또는 배열)의 [start, start + count). 범위가 모자라면 예외다(조용히 줄지 않는다)."""
    p = Path(v["file"])
    if not p.is_absolute():
        if source is None:
            raise SpecError("seeds.file의 상대 경로는 명세 파일이 있을 때만 쓴다")
        p = Path(source).resolve().parent / p
    try:
        pool = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SpecError(f"seeds.file을 읽을 수 없다: {p}: {e}") from None
    pool = pool.get("seeds") if isinstance(pool, dict) else pool
    start, n = int(v.get("start", 0)), int(v["count"])
    if not isinstance(pool, list) or n < 1 or start < 0 or start + n > len(pool):
        raise SpecError(f"seeds.file {p}: [{start}, {start + n})를 읽을 수 없다(시드 {len(pool) if isinstance(pool, list) else 0}개)")
    return _seeds(pool[start:start + n])


def _seeds(v, source: str | None = None) -> tuple[str, ...]:
    if isinstance(v, dict) and {"file", "count"} <= set(v) <= {"file", "count", "start"}:
        return _seed_file(v, source)
    if isinstance(v, (list, tuple)) and v and all(isinstance(s, str) and s for s in v):
        if len(set(v)) != len(v):
            raise SpecError("seeds에 중복이 있다")
        return tuple(v)
    if isinstance(v, dict) and set(v) <= {"prefix", "count", "start", "width"} and {"prefix", "count"} <= set(v):
        start, n = int(v.get("start", 0)), int(v["count"])
        if n < 1 or start < 0:
            raise SpecError("seeds.count ≥ 1, seeds.start ≥ 0")
        w = int(v.get("width", max(4, len(str(start + n - 1)))))
        return tuple(f"{v['prefix']}{i:0{w}d}" for i in range(start, start + n))
    raise SpecError("seeds는 문자열 목록, {prefix, count[, start, width]} 또는 {file, count[, start]}")


def parse_spec(raw: dict, source: str | None = None) -> ExperimentSpec:
    bad = sorted(set(raw) - KEYS)
    if bad:
        raise SpecError(f"모르는 명세 키: {bad}")
    for k in ("name", "backend", "seeds", "weights"):
        if k not in raw:
            raise SpecError(f"명세에 {k}가 없다" + (" (가중치 변형은 명시한다, I-6)" if k == "weights" else ""))
    for t, allowed in TABLES.items():
        if t in raw:
            if not isinstance(raw[t], dict):
                raise SpecError(f"[{t}]는 표여야 한다")
            extra = sorted(set(raw[t]) - allowed) if allowed is not None else []
            if extra:
                raise SpecError(f"[{t}]의 모르는 키: {extra}")
    for t in ("limits", "override"):
        if t in raw and not str(raw[t].get("reason", "")).strip():
            raise SpecError(f"[{t}]에는 사유(reason)가 필요하다(I-5, 계약 재정의 규칙)")
    if "limits" in raw and raw["limits"].get("preset", "ability_test_compat") != "ability_test_compat":
        raise SpecError("[limits].preset은 ability_test_compat만 있다")
    s = ExperimentSpec(name=str(raw["name"]), backend=raw["backend"], seeds=_seeds(raw["seeds"], source),weights=str(raw["weights"]),
                       precision=raw.get("precision", "fp32_strict"), ascension=int(raw.get("ascension", 10)),
                       arms=tuple(raw.get("arms", ("greedy",))), profile=raw.get("profile"), device=str(raw.get("device", "cpu")),
                       envs=int(raw.get("envs", 4)), workers=int(raw.get("workers", 1)),
                       chunk=int(raw.get("chunk", 50 if raw["backend"] == "rust-eval" else 8)), hooks=tuple(raw.get("hooks", ())),
                       report=tuple(raw.get("report", ())), limits=raw.get("limits"), override=raw.get("override"),
                       tripwire=dict(raw.get("tripwire", {})), canary=dict(raw.get("canary", {})),
                       keep_actions=bool(raw.get("keep_actions", False)), ckpt=raw.get("ckpt"),
                       rust=dict(raw["rust"]) if "rust" in raw else None, source=source,
                       game_mode=raw.get("game_mode", "standard"),
                       trace=raw.get("trace", "full" if raw.get("trace_out") else "off"),
                       trace_out=None if raw.get("trace_out") is None else str(raw["trace_out"]))
    if s.backend not in BACKENDS:
        raise SpecError(f"backend는 {BACKENDS} 중 하나")
    if s.precision not in PRECISIONS:
        raise SpecError(f"precision은 {PRECISIONS} 중 하나")
    if s.profile not in PROFILES + (None,):
        raise SpecError(f"profile은 {PROFILES} 중 하나")
    if not s.arms or len(set(s.arms)) != len(s.arms):
        raise SpecError("arms는 비어 있지 않고 중복이 없어야 한다")
    if s.backend != "rust-eval" and set(s.arms) - set(PY_ARMS):
        raise SpecError(f"{s.backend} 백엔드(PyDriver)의 arm은 {PY_ARMS}만 된다. 탐색 arm은 backend = \"rust-eval\"")
    if s.trace not in TRACE_MODES:
        raise SpecError(f"trace는 {TRACE_MODES} 중 하나")
    if s.trace == "off" and s.trace_out is not None:
        raise SpecError("trace = \"off\"인데 trace_out이 있다")
    if s.trace != "off" and s.backend == "rust-eval":
        raise SpecError(RUST_TRACE)
    if s.game_mode not in GAME_MODES:
        raise SpecError(f"game_mode는 {GAME_MODES} 중 하나")
    if s.game_mode == "dread" and (s.backend not in ("csharp", "rust-envd", "rust-eval") or s.ascension != 10):
        raise SpecError("game_mode = \"dread\"는 ascension = 10에서만 쓴다")
    if s.rust is not None and s.backend != "rust-eval":
        raise SpecError("[rust]는 backend = \"rust-eval\"에서만 쓴다")
    if s.backend == "rust-eval":
        arm_args = (s.rust or {}).get("arm_args") or {}
        if not isinstance(arm_args, dict) or not all(isinstance(v, list) and all(isinstance(x, str) for x in v)
                                                     for v in arm_args.values()):
            raise SpecError("[rust].arm_args는 {arm = [\"인자\", ...]} 표")
        if set(arm_args) - set(s.arms):
            raise SpecError(f"[rust].arm_args에 arms 밖의 arm이 있다: {sorted(set(arm_args) - set(s.arms))}")
        missing = [a for a in s.arms if a != "greedy" and a not in arm_args]
        if missing:
            raise SpecError(f"rust-eval의 탐색 arm {missing}은 [rust].arm_args에 run_eval 인자를 적는다(조용한 기본값 없음)")
        if s.hooks:
            raise SpecError("rust-eval은 스텝 훅을 돌리지 않는다(run_eval 기록의 diagnostics·search만 남는다)")
        if s.ascension != 10:
            raise SpecError("rust-eval(run_eval)은 승천 10만 돈다")
    if min(s.envs, s.workers, s.chunk) < 1:
        raise SpecError("envs·workers·chunk ≥ 1")
    if s.precision == "bf16_trunk" and not s.device.startswith("cuda"):
        raise SpecError("bf16_trunk는 GPU(device = \"cuda:N\")에서만 쓴다")
    if s.limits:
        fields = {f.name for f in dataclasses.fields(Limits)}
        if not set(s.limits) - {"reason", "preset"} <= fields:
            raise SpecError(f"[limits] 필드는 {sorted(fields)}")
    tw = s.tripwire
    if "expect" in tw and not 0 < float(tw["expect"]) <= 1:
        raise SpecError("tripwire.expect는 (0, 1] 승률")
    if tw.get("arm", s.arms[0]) not in s.arms:
        raise SpecError("tripwire.arm은 arms 중 하나")
    return s


def load_spec(path: str | Path) -> ExperimentSpec:
    p = Path(path)
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise SpecError(f"{p}: TOML 오류: {e}") from None
    return parse_spec(raw, source=str(p))
