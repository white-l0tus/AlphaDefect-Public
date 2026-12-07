"""통합 평가·감사 러너(설계서 research_notes/fable_eval_bridge_refactor_design_20261207.md).

Wave 1
- 1A: 평가 계약(`EvalContract`·`ResetSpec`·`Limits`), 단일 로더(`load_policy`), 단일 추론 진입점(`PolicyRunner`), 정밀도 2종과 격자 가드.
- 1C: 두 엔진 공통 환경 풀(`CsEnvPool`·`RustEnvPool`, `open_pool`)과 `FrameGuard`, Python 구동 드라이버(`PyDriver`),
  런 기록 샤드(`ShardSink`·`read_runs`), 짝 비교 통계(`diff`·`wilson`).

Wave 2
- 2E: 포드 안전 계층(`ResourcePlan`·`PodGuard`·`JobBoard`, `pod`).
- 2F: 청크 작업 큐(`WorkQueue`), 실험 명세(`ExperimentSpec`·`load_spec`), 명령줄(`python -m sts2eval`).
- 2G: `RustEvalDriver`, 기존 기록 어댑터, 버킷 추론 서버(`BatchPolicy`, `sts2eval serve`).
- 2H: 내장 훅·집계기(`HOOKS`·`AGGREGATORS`), `KorNames`, 표기 린트(`lint_markdown`).

공개 심볼은 처음 접근할 때 해당 모듈을 임포트한다(PEP 562). `python -m sts2eval`이 `torch`를 임포트하기 전에
스레드 수(`OMP_NUM_THREADS` 등)를 고정할 수 있도록, 패키지 임포트만으로는 `torch`·`numpy`·엔진 모듈을 불러오지 않는다.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS: dict[str, tuple[str, ...]] = {
    "contract": ("CAPS_CSHARP", "CAPS_RUST_ENVD", "Cap", "CapabilityError", "ContractError", "EpisodeKind", "EvalContract",
                 "Limits", "ResetSpec"),
    "driver_py": ("PyDriver",),
    "envpool": ("CSharpPool", "CsEnvPool", "EnvFault", "Frame", "FrameGuard", "FrameGuardError", "RustEnvdPool", "RustEnvPool",
                "open_pool"),
    "policy": ("GREEDY", "MERGED", "FrameError", "LoadedPolicy", "LoadError", "PolicyOut", "PolicyRunner", "Precision",
               "PrecisionError", "Sample", "assert_not_bf16_grid", "load_policy"),
    "sink": ("ShardSink", "read_runs"),
    "stats": ("diff", "wilson"),
    # Wave 2
    "pod": ("CgroupFS", "JobBoard", "PlanRejected", "PodError", "PodGuard", "ResourcePlan", "UnsafeStop", "pressure",
            "read_pid_file", "write_pid_file", "verify_process", "verify_target"),
    "queue": ("WorkQueue", "QueueError", "LeaseLost"),
    "spec": ("ExperimentSpec", "SpecError", "load_spec", "parse_spec"),
    "driver_rust": ("RustEvalDriver", "InferenceUnavailable", "adapt_run_eval", "adapt_ability_test", "read_records"),
    "policy_batch": ("BatchPolicy", "BucketNet"),
    "hooks": ("EvalHook", "Hook", "Aggregator", "CardPickHook", "EventChoiceHook", "AncientHook", "RouteHook", "CardStats",
              "EventStats", "AncientStats", "RouteStats", "HOOKS", "AGGREGATORS"),
    "report": ("KorNames", "Report", "LintError", "LintIssue", "lint_markdown", "md_table", "csv_bytes", "bold", "pct"),
}
_WHERE = {name: mod for mod, names in _EXPORTS.items() for name in names}
__all__ = sorted(_WHERE)


def __getattr__(name: str) -> Any:
    mod = _WHERE.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{mod}", __name__), name)
    globals()[name] = value                 # 다음 접근은 모듈 사전에서 바로 찾는다
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:  # 정적 분석기용(실행 시에는 임포트하지 않는다)
    from .contract import (CAPS_CSHARP, CAPS_RUST_ENVD, Cap, CapabilityError, ContractError, EpisodeKind, EvalContract,  # noqa: F401
                           Limits, ResetSpec)
    from .driver_py import PyDriver  # noqa: F401
    from .driver_rust import InferenceUnavailable, RustEvalDriver, adapt_ability_test, adapt_run_eval, read_records  # noqa: F401
    from .envpool import (CSharpPool, CsEnvPool, EnvFault, Frame, FrameGuard, FrameGuardError, RustEnvdPool,  # noqa: F401
                          RustEnvPool, open_pool)
    from .hooks import (AGGREGATORS, HOOKS, Aggregator, AncientHook, AncientStats, CardPickHook, CardStats,  # noqa: F401
                        EvalHook, EventChoiceHook, EventStats, Hook, RouteHook, RouteStats)
    from .pod import (CgroupFS, JobBoard, PlanRejected, PodError, PodGuard, ResourcePlan, UnsafeStop, pressure,  # noqa: F401
                      read_pid_file, verify_process, verify_target, write_pid_file)
    from .policy import (GREEDY, MERGED, FrameError, LoadedPolicy, LoadError, PolicyOut, PolicyRunner, Precision,  # noqa: F401
                         PrecisionError, Sample, assert_not_bf16_grid, load_policy)
    from .policy_batch import BatchPolicy, BucketNet  # noqa: F401
    from .queue import LeaseLost, QueueError, WorkQueue  # noqa: F401
    from .report import KorNames, LintError, LintIssue, Report, bold, csv_bytes, lint_markdown, md_table, pct  # noqa: F401
    from .sink import ShardSink, read_runs  # noqa: F401
    from .spec import ExperimentSpec, SpecError, load_spec, parse_spec  # noqa: F401
    from .stats import diff, wilson  # noqa: F401
