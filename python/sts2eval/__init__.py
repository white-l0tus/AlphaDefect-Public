"""통합 평가·감사 러너(설계서 research_notes/fable_eval_bridge_refactor_design_20261207.md).

Wave 1
- 1A: 평가 계약(`EvalContract`·`ResetSpec`·`Limits`), 단일 로더(`load_policy`), 단일 추론 진입점(`PolicyRunner`), 정밀도 2종과 격자 가드.
- 1C: 두 엔진 공통 환경 풀(`CsEnvPool`·`RustEnvPool`, `open_pool`)과 `FrameGuard`, Python 구동 드라이버(`PyDriver`),
  런 기록 샤드(`ShardSink`·`read_runs`), 짝 비교 통계(`diff`·`wilson`).
"""
from .contract import (CAPS_CSHARP, CAPS_RUST_ENVD, Cap, CapabilityError, ContractError, EpisodeKind, EvalContract, Limits,
                       ResetSpec)
from .driver_py import PyDriver
from .envpool import CSharpPool, CsEnvPool, EnvFault, Frame, FrameGuard, FrameGuardError, RustEnvdPool, RustEnvPool, open_pool
from .policy import (GREEDY, MERGED, FrameError, LoadedPolicy, LoadError, PolicyOut, PolicyRunner, Precision, PrecisionError,
                     Sample, assert_not_bf16_grid, load_policy)
from .sink import ShardSink, read_runs
from .stats import diff, wilson

__all__ = ["CAPS_CSHARP", "CAPS_RUST_ENVD", "Cap", "CapabilityError", "ContractError", "EpisodeKind", "EvalContract", "Limits",
           "ResetSpec", "GREEDY", "MERGED", "FrameError", "LoadedPolicy", "LoadError", "PolicyOut", "PolicyRunner", "Precision",
           "PrecisionError", "Sample", "assert_not_bf16_grid", "load_policy",
           "CsEnvPool", "RustEnvPool", "CSharpPool", "RustEnvdPool", "EnvFault", "Frame", "FrameGuard", "FrameGuardError",
           "open_pool", "PyDriver", "ShardSink", "read_runs", "diff", "wilson"]
