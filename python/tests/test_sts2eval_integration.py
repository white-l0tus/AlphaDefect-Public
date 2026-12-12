"""Wave 1 통합 스모크(1A+1B+1C 종단): 실제 체크포인트에서 유도한 `EvalContract` + `PolicyRunner` + 실제 엔진 풀
(`CsEnvPool`/`RustEnvPool`, 실행 파일은 `sts2env.runtime`이 찾는다) + `PyDriver` + `ShardSink`로 시드 1개를 끝까지 돌린다.

스텁이 하나도 없다. 체크포인트(`STS2_TEST_CKPT`, 없으면 저장소의 FOOL obs_format 27 체크포인트)와 엔진이 없으면 건너뛴다.
워크트리에서는 엔진 빌드가 옆에 없으므로 `STS2_HEADLESS_DLL`·`STS2_BIN_DIR`로 본 체크아웃의 빌드를 가리킨다.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sts2env.runtime import RuntimeNotFound, find_dotnet, find_headless_dll, find_rust_envd  # noqa: E402
from sts2eval import (CAPS_CSHARP, CAPS_RUST_ENVD, EpisodeKind, Limits, PolicyRunner, PyDriver, ResetSpec, ShardSink,  # noqa: E402
                      load_policy, open_pool, read_runs)
from sts2eval.driver_py import run_identity  # noqa: E402

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[2]
CKPT_NAME = "weights/files_v5/fool_ema_v24181.pt"


def _ckpt() -> Path | None:
    for p in (os.environ.get("STS2_TEST_CKPT"), ROOT / CKPT_NAME, Path.home() / "sts2/AlphaDefect-Public" / CKPT_NAME):
        if p and Path(p).is_file():
            return Path(p)
    return None


def _found(*finders) -> bool:
    try:
        for f in finders:
            f()
    except RuntimeNotFound:
        return False
    return True


# 스모크용 한도. 계약 기본값(20,000스텝·1,800초)을 사유와 함께 재정의해 계약·지문·매니페스트에 남긴다(I-5)
SMOKE = Limits(run_steps=4000, combat_steps=None, fight_steps=None, time_s=600.0)


class Decisions:
    """실제 지도 프레임이 FrameGuard와 러너의 경로 요약 검사를 통과했는지 본다."""
    name = "decisions"

    def on_run_start(self, run):
        run.state[self.name] = set()

    def on_step(self, run, obs, out, a):
        run.state[self.name].add(obs.decision.name)

    def on_run_end(self, run, final, result):
        return sorted(run.state[self.name])


def _e2e(backend: str, caps: frozenset, tmp_path: Path) -> dict:
    lp = load_policy(_ckpt())                                  # 1A: 단일 로더 → 체크포인트에서 유도한 계약
    c0 = lp.contract
    assert (c0.obs_format, c0.route_summary) == (27, True)
    c = c0.with_override(reason="통합 스모크: 시드 1개를 짧은 한도로", limits=SMOKE)
    assert c.fingerprint() != c0.fingerprint() and c.overrides[0][0] == "limits"
    runner = PolicyRunner(lp.net, c, provenance=lp.provenance)
    assert runner.provenance["contract"] == c.fingerprint()
    req = c.reset_request(ResetSpec(EpisodeKind.RUN, "W1INT0"), caps)
    assert req["route_summary"] is True and req["character"] == c.character
    pool = open_pool(backend, 1, c, log_dir=tmp_path / "logs")   # 1C 풀 + 1B 탐색(dotnet·DLL·fool-envd)
    try:
        hooks = [Decisions()]
        ident = run_identity(runner, pool, c.limits, hooks, arm="greedy")
        assert ident["contract"] == c.fingerprint() and ident["limits"] == SMOKE.as_dict()
        out = tmp_path / "out"
        with ShardSink(out, ident) as sink:
            drv = PyDriver(pool, runner, c.limits, arm="greedy", hooks=hooks, sink=sink, log_dir=tmp_path / "logs")
            recs = drv.run([ResetSpec(EpisodeKind.RUN, "W1INT0", tag="e2e")])
        assert len(recs) == 1
        rec = recs[0]
        # 재개: 같은 조건으로 다시 열면 이미 기록된 키를 건너뛴다(엔진에 reset을 보내지 않는다)
        with ShardSink(out, ident) as sink2:
            drv2 = PyDriver(pool, runner, c.limits, arm="greedy", hooks=hooks, sink=sink2)
            assert drv2.run([ResetSpec(EpisodeKind.RUN, "W1INT0", tag="e2e")]) == [] and drv2.skipped == 1
    finally:
        pool.close()
    runs, dups = read_runs(out)
    assert dups == 0 and runs == [rec]
    res = rec["result"]
    assert rec["key"]["seed"] == "W1INT0" and rec["key"]["kind"] == "run" and rec["key"]["character"] == c.character
    assert rec["prov"]["backend"] == pool.backend and rec["prov"]["spec"] == sink.fp
    assert res["steps"] > 0, rec
    assert rec["trace"]["n"] == res["steps"]
    assert res["err"] is None or "엔진 오류" not in res["err"], res
    assert "MAP" in rec["hooks"]["decisions"], rec["hooks"]
    print(f"\n[{backend}] steps={res['steps']} floor={res['floor']} act={res['act']} win={res['win']} stuck={res['stuck']} "
          f"err={res['err']} secs={res['secs']} trace={rec['trace']['hash']}")
    return rec


@pytest.mark.skipif(_ckpt() is None or not _found(find_dotnet, find_headless_dll), reason="체크포인트·dotnet·Sts2Headless.dll 없음")
def test_e2e_csharp_one_seed(tmp_path):
    _e2e("csharp", CAPS_CSHARP, tmp_path)


@pytest.mark.skipif(_ckpt() is None or not _found(find_rust_envd), reason="체크포인트·fool-envd 없음")
def test_e2e_rust_envd_one_seed(tmp_path):
    _e2e("rust-envd", CAPS_RUST_ENVD, tmp_path)
