"""sts2eval 절편 1C: EnvPool·FrameGuard·PyDriver·ShardSink·stats (설계서 4.4–4.7절, G1-e 부정 대조, G2-c 재개 원형).

과제는 1A의 실제 `ResetSpec`을 쓴다. 계약·러너는 대본 구동을 위해 경량 스텁(설계서 4.2–4.3절 덕 타입)으로 대신한다.
실제 계약·러너까지 잇는 1A+1B+1C 종단 스모크는 test_sts2eval_integration.py에 있다.
실제 엔진 스모크(C#, fool-envd)는 `sts2env.runtime`이 실행 파일을 찾을 때만 돈다.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pytest
from sts2env.runtime import RuntimeNotFound, find_dotnet, find_headless_dll, find_rust_envd
from sts2eval.contract import Limits
from sts2eval.driver_py import PyDriver
from sts2eval.envpool import (RUN, CsEnvPool, EnvFault, Frame, FrameGuardError, RustEnvPool)

from tests.support.driver import (
    Contract,
    Runner,
    Spec,
)


# ------------------------------------------------------ 실제 엔진 스모크 ----

def _found(find) -> Path | None:
    try:
        return find()
    except RuntimeNotFound:
        return None


def _dotnet() -> Path | None:
    return _found(find_dotnet)


def _dll() -> Path | None:
    return _found(find_headless_dll)


def _envd() -> Path | None:
    return _found(find_rust_envd)


class Decisions:
    name = "decisions"

    def on_run_start(self, run):
        run.state[self.name] = set()

    def on_step(self, run, obs, out, a):
        run.state[self.name].add(obs.decision.name)

    def on_run_end(self, run, final, result):
        return sorted(run.state[self.name])


def _real(pool, contract, seeds):
    lim = Limits(run_steps=120, combat_steps=None, fight_steps=None, time_s=120.0)
    try:
        return PyDriver(pool, Runner(contract), lim, arm="first").run([Spec(RUN, s) for s in seeds])
    finally:
        pool.close()


@pytest.mark.e2e
@pytest.mark.skipif(_dotnet() is None or _dll() is None, reason="dotnet 또는 Sts2Headless.dll 없음")
def test_real_csharp_pool_smoke_and_route_summary_negative():
    c = Contract()
    recs = _real(CsEnvPool(2, c), c, ["SMOKE0", "SMOKE1"])
    assert len(recs) == 2 and all(r["result"]["steps"] > 0 for r in recs)
    recs = PyDriver(CsEnvPool(1, c), Runner(c), Limits(120, None, None, 120.0), arm="x", hooks=[Decisions()]).run(
        [Spec(RUN, "SMOKE0")])
    assert "MAP" in recs[0]["hooks"]["decisions"]                     # 실제 지도 프레임이 FrameGuard를 통과
    bad = Contract(send_route_summary=False)                           # 계약은 요구하는데 reset에서 빠진 경우(S4)
    with pytest.raises(FrameGuardError, match="경로 요약"):
        _real(CsEnvPool(1, bad), bad, ["SMOKE0"])


@pytest.mark.e2e
@pytest.mark.skipif(_envd() is None, reason="fool-envd 없음")
def test_real_rust_pool_smoke_and_route_summary_negative():
    c = Contract()
    pool = RustEnvPool(3, c, procs=2)
    assert pool.fingerprint()["hello"]["format"] == 27
    try:
        recs = PyDriver(pool, Runner(c), Limits(120, None, None, 120.0), arm="first", hooks=[Decisions()]).run(
            [Spec(RUN, f"SMOKE{k}") for k in range(4)])
    finally:
        pool.close()
    assert len(recs) == 4 and all("MAP" in r["hooks"]["decisions"] for r in recs)
    bad = Contract(send_route_summary=False)
    with pytest.raises(FrameGuardError, match="경로 요약"):
        _real(RustEnvPool(1, bad), bad, ["SMOKE0"])


@pytest.mark.e2e
@pytest.mark.skipif(_envd() is None, reason="fool-envd 없음")
def test_real_rust_pool_kill_restarts_process_and_faults_every_lost_game():
    pool = RustEnvPool(3, Contract(), procs=1)
    try:
        for s in range(3):
            pool.reset(s, Spec(RUN, f"K{s}", tag=s))
        got = {f.slot: f for f in pool.poll(5.0)}
        assert sorted(got) == [0, 1, 2] and all(isinstance(f, Frame) for f in got.values())
        old = pool._procs[0].p
        pool.step(0, 0)                         # 아직 쓰지 않은 step
        pool.kill(1, "무응답 종료")              # 슬롯 2는 드라이버가 프레임을 쥐고 있는 상태
        assert old.poll() is not None and pool._procs[0].p is not old
        faults = {f.slot: f.reason for f in pool.poll(0)}
        assert faults == {0: "fool-envd 프로세스 재시작으로 게임 유실", 1: "무응답 종료"}
        pool.step(2, 0)                         # 재시작으로 게임을 잃은 슬롯: 엔진에 보내지 않고 바로 EnvFault
        (f2,) = pool.poll(0)
        assert isinstance(f2, EnvFault) and f2.slot == 2 and f2.tag == 2
        pool.reset(0, Spec(RUN, "K0", tag="again"))
        (f0,) = pool.poll(5.0)
        assert isinstance(f0, Frame) and f0.tag == "again" and np.array_equal(f0.obs.header, got[0].obs.header)
    finally:
        pool.close()
