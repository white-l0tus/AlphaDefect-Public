"""sts2eval 절편 1C: EnvPool·FrameGuard·PyDriver·ShardSink·stats (설계서 4.4–4.7절, G1-e 부정 대조, G2-c 재개 원형).

과제는 1A의 실제 `ResetSpec`을 쓴다. 계약·러너는 대본 구동을 위해 경량 스텁(설계서 4.2–4.3절 덕 타입)으로 대신한다.
실제 계약·러너까지 잇는 1A+1B+1C 종단 스모크는 test_sts2eval_integration.py에 있다.
실제 엔진 스모크(C#, fool-envd)는 `sts2env.runtime`이 실행 파일을 찾을 때만 돈다.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env.env import EngineError
from sts2env.protocol import DecisionKind as D
from sts2eval.contract import Limits, ResetSpec
from sts2eval.driver_py import PyDriver, run_identity
from sts2eval.envpool import (COMBAT, RUN, CsEnvPool, EnvFault, Frame, FrameGuardError, RustEnvPool)
from sts2eval.sink import CorruptShard, DuplicateRecord, ResumeMismatch, ShardSink, key_id, read_runs

from tests.support.driver import (
    Clock,
    Contract,
    Runner,
    ScriptPool,
    Spec,
    _rec,
    drive,
    mk,
)


def by_seed(recs):
    return {r["key"]["seed"] if r["key"]["seed"] is not None else r["key"]["tag"]: r for r in recs}


def run_script(n_steps, end):
    return [mk(D.EVENT, 2, combat=False, floor=1)] + [mk(D.COMBAT, 3, floor=2 + k) for k in range(n_steps - 1)] + [end]


# ------------------------------------------------------------ EnvPool ----

class FakeVec:
    def __init__(self, n):
        self.envs = [SimpleNamespace(_proc=SimpleNamespace(p=SimpleNamespace(kill=lambda: None))) for _ in range(n)]
        self.sent, self.ready = [], []

    def __len__(self):
        return len(self.envs)

    def send(self, i, req):
        self.sent.append((i, req))

    def send_step(self, i, a):
        self.sent.append((i, {"op": "step", "action": a}))

    def recv_ready(self, timeout=None):
        out, self.ready = self.ready, []
        return out

    def close(self):
        pass


@pytest.mark.integration
def test_cs_pool_reset_only_through_contract():
    c = Contract()
    pool = CsEnvPool(2, c, vec=FakeVec(2))
    with pytest.raises(TypeError, match="ResetSpec"):
        pool.reset(0, {"mode": "run", "seed": "A"})
    pool.reset(1, Spec(RUN, "A", tag=7))
    (spec, caps), = c.calls
    assert spec.seed == "A" and "route_summary" in caps and "replay" in caps
    i, req = pool._vec.sent[-1]
    assert i == 1 and req["op"] == "reset" and req["route_summary"] is True and "tag" not in req
    assert pool.last_request(1)["seed"] == "A"
    with pytest.raises(TypeError, match="ResetSpec"):             # 덕 타입 과제도 거부: kind 검사는 ResetSpec이 한다
        pool.reset(0, SimpleNamespace(kind=RUN, seed="A", tag=None))
    with pytest.raises(TypeError, match="EpisodeKind"):
        ResetSpec(None, "A")


@pytest.mark.integration
def test_cs_pool_rejects_contract_mode_mismatch():
    class Bad(Contract):
        def reset_request(self, spec, caps):
            return {"mode": "combat", "spec": {}}
    with pytest.raises(FrameGuardError, match="mode"):
        CsEnvPool(1, Bad(), vec=FakeVec(1)).reset(0, Spec(RUN, "A"))


@pytest.mark.integration
def test_cs_pool_poll_attaches_kind_faults_and_guards():
    pool = CsEnvPool(3, Contract(), vec=FakeVec(3))
    for s in range(3):
        pool.reset(s, Spec(RUN if s else COMBAT, f"S{s}", tag=s))
    pool.kill(2, "무응답 종료")
    pool._vec.ready = [(0, mk()), (1, EngineError("boom")), (2, EngineError("exited"))]
    f0, f1, f2 = pool.poll(0)
    assert isinstance(f0, Frame) and f0.kind == COMBAT and f0.tag == 0
    assert isinstance(f1, EnvFault) and "boom" in f1.reason and f1.kind == RUN
    assert isinstance(f2, EnvFault) and f2.reason == "무응답 종료"
    pool._vec.ready = [(1, mk(D.MAP, 3))]               # 경로 요약 없는 지도 프레임: 즉시 차단
    with pytest.raises(FrameGuardError):
        pool.poll(0)


@pytest.mark.integration
def test_rust_pool_rejects_other_formats():
    with pytest.raises(FrameGuardError, match="27"):
        RustEnvPool(1, Contract(obs_format=29), binary="/nonexistent")


# ------------------------------------------------------------- PyDriver ----

@pytest.mark.integration
def test_driver_terminal_semantics():
    scripts = {"WIN": run_script(3, mk(D.GAME_OVER, 0, done=True, victory=True, floor=49, act=2, hp=30)),
               "LOSS": run_script(2, mk(D.GAME_OVER, 0, done=True, floor=7, hp=0)),
               "STUCK": run_script(2, mk(D.COMBAT, 2, stuck=True, victory=True, floor=9)),
               "NOACT": run_script(1, mk(D.COMBAT, 0, floor=4))}
    recs, d, pool = drive(scripts, [Spec(RUN, s) for s in scripts])
    r = by_seed(recs)
    assert r["WIN"]["result"] == {"win": True, "floor": 49, "act": 2, "stuck": False, "err": None, "steps": 3,
                                  "secs": r["WIN"]["result"]["secs"], "hp_delta": (30 - 50) / 70}
    assert r["LOSS"]["result"]["win"] is False and r["LOSS"]["result"]["floor"] == 7 and not r["LOSS"]["result"]["stuck"]
    assert r["STUCK"]["result"]["win"] is False and r["STUCK"]["result"]["stuck"] is True     # victory여도 정체면 패배
    assert r["NOACT"]["result"]["stuck"] is False and r["NOACT"]["result"]["steps"] == 1
    assert r["WIN"]["trace"]["n"] == 3 and pool.actions  # 매 스텝 0번 후보
    assert all(rec["schema"] == "sts2eval.run/1" and rec["key"]["character"] == "FOOL" and rec["key"]["arm"] == "greedy"
               for rec in recs)
    assert len(recs) == 4 and d.skipped == 0


@pytest.mark.integration
def test_driver_passes_pool_kinds_to_runner():
    scripts = {"R": run_script(2, mk(D.GAME_OVER, 0, done=True)), "C": [mk(), mk(D.COMBAT, 0, done=True)]}
    c, clock = Contract(), Clock()
    runner = Runner(c)
    PyDriver(ScriptPool(2, c, scripts, clock), runner, Limits(None, None, None, None), arm="g", clock=clock).run(
        [Spec(RUN, "R"), Spec(COMBAT, None, combat_spec={"enc": "X"}, tag="C")])
    kinds = sorted({k for _, ks, _ in runner.calls for k in ks})
    assert kinds == [COMBAT, RUN]


@pytest.mark.integration
def test_driver_fault_ends_run_with_last_observation():
    scripts = {"F": [mk(D.EVENT, 2, combat=False, floor=3, hp=60), mk(D.COMBAT, 2, floor=5, hp=40), "fault"], "F0": ["fault"]}
    recs, _, _ = drive(scripts, [Spec(RUN, "F"), Spec(RUN, "F0")])
    r = by_seed(recs)
    assert r["F"]["result"]["stuck"] and r["F"]["result"]["floor"] == 5 and "boom" in r["F"]["result"]["err"]
    assert r["F"]["result"]["hp_delta"] == (40 - 60) / 70
    assert r["F0"]["result"] | {"secs": 0} == {"win": False, "floor": 0, "act": 0, "stuck": True, "err": "엔진 오류: boom",
                                               "steps": 0, "secs": 0, "hp_delta": 0.0}


@pytest.mark.integration
def test_driver_step_caps_by_kind(tmp_path):
    long = run_script(10, mk(D.GAME_OVER, 0, done=True))
    recs, _, pool = drive({"L": long, "C": [mk()] * 10}, [Spec(RUN, "L"), Spec(COMBAT, None, tag="C")],
                          limits=Limits(run_steps=3, combat_steps=5, fight_steps=None, time_s=None), log_dir=tmp_path)
    r = by_seed(recs)
    assert r["L"]["result"]["stuck"] and r["L"]["result"]["steps"] == 4 and r["L"]["trace"]["n"] == 3 and "3스텝" in r["L"]["result"]["err"]
    assert r["C"]["result"]["steps"] == 6 and r["C"]["key"]["kind"] == "combat"
    lines = [json.loads(x) for x in (tmp_path / "stuck.jsonl").read_text().splitlines()]
    assert {ln["reason"] for ln in lines} == {"3스텝 초과", "5스텝 초과"}
    ln = next(x for x in lines if x["key"]["seed"] == "L")
    assert ln["req"]["op"] == "reset" and ln["req"]["seed"] == "L" and ln["actions"] == [0, 0, 0] and len(ln["recent"]) == 4


@pytest.mark.integration
def test_driver_fight_cap_only_counts_consecutive_combat():
    ev = mk(D.EVENT, 2, combat=False)
    s = [ev, mk(), mk(), ev, mk(), mk(), mk(), mk(D.GAME_OVER, 0, done=True)]
    lim = Limits(run_steps=None, combat_steps=None, fight_steps=2, time_s=None)
    recs, _, _ = drive({"A": s, "C": [mk()] * 6 + [mk(D.COMBAT, 0, done=True)]}, [Spec(RUN, "A"), Spec(COMBAT, None, tag="C")], limits=lim)
    r = by_seed(recs)
    assert r["A"]["result"]["stuck"] and r["A"]["result"]["steps"] == 7 and "단일 전투" in r["A"]["result"]["err"]
    assert not r["C"]["result"]["stuck"]          # 전투당 한도는 런 과제에만


@pytest.mark.integration
def test_driver_time_cap_and_kill_unresponsive_engine():
    lim = Limits(run_steps=None, combat_steps=None, fight_steps=None, time_s=100.0)
    slow = [mk(D.EVENT, 2, combat=False), ("slow", 150.0, mk()), mk(D.GAME_OVER, 0, done=True)]
    hung = [mk(D.EVENT, 2, combat=False), "silent"]
    recs, _, pool = drive({"SLOW": slow, "HUNG": hung}, [Spec(RUN, "SLOW"), Spec(RUN, "HUNG")], limits=lim)
    r = by_seed(recs)
    assert r["SLOW"]["result"]["stuck"] and "100초 초과" in r["SLOW"]["result"]["err"]
    assert pool.kills and pool.kills[0][0] == 1
    assert r["HUNG"]["result"]["stuck"] and "무응답" in r["HUNG"]["result"]["err"] and r["HUNG"]["result"]["secs"] > 160


class Probe:
    name, version, wants = "probe", 3, ("v_pub",)

    def __init__(self):
        self.log = []

    def on_run_start(self, run):
        run.state[self.name] = {"steps": 0}
        self.log.append(("start", run.key["seed"]))

    def choose(self, run, obs, out):
        return 1 if obs.decision == D.EVENT else None

    def on_step(self, run, obs, out, a):
        run.state[self.name]["steps"] += 1
        assert out.extras["v_pub"] is not None and np.isfinite(out.value)
        self.log.append(("step", a))

    def on_run_end(self, run, final, result):
        return {"steps": run.state[self.name]["steps"], "win": result["win"]}


@pytest.mark.integration
def test_driver_hooks_called_and_recorded():
    h = Probe()
    recs, d, pool = drive({"A": run_script(3, mk(D.GAME_OVER, 0, done=True, victory=True))}, [Spec(RUN, "A")], hooks=[h])
    rec, = recs
    assert rec["hooks"]["probe"] == {"steps": 3, "win": True}
    assert rec["overrides"] == {"probe": 1} and pool.actions[0] == [1, 0, 0]
    assert h.log == [("start", "A"), ("step", 1), ("step", 0), ("step", 0)]
    assert d.want == ("v_pub",) and d.runner.calls[0][2] == ("v_pub",)
    ident = run_identity(d.runner, pool, d.limits, [h], "greedy")
    assert ident["hooks"] == {"probe": 3} and ident["contract"] == "c0ffee00c0ffee00" and ident["limits"]["time_s"] is None


@pytest.mark.integration
def test_driver_reuses_slots_spawns_children_and_rejects_bad_actions():
    class Spawner:
        name = "sp"

        def on_run_end(self, run, final, result):
            if run.key["parent"] is None and run.key["seed"] == "P":
                run.spawn(Spec(RUN, "K", tag="child"))

    scripts = {s: run_script(2, mk(D.GAME_OVER, 0, done=True)) for s in ("P", "K", "B", "C", "D")}
    recs, _, _ = drive(scripts, [Spec(RUN, s) for s in "PBCD"], n=2, hooks=[Spawner()])
    keys = {(r["key"]["seed"], r["key"]["parent"] is not None) for r in recs}
    assert keys == {("P", False), ("B", False), ("C", False), ("D", False), ("K", True)}
    child = next(r for r in recs if r["key"]["seed"] == "K")
    assert json.loads(child["key"]["parent"])["seed"] == "P" and child["key"]["tag"] == "child"

    class Bad:
        name = "bad"

        def choose(self, run, obs, out):
            return 9
    with pytest.raises(ValueError, match="후보 범위"):
        drive({"A": run_script(2, mk(D.GAME_OVER, 0, done=True))}, [Spec(RUN, "A")], hooks=[Bad()])
    with pytest.raises(TypeError, match="Limits"):
        PyDriver(None, None, {"run": 6000}, arm="x")


@pytest.mark.integration
def test_driver_route_less_map_frame_aborts_collection():
    s = [mk(D.EVENT, 2, combat=False), mk(D.MAP, 3, combat=False), mk(D.GAME_OVER, 0, done=True)]
    with pytest.raises(FrameGuardError, match="경로 요약"):
        drive({"A": s}, [Spec(RUN, "A")])


# --------------------------------------------------------------- Sink ----

SEEDS = [f"S{k:02d}" for k in range(12)]


def _scripts():
    rng = np.random.default_rng(0)
    return {s: run_script(int(rng.integers(1, 6)), mk(D.GAME_OVER, 0, done=True, victory=bool(rng.integers(2)),
                                                       floor=int(rng.integers(1, 50)))) for s in SEEDS}


def _strip(r):
    return {k: v for k, v in r.items() if k != "prov"} | {"result": {k: v for k, v in r["result"].items() if k != "secs"}}


IDENT = {"policy": {"sha256": "ab"}, "contract": "c0ffee", "engine": {"backend": "fake"}, "arm": "greedy",
         "limits": {"run_steps": None}, "hooks": {}}


@pytest.mark.integration
def test_sink_resume_after_stop_has_no_duplicates_and_matches_uninterrupted(tmp_path):
    scripts = _scripts()
    with ShardSink(tmp_path / "ref", IDENT) as s:
        ref, _, _ = drive(scripts, [Spec(RUN, x) for x in SEEDS], n=3, sink=s, keep_actions=True)

    stop = threading.Event()

    class StopAfter:
        name = "stopper"

        def on_run_end(self, run, final, result):
            self.n = getattr(self, "n", 0) + 1
            if self.n >= 5:
                stop.set()

    with ShardSink(tmp_path / "run", IDENT) as s:
        part, _, _ = drive(scripts, [Spec(RUN, x) for x in SEEDS], n=3, sink=s, stop=stop, hooks=[StopAfter()], keep_actions=True)
    assert 5 <= len(part) < len(SEEDS)
    with open(tmp_path / "run/runs/w000.jsonl", "ab") as f:        # 워커가 줄을 쓰다 죽은 흔적
        f.write(b'{"schema":"sts2eval.run/1","key":{"seed":"S1')
    s = ShardSink(tmp_path / "run", IDENT)
    assert s.repaired > 0 and s.resumed == len(part)
    rest, d, _ = drive(scripts, [Spec(RUN, x) for x in SEEDS], n=2, sink=s, keep_actions=True)
    s.close()
    assert d.skipped == len(part) and len(part) + len(rest) == len(SEEDS)
    got, dups = read_runs(tmp_path / "run")
    assert dups == 0 and len(got) == len(SEEDS)
    ref_by = {key_id(r["key"]): _strip(r) for r in ref}
    assert {key_id(r["key"]): _strip(r) for r in got} == ref_by       # 결정적 arm: 무중단 실행과 기록 동일(secs·prov 제외)
    m = json.loads((tmp_path / "run/manifest.json").read_text())
    assert [x["resumed"] for x in m["sessions"]] == [0, len(part)] and m["sessions"][1]["written"] == len(rest)


def _write_lines(p: Path, recs, tail=b""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in recs) + tail)


@pytest.mark.integration
def test_sink_repairs_truncated_or_invalid_tail(tmp_path):
    p = tmp_path / "a/runs/w000.jsonl"
    _write_lines(p, [_rec("A"), _rec("B")], tail=b'{"key": {"se')
    s = ShardSink(tmp_path / "a", IDENT)
    assert s.repaired == len(b'{"key": {"se') and s.has(_rec("B")["key"]) and not s.has(_rec("C")["key"])
    s.write(_rec("C"))
    s.close()
    assert [json.loads(x)["key"]["seed"] for x in p.read_text().splitlines()] == ["A", "B", "C"]
    q = tmp_path / "b/runs/w000.jsonl"
    _write_lines(q, [_rec("A")], tail=b'{"broken": \n')               # 개행은 있지만 JSON이 아닌 마지막 줄
    s = ShardSink(tmp_path / "b", IDENT)
    assert s.resumed == 1 and q.read_bytes().endswith(b"\n") and q.read_bytes().count(b"\n") == 1
    s.close()


@pytest.mark.integration
def test_sink_rejects_corruption_duplicates_and_mismatch(tmp_path):
    p = tmp_path / "c/runs/w000.jsonl"
    p.parent.mkdir(parents=True)
    p.write_bytes(json.dumps(_rec("A")).encode() + b"\nnot json\n" + json.dumps(_rec("B")).encode() + b"\n")
    with pytest.raises(CorruptShard):
        ShardSink(tmp_path / "c", IDENT)
    with ShardSink(tmp_path / "d", IDENT) as s:
        s.write(_rec("A"))
        with pytest.raises(DuplicateRecord):
            s.write(_rec("A", win=False))
    with pytest.raises(ResumeMismatch, match="policy.sha256"):
        ShardSink(tmp_path / "d", dict(IDENT, policy={"sha256": "cd"}))
    _write_lines(tmp_path / "d/runs/w001.jsonl", [_rec("A")])           # 다른 샤드의 같은 키
    got, dups = read_runs(tmp_path / "d")
    assert len(got) == 1 and dups == 1
    with pytest.raises(DuplicateRecord):
        ShardSink(tmp_path / "d", IDENT)
