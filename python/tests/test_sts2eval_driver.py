"""sts2eval 절편 1C: EnvPool·FrameGuard·PyDriver·ShardSink·stats (설계서 4.4–4.7절, G1-e 부정 대조, G2-c 재개 원형).

과제는 1A의 실제 `ResetSpec`을 쓴다. 계약·러너는 대본 구동을 위해 경량 스텁(설계서 4.2–4.3절 덕 타입)으로 대신한다.
실제 계약·러너까지 잇는 1A+1B+1C 종단 스모크는 test_sts2eval_integration.py에 있다.
실제 엔진 스모크(C#, fool-envd)는 `sts2env.runtime`이 실행 파일을 찾을 때만 돈다.
"""
from __future__ import annotations

import json
import struct
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env.env import EngineError
from sts2env.runtime import RuntimeNotFound, find_dotnet, find_headless_dll, find_rust_envd
from sts2env.protocol import CAND_INTS, HEADER_INTS, TOK_INTS, TOK_PRIV, DecisionKind as D, Obs, TokenKind as T
from sts2eval.contract import EpisodeKind, Limits, ResetSpec
from sts2eval.driver_py import PyDriver, run_identity
from sts2eval.envpool import (COMBAT, RUN, CsEnvPool, EnvFault, Frame, FrameGuard, FrameGuardError, RustEnvPool, _decode_envd,
                              _request)
from sts2eval.sink import CorruptShard, DuplicateRecord, ResumeMismatch, ShardSink, key_id, read_runs
from sts2eval.stats import diff, first_divergence, mcnemar_exact, paired_z, summarize, top2_gap, wilson


# ---------------------------------------------------------------- 스텁 ----

def Spec(kind: EpisodeKind, seed: str | None = None, *, combat_spec: dict | None = None, tag: object = None) -> ResetSpec:
    """실제 `ResetSpec`. 전투 과제는 seed를 버리고 빈 combat_spec을 채운다(대본은 tag로 찾는다)."""
    if kind == COMBAT:
        return ResetSpec(COMBAT, combat_spec=combat_spec if combat_spec is not None else {}, tag=tag)
    return ResetSpec(kind, seed, tag=tag)


@dataclass(frozen=True)
class Contract:                     # EvalContract(설계서 4.2절)의 덕 타입
    obs_format: int = 27
    route_summary: bool = True
    character: str = "FOOL"
    game_version: str = "v0.114.0"
    send_route_summary: bool = True     # 부정 대조용: 계약은 요구하는데 요청에서 빠진 경우(S4)
    calls: list = field(default_factory=list, compare=False)

    def reset_request(self, spec, caps):
        self.calls.append((spec, caps))
        tag = {"tag": spec.tag} if spec.tag is not None else {}         # 실제 계약처럼 tag를 싣는다: 풀이 엔진 요청에서 뺀다
        if int(spec.kind) == RUN:
            return {"mode": "run", "character": self.character, "ascension": spec.ascension, "seed": spec.seed, "snapshots": True,
                    "loop_cut": True, "stall_turns": 20, "obs_format": self.obs_format,
                    **({"route_summary": self.route_summary} if self.send_route_summary else {}), **tag}
        return {"mode": "combat", "spec": spec.combat_spec, "loop_cut": True, "stall_turns": 20, **tag}

    def fingerprint(self):
        return "c0ffee00c0ffee00"


def mk(decision=D.COMBAT, n=2, *, done=False, victory=False, stuck=False, floor=1, act=0, hp=50, max_hp=70, combat=None,
       fmt=27, toks=(T.GLOBAL,), priv=False):
    h = np.zeros(HEADER_INTS, np.int32)
    in_combat = decision in (D.COMBAT, D.CARD_SELECT) if combat is None else combat
    h[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15]] = [fmt, int(decision), len(toks), n, done, victory, act, floor, hp, max_hp, in_combat, stuck]
    ti = np.zeros((len(toks), TOK_INTS), np.int32)
    ti[:, 0] = [int(t) for t in toks]
    tp = np.zeros((len(toks), TOK_PRIV), np.float32)
    if priv:
        tp[0, 0] = 1.0
    return Obs(h, ti, np.zeros((len(toks), 30), np.float32), tp, np.zeros((n, CAND_INTS), np.int32), np.zeros((n, 20), np.float32))


MAP_OK = dict(toks=(T.GLOBAL, T.ROUTE_SUMMARY, T.ROUTE_SUMMARY))


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class ScriptPool:
    """각 시드의 프레임 대본을 차례로 내놓는 가짜 풀. 항목: Obs, "fault", "silent"(무응답), ("slow", 초, Obs)."""
    backend = "fake"
    caps = frozenset({"run", "combat"})

    def __init__(self, n, contract, scripts, clock):
        self.n, self.contract, self.scripts, self.clock = n, contract, scripts, clock
        self.guard = FrameGuard(contract)
        self.out, self.cur, self.reqs, self.kills, self.actions = [], {}, {}, [], {}

    def __len__(self):
        return self.n

    def _emit(self, slot):
        spec, pos = self.cur[slot]
        item = self.scripts[spec.seed if spec.seed is not None else spec.tag][pos]
        if isinstance(item, tuple):
            self.clock.t += item[1]
            item = item[2]
        if item == "silent":
            return
        self.out.append(EnvFault(slot, "엔진 오류: boom", spec.kind, spec.tag) if item == "fault" else Frame(slot, item, spec.kind, spec.tag))

    def reset(self, slot, spec):
        self.reqs[slot] = _request(self.contract, spec, self.caps)
        self.cur[slot] = (spec, 0)
        self.actions[slot] = []
        self._emit(slot)

    def step(self, slot, a):
        spec, pos = self.cur[slot]
        self.cur[slot] = (spec, pos + 1)
        self.actions[slot].append(a)
        self._emit(slot)

    def poll(self, timeout=None):
        out, self.out = self.out, []
        if not out:
            self.clock.t += timeout or 0.0      # 블로킹 대기를 흉내 낸다
        for f in out:
            if isinstance(f, Frame):
                self.guard.check(f.obs, f.kind)
        return out

    def kill(self, slot, reason):
        self.kills.append((slot, reason))
        spec, _ = self.cur[slot]
        self.out.append(EnvFault(slot, reason, spec.kind, spec.tag))

    def last_request(self, slot):
        return self.reqs.get(slot)

    def fingerprint(self):
        return {"backend": "fake"}

    def close(self):
        pass


class Runner:
    """PolicyRunner 덕 타입: 0번 후보를 고른다(로짓이 후보 순서대로 줄어든다)."""

    def __init__(self, contract):
        self.contract = contract
        self.provenance = {"sha256": "ab" * 32, "weights": "state", "precision": "fp32_strict", "impl": "ref"}
        self.calls = []

    def act(self, frames, kinds, select=None, want=()):
        self.calls.append((len(frames), list(kinds), tuple(want)))
        w = max(f.num_actions for f in frames)
        lg = np.full((len(frames), w), -np.inf, np.float32)
        for i, f in enumerate(frames):
            lg[i, :f.num_actions] = -np.arange(f.num_actions, dtype=np.float32)
        out = SimpleNamespace(logits=lg, value=np.linspace(0, 1, len(frames), dtype=np.float32),
                              extras={x: np.arange(len(frames)) for x in want})
        return lg.argmax(-1), out


def drive(scripts, tasks, *, n=2, limits=None, hooks=(), sink=None, stop=None, log_dir=None, contract=None, keep_actions=False):
    c, clock = contract or Contract(), Clock()
    pool = ScriptPool(n, c, scripts, clock)
    d = PyDriver(pool, Runner(c), limits or Limits(None, None, None, None), arm="greedy", hooks=hooks, sink=sink,
                 log_dir=log_dir, keep_actions=keep_actions, clock=clock)
    return d.run(tasks, stop=stop), d, pool


def by_seed(recs):
    return {r["key"]["seed"] if r["key"]["seed"] is not None else r["key"]["tag"]: r for r in recs}


def run_script(n_steps, end):
    return [mk(D.EVENT, 2, combat=False, floor=1)] + [mk(D.COMBAT, 3, floor=2 + k) for k in range(n_steps - 1)] + [end]


# --------------------------------------------------------- FrameGuard ----

@pytest.mark.unit
def test_guard_accepts_valid_frames():
    g = FrameGuard(Contract())
    g.check(mk(D.MAP, 3, **MAP_OK), RUN)
    g.check(mk(D.COMBAT, 2), COMBAT)
    g.check(mk(D.GAME_OVER, 0, done=True), RUN)


@pytest.mark.unit
def test_guard_map_without_route_summary_raises():
    with pytest.raises(FrameGuardError, match="경로 요약"):
        FrameGuard(Contract()).check(mk(D.MAP, 3), RUN)
    FrameGuard(Contract(route_summary=False)).check(mk(D.MAP, 3), RUN)     # 계약이 요구하지 않으면 통과


@pytest.mark.unit
@pytest.mark.parametrize("kind", [None, True, "run", 2, -1])
def test_guard_modeless_frame_raises(kind):
    with pytest.raises(FrameGuardError, match="런 종류"):
        FrameGuard(Contract()).check(mk(D.COMBAT, 2), kind)


@pytest.mark.unit
@pytest.mark.parametrize("dk", [D.MAP, D.SHOP, D.REST_SITE, D.EVENT, D.TREASURE])
def test_guard_run_frame_under_combat_kind_raises(dk):
    with pytest.raises(FrameGuardError, match="런 전용 결정"):
        FrameGuard(Contract()).check(mk(dk, 2, combat=False, **MAP_OK), COMBAT)


@pytest.mark.unit
def test_guard_format_and_corruption():
    with pytest.raises(FrameGuardError, match="관측 형식"):
        FrameGuard(Contract()).check(mk(fmt=29), RUN)
    o = mk(D.COMBAT, 3)
    o.header[3] = 4
    with pytest.raises(FrameGuardError, match="프레임 파손"):
        FrameGuard(Contract()).check(o, RUN)


@pytest.mark.unit
def test_guard_privileged_first_frames():
    with pytest.raises(FrameGuardError, match="특권"):
        FrameGuard(Contract()).check(mk(priv=True), RUN)
    with pytest.raises(FrameGuardError, match="특권"):
        FrameGuard(Contract()).check(mk(D.EVENT, 2, combat=False, toks=(T.GLOBAL, T.FUTURE_CONTENT)), RUN)
    g = FrameGuard(Contract(), priv_frames=3)
    for _ in range(3):
        g.check(mk(), RUN)
    g.check(mk(priv=True), RUN)            # 첫 N프레임만 본다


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


def _envd_body(rows, extras=(), errors=()):
    """server.rs poll 응답 형식으로 직렬화(오류 슬롯은 기본 헤더·빈 토큰)."""
    n = len(rows)
    ids = [i for i, _ in rows]
    hdr = [o.header if o is not None else np.zeros(HEADER_INTS, np.int32) for _, o in rows]
    tok = np.cumsum([0] + [len(o.tok_ints) if o is not None else 0 for _, o in rows]).astype("<i8")
    cand = np.cumsum([0] + [len(o.cand_ints) if o is not None else 0 for _, o in rows]).astype("<i8")
    live = [o for _, o in rows if o is not None]
    cat = lambda f, w, dt: np.concatenate([f(o) for o in live] or [np.zeros((0, w))]).astype(dt).tobytes()
    b = struct.pack("<I", n) + np.array(ids, "<i4").tobytes() + bytes(int(o is None) for _, o in rows)
    b += np.stack(hdr).astype("<i4").tobytes() + tok.tobytes() + cand.tobytes()
    b += cat(lambda o: o.tok_ints, 5, "<i4") + cat(lambda o: o.tok_feats[:, :22], 22, "<f4") + cat(lambda o: o.tok_priv, 2, "<f4")
    b += cat(lambda o: o.cand_ints, 5, "<i4") + cat(lambda o: o.cand_feats[:, :14], 14, "<f4")
    for recs in (extras, errors):
        b += struct.pack("<I", len(recs))
        for i, s in recs:
            b += struct.pack("<II", i, len(s.encode())) + s.encode()
    return b + struct.pack("<I", 0)


@pytest.mark.unit
def test_decode_envd_isolates_slot_errors():
    a, c = mk(D.COMBAT, 3), mk(D.MAP, 2, **MAP_OK)
    body = _envd_body([(0, a), (1, None), (2, c)], extras=[(2, '{"snapshot":"x"}')], errors=[(1, "panic")])
    got = dict(_decode_envd(body, {0, 1, 2}))
    assert isinstance(got[1], EngineError) and "panic" in str(got[1])
    assert np.array_equal(got[0].header, a.header) and got[0].num_actions == 3
    assert got[2].extra == {"snapshot": "x"} and (got[2].tok_ints[:, 0] == int(T.ROUTE_SUMMARY)).sum() == 2
    with pytest.raises(EngineError, match="슬롯 불일치"):
        _decode_envd(body, {0, 1})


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


def _rec(seed, win=True):
    return {"schema": "sts2eval.run/1", "key": {"arm": "g", "seed": seed, "asc": 10, "character": "FOOL", "parent": None,
                                                 "tag": None, "kind": "run"},
            "result": {"win": win, "floor": 49 if win else 10, "act": 2, "stuck": False, "err": None, "steps": 1, "secs": 0, "hp_delta": 0},
            "death": None, "trace": {"hash": "00" * 8, "n": 1}, "prov": {}, "hooks": {}}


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


# -------------------------------------------------------------- stats ----

@pytest.mark.unit
def test_wilson_and_mcnemar_and_paired_z():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.40383) < 1e-4 and abs(hi - 0.59617) < 1e-4
    assert wilson(0, 0) == (0.0, 1.0) and wilson(0, 10)[0] == 0.0
    assert mcnemar_exact(0, 0) == 1.0 and abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12 and mcnemar_exact(5, 5) == 1.0
    assert 0.0 < mcnemar_exact(3000, 2800) < 0.01                    # 큰 n에서도 넘침 없음
    z = paired_z([1, 1, 0, 1], [0, 1, 0, 0])
    assert abs(z["mean"] - 0.5) < 1e-12 and z["n"] == 4 and z["ci95"][0] < 0.5 < z["ci95"][1]


@pytest.mark.unit
def test_diff_pairs_by_seed_ignoring_arm():
    a = [dict(_rec(s, w), key=dict(_rec(s)["key"], arm="ad")) for s, w in [("A", 1), ("B", 1), ("C", 0), ("D", 1), ("X", 1)]]
    b = [dict(_rec(s, w), key=dict(_rec(s)["key"], arm="greedy")) for s, w in [("A", 1), ("B", 0), ("C", 0), ("D", 0), ("Y", 0)]]
    a[0]["trace"] = {"hash": "11", "n": 3, "actions": [0, 1, 2]}
    b[0]["trace"] = {"hash": "22", "n": 3, "actions": [0, 2, 2]}
    r = diff(a, b, ident_a={"arm": "ad", "contract": "x"}, ident_b={"arm": "greedy", "contract": "x"})
    assert r["identity_mismatch"] == ["arm"] and r["n_pairs"] == 4 and r["only_a"] == 1 and r["only_b"] == 1
    assert r["table"] == {"both": 1, "a_only": 2, "b_only": 0, "neither": 1} and r["delta"] == 0.5
    assert r["a"]["wins"] == 3 and r["b"]["wins"] == 1 and r["mcnemar_p"] == 0.5
    assert r["same_trace"] == 3 and [v for _, v in r["diverged"]] == [1]
    assert summarize(a)["n"] == 5


@pytest.mark.unit
def test_first_divergence_and_top2_gap():
    t = lambda h, acts=None: {"trace": {"hash": h, **({"actions": acts} if acts is not None else {})}}
    assert first_divergence(t("a"), t("a")) is None
    assert first_divergence(t("a"), t("b")) == -1
    assert first_divergence(t("a", [1, 2, 3]), t("b", [1, 2, 4])) == 2
    assert first_divergence(t("a", [1, 2]), t("b", [1, 2, 3])) == 2
    assert abs(top2_gap([0.5, -np.inf, 0.49995, 0.1]) - 5e-5) < 1e-9 and top2_gap([1.0]) == np.inf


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
