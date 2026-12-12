"""sts2eval_driver 공용 테스트 도구."""
from __future__ import annotations
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from sts2env.protocol import CAND_INTS, HEADER_INTS, TOK_INTS, TOK_PRIV, DecisionKind as D, Obs, TokenKind as T
from sts2eval.contract import EpisodeKind, Limits, ResetSpec
from sts2eval.driver_py import PyDriver
from sts2eval.envpool import (COMBAT, RUN, EnvFault, Frame, FrameGuard, _request)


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


def _rec(seed, win=True):
    return {"schema": "sts2eval.run/1", "key": {"arm": "g", "seed": seed, "asc": 10, "character": "FOOL", "parent": None,
                                                 "tag": None, "kind": "run"},
            "result": {"win": win, "floor": 49 if win else 10, "act": 2, "stuck": False, "err": None, "steps": 1, "secs": 0, "hp_delta": 0},
            "death": None, "trace": {"hash": "00" * 8, "n": 1}, "prov": {}, "hooks": {}}
