"""dread_exit_gate0 공용 테스트 도구."""
from __future__ import annotations
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

import dread_exit_gate0 as g0  # noqa: E402
from sts2env.protocol import DecisionKind  # noqa: E402


# ---------------------------------------------------------------- 점수 척도

def _frame(**kw):
    return SimpleNamespace(**{"stuck": False, "done": False, "victory": False, "num_actions": 3, "hp": 20, "max_hp": 80, **kw})


# ================================================================ 프로토콜 2 (Gate 0 v2) — 설계 7.2절 7·8·10·11과 감사 흐름

import threading  # noqa: E402

from sts2rl import exit_teacher as et  # noqa: E402

SURV_DIM = 4 + 56


def _surv(z=0.0):
    row = np.zeros(SURV_DIM, np.float32)
    row[3] = z
    return row


def _fo(**kw):
    """롤아웃·점수 프레임을 흉내 내는 합성 관측(필요한 속성만)."""
    h = np.zeros(34, np.int32)
    h[g0.HEADER_BOSSES_BEATEN] = kw.pop("beaten", 0)
    z = kw.pop("z", 0.0)
    o = SimpleNamespace(**{"stuck": False, "done": False, "victory": False, "num_actions": 3, "hp": 20, "max_hp": 80, "in_combat": True,
                           "combats_won": 0, "act": 2, "floor": 48, "decision": DecisionKind.COMBAT, "header": h, "extra": None, **kw})
    o.z = z
    return o


def _sig(x):
    return 1 / (1 + math.exp(-x))


# ---- 6(나머지). 감사 흐름(가짜 롤아웃): 가지치기·m3·보류 범위

def _audit(monkeypatch, table, stratum="A1E", *, scope="stage2_loose", mode="combat"):
    """table(action, seed) → (score, after_pcal)로 rollout2를 바꿔 audit_root2를 돌린다."""
    calls = []

    def fake(root, action, reseed, cfg, mode_):
        calls.append((action, reseed))
        score, after = table(action, reseed)
        return g0.Roll(score, after, 1, None, False)
        yield

    monkeypatch.setattr(g0, "rollout2", fake)
    scfg = et.STRATUM_CFG[stratum]
    seeds = et.crn_seeds5("EXITG0V200000000", 3, scfg.m1, scfg.m2, scfg.m3, scfg.m_holdout, 32)
    gen = g0.audit_root2(None, [5, 1, 2, 3], seeds, {"holdout_scope": scope}, scfg, mode)
    with pytest.raises(StopIteration) as stop:
        next(gen)
    return (*stop.value.value, calls, seeds, scfg)


# ---- 8. 정지 규칙

class FakeEngine:
    def __init__(self):
        self.o = _fo(done=False)

    def send(self, req):
        self.req = req

    def reply(self, req):
        return self.o

    def close(self):
        pass


def _shared():
    return {"lock": threading.Lock(), **{k: SimpleNamespace(value=0) for k in ("started", "completed", "roots", "truncated", "rec_A1", "rec_A2", "rec_A3")}}


def _drive_fake(ctl, n_envs=4, roots_per_run=2, group_of=None):
    """가짜 게임 제너레이터를 drive로 돌린다. 각 게임은 env 요청 몇 번 + 감사(add_root/add_record) + run 이벤트."""
    log = []

    def emit(kind, payload):
        if kind == "run":
            ctl.finish_run()
        log.append((kind, payload))

    def game(k):
        yield "env", {"op": "reset"}
        for _ in range(3):
            yield "env", {"op": "step", "action": 0}
            if ctl.audits_open():
                ctl.add_root()
        grp = group_of(k) if group_of else None
        if grp and ctl.audits_open():
            ctl.add_record(grp)
        emit("run", {"seed": f"S{k}", "floor": 3, "act": 0, "win": False, "stuck": False, "truncated": False})

    def next_game():
        k = ctl.start_run()
        return None if k is None else game(k)

    g0.drive(FakeEngine, lambda obs: [None] * len(obs), next_game, n_envs, emit)
    return log
