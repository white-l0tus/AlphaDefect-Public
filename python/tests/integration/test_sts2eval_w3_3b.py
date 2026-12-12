"""sts2eval 절편 3B: `OocRegretHook`(W3-2, `G0-C`·`T2-D` 짝 분기 원형)과 `value_audit` 어댑터·요약(W3-3).

짝 분기 훅은 실제 `PyDriver`·`ResetSpec` 위에서 가짜 풀(자식 결과를 `(스텝, 후보, 월드)`로 정하는 대본)로 돈다.
`value_audit` 요약은 합성 결정 줄로 지터·절벽·승자의 저주·동점률·격자 검출을 하나씩 확인한다.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env.protocol import CAND_INTS, HEADER_INTS, TOK_INTS, TOK_PRIV, DecisionKind as D, Obs, TokenKind as T
from sts2eval.audit_rust import (ValueAuditDriver, ValueAuditPrecisionError, load_value_audit,
                                 summarize_value_audit)
from sts2eval.branch_probe import OocRegret, OocRegretHook, aggregate_ooc_regret
from sts2eval.contract import Cap, EpisodeKind, Limits, ResetSpec
from sts2eval.driver_py import PyDriver
from sts2eval.envpool import Frame

from tests.support.sts2eval_w3_3b import dec

RUN = EpisodeKind.RUN


# ---------------------------------------------------------------- 스텁 ----

def mk(decision, n, *, done=False, victory=False, floor=1, act=0, combat=None):
    h = np.zeros(HEADER_INTS, np.int32)
    in_combat = decision in (D.COMBAT, D.CARD_SELECT) if combat is None else combat
    h[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 15]] = [27, int(decision), 1, n, done, victory, act, floor, 50, 70, in_combat, 0]
    ti = np.zeros((1, TOK_INTS), np.int32)
    ti[:, 0] = int(T.GLOBAL)
    return Obs(h, ti, np.zeros((1, 30), np.float32), np.zeros((1, TOK_PRIV), np.float32), np.zeros((n, CAND_INTS), np.int32),
               np.zeros((n, 20), np.float32))


# 부모 런: 이벤트(격차 0.1, 경합) → 전투 → 카드 보상(격차 1.0) → 게임 끝(패배)
PARENT = [mk(D.EVENT, 3, combat=False), mk(D.COMBAT, 2), mk(D.CARD_REWARD, 3, combat=False, floor=2), mk(D.GAME_OVER, 0, done=True)]
GAPS = {D.EVENT: 0.1, D.CARD_REWARD: 1.0, D.COMBAT: 0.05}


def child_win(step, first, branch):
    """이벤트(스텝 0)에서는 2순위 후보가 모든 월드에서 이기고 1순위는 진다. 카드 보상에서는 두 후보가 월드마다 같다."""
    if step == 0:
        return first == 1
    return branch % 2 == 0


class Pool:
    backend, caps = "fake", frozenset({"run", Cap.REPLAY, Cap.BRANCH, Cap.FIRST})

    def __init__(self, n=2):
        self.n, self.out, self.cur, self.specs = n, [], {}, []

    def __len__(self):
        return self.n

    def reset(self, slot, spec):
        self.specs.append(spec)
        self.cur[slot] = (spec, 0)
        self._emit(slot)

    def _emit(self, slot):
        spec, pos = self.cur[slot]
        if spec.first is None:
            o = PARENT[pos]
        else:       # 자식: 재생·후보 실행 뒤 바로 끝난다
            o = mk(D.GAME_OVER, 0, done=True, victory=child_win(len(spec.replay), spec.first, spec.branch))
        self.out.append(Frame(slot, o, spec.kind, spec.tag))

    def step(self, slot, a):
        spec, pos = self.cur[slot]
        self.cur[slot] = (spec, pos + 1)
        self._emit(slot)

    def poll(self, timeout=None):
        out, self.out = self.out, []
        return out

    def kill(self, slot, reason):
        raise AssertionError(reason)

    def last_request(self, slot):
        return None

    def fingerprint(self):
        return {"backend": "fake"}


class Runner:
    """후보 k의 로짓 = −k × 격차(결정 종류별). 그리디는 0번."""
    contract = SimpleNamespace(character="FOOL")
    provenance = {"precision": "fp32_strict"}

    def act(self, frames, kinds, select=None, want=()):
        w = max(f.num_actions for f in frames)
        lg = np.full((len(frames), w), -np.inf, np.float32)
        for i, f in enumerate(frames):
            lg[i, :f.num_actions] = -np.arange(f.num_actions, dtype=np.float32) * GAPS[f.decision]
        return lg.argmax(-1), SimpleNamespace(logits=lg, value=np.zeros(len(frames), np.float32), extras={})


def drive(hook, seeds=("S",)):
    pool = Pool()
    d = PyDriver(pool, Runner(), Limits(None, None, None, None), arm="greedy", hooks=[hook])
    return d.run([ResetSpec(RUN, s) for s in seeds]), pool


@pytest.mark.integration
def test_hook_spawns_crn_pairs_for_ooc_decisions_only():
    recs, pool = drive(OocRegretHook(stride=1, worlds=4))
    parent = next(r for r in recs if r["key"]["parent"] is None)
    probes = parent["hooks"]["ooc_regret"]["probes"]
    assert [(p["step"], p["kind"], p["cands"], p["played"]) for p in probes] == [(0, "EVENT", [0, 1], 0), (2, "CARD_REWARD", [0, 1], 0)]
    assert probes[0]["margin"] == pytest.approx(0.1) and probes[1]["margin"] == pytest.approx(1.0)
    kids = [s for s in pool.specs if s.first is not None]
    assert len(kids) == 2 * 2 * 4 and len(recs) == 1 + 16                  # 전투 결정과 자식 런은 프로브하지 않는다
    for step, replay in ((0, ()), (2, (0, 0))):
        mine = [s for s in kids if s.tag["step"] == step]
        assert {s.replay for s in mine} == {replay}
        by_cand = {c: sorted(s.branch for s in mine if s.first == c) for c in (0, 1)}
        assert by_cand[0] == by_cand[1] == [1, 2, 3, 4]                    # 두 후보가 같은 월드(공통 난수)
        assert all(s.seed == "S" and s.kind == RUN and s.tag["played"] == (s.first == 0) for s in mine)
    child = next(r for r in recs if r["key"]["parent"] is not None)
    assert json.loads(child["key"]["parent"])["seed"] == "S" and child["key"]["tag"]["probe"] == "ooc_regret"


@pytest.mark.integration
def test_hook_threshold_keeps_contested_only():
    _, pool = drive(OocRegretHook(stride=1, worlds=2, threshold=0.3))
    kids = [s for s in pool.specs if s.first is not None]
    assert len(kids) == 4 and {s.tag["kind"] for s in kids} == {"EVENT"}
    _, pool = drive(OocRegretHook(stride=1, worlds=2, kinds=("CARD_REWARD",)))
    assert {s.tag["kind"] for s in pool.specs if s.first is not None} == {"CARD_REWARD"}


@pytest.mark.integration
def test_end_to_end_regret_aggregation():
    recs, _ = drive(OocRegretHook(stride=1, worlds=4), seeds=("S", "U"))
    s = aggregate_ooc_regret(recs)
    assert s["runs"] == 2 and s["probed"] == 4 and s["stuck_children"] == 0
    ev, card = s["by_kind"]["EVENT"], s["by_kind"]["CARD_REWARD"]
    assert ev["diff"]["mean"] == 1.0 and ev["recoverable"]["mean"] == 1.0 and ev["naive_regret"]["mean"] == 1.0
    assert card["diff"]["mean"] == 0.0 and card["recoverable"]["mean"] == 0.0
    assert s["contested"]["decisions"] == 2 and s["contested"]["recoverable"]["mean"] == 1.0
    assert s["all"]["recoverable"]["mean"] == 0.5
    assert s["all"]["per_run"] == pytest.approx(0.5 * 4 / 2 * 1)          # 결정당 × 런당 표본 결정 수 × stride
    assert OocRegret().reduce(recs) == s


@pytest.mark.integration
def test_value_audit_driver_command_and_chunk(tmp_path, monkeypatch):
    seeds = tmp_path / "W1.json"
    seeds.write_text(json.dumps({"seeds": ["skip", "A", "B"]}))
    binary = tmp_path / "value_audit"
    line = json.dumps(dec("X", 1.0, [[1.0] * 4, [0.9] * 4]))
    binary.write_text(f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
a = sys.argv
out = Path(a[a.index('--out') + 1])
start, count = int(a[a.index('--start') + 1]), int(a[a.index('--count') + 1])
seeds = json.loads(Path(a[a.index('--seeds') + 1]).read_text())['seeds'][start:start + count]
with out.open('a') as fh:
    for s in seeds:
        fh.write({line!r}.replace('"X"', json.dumps(s)) + chr(10))
        fh.write(json.dumps(dict(seed=s, run=True, win=0, floor=5, err=None, fights=[])) + chr(10))
""")
    binary.chmod(0o755)
    monkeypatch.setenv("STS2_BIN_DIR", str(tmp_path))
    drv = ValueAuditDriver(model="m", socket_path="sock", worlds=8, cands=3, stride=10)
    out = tmp_path / "va.jsonl"
    assert drv.command(seeds, out, start=1, count=2) == [
        str(binary), "--seeds", str(seeds), "--start", "1", "--count", "2", "--shard", "0/1", "--infer", "remote:sock",
        "--model", "m", "--out", str(out), "--worlds", "8", "--cands", "3", "--stride", "10"]
    recs = drv.run_chunk(seeds, out, start=1, count=2)
    assert [r["key"]["seed"] for r in recs] == ["A", "B"] and all(len(r["hooks"]["value_audit"]["decisions"]) == 1 for r in recs)
    assert summarize_value_audit(load_value_audit([tmp_path]))["decisions"] == 2
    with pytest.raises(ValueAuditPrecisionError):
        drv.inference_server(tmp_path / "ckpt.pt", device="cpu", precision="bf16_trunk")
    with pytest.raises(ValueError):
        ValueAuditDriver(model="m", socket_path="s", worlds=2)
    bad = tmp_path / "list.json"
    bad.write_text(json.dumps(["A"]))
    with pytest.raises(ValueError, match="seeds"):
        drv.run_chunk(bad, out, count=1)
