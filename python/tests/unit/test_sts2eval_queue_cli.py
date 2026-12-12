"""Wave 2 절편 2F Fast Gate(설계서 6.4절 G2-c): 청크 작업 큐·재개·중단 복구·중복 0, TOML 명세, 카나리아·승률 인계철선, CLI 스모크.

엔진 없이 돈다. 청크 실행기는 시드에서 결정적으로 결과를 만드는 가짜(`fake_runner`)이고, 큐·`ShardSink`·`work_loop`는 실제 코드다.
KILL 복구는 실제 자식 프로세스를 `SIGKILL`로 죽이고, 잘린 끝줄을 덧붙인 뒤, 워커 수를 바꿔 재개한다.
"""
from __future__ import annotations

import pytest

from sts2eval import __main__ as cli
from sts2eval.spec import SpecError, parse_spec

from tests.support.queue_cli import (
    _contract,
    recs_with,
    run_rec,
)


@pytest.mark.unit
@pytest.mark.parametrize("raw, msg", [
    ({"name": "x", "backend": "csharp", "seeds": ["A"]}, "weights"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "sedes": 1}, "모르는 명세 키"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "limits": {"run_steps": 6000}}, "사유"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "override": {"route_summary": False}}, "사유"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "limits": {"reason": "r", "run_step": 1}}, "모르는 키"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "precision": "bf16_trunk"}, "GPU"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "arms": ["greedy", "ad_search"]}, "rust-eval"),
    ({"name": "x", "backend": "envd", "seeds": ["A"], "weights": "ema"}, "backend"),
    ({"name": "x", "backend": "csharp", "seeds": ["A", "A"], "weights": "ema"}, "중복"),
    ({"name": "x", "backend": "csharp", "seeds": {"prefix": "A"}, "weights": "ema"}, "seeds"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "tripwire": {"expect": 83}}, "expect"),
    ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "tripwire": {"arm": "merged"}}, "tripwire.arm"),
])
def test_spec_rejects(raw, msg):
    with pytest.raises(SpecError, match=msg):
        parse_spec(raw)


@pytest.mark.unit
def test_spec_tasks_seed_major_and_seed_formats():
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": {"prefix": "W", "count": 3, "start": 9998}, "weights": "ema",
                    "arms": ["greedy", "merged"], "ascension": 10})
    assert s.seeds == ("W09998", "W09999", "W10000")     # 집합 전체가 같은 자릿수
    assert [(t["seed"], t["arm"]) for t in s.tasks()][:3] == [("W09998", "greedy"), ("W09998", "merged"), ("W09999", "greedy")]
    assert parse_spec({"name": "x", "backend": "rust-eval", "seeds": ["A"], "weights": "ema", "arms": ["greedy", "ad"],
                       "rust": {"arm_args": {"ad": ["--mode", "mcts"]}}}).chunk == 50


@pytest.mark.unit
def test_spec_apply_limits_and_override_with_reason(tmp_path):
    from sts2eval.contract import Limits
    c0, _, _ = _contract(tmp_path)
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema",
                    "limits": {"reason": "과거 ability_test와 대조", "preset": "ability_test_compat"},
                    "override": {"reason": "부정 대조", "route_summary": not c0.route_summary}})
    c = s.apply(c0)
    assert c.limits == Limits.ability_test_compat() and c.route_summary != c0.route_summary
    assert {(k, why) for k, _, why in c.overrides} == {("limits", "과거 ability_test와 대조"), ("route_summary", "부정 대조")}
    assert c.fingerprint() != c0.fingerprint()
    s2 = parse_spec({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema",
                     "limits": {"reason": "스모크", "run_steps": 4000, "time_s": 60.0}})
    c2 = s2.apply(c0)
    assert (c2.limits.run_steps, c2.limits.time_s, c2.limits.combat_steps) == (4000, 60.0, c0.limits.combat_steps)
    assert parse_spec({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema"}).apply(c0) is c0


def canary_set(arm="greedy", flip=(), floor_off=(), steps_off=()):
    out = []
    for i, s in enumerate(cli.CANARY_SEEDS):
        win = (i % 3 == 0) ^ (i in flip)
        out.append(run_rec(s, win, 30 + i + (1 if i in floor_off else 0), 100 + (5 if i in steps_off else 0), arm,
                           actions=(1, 2, 9) if i in steps_off else (1, 2, 3)))
    return out


@pytest.mark.unit
def test_canary_strict_requires_all_24():
    ref = canary_set()
    assert cli.canary_verdict(canary_set(), ref, strict=True)["pass"]
    v = cli.canary_verdict(canary_set(steps_off=(4,)), ref, strict=True)
    assert not v["pass"] and v["match"] == 23 and v["mismatch"][0]["diff"] == ["steps", "trace"]
    assert v["mismatch"][0]["first_divergence"] == 2         # 행동 열이 있으면 첫 분기 스텝을 낸다
    # 느슨한 구성은 스텝·궤적을 보지 않는다
    assert cli.canary_verdict(canary_set(steps_off=(4,)), ref, strict=False)["match"] == 24


@pytest.mark.unit
def test_canary_loose_22_of_24_and_missing():
    ref = canary_set()
    assert cli.canary_verdict(canary_set(flip=(1,), floor_off=(5,)), ref, strict=False)["pass"]
    v = cli.canary_verdict(canary_set(flip=(1, 2), floor_off=(5,)), ref, strict=False)
    assert not v["pass"] and v["match"] == 21 and v["need"] == 22
    v = cli.canary_verdict(canary_set()[:-1], ref, strict=True)
    assert not v["pass"] and v["mismatch"][-1]["diff"] == ["missing:cand"]


@pytest.mark.unit
def test_canary_flat_golden_ability_test_format():
    ref = [{"seed": s, "win": i % 3 == 0, "floor": 30 + i, "asc": 10} for i, s in enumerate(cli.CANARY_SEEDS)]
    assert cli.canary_verdict(canary_set(), ref, strict=True)["pass"]       # 기준에 스텝·궤적이 없으면 승패·층만
    assert not cli.canary_verdict(canary_set(flip=(0,)), ref, strict=True)["pass"]


@pytest.mark.unit
def test_search_arm_slack():
    assert cli.search_verdict(10, 6)["pass"] and not cli.search_verdict(10, 5)["pass"]


@pytest.mark.unit
def test_tripwire_1207_incident_trips_within_30_40_runs():
    # 12/07 사고: 기대 83%, 문턱 73%, 실제 43%
    assert not cli.tripwire(recs_with(12, 29), "greedy", 0.83)["tripped"]           # 30판 전에는 판정하지 않는다
    tw = cli.tripwire(recs_with(13, 30), "greedy", 0.83)
    assert tw["tripped"] and tw["upper"] < 0.73 and abs(tw["threshold"] - 0.73) < 1e-9
    assert not cli.tripwire(recs_with(23, 30), "greedy", 0.83)["tripped"]           # 정상 범위는 건드리지 않는다
    assert not cli.tripwire(recs_with(13, 30, arm="merged"), "greedy", 0.83)["tripped"]
    assert not cli.tripwire(recs_with(780, 1000), "greedy", 0.83)["tripped"]
    assert not cli.tripwire(recs_with(690, 1000), "greedy", 0.83)["tripped"]    # 상한 약 0.738: 아직 문턱 위
    assert cli.tripwire(recs_with(670, 1000), "greedy", 0.83)["tripped"]


@pytest.mark.unit
def test_spec_rust_table():
    base = {"name": "x", "backend": "rust-eval", "seeds": ["A"], "weights": "ema", "arms": ["greedy", "ad"]}
    s = parse_spec({**base, "rust": {"arm_args": {"ad": ["--mode", "mcts", "--ad", "on"]}, "model": "m.onnx"}})
    assert s.rust_arm_args("greedy") == ("--mode", "greedy") and s.rust_arm_args("ad") == ("--mode", "mcts", "--ad", "on")
    for raw, msg in (({**base}, "arm_args"),                                                    # 탐색 arm에 조용한 기본값 없음
                     ({**base, "rust": {"arm_args": {"zz": []}}}, "arms 밖"),
                     ({**base, "rust": {"arm_args": {"ad": []}, "bogus": 1}}, "모르는 키"),
                     ({**base, "rust": {"arm_args": {"ad": []}}, "hooks": ["card_stats"]}, "훅"),
                     ({**base, "rust": {"arm_args": {"ad": []}}, "ascension": 9}, "승천 10"),
                     ({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema", "rust": {}}, "에서만 쓴다")):
        with pytest.raises(SpecError, match=msg):
            parse_spec(raw)
    # [rust]가 없는 명세의 지문은 [rust] 도입 전과 같다(이미 쓴 run.json과 재개 호환)
    cs = parse_spec({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema"})
    assert "rust" not in cs.as_dict() and cli._spec_of({"spec": cs.as_dict()}) == cs


@pytest.mark.unit
def test_pressure_gate_blocks_claims_and_rate_limits():
    t = [0.0]
    calls = []

    def probe():
        calls.append(t[0])
        return ["cpu: 99 > 96코어"] if len(calls) == 1 else []

    gate = cli.PressureGate(every_s=30.0, probe=probe, clock=lambda: t[0])
    assert gate() and gate() and calls == [0.0]             # 30초 안에는 다시 재지 않는다
    t[0] = 31.0
    assert gate() == [] and calls == [0.0, 31.0]
