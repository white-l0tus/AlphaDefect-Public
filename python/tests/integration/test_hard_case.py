"""어려운 사례 재시작: 설정, 은행(sts2rl/hard_case.py), 수집 프로세스 배선, scout(tools/hard_case_scout.py).

hard_case_frac = 0이면 reset 요청·큐 항목·학습 기록에 새 키가 하나도 없어야 한다(비트 동일성은 Fast Gate F6이 본다).
"""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.collector import (
    META,
    _Queue,
    _record,
    _run_actor,
    entry,
    header,
)

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))        # spawn 워커가 scout 모듈을 이름으로 가져온다

import hard_case_scout as SCOUT  # noqa: E402
from sts2env import EngineError  # noqa: E402
from sts2env.protocol import DecisionKind  # noqa: E402
from sts2rl import actor as A  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig  # noqa: E402
from sts2rl.prep import cur_key  # noqa: E402
from sts2rl.prep_worker import slim_summary  # noqa: E402


# ---------------------------------------------------------------- 은행

@pytest.mark.integration
def test_bank_matching_header_loads_and_samples(tmp_path):
    p = tmp_path / "b.jsonl"
    H.write_bank(p, header(), [entry("HC0000001"), entry("HC0000002", act=1, floor=22)])
    bank = H.HardCaseBank(p, META)
    rng = np.random.default_rng(0)
    seen, seeds = set(), set()
    for _ in range(50):
        e, reseed = bank.sample(rng)
        assert 1 <= reseed < 2**31 - 1 and type(reseed) is int
        seen.add(e["seed"]); seeds.add(reseed)
    assert seen == {"HC0000001", "HC0000002"} and len(seeds) == 50
    assert not list(tmp_path.glob(".*tmp"))


@pytest.mark.integration
@pytest.mark.parametrize("key,value", [("engine_commit", "f" * 40), ("adapter_source_sha256", "b" * 64), ("game_mode", "dread"),
                                       ("ascension", 9), ("character", "DEFECT"), ("route_summary", False)])
def test_bank_mismatch_refused(tmp_path, key, value):
    p = tmp_path / "b.jsonl"
    H.write_bank(p, header(**{key: value}), [entry()])
    with pytest.raises(H.HardCaseError, match=key):
        H.HardCaseBank(p, META)


@pytest.mark.integration
def test_bank_requires_header(tmp_path):
    p = tmp_path / "b.jsonl"
    p.write_text(json.dumps(entry()) + "\n")
    with pytest.raises(H.HardCaseError):
        H.HardCaseBank(p, META)
    p.write_text(json.dumps(header()))           # 개행 없는 헤더 = 쓰는 중
    with pytest.raises(H.HardCaseError):
        H.HardCaseBank(p, META)
    with pytest.raises(FileNotFoundError):
        H.HardCaseBank(tmp_path / "none.jsonl", META)


def _touch(p: Path, text: str, ns: int) -> None:
    p.write_text(text)
    os.utime(p, ns=(ns, ns))


@pytest.mark.integration
def test_bank_hot_reload_partial_lines_and_bad_replacement(tmp_path):
    p = tmp_path / "b.jsonl"
    lines = lambda *es, **h: "".join(json.dumps(x) + "\n" for x in (header(**h), *es))
    log: list[str] = []
    _touch(p, lines(entry("HC0000001")) + '{"seed": "HC00000', 10**18)       # 끝의 미완성 행은 버린다
    bank = H.HardCaseBank(p, META, log=log.append)
    assert len(bank) == 1 and not bank.reload()
    _touch(p, lines(entry("HC0000001"), entry("HC0000002")), 10**18 + 1)
    assert bank.reload() and len(bank) == 2 and not bank.reload()
    _touch(p, lines(), 10**18 + 2)                                          # 제자리에서 다시 쓰는 중(헤더만): 유지
    assert not bank.reload() and len(bank) == 2
    _touch(p, lines(entry("HC0000003"), engine_commit="0" * 40), 10**18 + 3)   # 맞지 않는 은행은 받지 않는다
    assert not bank.reload() and [e["seed"] for e in bank.entries] == ["HC0000001", "HC0000002"]
    assert any("engine_commit" in m for m in log)
    _touch(p, lines(entry("HC0000004")), 10**18 + 4)
    assert bank.reload() and [e["seed"] for e in bank.entries] == ["HC0000004"]
    p.unlink()
    assert not bank.reload() and len(bank) == 1


@pytest.mark.integration
def test_bank_empty_and_cut_flag_warning(tmp_path):
    p = tmp_path / "b.jsonl"
    H.write_bank(p, header(), [])
    log: list[str] = []
    bank = H.HardCaseBank(p, META, cut_flags={"loop_cut": True, "stall_turns": 3}, log=log.append)
    assert bank.sample(np.random.default_rng(0)) is None
    assert any("cut_flags" in m for m in log)


@pytest.mark.integration
@pytest.mark.parametrize("seed", ["W1_0001", "w1abc", "RV1_3", "VAL0000", "CANARY7", "EVAL000"])
def test_bank_refuses_eval_prefix_seeds(tmp_path, seed):
    with pytest.raises(H.HardCaseError):
        H.write_bank(tmp_path / "b.jsonl", header(), [entry(seed)])
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(header()) + "\n" + json.dumps(entry(seed)) + "\n")
    with pytest.raises(H.HardCaseError):
        H.HardCaseBank(p, META)


@pytest.mark.integration
@pytest.mark.parametrize("pool", ["W1", "RV1"])
def test_bank_refuses_fixed_eval_pool_seeds(tmp_path, pool):
    """W1·RV1 풀의 실제 시드는 접두사가 없는 임의 문자열이다."""
    seed = json.loads((REPO / "seeds" / f"{pool}.json").read_text())["seeds"][0]
    with pytest.raises(H.HardCaseError, match="seeds"):
        H.write_bank(tmp_path / "b.jsonl", header(), [entry(seed)])


HC_REQ_KEYS = {"replay", "reseed_ooc", "fallback_seed"}
HC_ITEM_KEYS = {"hard_case", "hc_fallback", "hc_mismatch"}


@pytest.mark.integration
def test_actor_frac_zero_adds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(H.HardCaseBank, "for_config", classmethod(lambda *a: pytest.fail("bank opened with frac=0")))
    r = _run_actor(tmp_path, monkeypatch, 0.0, runs=6)
    assert len(r.reqs) == 6 and not any(HC_REQ_KEYS & set(q) for q in r.reqs)
    assert all(q["seed"].startswith("R0_") for q in r.reqs)
    assert r.items and not any((HC_ITEM_KEYS | {"start_act"}) & set(t) for t in r.segments)
    assert not any(HC_ITEM_KEYS & set(t) for t in r.items)
    assert len(r.ended) == 6 and all(t["start_act"] == 0 and t["surv_ragged"] is not None for t in r.ended)
    assert len(r.added) == 6 and len(r.probed) == 12


@pytest.mark.integration
def test_actor_hard_case_runs_are_separated(tmp_path, monkeypatch):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=24)
    hc = [q for q in r.reqs if "replay" in q]
    normal = [q for q in r.reqs if "replay" not in q]
    assert 4 <= len(hc) <= 20 and len(hc) + len(normal) == 24
    by_seed = {"HC0000001": 0, "HC0000002": 1}
    for q in hc:
        assert q["seed"] in by_seed and q["replay"] == [0, 1, 0] and q["fallback_seed"].startswith("R0_")
        assert 1 <= q["reseed_ooc"] < 2**31 - 1 and q["mode"] == "run" and q["snapshots"] is True
    assert not any(HC_REQ_KEYS & set(q) for q in normal)

    done_hc = [t for t in r.ended if t.get("hard_case")]
    done = [t for t in r.ended if not t.get("hard_case")]
    assert len(done_hc) == len(hc) and len(done) == len(normal)
    assert sorted({t["start_act"] for t in done_hc}) == [1, 2] and all(t["start_act"] == 0 for t in done)
    assert all(t["surv_ragged"] is None for t in done_hc) and all(t["surv_ragged"] is not None for t in done)
    assert not any("hc_fallback" in t for t in r.items)
    # 전투 연습 풀에는 정규 런만
    assert len(r.added) == len(normal) and len(r.probed) == 2 * len(normal)
    # 중간 분할 항목도 정규 런(cur "run")과 섞이지 않는다
    seg_keys = [cur_key(t) for t in r.segments]
    assert seg_keys.count("mid") == len(hc) and seg_keys.count("run") == len(normal)
    assert {cur_key(t) for t in done_hc} == {"mid"} and {cur_key(t) for t in done} == {"run"}


@pytest.mark.integration
def test_actor_fallback_counts_as_normal_run(tmp_path, monkeypatch, capsys):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=16, hc_ok=False)
    n_hc = sum("replay" in q for q in r.reqs)
    assert n_hc > 0
    assert not any("hard_case" in t for t in r.items) and sum(bool(t.get("hc_fallback")) for t in r.ended) == n_hc
    assert all(t["start_act"] == 0 and t["surv_ragged"] is not None for t in r.ended)
    assert len(r.added) == 16 and all(cur_key(t) == "run" for t in r.ended)
    assert "hard-case 재생 실패" in capsys.readouterr().out


@pytest.mark.integration
def test_actor_mismatch_counts_as_normal_run(tmp_path, monkeypatch, capsys):
    r = _run_actor(tmp_path, monkeypatch, 0.5, runs=16, hc_ok=True, hc_mismatch=True)
    n_hc = sum("replay" in q for q in r.reqs)
    assert n_hc > 0
    assert not any("hard_case" in t for t in r.items)
    assert sum(bool(t.get("hc_mismatch")) for t in r.ended) == n_hc
    assert all(t["start_act"] == 0 and t["surv_ragged"] is not None for t in r.ended)
    assert "hard-case 첫 프레임 불일치" in capsys.readouterr().out
    ended = [slim_summary(t) for t in r.ended]
    rec = _record(r.cfg, ended)
    assert rec["hc_mismatch"] == n_hc and rec["hc_n"] == 0


@pytest.mark.integration
def test_actor_reply_without_marker_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(H.HardCaseError, match="hard_case.ok"):
        _run_actor(tmp_path, monkeypatch, 0.5, hc_ok=None)


@pytest.mark.integration
def test_actor_requires_rust_backend(tmp_path, monkeypatch):
    cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", hard_case_frac=0.2, hard_case_bank="b",
                      model=ModelConfig(d=32, layers=1, heads=2))
    monkeypatch.setattr(A, "load_weights", lambda *a, **k: (1, -1.0, 0.0))
    with pytest.raises(ValueError, match="rust"):
        A._actor_loop(0, cfg, "w.pt", _Queue(), threading.Event(), object())


@pytest.mark.integration
def test_scout_cli_rejects_eval_prefix_before_loading(tmp_path):
    with pytest.raises(SystemExit, match="평가 시드"):
        SCOUT.main(["--ckpt", str(tmp_path / "missing.pt"), "--out", str(tmp_path / "b.jsonl"), "--seeds-prefix", "W1"])
    assert not (tmp_path / "b.jsonl").exists()
    assert SCOUT.scout_seeds("HC", 5, 2) == ["HC0000005", "HC0000006"]


class _FloorEnv:
    """시드 끝 글자가 W면 승리, S면 막힘, 그 밖에는 패배. 걸음 k의 층은 k, 짝수 걸음은 지도 결정, 40걸음에 끝난다."""

    def __init__(self, fail_at: int | None = None):
        self.k, self.seed, self.waiting, self.polls, self.fail_at = {}, {}, set(), 0, fail_at

    def send(self, i, req):
        self.seed[i], self.k[i] = req["seed"], 0
        self.waiting.add(i)

    def send_step(self, i, a):
        self.k[i] += 1
        self.waiting.add(i)

    def recv_ready(self, timeout):
        self.polls += 1
        if self.polls == self.fail_at:
            raise EngineError("boom")
        out = []
        for i in sorted(self.waiting):
            k, kind = self.k[i], self.seed[i][-1]
            end = k == 40
            out.append((i, SimpleNamespace(
                decision=DecisionKind.MAP if k % 2 == 0 else DecisionKind.COMBAT, floor=k, act=int(k > 17), done=end and kind != "S",
                stuck=end and kind == "S", victory=end and kind == "W", num_actions=0 if end else 2)))
        self.waiting.clear()
        return out

    def close(self):
        pass


def _scout_run(seeds, envs=2, **kw):
    got, made = [], []

    def make_env():
        made.append(_FloorEnv(kw.pop("fail_at", None)))
        return made[-1]
    SCOUT.scout_loop(make_env, lambda obs: [1] * len(obs), seeds, envs, lambda s: {"seed": s}, got.append,
                     floor_min=6, floor_max=30, max_per_run=kw.get("max_per_run", 3), max_steps=1000)
    return got, made


@pytest.mark.integration
def test_scout_saves_only_lost_runs_within_floor_range():
    got, _ = _scout_run(["HC1L", "HC2W", "HC3S", "HC4L", "HC5W"])
    by = {r["seed"]: r for r in got}
    assert len(got) == 5 and by["HC2W"]["win"] and by["HC3S"]["stuck"]
    assert [by[s]["entries"] for s in ("HC2W", "HC3S", "HC5W")] == [[], [], []]
    for s in ("HC1L", "HC4L"):
        es = by[s]["entries"]
        assert [e["floor"] for e in es] == [6, 18, 30] and [e["act"] for e in es] == [0, 1, 1]
        assert all(e["death_floor"] == 40 and e["actions"] == [1] * e["floor"] and e["seed"] == s for e in es)
    assert len(_scout_run(["HC1L"], max_per_run=2)[0][0]["entries"]) == 2


@pytest.mark.integration
def test_scout_restarts_after_engine_failure():
    got, made = _scout_run(["HC1L", "HC2L", "HC3L", "HC4L"], fail_at=3)
    assert len(made) == 2
    assert sorted(r["seed"] for r in got if "error" in r) == ["HC1L", "HC2L"]
    assert sorted(r["seed"] for r in got if "entries" in r) == ["HC3L", "HC4L"]


@pytest.mark.integration
def test_scout_picks_weights():
    full = {"opt": 1, "state": {"w": 1}, "ema": {"w": 2}, "sf_x": {"w": 3}}
    assert SCOUT.pick_weights(full, "auto") == "sf_x"
    assert SCOUT.pick_weights({**full, "sf_x": None}, "auto") == "ema"
    assert SCOUT.pick_weights({"state": {"w": 1}}, "auto") == "auto"
    assert SCOUT.pick_weights({"state": {}, "ema_state": {"w": 1}}, "auto") == "ema_state"
    assert SCOUT.pick_weights(full, "ema") == "ema"
    with pytest.raises(SystemExit):
        SCOUT.pick_weights({"opt": 1, "state": {"w": 1}}, "auto")
