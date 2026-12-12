"""트레이스 설계서 Slice 2 묶음 E·F: `sts2eval` 이중 기록(G2-2), 기본 꺼짐(G2-1), 은행 뷰와 닫힘 실패 가드(G2-4).

실제 엔진 시험은 `STS2_RUST_BIN`(fool-envd)이 있을 때만 돈다. `STS2_REPLAY_BIN`(sts2-replay)까지 있으면 쓰기 시점 요약을
엔진 재생 요약과 필드별로 대조한다(T-9).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "tools"))

import hard_case_scout as SCOUT  # noqa: E402
from sts2env import EngineError  # noqa: E402
from sts2env.protocol import (CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV, ActionKind as A,  # noqa: E402
                              DecisionKind as D, Obs, TokenKind as T, Zone)
from sts2eval.contract import EpisodeKind, Limits, ResetSpec  # noqa: E402
from sts2eval.driver_py import PyDriver, run_identity  # noqa: E402
from sts2eval.hooks import CardPickHook, Hook, TraceProbe, TraceProbeHook  # noqa: E402
from sts2eval.sink import ResumeMismatch, ShardSink, TraceSink, key_id, read_runs  # noqa: E402
from sts2eval.spec import SpecError, parse_spec  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2trace import bank, dataset, exporter, ext as extmod, schema, seedguard  # noqa: E402
from test_sts2eval_driver import Clock, Contract, Runner, ScriptPool  # noqa: E402

VOCAB = ["<pad>", "CARD.ALPHA", "CARD.BETA", "RELIC.ONE", "RELIC.TWO", "MAPNODE:Monster", "MAPNODE:Elite", "REST:SMITH",
         "SHOP:CARD_REMOVAL", "POTION.BREW", "ALT:SKIP", "EVENTOPT:NEOW.pages.INITIAL.options.ONE",
         "EVENTOPT:NEOW.pages.INITIAL.options.TWO"]
V = {name: i for i, name in enumerate(VOCAB)}


def frame(decision=D.COMBAT, cands=((A.END_TURN,),), toks=(), *, floor=1, act=0, hp=50, max_hp=70, gold=99, done=False,
          victory=False, stuck=False, extra=None, turn=0, slots=3, in_combat=None):
    """후보: (행동 종류[, 어휘 이름[, 가리키는 기록]]). 기록: (종류, 어휘 이름, 구역[, aux[, 특징3]]). 0번 기록은 전역이다."""
    all_toks = [(T.GLOBAL, None, Zone.NONE), *toks]
    n, m = len(all_toks), 0 if done else len(cands)
    ti, tf = np.zeros((n, TOK_INTS), np.int32), np.zeros((n, TOK_FEATS), np.float32)
    for i, t in enumerate(all_toks):
        kind, name, zone, aux, f3 = (*t, 0, 0)[:5] if len(t) < 5 else t
        ti[i] = (int(kind), V.get(name, 0), int(zone), -1, V.get(aux, 0) if isinstance(aux, str) else aux)
        tf[i, 3] = f3
    tf[0, 9], tf[0, 11] = turn, slots
    ci = np.zeros((m, CAND_INTS), np.int32)
    for k, c in enumerate(cands[:m]):
        kind, name, ref = (*c, None, None)[:3]
        ci[k] = (int(kind), -1 if ref is None else ref, -1, V.get(name, 0), 0)
    h = np.zeros(HEADER_INTS, np.int32)
    inside = decision == D.COMBAT if in_combat is None else in_combat
    h[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15]] = [27, int(decision), n, m, done, victory, act, floor, hp, max_hp, gold, inside,
                                                     stuck]
    return Obs(h, ti, tf, np.zeros((n, TOK_PRIV), np.float32), ci, np.zeros((m, CAND_FEATS), np.float32), extra=extra)


DECK = ((T.CARD, "CARD.ALPHA", Zone.DECK, 0, 1), (T.CARD, "CARD.BETA", Zone.DECK), (T.RELIC, "RELIC.ONE", Zone.ALLY),
        (T.POTION, "POTION.BREW", Zone.ALLY))


def combat(floor, hp, turn, enc="SLIMES_WEAK", room="Monster", start=False):
    extra = {"combat": {"room": room, "encounter": enc, "act": 0, "floor": floor, "hp": hp, "max_hp": 70, "deck": 2, "relics": 1,
                        "potions": 1, "upgrades": 1}} if start else None
    return frame(D.COMBAT, ((A.USE_POTION, "POTION.BREW"), (A.END_TURN,)), floor=floor, hp=hp, turn=turn, extra=extra)


def full_script(*, end="loss") -> list:
    """고대 존재 → 지도 → 전투 → 카드 보상 → 휴식(대장간) → 상점(카드 구매·제거) → 지도 → 이벤트 전투 → 끝."""
    last = {"loss": frame(D.GAME_OVER, toks=DECK, floor=4, hp=0, done=True),
            "win": frame(D.GAME_OVER, toks=DECK, floor=4, hp=0, done=True, victory=True),
            "stuck": frame(D.EVENT, ((A.EVENT_OPTION,),), floor=4, hp=30, stuck=True),
            "fault": "fault"}[end]
    return [
        frame(D.EVENT, ((A.EVENT_OPTION, VOCAB[11], 1), (A.EVENT_OPTION, VOCAB[12], 2)),
              ((T.OPTION, None, Zone.OFFER, "RELIC.ONE"), (T.OPTION, None, Zone.OFFER, "RELIC.TWO"))),
        frame(D.MAP, ((A.MAP_MOVE, "MAPNODE:Monster"),), floor=1, hp=60),
        combat(2, 60, 1, start=True),
        combat(2, 55, 2),
        frame(D.CARD_REWARD, ((A.PICK_CARD_REWARD, "CARD.ALPHA"), (A.PICK_CARD_REWARD, "CARD.BETA"), (A.CARD_REWARD_ALT, "ALT:SKIP")),
              floor=2, hp=44),
        frame(D.REST_SITE, ((A.REST_OPTION, "REST:SMITH"),), floor=3, hp=44),
        frame(D.CARD_SELECT, ((A.SELECT_CARD, "CARD.ALPHA"),), floor=3, hp=44, in_combat=False),
        frame(D.SHOP, ((A.BUY, "CARD.BETA"), (A.LEAVE,)), ((T.CARD, "CARD.BETA", Zone.OFFER), (T.RELIC, "RELIC.TWO", Zone.OFFER)),
              floor=3, hp=44),
        frame(D.SHOP, ((A.BUY, "SHOP:CARD_REMOVAL"), (A.LEAVE,)), floor=3, hp=44),
        frame(D.CARD_SELECT, ((A.SELECT_CARD, "CARD.BETA"),), floor=3, hp=44, in_combat=False),
        frame(D.MAP, ((A.MAP_MOVE, "MAPNODE:Elite"),), floor=3, hp=44),
        combat(4, 44, 1, enc="PUNCH_OFF_EVENT_ENCOUNTER", start=True),
        last,
    ]


SEEDS = [f"S2T{i:03d}" for i in range(12)]
ENDS = ("loss", "win", "stuck", "fault")
CONTRACT = {"character": "FOOL", "obs_format": 27, "route_summary": False, "loop_cut": True, "stall_turns": 20, "auto_gold": True}
MANIFEST = {"spec": {"name": "slice2", "ascension": 10, "arms": ["greedy"]}, "contract": CONTRACT}


def scripts(seeds=SEEDS):
    return {s: full_script(end=ENDS[i % len(ENDS)]) for i, s in enumerate(seeds)}


def drive(out: Path, *, trace: str | None = "full", seeds=SEEDS, hooks=None, keep_actions=False, engine=None):
    """가짜 시계라 `secs`까지 결정적이다. (이번 기록, 드라이버)"""
    contract, clock = Contract(route_summary=False), Clock()
    pool = ScriptPool(3, contract, scripts(seeds), clock)
    if engine is not None:
        pool.fingerprint = lambda: engine
    runner = Runner(contract)
    hooks = [CardPickHook(VOCAB)] if hooks is None else hooks
    ident = run_identity(runner, pool, Limits(None, None, None, None), hooks, arm="greedy")
    if trace is None:
        sink = ShardSink(out, ident, manifest=dict(MANIFEST))
    else:
        probe = TraceProbeHook(VOCAB)
        sink = TraceSink(out, ident, trace_dir=out / "trace", probe=probe, mode=trace, manifest=dict(MANIFEST))
        hooks = [*hooks, probe]
    with sink:
        driver = PyDriver(pool, runner, Limits(None, None, None, None), arm="greedy", hooks=hooks, sink=sink, clock=clock,
                          keep_actions=keep_actions)
        recs = driver.run([ResetSpec(EpisodeKind.RUN, s) for s in seeds])
    return recs, driver


def assert_same_records(out: Path, trace_dir: Path | None = None) -> dict:
    """G2-2: JSONL의 기록과 `.s2t`에서 되만든 기록이 키별로 같다. {시드: 트레이스 레코드}를 돌려준다."""
    want = {key_id(r["key"]): r for r in read_runs(out)[0]}
    got, recs = {}, {}
    for rec in dataset.open_dataset(trace_dir or out / "trace").iter():
        e = exporter.eval_record(rec)
        got[key_id(e["key"])] = e
        recs[rec.core.seed if rec.core.origin.kind == schema.OriginKind.SEED else f"{rec.core.seed}+child"] = rec
    assert got.keys() == want.keys()
    for k in want:
        assert exporter.same(got[k], want[k]), exporter.diff(got[k], want[k])
    return recs


# ---------------------------------------------------------------- G2-1: 기본 꺼짐

def _raw(**kw):
    return {"name": "n", "backend": "csharp", "seeds": ["A"], "weights": "ema", **kw}


@pytest.mark.integration
def test_spec_trace_is_off_by_default_and_keeps_the_old_fingerprint():
    s = parse_spec(_raw())
    assert (s.trace, s.trace_out) == ("off", None) and not {"trace", "trace_out"} & set(s.as_dict())
    assert s.with_trace(None) is s
    on = parse_spec(_raw(trace_out="t"))
    assert on.trace == "full" and on.fingerprint() != s.fingerprint() and on.trace_dir("/o") == Path("/o/t")
    assert parse_spec(_raw(trace="summary")).trace_dir("/o") == Path("/o/trace")
    assert s.with_trace("/abs/t").trace == "full" and s.with_trace("/abs/t").trace_dir("/o") == Path("/abs/t")
    assert parse_spec(_raw(trace="summary")).with_trace("/t").trace == "summary"
    again = parse_spec({k: v for k, v in on.as_dict().items() if v is not None})      # 워커가 run.json에서 되읽는 길
    assert again == on


@pytest.mark.unit
@pytest.mark.parametrize("kw", [{"trace": "all"}, {"trace": "off", "trace_out": "t"}, {"backend": "rust-eval", "trace": "full"}])
def test_spec_rejects_bad_trace(kw):
    with pytest.raises(SpecError):
        parse_spec(_raw(**kw))


@pytest.mark.integration
def test_cli_trace_flag_refuses_rust_eval():
    with pytest.raises(SpecError):
        parse_spec(_raw(backend="rust-eval")).with_trace("/t")


@pytest.mark.integration
def test_trace_off_imports_no_zstandard():
    code = "import sys, sts2eval.hooks, sts2rl.hard_case; sys.exit('zstandard' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(REPO / "python")}).returncode == 0


# ---------------------------------------------------------------- G2-2: 이중 기록 동치

@pytest.mark.integration
@pytest.mark.parametrize("keep_actions", [False, True])
def test_dual_write_leaves_jsonl_unchanged_and_roundtrips(tmp_path, keep_actions):
    drive(tmp_path / "off", trace=None, keep_actions=keep_actions)
    drive(tmp_path / "on", keep_actions=keep_actions)
    shard = "runs/w000.jsonl"
    assert (tmp_path / "on" / shard).read_bytes() == (tmp_path / "off" / shard).read_bytes()
    assert not (tmp_path / "off" / "trace").exists()
    recs = assert_same_records(tmp_path / "on")
    assert len(recs) == len(SEEDS)
    jsonl = {r["key"]["seed"]: r for r in read_runs(tmp_path / "on")[0]}
    for seed, rec in recs.items():
        assert schema.u64_hex(rec.core.tape_hash) == jsonl[seed]["trace"]["hash"]
        assert len(rec.actions) == rec.core.steps == jsonl[seed]["trace"]["n"]
        assert rec.ext["hook.card_stats/1"] == jsonl[seed]["hooks"]["card_stats"]
        assert rec.core.seed_class == schema.SeedClass.EVAL


@pytest.mark.integration
def test_probe_summary_and_extensions(tmp_path):
    drive(tmp_path)
    recs = assert_same_records(tmp_path)
    c = recs["S2T000"].core                                   # 패배
    assert (c.result, c.cause, c.death_enc) == (schema.Result.LOSS, schema.Cause.DEATH_COMBAT, 2)
    assert c.enc_room == [schema.Room.Monster, schema.Room.Event]
    assert c.enc_id == ["ENCOUNTER.SLIMES_WEAK", "ENCOUNTER.PUNCH_OFF_EVENT_ENCOUNTER"]
    assert c.enc_step0 == [2, 11] and c.enc_steps == [2, 1] and c.enc_turns == [2, 1]
    assert c.enc_outcome == [schema.Outcome.WIN, schema.Outcome.DEATH]
    assert (c.enc_hp0, c.enc_hp1) == ([60, 44], [44, 0])
    assert c.enc_pots_used == [2, 1] and c.enc_deck == [2, 2] and c.enc_upgrades == [1, 1]
    assert c.map_step == [1, 10] and c.map_floor == [1, 3] and c.map_hp == [60, 44]
    assert c.map_room == [schema.MapRoom.Monster, schema.MapRoom.Elite]
    assert (c.hp_start, c.hp_end, c.deck_end, c.relics_end, c.potions_end, c.potion_slots) == (50, 0, 2, 1, 1, 3)
    ext = recs["S2T000"].ext
    assert ext["deck.final/1"] == {"cards": [["CARD.ALPHA", 1], ["CARD.BETA", 0]], "relics": ["RELIC.ONE"]}
    ooc = ext["ooc.choices/1"]
    extmod.check_ooc_choices(ooc)
    assert ooc["card_offers"] == [{"act": 0, "floor": 2, "offered": ["CARD.ALPHA", "CARD.BETA"], "picked": "CARD.ALPHA"}]
    assert ooc["relic_offers"][0]["offered"] == ["RELIC.ONE", "RELIC.TWO"] and ooc["relic_offers"][0]["picked"] == "RELIC.ONE"
    assert ooc["events"] == [{"act": 0, "floor": 1, "event": "EVENT.NEOW", "path": [VOCAB[11]]}]
    assert ooc["rests"] == [{"act": 0, "floor": 3, "choice": "SMITH", "cards": ["CARD.ALPHA"]}]
    assert ooc["shops"] == [{"act": 0, "floor": 3, "offered": ["CARD.BETA", "RELIC.TWO"], "bought": ["CARD.BETA"],
                             "removed": ["CARD.BETA"]}]
    win, stuck, fault = (recs[f"S2T00{i}"].core for i in (1, 2, 3))
    assert (win.result, win.death_enc, win.hp_end) == (schema.Result.WIN, 0, 44)      # 승리 화면의 체력 0은 쓰지 않는다
    assert (stuck.result, stuck.cause) == (schema.Result.STUCK, schema.Cause.ENGINE_STUCK)
    assert (fault.result, fault.cause) == (schema.Result.ERROR, schema.Cause.ENGINE_ERROR)
    assert fault.enc_outcome[-1] == schema.Outcome.INCOMPLETE and fault.steps == len(recs["S2T003"].actions)
    assert "deck.final/1" not in recs["S2T003"].ext                                    # 전투 중에 끊긴 런


@pytest.mark.integration
def test_summary_mode_has_no_tape(tmp_path):
    drive(tmp_path, trace="summary", keep_actions=True)
    for rec in assert_same_records(tmp_path).values():
        assert rec.core.flags & schema.F_NO_TAPE and not len(rec.actions) and rec.core.enc_id


class _Spawn(Hook):
    name = "spawn"

    def on_step(self, run, obs, out, action):
        if run.key["parent"] is None and len(run.actions) == 1:
            run.spawn(ResetSpec(EpisodeKind.RUN, run.spec.seed, replay=(0,), branch=5, first=0, tag="child"), "child")


@pytest.mark.integration
def test_prefix_children_carry_the_whole_tape(tmp_path):
    drive(tmp_path, seeds=["S2T000"], hooks=[_Spawn()])
    recs = assert_same_records(tmp_path)
    child = recs["S2T000+child"]
    assert child.core.origin.kind == schema.OriginKind.PREFIX and child.core.origin.own_from == 1
    assert child.ctl == (schema.Ctl.branch(1, 5),)
    assert len(child.actions) == child.core.steps == 2 + len(recs["S2T000"].actions)
    assert child.core.enc_step0[0] == 2 + 2 and child.core.hp_start is None


@pytest.mark.integration
def test_combat_tasks_are_recorded_too(tmp_path):
    contract, clock = Contract(route_summary=False), Clock()
    pool = ScriptPool(1, contract, {"fight": [combat(1, 50, 1), frame(D.GAME_OVER, done=True, victory=True)]}, clock)
    runner = Runner(contract)
    ident = run_identity(runner, pool, Limits(None, None, None, None), [], arm="greedy")
    probe = TraceProbeHook(VOCAB)
    with TraceSink(tmp_path, ident, trace_dir=tmp_path / "trace", probe=probe, manifest=dict(MANIFEST)) as sink:
        PyDriver(pool, runner, Limits(None, None, None, None), arm="greedy", hooks=[probe], sink=sink, clock=clock).run(
            [ResetSpec(EpisodeKind.COMBAT, combat_spec={}, tag="fight")])
    (rec,) = assert_same_records(tmp_path).values()
    assert rec.core.kind == schema.Kind.COMBAT and list(rec.actions) == [0] and not rec.core.enc_id


@pytest.mark.integration
def test_resume_rewrites_only_what_the_trace_lost(tmp_path):
    drive(tmp_path, seeds=SEEDS[:4])
    jsonl = (tmp_path / "runs" / "w000.jsonl").read_bytes()
    for seg in (tmp_path / "trace" / "seg").glob("*.s2t"):      # 쓰기 전에 죽은 블록
        seg.unlink()
    recs, driver = drive(tmp_path, seeds=SEEDS[:4])
    assert len(recs) == 4 and driver.skipped == 0
    assert (tmp_path / "runs" / "w000.jsonl").read_bytes() == jsonl
    assert_same_records(tmp_path)
    recs, driver = drive(tmp_path, seeds=SEEDS[:4])             # 둘 다 있으면 건너뛴다
    assert recs == [] and driver.skipped == 4


@pytest.mark.integration
def test_resume_refuses_another_trace_mode(tmp_path):
    drive(tmp_path, seeds=SEEDS[:1])
    with pytest.raises(ResumeMismatch):
        drive(tmp_path, trace="summary", seeds=SEEDS[:1])


# ---------------------------------------------------------------- G2-4: 은행 뷰

class _FloorEnv:
    """시드 끝 글자: W 승리, S 정체, C 끝나지 않음(스텝 한도), 그 밖은 패배. 걸음 k의 층은 k, 짝수 걸음은 지도 결정."""

    def __init__(self, fail_at=None):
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
            act = int(k > 17)
            if k == 40 and kind != "C":
                o = frame(D.GAME_OVER, toks=DECK, floor=k, act=act, done=kind != "S", stuck=kind == "S", victory=kind == "W")
            elif k % 2 == 0:
                o = frame(D.MAP, ((A.MAP_MOVE, "MAPNODE:Monster"),) * 2, floor=k, act=act)
            else:
                o = frame(D.COMBAT, ((A.END_TURN,),) * 2, floor=k, act=act)
            out.append((i, o))
        self.waiting.clear()
        return out

    def close(self):
        pass


HEADER = {"type": "header", "version": 1, "engine_commit": "e" * 40, "adapter_source_sha256": "a" * 64, "game_mode": "standard",
          "ascension": 10, "character": "FOOL", "route_summary": True, "cut_flags": {"loop_cut": True, "stall_turns": 8},
          "scout": {"ckpt": "/x.pt", "ckpt_sha256": "c" * 64, "weights": "state", "precision": "fp32", "dedup": "off",
                    "seeds_prefix": "HC", "start_seed": 0, "num_runs": 7, "floor_min": 6, "floor_max": 30, "max_per_run": 3}}


def scout_both_ways(tmp_path, seeds, *, fail_at=None, header=HEADER, max_steps=60, **kw):
    """scout의 은행 파일(`--out`)과 트레이스를 한 번의 실행에서 만든다."""
    tally, made = SCOUT.Tally(len(seeds)), []
    trace = SCOUT.ScoutTrace(tmp_path / "trace", header, hello=header, obs_format=27, max_steps=max_steps)

    def make_env():
        made.append(_FloorEnv(fail_at if not made else None))
        return made[-1]

    def on_result(res):
        tally.add(res)
        trace.add(res)

    scout = header["scout"]
    SCOUT.scout_loop(make_env, lambda obs: [1] * len(obs), seeds, 2, lambda s: {"seed": s}, on_result,
                     floor_min=scout["floor_min"], floor_max=scout["floor_max"], max_per_run=scout["max_per_run"],
                     max_steps=max_steps, make_probe=lambda: TraceProbe(VOCAB), **kw)
    trace.close()
    old = tmp_path / "bank.jsonl"
    H.write_bank(old, {**header, "scout": {**scout, **tally.counts()}},
                 sorted(tally.entries, key=lambda e: (e["seed"], len(e["actions"]))))
    return old, tally


SCOUT_SEEDS = ["HC7L", "HC1L", "HC2W", "HC3S", "HC4L", "HC5C", "HC6L"]


@pytest.mark.integration
@pytest.mark.parametrize("fail_at", [None, 3])
def test_bank_view_is_byte_identical_to_scout_bank(tmp_path, fail_at):
    old, tally = scout_both_ways(tmp_path, SCOUT_SEEDS, fail_at=fail_at)
    ds = dataset.open_dataset(tmp_path / "trace")
    assert bank.export_bank(ds, tmp_path / "view.jsonl") == len(tally.entries) > 0
    assert (tmp_path / "view.jsonl").read_bytes() == old.read_bytes()
    assert bank.main(["export", str(tmp_path / "trace"), str(tmp_path / "cli.jsonl")]) == 0
    assert (tmp_path / "cli.jsonl").read_bytes() == old.read_bytes()
    results = {r.core.seed: r.core.result for r in ds.iter()}       # 승·패·정체·오류 전부 남는다(T-5)
    assert set(results) == set(SCOUT_SEEDS) and ds.manifest["purpose"] == "scout"
    assert results["HC5C"] in (schema.Result.TRUNCATED, schema.Result.ERROR)
    assert H.read_bank(old)[1] == H.read_bank(tmp_path / "view.jsonl")[1]
    if fail_at:
        assert tally.errors == 2 and list(results.values()).count(schema.Result.ERROR) == 2


@pytest.mark.integration
def test_bank_view_other_limits_and_derived_act(tmp_path):
    scout_both_ways(tmp_path, ["HC1L"])
    ds = dataset.open_dataset(tmp_path / "trace")
    view = bank.select(ds, floor_min=10, floor_max=20, max_per_run=2)
    assert [(e["floor"], e["act"]) for e in view.entries] == [(10, 0), (20, 1)]
    assert view.header["scout"]["max_per_run"] == 2 and view.header["scout"]["snapshots"] == 2
    rec = next(iter(ds.iter()))
    core = rec.core
    core.enc_step0, core.enc_act, core.enc_room = [3, 17, 33], [0, 0, 1], [1, int(schema.Room.Boss), int(schema.Room.Boss)]
    derived = dataset.Record(core, rec.actions, (), {}, rec.meta, rec.locator)      # 막 기록이 없는 트레이스(Rust 작성자)
    assert bank.map_acts(derived) == [min(2, (s > 17) + (s > 33)) for s in core.map_step]


@pytest.mark.integration
def test_scout_trace_refuses_eval_seed_and_nonempty_dir(tmp_path):
    trace = SCOUT.ScoutTrace(tmp_path / "trace", HEADER, hello=HEADER, obs_format=27, max_steps=10)
    with pytest.raises(seedguard.EvalSeedError):
        trace.add({"seed": "W1_0001", "stuck": False, "trace": {"core": {}, "ext": {}, "actions": [0]}})
    with pytest.raises(SystemExit, match="새 디렉터리"):
        SCOUT.main(["--ckpt", str(tmp_path / "x.pt"), "--out", str(tmp_path / "b.jsonl"), "--trace-out", str(tmp_path / "trace")])


@pytest.mark.unit
def test_scout_defaults_trace_off():
    assert SCOUT.parse_args(["--ckpt", "c", "--out", "o"]).trace_out == ""
    assert "trace" not in SCOUT.RunRecord("HC1", 6, 30).finish(frame(D.GAME_OVER, floor=9, done=True), 3)


@pytest.mark.integration
def test_eval_trace_cannot_become_a_training_bank(tmp_path):
    engine = {"backend": "rust-envd", "hello": {"engine_commit": "e" * 40, "adapter_source_sha256": "a" * 64}}
    drive(tmp_path, seeds=SEEDS[:4], engine=engine)
    ds = dataset.open_dataset(tmp_path / "trace")
    with pytest.raises(seedguard.EvalSeedError):
        bank.export_bank(ds, tmp_path / "b.jsonl")
    assert not (tmp_path / "b.jsonl").exists()
    view = bank.select(ds, floor_min=0, override_reason="시험")
    view.to_legacy_jsonl(tmp_path / "b.jsonl")
    note = json.loads((tmp_path / "b.jsonl.manifest.json").read_text())
    assert note["tainted"] and note["override"]["seeds"] == sorted(SEEDS[:4])
    assert view.entries and view.header["cut_flags"] == {"loop_cut": True, "stall_turns": 20}


# ---------------------------------------------------------------- G2-4: 닫힘 실패 시드 가드

@pytest.fixture(params=["missing", "empty", "broken"])
def no_pool(request, tmp_path, monkeypatch):
    root = tmp_path / "seeds"
    if request.param != "missing":
        root.mkdir()
    if request.param == "broken":
        (root / "W1.json").write_text("{")
    monkeypatch.delenv(seedguard.ENV_POOL_DIR, raising=False)
    monkeypatch.setattr(H, "SEED_POOL_DIR", root)
    return root


@pytest.mark.integration
def test_hard_case_fails_closed_without_seed_pool(no_pool, tmp_path):
    for call in (H.eval_pool_seeds, lambda: H.check_not_eval_seed("HC0000001")):
        with pytest.raises(H.HardCaseError):
            call()
    entry = {"seed": "HC0000001", "actions": [0], "floor": 9, "act": 0, "death_floor": 12}
    with pytest.raises(H.HardCaseError):
        H.write_bank(tmp_path / "b.jsonl", HEADER, [entry])
    assert not (tmp_path / "b.jsonl").exists()
    (tmp_path / "c.jsonl").write_text(json.dumps(HEADER) + "\n" + json.dumps(entry) + "\n")
    with pytest.raises(H.HardCaseError):
        H.read_bank(tmp_path / "c.jsonl")
    with pytest.raises(H.HardCaseError):
        SCOUT.scout_seeds("HC", 0, 1)


@pytest.mark.integration
def test_hard_case_pool_override_and_bench_pool(monkeypatch, tmp_path):
    monkeypatch.delenv(seedguard.ENV_POOL_DIR, raising=False)
    bench = json.loads((REPO / "seeds" / "sts2bench_v1_10k.json").read_text())["seeds"]
    with pytest.raises(H.HardCaseError):
        H.check_not_eval_seed(bench[-1].lower())
    (tmp_path / "x.txt").write_text("OnlyThisSeed\n")
    monkeypatch.setenv(seedguard.ENV_POOL_DIR, str(tmp_path))
    with pytest.raises(H.HardCaseError):
        H.check_not_eval_seed("ONLYTHISSEED")
    H.check_not_eval_seed(bench[-1])


@pytest.mark.integration
def test_bank_view_fails_closed_without_seed_pool(tmp_path):
    scout_both_ways(tmp_path, ["HC1L"])
    with pytest.raises(seedguard.SeedPoolUnavailable):
        bank.export_bank(dataset.open_dataset(tmp_path / "trace"), tmp_path / "v.jsonl", seed_pool_dir=tmp_path / "nope")


# ---------------------------------------------------------------- 실제 fool-envd(있을 때만)

def _env_file(name: str) -> str:
    p = os.environ.get(name)
    if not p or not Path(p).is_file():
        pytest.skip(f"{name} 필요")
    return p


def _tiny_ckpt(tmp_path: Path, envd: str) -> Path:
    torch = pytest.importorskip("torch")
    from sts2rl.catalog import Catalog
    from sts2rl.config import TrainConfig
    from sts2rl.model import ModelConfig, PolicyValueNet
    mc = ModelConfig(d=32, layers=1, heads=2, n_zones=19)
    cfg = TrainConfig(character="FOOL", env_backend="rust", route_summary=True, action_dedup=True, loop_cut=True, stall_turns=8,
                      solver_share=0.0, rust_bin=envd, run_dir=str(tmp_path), model=mc)
    torch.manual_seed(0)
    path = tmp_path / "tiny_ema.pt"
    torch.save({"config": cfg.to_dict(), "state": PolicyValueNet(mc).state_dict(), "obs_format": 27, "version": 1,
                "vocab_n": Catalog().vocab_size}, path)
    return path


def _check_replay(trace_dir: Path, tmp_path: Path) -> None:
    """T-9: 엔진 재생 요약과의 차이는 알려진 `enc_hp0`(전투 시작 회복)뿐이어야 한다."""
    replay = os.environ.get("STS2_REPLAY_BIN")
    if not replay:
        return
    for k, seg in enumerate(sorted((trace_dir / "seg").glob("*.s2t"))):
        report = tmp_path / f"verify{k}.json"
        subprocess.run([replay, "verify", str(seg), "--level", "v1", "--threads", "4", "--allow-fp-mismatch",
                        "--report", str(report)], capture_output=True)
        r = json.loads(report.read_text())
        assert r["replayed"] == r["runs"] > 0 and set(r.get("diff_fields") or {}) <= {"enc_hp0"}, r.get("diff_fields")


@pytest.mark.e2e
def test_real_engine_dual_write_through_the_cli_unit(tmp_path):
    from sts2eval.__main__ import Unit
    envd = _env_file("STS2_RUST_BIN")
    ckpt = _tiny_ckpt(tmp_path, envd)
    spec = parse_spec({"name": "g22", "backend": "rust-envd", "seeds": {"prefix": "VAL", "count": 12}, "weights": "state",
                       "envs": 4, "hooks": ["card_stats", "ancient_stats", "event_stats", "route"], "trace": "full"})
    out = tmp_path / "out"
    unit = Unit(spec, str(ckpt), out, "w000")
    try:
        unit.run_chunk(spec.tasks(), threading.Event())
        flushed = sum(1 for _ in dataset.open_dataset(out / "trace").iter())     # 청크가 끝나면 이미 파일에 있다
    finally:
        unit.close()
    assert flushed == 12
    recs = assert_same_records(out)
    assert len(recs) == 12 and all(r.ext.get("deck.final/1") and r.ext.get("ooc.choices/1") for r in recs.values())
    _check_replay(out / "trace", tmp_path)


@pytest.mark.e2e
def test_real_engine_scout_bank_matches_view(tmp_path):
    envd = _env_file("STS2_RUST_BIN")
    ckpt = _tiny_ckpt(tmp_path, envd)
    argv = ["--ckpt", str(ckpt), "--rust-bin", envd, "--num-runs", "6", "--workers", "1", "--envs-per-worker", "3",
            "--floor-min", "1", "--max-per-run", "2"]
    assert SCOUT.main([*argv, "--out", str(tmp_path / "off.jsonl")]) == 0
    assert SCOUT.main([*argv, "--out", str(tmp_path / "on.jsonl"), "--trace-out", str(tmp_path / "trace")]) == 0
    assert bank.main(["export", str(tmp_path / "trace"), str(tmp_path / "view.jsonl")]) == 0
    want = (tmp_path / "off.jsonl").read_bytes()
    assert (tmp_path / "on.jsonl").read_bytes() == want == (tmp_path / "view.jsonl").read_bytes()
    assert H.read_bank(tmp_path / "view.jsonl")[1]
    _check_replay(tmp_path / "trace", tmp_path)
