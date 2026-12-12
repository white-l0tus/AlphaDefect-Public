"""Wave 2 절편 2F Fast Gate(설계서 6.4절 G2-c): 청크 작업 큐·재개·중단 복구·중복 0, TOML 명세, 카나리아·승률 인계철선, CLI 스모크.

엔진 없이 돈다. 청크 실행기는 시드에서 결정적으로 결과를 만드는 가짜(`fake_runner`)이고, 큐·`ShardSink`·`work_loop`는 실제 코드다.
KILL 복구는 실제 자식 프로세스를 `SIGKILL`로 죽이고, 잘린 끝줄을 덧붙인 뒤, 워커 수를 바꿔 재개한다.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from sts2eval import __main__ as cli
from sts2eval.queue import Heartbeat, LeaseLost, QueueError, WorkQueue, sync_done, token_alive, worker_token
from sts2eval.sink import ShardSink, key_id, make_record, read_runs
from sts2eval.spec import SpecError, load_spec, parse_spec

PY = Path(__file__).resolve().parents[1]
IDENT = {"policy": {"sha256": "fake"}, "contract": "c0", "engine": {"fake": 1}, "arm": "greedy+merged", "limits": {}, "hooks": {}}


# ---------------------------------------------------------------- 결정적 가짜 실행기

def fake_record(t: dict) -> dict:
    h = int(hashlib.blake2b(f"{t['arm']}/{t['seed']}".encode(), digest_size=4).hexdigest(), 16)
    key = {"arm": t["arm"], "seed": t["seed"], "asc": t["asc"], "character": "FOOL", "parent": None, "tag": None, "kind": "run"}
    res = {"win": h % 3 != 0, "floor": h % 50, "act": h % 3, "stuck": False, "err": None, "steps": 3, "secs": 0.0, "hp_delta": 0.0}
    return make_record(key, res, [h % 7, h % 11, h % 13], prov={"spec": None, "worker": "fake", "driver": "fake", "backend": "none"},
                       hooks={})


def fake_runner(sink: ShardSink, delay: float = 0.0, kill_after: int | None = None):
    """PyDriver와 같은 규칙: 기록된 키는 건너뛰고, stop이 서면 진행 중인 런은 쓰지 않고 끝낸다."""
    n = [0]

    def run_chunk(tasks, stop):
        for t in tasks:
            if stop.is_set():
                return
            rec = fake_record(t)
            if sink.has(rec["key"]):
                continue
            if kill_after is not None and n[0] >= kill_after:
                stop.set()              # 양보(TERM) 흉내: 이 청크 중간에 멈춘다
                return
            sink.write(rec)
            n[0] += 1
            time.sleep(delay)
    return run_chunk


def tasks_of(n_seeds: int, arms=("greedy", "merged"), prefix="S") -> list[dict]:
    return [{"arm": a, "seed": f"{prefix}{i:04d}", "asc": 10} for i in range(n_seeds) for a in arms]


def strip(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True)


def baseline(tmp_path: Path, tasks: list[dict], chunk: int) -> dict[str, str]:
    out = tmp_path / "base"
    q = WorkQueue.create(out, tasks, chunk)
    with ShardSink(out, IDENT, shard="w000") as sink:
        st = cli.work_loop(q, sink, fake_runner(sink), "w000+h+1", threading.Event(), idle_s=0.01)
    assert st["done"] == -(-len(tasks) // chunk) and q.finished()
    recs, dups = read_runs(out)
    assert dups == 0 and len(recs) == len(tasks)
    return {key_id(r["key"]): strip(r) for r in recs}


# ---------------------------------------------------------------- 큐 기본

@pytest.mark.integration
def test_create_claim_done_and_resume_plan(tmp_path):
    tasks = tasks_of(10)
    q = WorkQueue.create(tmp_path, tasks, 3)
    assert q.counts() == {"pending": 7, "claimed": 0, "done": 0}
    a = q.claim("wA+h+1")
    b = q.claim("wB+h+2")
    assert a.name != b.name and a.tasks == tasks[:3] and b.tasks == tasks[3:6]
    assert q.counts() == {"pending": 5, "claimed": 2, "done": 0}
    a.done()
    b.release()
    assert q.counts() == {"pending": 6, "claimed": 0, "done": 1}
    with pytest.raises(LeaseLost):
        a.done()
    # 같은 계획이면 이어 쓰고, 다르면 거부(I-10)
    assert WorkQueue.create(tmp_path, tasks, 3).counts() == {"pending": 6, "claimed": 0, "done": 1}
    with pytest.raises(QueueError):
        WorkQueue.create(tmp_path, tasks, 4)
    with pytest.raises(QueueError):
        WorkQueue.create(tmp_path, tasks[:-1], 3)
    with pytest.raises(QueueError):
        WorkQueue(tmp_path / "nowhere")


@pytest.mark.integration
def test_create_recovers_half_built_queue(tmp_path):
    tasks = tasks_of(9, arms=("greedy",))
    q = WorkQueue.create(tmp_path, tasks, 2)
    l0 = q.claim("w+h+1")
    (q.dir / "plan.json").unlink()                           # 만들다 죽은 큐: 계획 표식과 청크 하나가 없다
    (q.dir / "pending" / "c000004.json").unlink()
    q2 = WorkQueue.create(tmp_path, tasks, 2)
    assert q2.counts() == {"pending": 4, "claimed": 1, "done": 0}      # 임대 중인 c000000은 다시 만들지 않는다
    l0.done()
    got = []
    while (lease := q2.claim("w+h+1")) is not None:
        got += lease.tasks
        lease.done()
    assert got == tasks[2:]


@pytest.mark.integration
def test_reap_dead_owner_and_stale_lease(tmp_path):
    q = WorkQueue.create(tmp_path, tasks_of(4, arms=("greedy",)), 1)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    l_dead = q.claim(worker_token("w0").rsplit("+", 1)[0] + f"+{dead.pid}")
    l_stale = q.claim(worker_token("w1"))
    l_live = q.claim(worker_token("w2"))
    old = time.time() - 1000
    os.utime(l_stale.path, (old, old))
    assert not token_alive(l_dead.worker) and token_alive(l_live.worker) and token_alive("w+otherhost+1")
    back = sorted(q.reap(stale_s=120))
    assert back == sorted([l_dead.name, l_stale.name]) and q.counts() == {"pending": 3, "claimed": 1, "done": 0}
    with pytest.raises(LeaseLost):
        l_stale.heartbeat()
    l_live.done()


@pytest.mark.integration
def test_heartbeat_renews_and_detects_loss(tmp_path):
    q = WorkQueue.create(tmp_path, tasks_of(2, arms=("greedy",)), 1)
    lease = q.claim(worker_token("w0"))
    old = time.time() - 500
    os.utime(lease.path, (old, old))
    with Heartbeat(lease, every=0.05) as hb:
        time.sleep(0.3)
        assert time.time() - lease.path.stat().st_mtime < 5
        os.rename(lease.path, q.dir / "pending" / lease.name)        # 관리 루프가 회수했다
        time.sleep(0.3)
    assert hb.lost.is_set()


@pytest.mark.integration
def test_add_child_chunk(tmp_path):
    q = WorkQueue.create(tmp_path, tasks_of(1, arms=("greedy",)), 1)
    name = q.add([{"arm": "greedy", "seed": "KID0", "asc": 10}])
    assert name.startswith("x") and q.counts()["pending"] == 2
    assert not list((q.dir / "pending").glob(".*"))                # 임시 파일이 남지 않는다


@pytest.mark.integration
def test_concurrent_claim_processes_never_share_a_chunk(tmp_path):
    n = 120
    WorkQueue.create(tmp_path, tasks_of(n, arms=("greedy",)), 1)
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from sts2eval.queue import WorkQueue\n"
            "q = WorkQueue(sys.argv[2]); got = []\n"
            "while (l := q.claim(sys.argv[3] + '+h+1')) is not None:\n    got.append(l.name); l.done()\n"
            "print(' '.join(got))")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(PY), str(tmp_path), f"w{k}"], stdout=subprocess.PIPE, text=True)
          for k in range(4)]
    names = [x for p in ps for x in p.communicate(timeout=120)[0].split()]
    assert all(p.returncode == 0 for p in ps)
    assert len(names) == n and len(set(names)) == n          # 모든 청크를 정확히 한 번
    assert WorkQueue(tmp_path).counts() == {"pending": 0, "claimed": 0, "done": n}


# ---------------------------------------------------------------- G2-c: 재개·탄력성

@pytest.mark.integration
def test_g2c_yield_then_resume_with_more_workers(tmp_path):
    tasks = tasks_of(40)
    base = baseline(tmp_path, tasks, 6)
    out = tmp_path / "run"
    q = WorkQueue.create(out, tasks, 6)
    with ShardSink(out, IDENT, shard="w000") as s0:          # 워커 1개가 17런 쓰고 양보(TERM): 임대를 반납한다
        st = cli.work_loop(q, s0, fake_runner(s0, kill_after=17), "w000+h+1", threading.Event(), idle_s=0.01)
    assert st == {"done": 2, "released": 1, "lost": 0} and q.counts()["claimed"] == 0
    assert len(read_runs(out)[0]) == 17
    # 워커 3개로 재개(샤드 수가 달라도 된다)
    sinks = [ShardSink(out, IDENT, shard=f"w{k:03d}") for k in range(3)]
    stop = threading.Event()
    ths = [threading.Thread(target=cli.work_loop, args=(q, s, fake_runner(s, delay=0.001), f"w{k:03d}+h+{k}", stop),
                            kwargs={"idle_s": 0.01}) for k, s in enumerate(sinks)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(60)
    for s in sinks:
        s.close()
    recs, dups = read_runs(out)
    assert dups == 0 and q.finished()
    assert {key_id(r["key"]): strip(r) for r in recs} == base       # 키 집합 동일, 결정적 기록 비트 동일


@pytest.mark.integration
def test_g2c_sigkill_torn_tail_reap_and_resume(tmp_path):
    tasks = tasks_of(30)
    base = baseline(tmp_path, tasks, 4)
    out = tmp_path / "run"
    q = WorkQueue.create(out, tasks, 4)
    ShardSink(out, IDENT, shard="w000").close()             # 매니페스트를 먼저 만든다(발사기 역할)
    code = ("import sys, threading; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])\n"
            "from test_sts2eval_queue_cli import IDENT, fake_runner\n"
            "from sts2eval.__main__ import work_loop\nfrom sts2eval.queue import WorkQueue, worker_token\n"
            "from sts2eval.sink import ShardSink\n"
            "s = ShardSink(sys.argv[3], IDENT, shard='w000', fsync_s=0.0)\n"
            "work_loop(WorkQueue(sys.argv[3]), s, fake_runner(s, delay=0.05), worker_token('w000'), threading.Event(), renew_s=0.2)\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(PY), str(Path(__file__).parent), str(out)])
    shard = out / "runs" / "w000.jsonl"
    t_end = time.time() + 90
    while time.time() < t_end and (not shard.exists() or shard.read_bytes().count(b"\n") < 9):
        time.sleep(0.05)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    with open(shard, "ab") as f:                             # 쓰다 만 줄(잘린 끝줄)
        f.write(b'{"schema":"sts2eval.run/1","key":{"arm":"gre')
    before = len(read_runs(out)[0])                          # 다른 워커의 잘린 끝줄은 읽기에서 건너뛴다
    assert 9 <= before < len(tasks)
    assert q.counts()["claimed"] == 1
    assert len(q.reap(stale_s=120)) == 1                     # 주인 PID가 죽었으므로 즉시 회수
    # 같은 샤드 이름으로 재합류(잘린 줄 복구) + 새 워커 1개
    s0 = ShardSink(out, IDENT, shard="w000")
    assert s0.repaired > 0 and s0.resumed == before
    s1 = ShardSink(out, IDENT, shard="w001")
    stop = threading.Event()
    ths = [threading.Thread(target=cli.work_loop, args=(q, s, fake_runner(s), f"w00{k}+h+{k}", stop), kwargs={"idle_s": 0.01})
           for k, s in enumerate((s0, s1))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(60)
    s0.close()
    s1.close()
    recs, dups = read_runs(out)
    assert dups == 0 and q.finished()
    assert {key_id(r["key"]): strip(r) for r in recs} == base


@pytest.mark.integration
def test_sync_done_prevents_duplicate_after_reclaim(tmp_path):
    tasks = tasks_of(4, arms=("greedy",))
    q = WorkQueue.create(tmp_path, tasks, 4)
    ShardSink(tmp_path, IDENT, shard="w000").close()
    a = ShardSink(tmp_path, IDENT, shard="w000")
    b = ShardSink(tmp_path, IDENT, shard="w001")              # b는 a가 쓰기 전에 열렸다
    lease = q.claim("w000+h+1")
    fake_runner(a, kill_after=2)(lease.tasks, threading.Event())
    lease.release()                                          # a가 2런 쓰고 반납
    assert sync_done(b) == 2
    cli.work_loop(q, b, fake_runner(b), "w001+h+2", threading.Event(), idle_s=0.01)
    a.close()
    b.close()
    recs, dups = read_runs(tmp_path)
    assert dups == 0 and len(recs) == 4


@pytest.mark.integration
def test_work_loop_stops_claiming_on_stop_file(tmp_path):
    q = WorkQueue.create(tmp_path, tasks_of(4, arms=("greedy",)), 1)
    (tmp_path / "STOP").touch()
    with ShardSink(tmp_path, IDENT, shard="w000") as s:
        st = cli.work_loop(q, s, fake_runner(s), "w000+h+1", threading.Event(), tmp_path / "STOP")
    assert st == {"done": 0, "released": 0, "lost": 0} and q.counts()["pending"] == 4


# ---------------------------------------------------------------- 명세

CARD_EVENT = """
name      = "card_event_5k"
backend   = "rust-envd"
seeds     = { prefix = "CARD5K", count = 5000 }
weights   = "state"
precision = "bf16_trunk"
profile   = "gpu-shared"
device    = "cuda:3"
envs      = 512
hooks     = ["diagnostics", "card_stats", "event_stats"]
report    = ["card_stats_kor", "event_stats_kor"]
"""


@pytest.mark.integration
def test_spec_design_example_parses(tmp_path):
    p = tmp_path / "card_event_5k.toml"
    p.write_text(CARD_EVENT, encoding="utf-8")
    s = load_spec(p)
    assert (s.name, s.backend, s.precision, s.profile, s.device, s.envs, s.weights) == \
        ("card_event_5k", "rust-envd", "bf16_trunk", "gpu-shared", "cuda:3", 512, "state")
    assert len(s.seeds) == 5000 and s.seeds[0] == "CARD5K0000" and s.seeds[-1] == "CARD5K4999"
    assert s.arms == ("greedy",) and s.chunk == 8 and s.nice == 10 and s.source == str(p)
    assert s.hooks == ("diagnostics", "card_stats", "event_stats")
    # 왕복: as_dict → parse_spec이 같은 명세(워커가 run.json에서 복원하는 경로)
    assert cli._spec_of(json.loads(json.dumps({"spec": s.as_dict()}))).fingerprint() == s.fingerprint()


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


@pytest.mark.integration
def test_spec_bad_toml(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("name = ", encoding="utf-8")
    with pytest.raises(SpecError, match="TOML"):
        load_spec(p)


@pytest.mark.unit
def test_spec_tasks_seed_major_and_seed_formats():
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": {"prefix": "W", "count": 3, "start": 9998}, "weights": "ema",
                    "arms": ["greedy", "merged"], "ascension": 10})
    assert s.seeds == ("W09998", "W09999", "W10000")     # 집합 전체가 같은 자릿수
    assert [(t["seed"], t["arm"]) for t in s.tasks()][:3] == [("W09998", "greedy"), ("W09998", "merged"), ("W09999", "greedy")]
    assert parse_spec({"name": "x", "backend": "rust-eval", "seeds": ["A"], "weights": "ema", "arms": ["greedy", "ad"],
                       "rust": {"arm_args": {"ad": ["--mode", "mcts"]}}}).chunk == 50


def _contract(tmp_path):
    torch = pytest.importorskip("torch")
    from sts2env.protocol import format_for
    from sts2eval.contract import EvalContract
    from sts2rl.config import TrainConfig
    from sts2rl.model import ModelConfig
    cfg = TrainConfig()
    cfg.character = "IRONCLAD"
    cd = cfg.to_dict()
    cd["model"] = dataclasses.asdict(ModelConfig(d=32, layers=1, heads=2))
    blob = {"version": 1000, "obs_format": format_for("IRONCLAD"), "catalog_version": "v0.114.0", "config": cd}
    return EvalContract.from_checkpoint(blob), blob, torch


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


# ---------------------------------------------------------------- 카나리아·인계철선

def run_rec(seed: str, win: bool, floor: int, steps: int = 100, arm: str = "greedy", actions=(1, 2, 3)) -> dict:
    key = {"arm": arm, "seed": seed, "asc": 10, "character": "FOOL", "parent": None, "tag": None, "kind": "run"}
    return make_record(key, {"win": win, "floor": floor, "act": 2, "stuck": False, "err": None, "steps": steps, "secs": 1.0,
                             "hp_delta": 0.0}, list(actions), prov={}, hooks={}, keep_actions=True)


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


def recs_with(wins: int, n: int, arm="greedy") -> list[dict]:
    return [run_rec(f"T{i:04d}", i < wins, 10, arm=arm) for i in range(n)]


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


@pytest.mark.integration
def test_resolve_expect_spec_then_sidecar(tmp_path):
    ck = tmp_path / "c.pt"
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema"})
    assert cli.resolve_expect(s, str(ck))[0] is None
    (tmp_path / "c.pt.val1000.json").write_text(json.dumps({"win_rate": 0.41}))
    assert cli.resolve_expect(s, str(ck)) == (0.41, str(tmp_path / "c.pt.val1000.json"))
    s2 = dataclasses.replace(s, tripwire={"expect": 0.5})
    assert cli.resolve_expect(s2, str(ck)) == (0.5, "spec")


class _Contract:
    def as_dict(self):
        return {"fake": True}

    def collate_kwargs(self):
        return {"attend": True, "dedup": "off", "xmem": False}


@pytest.mark.integration
def test_supervise_tripwire_aborts_with_exit_4(tmp_path):
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": [f"T{i:04d}" for i in range(100)], "weights": "ema"})
    q = WorkQueue.create(tmp_path, s.tasks(), 8)
    with ShardSink(tmp_path, IDENT, shard="w000") as sink:
        for r in recs_with(13, 30):
            sink.write(r)
    code = cli.supervise(tmp_path, s, q, 0, {"expect": 0.83}, _Contract())
    assert code == cli.EXIT_TRIP
    ab = json.loads((tmp_path / "ABORTED.json").read_text())
    assert ab["reason"] == "tripwire" and ab["tripwire"]["n"] == 30 and ab["collate"]["attend"] is True
    assert (tmp_path / "STOP").exists()


@pytest.mark.integration
def test_supervise_finished_queue_writes_summary(tmp_path):
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": ["T0000", "T0001"], "weights": "ema"})
    q = WorkQueue.create(tmp_path, s.tasks(), 8)
    with ShardSink(tmp_path, IDENT, shard="w000") as sink:
        for r in recs_with(1, 2):
            sink.write(r)
    while (lease := q.claim("w+h+1")) is not None:
        lease.done()
    assert cli.supervise(tmp_path, s, q, 4, {"expect": None}, _Contract()) == 0
    sm = json.loads((tmp_path / "summary.json").read_text())
    assert sm["arms"]["greedy"]["n"] == 2 and sm["dups"] == 0


@pytest.mark.integration
def test_prepare_refuses_different_conditions(tmp_path):
    from sts2eval.sink import ResumeMismatch
    c0, _, _ = _contract(tmp_path)
    ck = tmp_path / "c.pt"
    ck.write_bytes(b"x")
    s = parse_spec({"name": "x", "backend": "csharp", "seeds": ["A"], "weights": "ema"})
    run = cli._prepare(s, str(ck), tmp_path / "o", c0, (None, "-"))
    assert cli._prepare(s, str(ck), tmp_path / "o", c0, (None, "-"))["spec_fp"] == run["spec_fp"]
    with pytest.raises(ResumeMismatch, match="spec_fp"):
        cli._prepare(dataclasses.replace(s, seeds=("A", "B")), str(ck), tmp_path / "o", c0, (None, "-"))
    c1 = c0.with_override(reason="부정 대조", route_summary=not c0.route_summary)
    with pytest.raises(ResumeMismatch, match="contract_fp"):
        cli._prepare(s, str(ck), tmp_path / "o", c1, (None, "-"))


# ---------------------------------------------------------------- 훅 해석

class Probe:
    name = "probe"


@pytest.mark.integration
def test_resolve_hooks_module_class():
    assert isinstance(cli.resolve_hooks(["test_sts2eval_queue_cli:Probe"])[0], Probe)


@pytest.mark.integration
def test_resolve_builtin_hooks_from_2h_table():
    from sts2eval.hooks import HOOKS
    hooks = cli.resolve_hooks(["card_stats", "route"])
    assert [type(h) for h in hooks] == [HOOKS["card_stats"], HOOKS["route"]]
    with pytest.raises(SpecError, match="모르는 내장 훅"):
        cli.resolve_hooks(["diagnostics_typo"])


# ---------------------------------------------------------------- CLI 스모크

def write_run_dir(d: Path, arm: str, wins: list[bool], *, extra_arm: str | None = None) -> None:
    with ShardSink(d, {**IDENT, "arm": arm}, shard="w000") as sink:
        for i, w in enumerate(wins):
            sink.write(run_rec(f"P{i:04d}", w, 20 + i, arm=arm, actions=(1, 2, 3) if w else (1, 4)))
            if extra_arm:
                sink.write(run_rec(f"P{i:04d}", not w, 20 + i, arm=extra_arm))


@pytest.mark.integration
def test_cli_status(tmp_path, capsys):
    tasks = tasks_of(6)
    baseline(tmp_path, tasks, 4)
    out = tmp_path / "base"
    assert cli.main(["status", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "기록 12 (중복 0)" in txt and "완료 3" in txt and "greedy:" in txt
    assert cli.main(["status", str(out), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["queue"]["done"] == 3 and st["records"] == 12 and set(st["arms"]) == {"greedy", "merged"}
    assert cli.main(["status", str(tmp_path / "empty")]) == 0      # 큐가 없는 디렉터리도 보고한다
    assert json.loads(json.dumps(cli.status(tmp_path / "empty")))["queue"] is None


@pytest.mark.integration
def test_cli_diff(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    wa = [True] * 30 + [False] * 10
    wb = [True] * 20 + [False] * 20
    write_run_dir(a, "greedy", wa)
    write_run_dir(b, "search", wb, extra_arm="greedy2")
    assert cli.main(["diff", str(a), str(b)]) == cli.EXIT_USAGE              # b에 arm이 둘: 골라야 한다
    capsys.readouterr()
    assert cli.main(["diff", str(a), str(b), "--arm-b", "search", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["n_pairs"] == 40 and r["table"] == {"both": 20, "a_only": 10, "b_only": 0, "neither": 10}
    assert r["mcnemar_p"] < 0.01 and abs(r["delta"] - 0.25) < 1e-12 and r["identity_mismatch"] == ["arm"]
    assert cli.main(["diff", str(a), str(b), "--arm-b", "search"]) == 0
    txt = capsys.readouterr().out
    assert "McNemar" in txt and "+25.00%p" in txt and "주의: 실행 조건이 다르다" in txt
    # 같은 디렉터리 안의 두 arm 짝비교
    assert cli.main(["diff", str(b), str(b), "--arm-a", "search", "--arm-b", "greedy2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["table"]["both"] == 0


@pytest.mark.integration
def test_cli_doctor(capsys):
    pytest.importorskip("torch")
    assert cli.main(["doctor"]) == 0
    txt = capsys.readouterr().out
    assert "sts2env doctor" in txt and "sts2eval.pod" in txt and "cgroup" in txt


@pytest.mark.integration
def test_cli_dry_run_with_synthetic_checkpoint(tmp_path, capsys):
    c0, blob, torch = _contract(tmp_path)
    from sts2rl.model import ModelConfig, PolicyValueNet
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"]))
    from sts2rl.catalog import Catalog
    ck = tmp_path / "c.pt"
    torch.save({**blob, "vocab_n": Catalog().vocab_size, "state": net.state_dict(), "content_names": list(net.content_names)}, ck)
    spec = tmp_path / "s.toml"
    spec.write_text('name = "smoke"\nbackend = "csharp"\nseeds = { prefix = "VAL", count = 20 }\nweights = "state"\n'
                    'arms = ["greedy", "merged"]\nchunk = 6\n[limits]\nreason = "스모크"\nrun_steps = 4000\n'
                    '[tripwire]\nexpect = 0.4\n', encoding="utf-8")
    assert cli.main(["run", str(spec), "--ckpt", str(ck), "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert (d["tasks"], d["chunks"], d["workers"]) == (40, 7, 1) and d["limits"]["run_steps"] == 4000
    assert d["contract"]["overrides"][0][0] == "limits" and d["tripwire"] == {"expect": 0.4, "source": "spec"}
    assert not (tmp_path / "o").exists()                    # 미리보기는 아무것도 만들지 않는다
    assert cli.main(["run", str(spec), "--out", str(tmp_path / "o"), "--dry-run"]) == cli.EXIT_USAGE    # 체크포인트 없음


def _dummy(tmp_path: Path, tag: str, *, session: bool) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", tag], start_new_session=session)


@pytest.mark.integration
def test_cli_stop_terminates_verified_session_only(tmp_path, capsys):
    out = tmp_path / "o"
    (out / "workers").mkdir(parents=True)
    leader = _dummy(tmp_path, "sts2eval-launcher", session=True)
    worker = _dummy(tmp_path, "sts2eval-worker", session=True)
    stranger = _dummy(tmp_path, "someone-else", session=True)
    try:
        time.sleep(0.3)
        (out / "run.pid").write_text(str(leader.pid))
        (out / "workers" / "w000.pid").write_text(str(worker.pid))
        assert cli.main(["stop", str(out)]) == 0
        txt = capsys.readouterr().out
        assert leader.wait(10) is not None and worker.wait(10) is not None
        assert "PGID" in txt and "워커 w000" in txt
        # 낡은 PID 파일(sts2eval이 아닌 프로세스)은 거부한다
        (out / "run.pid").write_text(str(stranger.pid))
        assert cli.main(["stop", str(out)]) == 0
        assert "거부" in capsys.readouterr().out and stranger.poll() is None
        # 자기 자신·조상은 거부한다
        assert cli.check_target(os.getpid(), group=False) is not None
        assert cli.check_target(os.getppid(), group=False) is not None
    finally:
        for p in (leader, worker, stranger):
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.integration
def test_cli_stop_reads_pod_pid_files_and_refuses_reused_pid(tmp_path, capsys):
    """CLI가 쓰는 PID 파일은 pod 형식(PID + 시작 시각). 시작 시각이 다르면(PID 재사용) 신호를 보내지 않는다."""
    from sts2eval import pod
    out = tmp_path / "o"
    (out / "workers").mkdir(parents=True)
    w = _dummy(tmp_path, "sts2eval-worker", session=False)
    try:
        time.sleep(0.3)
        pf = out / "workers" / "w000.pid"
        pod.write_pid_file(pf, w.pid)
        assert cli._pidof(pf) == w.pid and pod.read_pid_file(pf)[1] is not None
        pf.write_text(f"{w.pid}\n{pod.read_pid_file(pf)[1] + 1}\n")         # 다른 프로세스가 물려받은 PID 흉내
        assert "이미 없다" in cli.terminate(pf) and not pf.exists()    # 기록된 프로세스는 끝났다: 신호 없이 낡은 PID 파일만 정리
        time.sleep(0.2)
        assert w.poll() is None                                          # PID를 물려받은 프로세스는 건드리지 않는다
        pod.write_pid_file(pf, w.pid)
        assert "TERM으로 종료(PID" in cli.terminate(pf) and w.wait(10) is not None and not pf.exists()
    finally:
        if w.poll() is None:
            w.kill()
            w.wait()


@pytest.mark.integration
def test_cli_yield_terms_k_workers(tmp_path, capsys):
    out = tmp_path / "o"
    (out / "workers").mkdir(parents=True)
    ws = [_dummy(tmp_path, f"sts2eval-worker-{k}", session=False) for k in range(3)]
    try:
        time.sleep(0.3)
        for k, p in enumerate(ws):
            (out / "workers" / f"w{k:03d}.pid").write_text(str(p.pid))
        assert cli.main(["yield", str(out), "--workers", "2"]) == 0
        assert ws[2].wait(10) is not None and ws[1].wait(10) is not None and ws[0].poll() is None
        assert set(cli.live_workers(out)) == {"w000"}         # 끝난 워커의 PID 파일은 정리된다
    finally:
        for p in ws:
            if p.poll() is None:
                p.kill()
                p.wait()


# ---------------------------------------------------------------- Wave 2 접합(통합 브랜치)

@pytest.mark.integration
def test_package_import_is_lazy_and_cli_pins_threads_before_numpy():
    """`import sts2eval`은 torch·numpy를 불러오지 않는다(2E 보고 이슈 #2). `python -m sts2eval`은 그 전에 스레드를 1로 고정한다."""
    env = {k: v for k, v in os.environ.items() if k not in cli.THREAD_ENV + ("RAYON_NUM_THREADS",)}
    env["PYTHONPATH"] = str(PY)
    code = ("import sys, sts2eval; assert 'torch' not in sys.modules and 'numpy' not in sys.modules, sorted(sys.modules)\n"
            "assert sts2eval.PodGuard.__module__ == 'sts2eval.pod' and 'torch' not in sys.modules\n"
            "import sts2eval.__main__; assert 'torch' not in sys.modules\nprint('ok')")
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip() == "ok"
    probe = ("import runpy, sys, os\nsys.argv = ['sts2eval', '--help']\n"
             "try:\n    runpy.run_module('sts2eval', run_name='__main__')\nexcept SystemExit:\n    pass\n"
             "print([os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TORCH_NUM_THREADS', 'RAYON_NUM_THREADS')])")
    out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "['1', '1', '1', '1']"


@pytest.mark.integration
def test_package_exports_wave2_symbols():
    import sts2eval
    for name in ("PodGuard", "ResourcePlan", "JobBoard", "WorkQueue", "ExperimentSpec", "RustEvalDriver", "HOOKS", "AGGREGATORS",
                 "KorNames", "lint_markdown", "Report", "md_table", "PolicyRunner", "ShardSink"):
        assert getattr(sts2eval, name) is not None and name in sts2eval.__all__
    with pytest.raises(AttributeError):
        sts2eval.no_such_symbol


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


@pytest.mark.integration
def test_rust_eval_unit_runs_chunks_through_driver(tmp_path, monkeypatch):
    """backend = "rust-eval": 청크의 arm별 미기록 시드만 run_eval 한 번에 넘기고, 결과를 샤드에 중복 없이 쓴다."""
    from sts2eval import driver_rust
    from sts2eval.policy import load_policy

    c0, blob, torch = _contract(tmp_path)
    from sts2rl.catalog import Catalog
    from sts2rl.model import ModelConfig, PolicyValueNet
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"]))
    ck = tmp_path / "c.pt"
    torch.save({**blob, "vocab_n": Catalog().vocab_size, "state": net.state_dict(), "content_names": list(net.content_names)}, ck)
    binary = tmp_path / "run_eval"
    binary.write_text("""#!/usr/bin/env python3
import json, sys
from pathlib import Path
a = sys.argv
seeds = json.loads(Path(a[a.index('--seeds') + 1]).read_text())
start, count = int(a[a.index('--start') + 1]), int(a[a.index('--count') + 1])
mode = a[a.index('--mode') + 1]
Path(a[a.index('--out') + 1]).write_text(''.join(json.dumps(dict(seed=s, win=int(mode == 'mcts'), stuck=0, floor=9, act=0))
                                              + chr(10) for s in seeds[start:start + count]))
""")
    binary.chmod(0o755)
    calls = []

    class FakeServer:
        def __init__(self, *a, **k):
            calls.append(("server", k["device"], k["precision"]))

        def __enter__(self):
            return lambda: calls.append(("restart",))

        def __exit__(self, *exc):
            calls.append(("server_stop",))

    monkeypatch.setattr(driver_rust.RustEvalDriver, "inference_server", lambda self, *a, **k: FakeServer(*a, **k))
    spec = parse_spec({"name": "r", "backend": "rust-eval", "seeds": ["A", "B", "C"], "weights": "state", "arms": ["greedy", "ad"],
                       "rust": {"binary": str(binary), "arm_args": {"ad": ["--mode", "mcts"]}}})
    out = tmp_path / "o"
    u = cli.Unit(spec, str(ck), out, "w000")
    try:
        assert u.contract.fingerprint() == spec.apply(load_policy(ck, weights="state").contract).fingerprint()
        u.run_chunk(spec.tasks()[:4], threading.Event())         # A·B 두 시드 × 두 arm
        u.run_chunk(spec.tasks(), threading.Event())             # 재임대: 이미 기록된 A·B는 건너뛴다
    finally:
        u.close()
    recs, dups = read_runs(out)
    assert dups == 0 and sorted((r["key"]["arm"], r["key"]["seed"]) for r in recs) == [
        ("ad", "A"), ("ad", "B"), ("ad", "C"), ("greedy", "A"), ("greedy", "B"), ("greedy", "C")]
    assert all(r["result"]["win"] == (r["key"]["arm"] == "ad") for r in recs)
    assert {r["prov"]["backend"] for r in recs} == {"rust-eval"} and {r["key"]["character"] for r in recs} == {u.contract.character}
    raws = sorted(p.name for p in (out / "rust_raw" / "w000").glob("*.jsonl"))
    assert raws == ["ad_A_2.jsonl", "ad_C_1.jsonl", "greedy_A_2.jsonl", "greedy_C_1.jsonl"]     # arm별 한 번씩, 남은 시드만
    assert calls == [("server", "cpu", "fp32_strict"), ("server_stop",)]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["identity"]["engine"]["backend"] == "rust-eval" and manifest["identity"]["rust"]["arm_args"]["ad"] == ["--mode", "mcts"]


@pytest.mark.integration
def test_cli_lint_md(tmp_path, capsys):
    good, bad = tmp_path / "good.md", tmp_path / "bad.md"
    good.write_text("# 제목\n\n- **풀**의 승률 40.9%\n", encoding="utf-8")
    bad.write_text("# 제목\n\n수식 $x^2$ 와 범위 1~2\n", encoding="utf-8")
    assert cli.main(["lint-md", str(good)]) == 0
    assert cli.main(["lint-md", str(good), str(bad)]) == cli.EXIT_ERR
    txt = capsys.readouterr().out
    assert "bad.md:" in txt and "latex" in txt and "good.md:" not in txt


@pytest.mark.integration
def test_cli_report_from_run_dir(tmp_path, capsys):
    from sts2eval.report import KorNames
    try:
        KorNames()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    d = tmp_path / "run"
    with ShardSink(d, IDENT, shard="w000") as sink:
        for i, (win, counts) in enumerate(((True, {"HOBBLING_SHOT": [1, 0, 0, 1, 0, 0]}), (False, {"HOBBLING_SHOT": [1, 0, 0, 0, 0, 0]}))):
            r = run_rec(f"R{i}", win, 10)
            r["hooks"] = {"card_stats": counts}
            sink.write(r)
    assert cli.main(["report", str(d), "--agg", "card_stats"]) == 0
    rdir = d / "report" / "greedy"
    md = (rdir / "card_stats.md").read_text(encoding="utf-8")
    assert "**발목 사격** (`HOBBLING_SHOT`)" in md and (rdir / "card_stats.csv").is_file()
    assert json.loads((rdir / "card_stats.summary.json").read_text())["runs"] == 2
    assert cli.main(["report", str(d)]) == cli.EXIT_USAGE                      # 집계기 없음(run.json도 없다)
    assert cli.main(["report", str(d), "--agg", "nope"]) == cli.EXIT_USAGE


@pytest.mark.integration
def test_cli_serve_dispatches_after_pinning(monkeypatch):
    import sts2eval.policy_batch as pb
    seen = {}
    monkeypatch.setattr(pb, "serve", lambda argv: seen.update(argv=argv, omp=os.environ.get("OMP_NUM_THREADS")))
    monkeypatch.setattr(cli, "set_nice", lambda *a, **k: seen.update(nice=a))
    assert cli.main(["serve", "--ckpt", "x.pt", "--socket", "/tmp/s.sock"]) == 0
    assert seen == {"argv": ["--ckpt", "x.pt", "--socket", "/tmp/s.sock"], "omp": "1", "nice": (10,)}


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


@pytest.mark.integration
def test_work_loop_does_not_claim_under_pressure(tmp_path):
    q = WorkQueue.create(tmp_path, tasks_of(2, arms=("greedy",)), 2)
    stop = threading.Event()
    n = [0]

    def gate():
        n[0] += 1
        if n[0] >= 3:
            stop.set()
        return ["mem"]

    with ShardSink(tmp_path, IDENT, shard="w000") as sink:
        st = cli.work_loop(q, sink, fake_runner(sink), "w000+h+1", stop, idle_s=0.0, gate=gate)
    assert st == {"done": 0, "released": 0, "lost": 0} and q.counts()["pending"] == 1
