"""sts2eval_queue_cli 공용 테스트 도구."""
from __future__ import annotations

import dataclasses
import hashlib
import time

import pytest
from sts2eval.sink import ShardSink, make_record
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


# ---------------------------------------------------------------- 카나리아·인계철선

def run_rec(seed: str, win: bool, floor: int, steps: int = 100, arm: str = "greedy", actions=(1, 2, 3)) -> dict:
    key = {"arm": arm, "seed": seed, "asc": 10, "character": "FOOL", "parent": None, "tag": None, "kind": "run"}
    return make_record(key, {"win": win, "floor": floor, "act": 2, "stuck": False, "err": None, "steps": steps, "secs": 1.0,
                             "hp_delta": 0.0}, list(actions), prov={}, hooks={}, keep_actions=True)


def recs_with(wins: int, n: int, arm="greedy") -> list[dict]:
    return [run_rec(f"T{i:04d}", i < wins, 10, arm=arm) for i in range(n)]
