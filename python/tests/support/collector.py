"""hard_case 공용 테스트 도구."""
from __future__ import annotations
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))        # spawn 워커가 scout 모듈을 이름으로 가져온다
from sts2env.protocol import DecisionKind, Zone  # noqa: E402
from sts2rl import actor as A  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2rl import train_stats as TS  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig  # noqa: E402
from tests.support.frames import DEFEND, STRIKE, card, make_obs  # noqa: E402


HELLO = {"engine_commit": "e" * 40, "adapter_source_sha256": "a" * 64}
META = H.run_meta(HELLO, game_mode="standard", character="FOOL", route_summary=True)


def header(**kw) -> dict:
    return {"type": "header", "version": 1, **META, "cut_flags": {"loop_cut": True, "stall_turns": 8}, **kw}


def entry(seed="HC0000001", act=0, floor=9, actions=(0, 1, 0), death=15) -> dict:
    return {"seed": seed, "actions": list(actions), "floor": floor, "act": act, "death_floor": death}


# ---------------------------------------------------------------- 수집 프로세스 배선

def _frame(decision, *, floor, act=0, extra=None, in_combat=False, done=False, victory=False):
    o = make_obs([card(STRIKE, Zone.DECK), card(DEFEND, Zone.DECK)],
                 [(15, None, None, 0, None), (15, None, None, 1, None)], decision=decision, in_combat=in_combat,
                 n_enemies=1 if in_combat else 0)
    h = o.header.copy()
    h[4], h[5], h[6], h[7], h[8], h[9] = done, victory, act, floor, 50, 70
    if done:
        h[3] = 0
    o.header, o.extra = h, extra
    return o


class _RunEnv:
    """런 하나 = 지도(스냅숏) → 전투 → 지도(스냅숏) → 패배. `runs`번 끝나면 멈춘다. hc_ok: None이면 hard_case 표지를 보내지 않는다."""

    def __init__(self, stop, runs: int, hc_ok=True, hc_mismatch: bool = False):
        self.stop, self.runs, self.hc_ok, self.hc_mismatch = stop, runs, hc_ok, hc_mismatch
        self.resets, self.stage, self.waiting = [], {}, {}
        self.by_seed = {"HC0000001": (0, 9), "HC0000002": (1, 22)}

    @property
    def pending(self):
        return set(self.waiting)

    def send(self, i, req):
        if len(self.resets) == self.runs:
            self.stop.set()
            return
        self.resets.append(req)
        self.stage[i] = 0
        extra = {"snapshot": "{}"}
        act, floor = 0, 10
        if "replay" in req:
            if self.hc_ok is not None:
                extra["hard_case"] = {"ok": self.hc_ok, **({} if self.hc_ok else {"reason": "not_map_choice"})}
            if self.hc_ok and req["seed"] in self.by_seed:
                act, floor = self.by_seed[req["seed"]]
                if self.hc_mismatch:
                    floor += 1
        self.waiting[i] = _frame(DecisionKind.MAP, act=act, floor=floor, extra=extra)

    def send_step(self, i, a):
        self.stage[i] += 1
        k = self.stage[i]
        self.waiting[i] = (_frame(DecisionKind.COMBAT, floor=11, in_combat=True,
                                  extra={"combat": {"room": "Monster", "encounter": "X", "act": 0}}) if k == 1 else
                           _frame(DecisionKind.MAP, floor=11, extra={"snapshot": "{}"}) if k == 2 else
                           _frame(DecisionKind.GAME_OVER, floor=12, done=True))

    def recv_ready(self, timeout=None):
        out, self.waiting = sorted(self.waiting.items()), {}
        return out

    def close(self):
        pass


class _Queue:
    def __init__(self):
        self.items = []

    def put(self, item, timeout=None):
        self.items.append(item)


def _run_actor(tmp_path, monkeypatch, frac: float, *, runs=16, hc_ok=True, hc_mismatch: bool = False):
    cfg = TrainConfig(run_dir=str(tmp_path), character="FOOL", envs_per_actor=1, run_fraction=1.0, env_backend="rust",
                      route_summary=True, solver_share=0.0, probe_prob=1.0, run_segment_steps=2, survival_coef=0.1,
                      hard_case_frac=frac, hard_case_bank="bank.jsonl" if frac else "",
                      model=ModelConfig(d=32, layers=1, heads=2, survival_head=True))
    if frac:
        H.write_bank(tmp_path / "bank.jsonl", header(), [entry("HC0000001", act=0), entry("HC0000002", act=1, floor=22)])
    monkeypatch.setattr(H, "engine_hello", lambda rust_bin="": HELLO)
    monkeypatch.setattr(A, "load_weights", lambda *a, **k: (1, -1.0, 0.0))
    added, probed = [], []

    class Pools(A.SnapshotPools):
        def add(self, *a, **k):
            added.append(a)
            return super().add(*a, **k)

        def add_probe(self, *a, **k):
            probed.append(a)
            return super().add_probe(*a, **k)

    monkeypatch.setattr(A, "SnapshotPools", Pools)
    stop = threading.Event()
    env, q = _RunEnv(stop, runs, hc_ok, hc_mismatch=hc_mismatch), _Queue()
    torch.manual_seed(0)
    A._actor_loop(0, cfg, str(tmp_path / "w.pt"), q, stop, env)
    assert all(it[0] == "traj" for it in q.items)
    items = [it[2] for it in q.items]
    return SimpleNamespace(cfg=cfg, reqs=env.resets, items=items, ended=[t for t in items if not t.get("segment")],
                           segments=[t for t in items if t.get("segment")], added=added, probed=probed)


# ---------------------------------------------------------------- 학습 기록

def _record(cfg, ended):
    runs = [t for t in ended if t["mode"] == A.MODE_RUN and not t.get("start_act")]       # train.py와 같은 나눔
    mids = [t for t in ended if t["mode"] == A.MODE_RUN and t.get("start_act")]
    B = SimpleNamespace(intake={}, remote_used=0, n_macro_pending=0, n_group_pending=0, group_c=0.0)
    empty = np.zeros(0, bool)
    zeros = dict.fromkeys(("now", "total_steps", "sps", "dropped", "stale", "long_kept", "n_deferred", "N", "phi_steps", "wp_steps",
                           "wp_rounds", "progress", "t_collect", "t_learn", "t_prep", "t_ppo", "sync_seconds", "publish_seconds",
                           "epochs_done"), 0)
    rec, _ = TS.build_record(
        cfg, **zeros, version=1, ended=ended, B=B, grp_acc={}, combat=[], win_rate=0.5, boss=[], fights={}, runs=runs, mids=mids,
        fresh=empty, macro=empty, forced=empty, card_acc={"cards": [], "ancient": []}, run_items=[], lag_split={}, rank_lag={},
        shaping=lambda: 0.0, phi_buf=[], wp_coef=lambda: 0.0, wp_loss=None, wp_buf=[], label_stats=None, phi_stats={},
        distill_stats={}, ppg_stats={}, cur={}, macro_eff=None, mdiag=None, health=None, fight_end=None, luck=[0, 0, 0, 0, 0],
        trajs=[], bridge=None, timing={}, prep_pipe=None, t_prep_wait=None, stats={})
    return rec
