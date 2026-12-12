"""async_prep 공용 테스트 도구."""
from __future__ import annotations

import pickle
import queue
from functools import lru_cache
import re
import time
from collections import deque
from pathlib import Path

import numpy as np


from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV, DecisionKind  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from sts2rl.model import CO_POT_SLOTS  # noqa: E402

MACRO_KINDS = (DecisionKind.CARD_REWARD, DecisionKind.MAP, DecisionKind.EVENT, DecisionKind.REST_SITE, DecisionKind.SHOP)


# ---------------------------------------------------------------- 合成轨迹

def _ragged(rng, decision: np.ndarray, in_combat: np.ndarray, floor: np.ndarray, mode: int) -> Ragged:
    n = len(decision)
    nt = rng.integers(1, 4, n); nc = rng.integers(1, 5, n)
    h = np.zeros((n, HEADER_INTS), np.int32)
    h[:, 0] = 29; h[:, 1] = decision; h[:, 2] = nt; h[:, 3] = nc; h[:, 7] = floor; h[:, 11] = in_combat
    T_, M_ = int(nt.sum()), int(nc.sum())
    return Ragged(h, rng.integers(0, 50, (T_, TOK_INTS)).astype(np.int32), rng.normal(size=(T_, TOK_FEATS)).astype(np.float32),
                  rng.normal(size=(T_, TOK_PRIV)).astype(np.float32), np.concatenate([[0], np.cumsum(nt)]),
                  rng.integers(0, 50, (M_, CAND_INTS)).astype(np.int32), rng.normal(size=(M_, CAND_FEATS)).astype(np.float32),
                  np.concatenate([[0], np.cumsum(nc)]), np.full(n, mode, np.int64))


def _common(rng, item: dict, n: int, version: int, fh_dims: int) -> dict:
    item.update({
        "len": n, "vers": (version - rng.integers(0, 6, n)).astype(np.int64),
        "actions": rng.integers(0, 1, n).astype(np.int64), "logp": rng.normal(-1.0, 0.3, n).astype(np.float32),
        "values": rng.normal(0, 0.5, n).astype(np.float32), "rewards": rng.normal(0, 0.1, n).astype(np.float32),
        "forced": rng.random(n) < 0.05, "anc": rng.random(n) < 0.02,
        "nv": np.where(rng.random(n) < 0.5, rng.normal(0, 0.5, n), np.nan).astype(np.float32),
        "aux_m": rng.random(n) < 0.5, "aux_win": rng.random(n).astype(np.float32), "aux_hp": rng.normal(size=n).astype(np.float32),
        "fh_m": rng.random(n) < 0.5, "fh_y": rng.normal(size=(n, fh_dims)).astype(np.float32),
        "co_m": rng.random(n) < 0.3, "co_hp": rng.random(n).astype(np.float32),
        "co_vid": rng.integers(0, 9, (n, CO_POT_SLOTS)).astype(np.int64), "co_y": rng.integers(-1, 2, (n, CO_POT_SLOTS)).astype(np.float32),
        "v_send": np.int64(version - rng.integers(0, 2)), "t_send": 0.0,
    })
    if rng.random() < 0.6:          # 部分轨迹带行为概率（改选纳入行为分布）
        item["logp_mu"] = (item["logp"] - rng.random(n).astype(np.float32) * 0.1).astype(np.float32)
    if rng.random() < 0.2:
        item["det"] = rng.random(n) < 0.1
    if rng.random() < 0.3:
        item["wp"] = [(rng.integers(0, 9, 4).tolist(), [0.1, 0.2], float(rng.random()), float(rng.random())) for _ in range(rng.integers(1, 4))]
    if rng.random() < 0.3:
        item["phi_label"] = {"act": int(rng.integers(0, 3)), "y": float(rng.random())}
    return item


def make_items(seed: int = 0, version: int = 10, n_groups: int = 200, n_combat: int = 400, fh_dims: int = 5) -> list[tuple]:
    """一串 (kind, rank, item)：整局（同种子两局一组、每局 1–3 段，段内有战斗与局外步）与战斗练习交错。每次调用生成全新对象（组批会改它们）。"""
    # 준비 과정이 배열을 직접 바꾼다. 자주 쓰이는 입력만 바이트로 보관하고 매번 독립된 배열을 돌려준다.
    return pickle.loads(_serialized_items(seed, version, n_groups, n_combat, fh_dims))


@lru_cache(maxsize=2)
def _serialized_items(seed, version, n_groups, n_combat, fh_dims):
    return pickle.dumps(_make_items(seed, version, n_groups, n_combat, fh_dims), protocol=5)


def _make_items(seed, version, n_groups, n_combat, fh_dims):
    rng = np.random.default_rng(seed)
    out = []
    gid = 0
    for g in range(n_groups):
        for member in range(2):
            gid += 1
            n_seg = int(rng.integers(1, 4))
            for s in range(n_seg):
                n_f = int(rng.integers(1, 3))       # 这一段里的战斗场数
                dec, inc, fl = [], [], []
                floor = 1 + s * 3
                for _ in range(n_f):
                    k = int(rng.integers(3, 8))
                    dec += [DecisionKind.COMBAT] * k; inc += [1] * k; fl += [floor] * k
                    m = int(rng.integers(1, 4))
                    dec += [int(rng.choice(MACRO_KINDS)) for _ in range(m - 1)] + [DecisionKind.MAP]; inc += [0] * m; fl += [floor] * m
                    floor += 1
                dec, inc, fl = np.array(dec, np.int32), np.array(inc, np.int32), np.array(fl, np.int32)
                n = len(dec)
                item = {"mode": T.MODE_RUN, "gid": gid, "grp": (f"seed{g}", 2), "segment": s < n_seg - 1,
                        "ragged": _ragged(rng, dec, inc, fl, T.MODE_RUN), "macro": inc == 0,
                        "sig": np.where(inc == 0, rng.integers(0, 4, n), 0).astype(np.int64), "boot": float(rng.normal(0, 0.3)) if s < n_seg - 1 else 0.0,
                        "win": bool(rng.random() < 0.3), "floor": int(floor), "start_act": 0, "choices": {}}
                _common(rng, item, n, version, fh_dims)
                rank = int(rng.choice([0, 1, T.REMOTE_RANK0]))
                out.append(("traj", rank, item))
            if rng.random() < 0.5:      # 战斗练习插在中间
                for _ in range(2):
                    n = int(rng.integers(4, 32))
                    dec = np.full(n, DecisionKind.COMBAT, np.int32)
                    item = {"mode": T.MODE_COMBAT, "slot": rng.choice([None, "boss", "act1"]), "act": int(rng.integers(0, 3)), "room": "Monster",
                            "ragged": _ragged(rng, dec, np.ones(n, np.int32), np.ones(n, np.int32), T.MODE_COMBAT), "macro": np.zeros(n, bool),
                            "win": bool(rng.random() < 0.6), "hp_delta": float(rng.normal(-0.1, 0.05))}
                    _common(rng, item, n, version, fh_dims)
                    out.append(("traj", int(rng.integers(0, 3)), item))
    for _ in range(n_combat):
        n = int(rng.integers(4, 30))
        dec = np.full(n, DecisionKind.COMBAT, np.int32)
        item = {"mode": T.MODE_COMBAT, "slot": None, "ragged": _ragged(rng, dec, np.ones(n, np.int32), np.ones(n, np.int32), T.MODE_COMBAT),
                "macro": np.zeros(n, bool), "win": bool(rng.random() < 0.6), "hp_delta": float(rng.normal(-0.1, 0.05))}
        _common(rng, item, n, version, fh_dims)
        out.append(("traj", 0, item))
    return out


class ListSource:
    """采集队列的替身：按顺序给出预先生成的轨迹，取完后像真队列一样等到超时抛 queue.Empty。"""

    def __init__(self, items):
        self.q = deque(items)

    def get(self, timeout: float):
        if self.q:
            return self.q.popleft()
        time.sleep(min(timeout, 0.05))
        raise queue.Empty()


def make_cfg(**kw) -> TrainConfig:
    cfg = TrainConfig()
    cfg.batch_steps = 900
    cfg.max_policy_lag = 3
    cfg.macro_cross_segment = True
    cfg.run_group = 2
    cfg.group_ttl = 1e9
    cfg.macro_defer_ttl = 1e9
    cfg.explore_offpolicy = True
    cfg.combat_fight_boot = True
    cfg.combat_fight_boot_map = True
    cfg.combat_fight_center = True
    cfg.luck_cv_apply = False
    cfg.long_keep_steps = 20
    cfg.model.combat_aux = True
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


PREP_KW = dict(dd="off", run_dir=None, want_wp=True, want_fh=True, want_co=True)


# ---------------------------------------------------------------- 逐位比较

WALL_CLOCK = re.compile(r"^rank_lag\[\d+\]\[2\]$")     # 各采集进程的排队秒数合计（time.time() − t_send），随墙钟变


def same(a, b, path="") -> None:
    if WALL_CLOCK.match(path):
        assert isinstance(a, float) and isinstance(b, float), path
        return
    if isinstance(a, Ragged):
        assert isinstance(b, Ragged), path
        for k in ("header", "tok_ints", "tok_feats", "tok_priv", "tok_off", "cand_ints", "cand_feats", "cand_off", "mode"):
            same(getattr(a, k), getattr(b, k), f"{path}.{k}")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a_, b_ = np.asarray(a), np.asarray(b)
        assert a_.dtype == b_.dtype and a_.shape == b_.shape, f"{path}: {a_.dtype}{a_.shape} vs {b_.dtype}{b_.shape}"
        assert np.array_equal(a_, b_, equal_nan=a_.dtype.kind == "f"), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {sorted(map(str, a))} vs {sorted(map(str, b))}"
        for k in a:
            same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{path}: len {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), path
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


def same_batch(a: T.PreparedBatch, b: T.PreparedBatch) -> None:
    for k in T.PreparedBatch.__dataclass_fields__:
        if k in ("t_collect", "t_prep"):
            continue
        same(getattr(a, k), getattr(b, k), k)


def run_sync(cfg, items, version: int, n_batches: int, **kw):
    st, src = T.PrepState(), ListSource(items)
    out = [T.collect_and_prep(st, src, version + i, cfg, **{**PREP_KW, **kw}) for i in range(n_batches)]
    return out, st

SHM_DIR = Path("/dev/shm")


def shm_blocks(tag: str) -> list[str]:
    return sorted(p.name for p in SHM_DIR.glob(f"{tag}_*")) if SHM_DIR.exists() else []


def same_proc_batch(s: T.PreparedBatch, p: T.PreparedBatch) -> None:
    """同步的批 s 与组批进程送回的批 p：主线程读的全部东西逐位相同。"""
    for k in T.PreparedBatch.__dataclass_fields__:
        if k in ("t_collect", "t_prep", "trajs", "ended", "run_items", "intake", "remote_used"):
            continue
        same(getattr(s, k), getattr(p, k), k)
    assert s.intake is None and s.remote_used is None
    same([T.slim_summary(t) for t in s.ended], p.ended, "ended")
    same([T.slim_summary(t) for t in s.run_items], p.run_items, "run_items")
    assert isinstance(p.trajs, T.TrajSummaries) and len(p.trajs) == len(s.trajs)
    same([T.slim_traj(t) for t in s.trajs], list(p.trajs), "trajs")
    runs = [t for t in s.ended if t["mode"] == T.MODE_RUN and not t.get("start_act")]
    same(T.intake_stats(s.run_items, runs), p.intake, "intake")
    assert p.remote_used == int(sum(int(t["fresh"].sum()) for t in s.trajs if t.get("remote")))
    # 主线程照原样从瘦身摘要读的统计（lag 用 vers[-1]、phi_new 用 phi_label["act"]、run_segments 用 segment）
    assert [t["vers"][-1] for t in s.ended] == [t["vers"][-1] for t in p.ended]
    assert [bool(t.get("phi_label")) and t["phi_label"]["act"] for t in s.ended] == [bool(t.get("phi_label")) and t["phi_label"]["act"] for t in p.ended]
    assert sum(1 for t in s.run_items if t.get("segment")) == sum(1 for t in p.run_items if t.get("segment"))


def _log_lines(run_dir: Path) -> list[dict]:
    import json
    p = run_dir / "log.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _refs(x, out: list) -> list:
    """清单里全部 _ShmRef（按出现次数，重复的也算）。"""
    if isinstance(x, T._ShmRef):
        out.append(x)
    elif isinstance(x, Ragged):
        for v in x.__dict__.values():
            _refs(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            _refs(v, out)
    elif isinstance(x, tuple) and type(x) is tuple:
        for v in x:
            _refs(v, out)
    return out
