"""收集 + 组批与 PPO 重叠（TrainConfig.async_prep，train.collect_and_prep / PrepPipeline）的测试。

  python -m pytest -q python/tests/test_async_prep.py

合成轨迹（不需要引擎、不需要显卡）覆盖：
  - 同步与后台线程组出的 PreparedBatch 逐位相同（含跨批状态：跨段局外、同种子成组、group_c）
  - 1 深流水线确实重叠（组批 0.15 秒、PPO 0.2 秒，3 批约 0.75 秒而不是约 1.05 秒）
  - 组批线程的异常原样交给主线程，停止时不卡住
  - 组批进程（async_prep_proc，PrepProcessPipeline）：与同步逐位相同、结果队列字节数与还原时间、/dev/shm 不泄漏、出错与停下、
    真引擎 CPU 冒烟与 SIGTERM（需要引擎与 dotnet，没有就跳过）
另有可选的对照测试：
  STS2_BASELINE_TRAIN=train.py   改动之前的 train.py（把原来内联的收集 + 组批代码段抠出来执行，与 collect_and_prep 逐位对照）
"""
from __future__ import annotations

import os
import queue
import re
import sys
import textwrap
import time
from collections import deque
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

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


def run_async(cfg, items, version: int, n_batches: int, **kw):
    st, src = T.PrepState(), ListSource(items)
    pipe = T.PrepPipeline(lambda v, stop: T.collect_and_prep(st, src, v, cfg, stop=stop, **{**PREP_KW, **kw}))
    out = []
    try:
        pipe.submit(version)
        for i in range(n_batches):
            b = pipe.result()
            if i + 1 < n_batches:
                pipe.submit(version + i + 1)       # 与 train.main 一样：PPO 开始时提交下一批（按 version + 1）
            out.append(b)
    finally:
        assert pipe.close(timeout=5)
    return out, st


# ---------------------------------------------------------------- 测试

def _select_reference(r: Ragged, idx: np.ndarray) -> Ragged:
    """改动之前的 Ragged.select（2026-12-03 前）：每个数组各自重算一遍行下标（记录 3 次、候选 2 次）。"""
    def take(arr, off):
        lens = off[idx + 1] - off[idx]
        starts = np.repeat(off[idx], lens)
        within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        return arr[starts + within], np.concatenate([[0], np.cumsum(lens)])
    ti, to = take(r.tok_ints, r.tok_off); tf, _ = take(r.tok_feats, r.tok_off); tp, _ = take(r.tok_priv, r.tok_off)
    ci, co = take(r.cand_ints, r.cand_off); cf, _ = take(r.cand_feats, r.cand_off)
    return Ragged(r.header[idx], ti, tf, tp, to, ci, cf, co, r.modes()[idx])


@pytest.mark.unit
def test_ragged_select_shared_rows_identical():
    """Ragged.select 的记录、候选行下标各算一次后与原来逐数组重算逐位相同（数值、dtype、形状），含乱序、重复、空选、零记录 / 零候选的步。"""
    rng = np.random.default_rng(5)
    n = 300
    r = _ragged(rng, rng.integers(0, 6, n), rng.integers(0, 2, n), rng.integers(0, 50, n), 1)
    # 造几步没有记录、没有候选（偏移相等）
    nt = np.diff(r.tok_off); nc = np.diff(r.cand_off)
    for i in (0, 7, 299):
        nt[i] = 0
    for i in (3, 7, 150):
        nc[i] = 0
    r = Ragged(r.header, r.tok_ints[:nt.sum()], r.tok_feats[:nt.sum()], r.tok_priv[:nt.sum()], np.concatenate([[0], np.cumsum(nt)]),
               r.cand_ints[:nc.sum()], r.cand_feats[:nc.sum()], np.concatenate([[0], np.cumsum(nc)]), r.mode)
    for idx in (rng.permutation(n), rng.integers(0, n, 517), np.array([7, 7, 0, 299, 3]), np.zeros(0, np.int64), np.arange(n)[::-3]):
        a, b = r.select(idx), _select_reference(r, idx)
        for f in ("header", "tok_ints", "tok_feats", "tok_priv", "tok_off", "cand_ints", "cand_feats", "cand_off", "mode"):
            x, y = getattr(a, f), getattr(b, f)
            assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y), f


@pytest.mark.unit
def test_config_default_off():
    assert TrainConfig().async_prep is False
    assert TrainConfig.from_args([]).async_prep is False
    assert TrainConfig.from_args(["--async-prep", "true"]).async_prep is True
    assert TrainConfig.from_args(["--async-prep", "false"]).async_prep is False     # type=bool 会把 "false" 当成真


@pytest.mark.integration
def test_synthetic_batches_exercise_paths():
    """确认合成数据真的走到了跨段局外、成组放行、过旧丢弃、战斗收尾去均值、运气统计、各类标签。"""
    cfg = make_cfg()
    bs, st = run_sync(cfg, make_items(), 10, 3)
    tot = lambda f: sum(f(b) for b in bs)
    assert tot(lambda b: b.n_deferred) > 0
    assert tot(lambda b: b.grp_acc.get("groups", 0)) > 0 and tot(lambda b: b.grp_acc.get("peer_steps", 0)) > 0
    assert tot(lambda b: b.stale) > 0 and tot(lambda b: b.long_kept) > 0
    assert any(b.fight_end for b in bs) and any(b.luck[0] for b in bs)
    assert all(b.N > 0 and len(b.data) == len(b.adv) for b in bs)
    assert tot(lambda b: len(b.new_wp)) > 0 and tot(lambda b: len(b.phi_fresh)) > 0
    assert {"aux_m", "fh_m", "fh_y", "co_m", "co_vid"} <= set(bs[0].per_step)
    assert st.group_c > 0 and bs[-1].group_c == st.group_c
    assert any(b.n_macro_pending for b in bs) or any(b.n_group_pending for b in bs)
    assert any(b.macro_eff for b in bs) and all(np.isfinite(b.adv_n).all() for b in bs)


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, {"combat_value_frac": 1.0, "luck_cv_apply": True, "run_group": 1},
                                {"macro_seg_adv": True}, {"combat_fight_center": False, "explore_offpolicy": False}])
def test_sync_vs_async_identical(kw):
    cfg = make_cfg(**kw)
    a, st_a = run_sync(cfg, make_items(seed=1), 10, 4)
    b, st_b = run_async(cfg, make_items(seed=1), 10, 4)
    assert len(a) == len(b) == 4
    for x, y in zip(a, b):
        same_batch(x, y)
    assert st_a.group_c == st_b.group_c and len(st_a.macro_pending) == len(st_b.macro_pending)
    assert len(st_a.group_pending) == len(st_b.group_pending)
    assert [x.version_ref for x in b] == [10, 11, 12, 13]


@pytest.mark.integration
def test_version_ref_controls_freshness():
    """async_prep 时第 k+1 批按 version + 1 判过旧：同一批轨迹按大一版判，入训步不会更多、落后版本数整体 +1。"""
    cfg = make_cfg(macro_cross_segment=False, run_group=1, long_keep_steps=None)
    a, _ = run_sync(cfg, make_items(seed=2), 10, 1)
    b, _ = run_sync(cfg, make_items(seed=2), 11, 1)
    assert b[0].stale > a[0].stale
    la = [t["lag"] for t in a[0].run_items]; lb = [t["lag"] for t in b[0].run_items]
    k = min(len(la), len(lb))
    assert all(np.array_equal(x + 1, y) for x, y in zip(la[:k], lb[:k]))


@pytest.mark.integration
@pytest.mark.perf
def test_overlap_timing():
    """组批 0.15 秒、PPO 0.2 秒：同步 3 批约 1.05 秒，1 深流水线约 0.75 秒（之后两批取结果几乎不等）。"""
    prep_s, ppo_s, n = 0.15, 0.2, 3

    def fake_prep(v, stop=None):
        time.sleep(prep_s)
        return v

    t0 = time.time()
    for v in range(n):
        assert fake_prep(v) == v
        time.sleep(ppo_s)
    t_sync = time.time() - t0

    pipe = T.PrepPipeline(fake_prep)
    waits = []
    t0 = time.time()
    try:
        version = 0
        pipe.submit(version)
        for i in range(n):
            tw = time.time(); v = pipe.result(); waits.append(time.time() - tw)
            assert v == version
            if i + 1 < n:
                pipe.submit(version + 1)
            time.sleep(ppo_s)       # PPO
            version += 1
        t_async = time.time() - t0
    finally:
        assert pipe.close(timeout=5)
    print(f"sync {t_sync:.3f}s, async {t_async:.3f}s, waits {[round(w, 3) for w in waits]}")
    assert t_sync >= 1.0
    assert t_async < 0.9, t_async
    assert abs(t_async - (prep_s + n * ppo_s)) < 0.12, t_async
    assert waits[0] >= prep_s - 0.01 and max(waits[1:]) < 0.03, waits


@pytest.mark.integration
@pytest.mark.perf
def test_exception_propagates():
    calls = []

    def fn(v, stop):
        calls.append(v)
        if v == 1:
            raise ValueError("boom at 1")
        return v

    pipe = T.PrepPipeline(fn)
    pipe.submit(0); assert pipe.result() == 0
    pipe.submit(1)
    with pytest.raises(ValueError, match="boom at 1"):
        pipe.result()
    t0 = time.time()
    assert pipe.close(timeout=5) and time.time() - t0 < 1.0
    with pytest.raises(RuntimeError):     # 线程已退出，不再接受新批
        pipe.submit(2)


@pytest.mark.integration
def test_actor_error_item_propagates():
    """采集进程报错（kind == "error"）在组批线程里抛 RuntimeError，主线程照样拿到。"""
    cfg = make_cfg()
    st, src = T.PrepState(), ListSource([("error", 3, "Traceback: engine died")])
    pipe = T.PrepPipeline(lambda v, stop: T.collect_and_prep(st, src, v, cfg, stop=stop, **PREP_KW))
    pipe.submit(0)
    with pytest.raises(RuntimeError, match="采集进程 3 出错"):
        pipe.result()
    assert pipe.close(timeout=5)


@pytest.mark.integration
@pytest.mark.perf
def test_shutdown_while_waiting_for_trajectories():
    """组批线程卡在等轨迹（队列空、600 秒超时）时 close() 也能在 1 秒内停下，不会让 latest.pt 存不下来。"""
    cfg = make_cfg()
    st, src = T.PrepState(), ListSource([])
    pipe = T.PrepPipeline(lambda v, stop: T.collect_and_prep(st, src, v, cfg, stop=stop, **PREP_KW))
    pipe.submit(0)
    time.sleep(0.3)
    assert pipe.thread.is_alive()
    t0 = time.time()
    assert pipe.close(timeout=5)
    assert time.time() - t0 < 1.5


@pytest.mark.integration
@pytest.mark.perf
def test_main_thread_interrupt_shutdown():
    """主线程在 PPO 中被打断（SIGTERM → SystemExit、KeyboardInterrupt）时组批线程正在等轨迹：finally 里 close() 不卡住。"""
    cfg = make_cfg()
    st, src = T.PrepState(), ListSource([])
    pipe = T.PrepPipeline(lambda v, stop: T.collect_and_prep(st, src, v, cfg, stop=stop, **PREP_KW))
    t0 = time.time()
    with pytest.raises(KeyboardInterrupt):
        try:
            pipe.submit(0)
            time.sleep(0.3)         # “PPO”
            raise KeyboardInterrupt
        finally:
            assert pipe.close(timeout=5)
    assert time.time() - t0 < 2.0 and not pipe.thread.is_alive()


@pytest.mark.integration
def test_one_deep_guard():
    pipe = T.PrepPipeline(lambda v, stop: v)
    try:
        pipe.submit(0)
        with pytest.raises(RuntimeError):
            pipe.submit(1)
        assert pipe.result() == 0
        with pytest.raises(RuntimeError):
            pipe.result()
    finally:
        assert pipe.close(timeout=5)


# ---------------------------------------------------------------- 与改动之前内联代码的对照（可选）

BASELINE = os.environ.get("STS2_BASELINE_TRAIN", "")


def _baseline_block(src: str) -> str:
    """从改动之前的 train.py 抠出原来内联在主循环里的收集 + 组批代码（收集到“PPO 更新”之前、逐步 PPO 输入、解释方差）。"""
    a = src.index("            trajs, ended, run_items, n_steps, dropped, stale, n_deferred = [], [], [], 0, 0, 0, 0")
    b = src.index("            # ---- PPO 更新")
    c = src.index("            anc = np.concatenate(")
    d = src.index("            co_acc = torch.zeros(4, device=device)")
    e = src.index("            vals_all = np.concatenate(")
    f = src.index("            if value_probe:")
    return "\n".join(textwrap.dedent(src[i:j]) for i, j in ((a, b), (c, d), (e, f)))


@pytest.mark.integration
@pytest.mark.skipif(not (BASELINE and Path(BASELINE).exists()), reason="没给 STS2_BASELINE_TRAIN")
def test_matches_baseline_inline_code():
    code = compile(_baseline_block(Path(BASELINE).read_text(encoding="utf-8")), "baseline_block", "exec")
    cfg = make_cfg()
    new, st = run_sync(cfg, make_items(seed=3), 10, 3)
    src = ListSource(make_items(seed=3))
    ns = dict(vars(T))
    ns.update(cfg=cfg, macro_pending={}, group_pending={}, group_c=0.0, got_any=False, recent=deque(maxlen=400),
              wp_buf=[], wp_pos=0, wp_net=object(), phi_buf=deque(maxlen=cfg.phi_buffer), feeder=src, out_q=None, dd="off",
              run_dir=Path("/nonexistent_sts2_dump_dir"), fh_opt=object(), co=object())
    my_wp, my_pos, my_phi, my_recent = [], 0, deque(maxlen=cfg.phi_buffer), deque(maxlen=400)
    for i, B in enumerate(new):
        ns["version"] = 10 + i
        exec(code, ns)
        for k in ("trajs", "ended", "run_items", "dropped", "stale", "n_deferred", "long_kept", "grp_acc", "lag_split", "rank_lag", "cur",
                  "phi_fresh", "luck", "fight_end", "data", "actions", "old_logp", "beh_logp", "adv", "ret", "macro", "fresh", "forced",
                  "legacy", "det", "use", "adv_n", "w_pi", "det_used", "N", "dec", "multi", "macro_eff", "per_step"):
            same(getattr(B, k), ns[k], k)
        same(B.health_ev, ns["health"]["ev"], "health_ev")
        assert B.group_c == ns["group_c"] and B.n_macro_pending == len(ns["macro_pending"]) and B.n_group_pending == len(ns["group_pending"])
        # 主线程追加共享缓冲的结果与原来收集时逐条追加的相同
        my_recent.extend(B.ended); my_phi.extend(B.phi_fresh)
        for r in B.new_wp:
            if len(my_wp) < cfg.wp_buffer:
                my_wp.append(r)
            else:
                my_wp[my_pos] = r; my_pos = (my_pos + 1) % cfg.wp_buffer
        same(list(my_phi), list(ns["phi_buf"]), "phi_buf"); same(my_wp, ns["wp_buf"], "wp_buf"); assert my_pos == ns["wp_pos"]
        same(list(my_recent), list(ns["recent"]), "recent")


# ================================================================ 组批进程（TrainConfig.async_prep_proc，train.PrepProcessPipeline）
# 组批在单独的进程里：大数组经 /dev/shm 共享内存零拷贝送回，结果队列上只有清单与瘦身后的统计。
#   - 与同步逐位相同（主线程读的全部字段：数组、统计快照、ended / run_items 的瘦身摘要、trajs 的逐步视图、局外入训统计、remote_used）
#   - 结果队列上的字节数小（26 万步的批 < 500 KB），主进程还原 < 50 毫秒
#   - /dev/shm 不留块：release() 之后、close()（含出错、强行结束、没取走的批）之后
#   - 真引擎 CPU 冒烟（5 版、退出码 0、latest.pt）与 SIGTERM 正常退出（可选：需要引擎与 dotnet）

import pickle  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402

SHM_DIR = Path("/dev/shm")


def shm_blocks(tag: str) -> list[str]:
    return sorted(p.name for p in SHM_DIR.glob(f"{tag}_*")) if SHM_DIR.exists() else []


def proc_pipe(cfg, items, **kw) -> T.PrepProcessPipeline:
    return T.PrepProcessPipeline(ListSource(items), cfg, **{**PREP_KW, **kw})


def run_proc(cfg, items, version: int, n_batches: int, prefetch_items: int = 0, **kw):
    pipe = proc_pipe(cfg, items, prefetch_items=prefetch_items, **kw)
    out, sizes = [], []
    try:
        pipe.submit(version)
        for i in range(n_batches):
            b = pipe.result(); sizes.append(pipe.last_payload_bytes)
            if i + 1 < n_batches:
                pipe.submit(version + i + 1)
            out.append(b)
    finally:
        assert pipe.close(timeout=10)
    return out, sizes, pipe.tag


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


@pytest.mark.unit
def test_config_proc_flag():
    assert TrainConfig().async_prep_proc is False
    assert TrainConfig.from_args([]).async_prep_proc is False
    assert TrainConfig.from_args(["--async-prep-proc", "true"]).async_prep_proc is True
    assert TrainConfig.from_args(["--async-prep-proc", "false"]).async_prep_proc is False
    c = TrainConfig.from_args(["--async-prep-proc", "true", "--async-prep", "false"])
    assert c.async_prep_proc is True and c.async_prep is False


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, {"combat_value_frac": 1.0, "luck_cv_apply": True, "run_group": 1},
                                {"macro_seg_adv": True}, {"combat_fight_center": False, "explore_offpolicy": False},
                                {"macro_cross_segment": False, "run_group": 1, "long_keep_steps": None}])
@pytest.mark.parametrize("prefetch", [0, 64])
def test_sync_vs_proc_identical(kw, prefetch):
    cfg = make_cfg(**kw)
    a, st_a = run_sync(cfg, make_items(seed=1), 10, 4)
    b, sizes, tag = run_proc(cfg, make_items(seed=1), 10, 4, prefetch_items=prefetch)
    try:
        assert len(a) == len(b) == 4
        for x, y in zip(a, b):
            same_proc_batch(x, y)
        assert [x.version_ref for x in b] == [10, 11, 12, 13]
        assert b[-1].group_c == st_a.group_c and b[-1].n_macro_pending == len(st_a.macro_pending)
        assert b[-1].n_group_pending == len(st_a.group_pending)
        assert all(x._shm is not None for x in b)
    finally:
        for x in b:
            x.release()
    assert shm_blocks(tag) == []


@pytest.mark.integration
def test_proc_sync_baseline_main_buffers():
    """主线程追加共享缓冲（recent、phi_buf、wp_buf）的结果：组批进程的批与同步的批相同（ended 按瘦身摘要比）。"""
    cfg = make_cfg()
    a, _ = run_sync(cfg, make_items(seed=4), 10, 3)
    b, _, tag = run_proc(cfg, make_items(seed=4), 10, 3)
    try:
        same([x for B in a for x in B.new_wp], [x for B in b for x in B.new_wp], "new_wp")
        same([x for B in a for x in B.phi_fresh], [x for B in b for x in B.phi_fresh], "phi_fresh")
        same([T.slim_summary(t) for B in a for t in B.ended], [t for B in b for t in B.ended], "recent")
    finally:
        for x in b:
            x.release()
    assert shm_blocks(tag) == []


# ---------------------------------------------------------------- 大批：结果队列字节数与还原时间

def make_big_items(total_steps: int, seed: int = 0, version: int = 10, seg=(128, 512), combat_share: float = 0.15,
                   combat_len=(8, 40), fh_dims: int = 5) -> list[tuple]:
    """约 total_steps 步：整局分段（seg 步一段，最后一段结束一局）与一部分战斗练习。用来量结果队列上的字节数。"""
    rng = np.random.default_rng(seed)
    out, n_tot, gid = [], 0, 0
    while n_tot < total_steps:
        if rng.random() < combat_share:
            n = int(rng.integers(*combat_len))
            item = {"mode": T.MODE_COMBAT, "slot": rng.choice([None, "boss", "act1"]), "act": int(rng.integers(0, 3)), "room": "Monster",
                    "ragged": _ragged(rng, np.full(n, DecisionKind.COMBAT, np.int32), np.ones(n, np.int32), np.ones(n, np.int32), T.MODE_COMBAT),
                    "macro": np.zeros(n, bool), "win": bool(rng.random() < 0.6), "hp_delta": float(rng.normal(-0.1, 0.05)),
                    "reward": float(rng.normal()), "stuck": False, "real": False, "probe": False, "choices": {}, "cards": {}, "ancient": {}}
            _common(rng, item, n, version, fh_dims)
            out.append(("traj", int(rng.integers(0, 3)), item)); n_tot += n
            continue
        gid += 1
        n_seg = int(rng.integers(1, 4))
        for s in range(n_seg):
            n = int(rng.integers(*seg))
            inc = (rng.random(n) < 0.8).astype(np.int32)
            dec = np.where(inc == 1, DecisionKind.COMBAT, DecisionKind.MAP).astype(np.int32)
            item = {"mode": T.MODE_RUN, "gid": gid, "segment": s < n_seg - 1, "ragged": _ragged(rng, dec, inc, np.full(n, 1 + s, np.int32), T.MODE_RUN),
                    "macro": inc == 0, "sig": np.zeros(n, np.int64), "boot": 0.0, "win": bool(rng.random() < 0.3), "floor": 3 + s * 10,
                    "final_act": s, "start_act": 0, "choices": {"MAP": int(rng.integers(1, 9))}, "cards": {}, "ancient": {},
                    "death": None, "bosses": [], "elite_fights": 1, "elite_pots": 0, "boss_pots": [], "reward": float(rng.normal()), "stuck": False}
            _common(rng, item, n, version, fh_dims)
            out.append(("traj", int(rng.choice([0, 1, T.REMOTE_RANK0])), item)); n_tot += n
    return out


def _big_batch(total_steps: int, **kw) -> T.PreparedBatch:
    cfg = make_cfg(batch_steps=total_steps, macro_cross_segment=False, run_group=1, max_policy_lag=10, long_keep_steps=None)
    st, src = T.PrepState(), ListSource(make_big_items(total_steps + total_steps // 4, **kw))
    return T.collect_and_prep(st, src, 10, cfg, **PREP_KW)


@pytest.mark.integration
@pytest.mark.perf
def test_ipc_payload_and_roundtrip_262k():
    """26 万步（Vast run7b 的批大小）：结果队列上的序列化字节数 < 500 KB（不是几百 MB），主进程按清单还原 < 50 毫秒，逐位相同。"""
    B = _big_batch(262_144)
    assert B.N >= 262_144 * 0.9
    naive = len(pickle.dumps(B, protocol=5))
    name = f"{T.SHM_PREFIX}_test_{os.getpid()}_big"
    t0 = time.perf_counter(); meta, h = T.pack_batch(B, name); t_pack = time.perf_counter() - t0
    h.close()
    raw = pickle.dumps(("ok", 0, meta), protocol=5)
    P = None
    try:
        t0 = time.perf_counter()
        P = T.unpack_batch(pickle.loads(raw)[2])
        t_unpack = time.perf_counter() - t0
        print(f"\n262k 步：整批直接序列化 {naive / 2**20:.1f} MB；结果队列 {len(raw) / 1024:.1f} KB；共享内存 {meta['size'] / 2**20:.1f} MB；"
              f"打包 {t_pack * 1000:.0f} ms；还原 {t_unpack * 1000:.2f} ms；trajs {len(B.trajs)} 局，ended {len(B.ended)} 局")
        assert len(raw) < 500 * 1024, len(raw)
        assert naive > 50 * len(raw)
        assert t_unpack < 0.05, t_unpack
        same_proc_batch(B, P)
        assert (SHM_DIR / name).exists()
    finally:
        if P is not None:
            P.release()
        T._shm_unlink_name(name)
    assert not (SHM_DIR / name).exists()


@pytest.mark.integration
@pytest.mark.perf
def test_ipc_payload_combat_heavy():
    """最坏情况（全是 8–40 步的战斗练习，每局都进 ended）：结果队列仍只有几 MB 量级，远小于整批（只报告，宽松上限）。"""
    B = _big_batch(131_072, combat_share=1.0)
    name = f"{T.SHM_PREFIX}_test_{os.getpid()}_combat"
    meta, h = T.pack_batch(B, name); h.close()
    raw = pickle.dumps(("ok", 0, meta), protocol=5)
    t0 = time.perf_counter(); P = T.unpack_batch(pickle.loads(raw)[2]); t_unpack = time.perf_counter() - t0
    try:
        naive = len(pickle.dumps(B, protocol=5))
        print(f"\n131k 步战斗练习 {len(B.ended)} 局：整批 {naive / 2**20:.1f} MB；结果队列 {len(raw) / 1024:.1f} KB（每局 {len(raw) / len(B.ended):.0f} B）；还原 {t_unpack * 1000:.1f} ms")
        assert len(raw) < naive / 20 and len(raw) / len(B.ended) < 400
        same_proc_batch(B, P)
    finally:
        P.release()
    assert not (SHM_DIR / name).exists()


@pytest.mark.integration
@pytest.mark.perf
def test_pipeline_payload_small():
    """经组批进程走一趟：结果队列上实际传的字节数小，取批（批已组好时）几乎不等。"""
    cfg = make_cfg(batch_steps=20_000, macro_cross_segment=False, run_group=1, max_policy_lag=10, long_keep_steps=None)
    pipe = T.PrepProcessPipeline(ListSource(make_big_items(60_000, seed=5)), cfg, **PREP_KW)
    try:
        pipe.submit(10)
        # 공유 메모리 생성 후에도 전송이 진행될 수 있다. 결과는 이 스레드만 꺼낸다.
        deadline = time.monotonic() + 30
        while pipe.inbox.empty():
            if time.monotonic() >= deadline:
                pytest.fail(f"준비 결과 대기 시간 초과 (exitcode={pipe.proc.exitcode})")
            time.sleep(0.05)
        t0 = time.perf_counter(); B = pipe.result(); dt = time.perf_counter() - t0
        print(f"\n2 万步经组批进程：结果队列 {pipe.last_payload_bytes / 1024:.1f} KB，取批 {dt * 1000:.1f} ms")
        assert pipe.last_payload_bytes < 200 * 1024 and dt < 0.1
        assert B.N >= 20_000 and len(B.data) == len(B.adv)
        B.release()
    finally:
        assert pipe.close(timeout=10)
    assert shm_blocks(pipe.tag) == []


# ---------------------------------------------------------------- 共享内存不泄漏、出错与停下

@pytest.mark.integration
def test_release_unlinks_and_views_stay_valid():
    """release() 之后 /dev/shm 里的块立即消失；主线程手里还拿着视图（局部变量）时照样能读（映射由视图持有，不会段错误）。"""
    cfg = make_cfg()
    b, _, tag = run_proc(cfg, make_items(seed=1), 10, 1)
    B = b[0]
    assert shm_blocks(tag) == [f"{tag}_0"]
    data, adv = B.data, B.adv           # 像 train.main 的局部变量一样拿着
    ref = float(np.abs(data.tok_feats).sum()), float(adv.sum())
    B.release(); B.release()
    assert shm_blocks(tag) == []
    assert (float(np.abs(data.tok_feats).sum()), float(adv.sum())) == ref
    del data, adv, b, B


@pytest.mark.integration
def test_minibatch_threads_on_shm_views():
    """train.minibatches 的组批线程（collate_workers=2）直接读共享内存上的视图，结果与同步的批相同；用完再 release。"""
    import torch
    cfg = make_cfg()
    a, _ = run_sync(cfg, make_items(seed=1), 10, 1)
    b, _, tag = run_proc(cfg, make_items(seed=1), 10, 1)
    perm = np.random.default_rng(0).permutation(a[0].use)
    got = []
    for B in (a[0], b[0]):
        out = []
        for idx, mb in T.minibatches(B.data, perm, 128, torch.device("cpu"), {}, B.per_step, workers=2):
            out.append((idx, {k: v.numpy().copy() for k, v in mb.items() if isinstance(v, torch.Tensor)}))
        got.append(out)
    b[0].release()
    assert shm_blocks(tag) == []
    assert len(got[0]) == len(got[1])
    for (i0, m0), (i1, m1) in zip(*got):
        assert np.array_equal(i0, i1) and set(m0) == set(m1)
        for k in m0:
            assert np.array_equal(m0[k], m1[k], equal_nan=True), k


@pytest.mark.integration
def test_close_unlinks_unconsumed_batch():
    """组好、还没取走的批（主进程退出时）：close() 删掉它的共享内存块。"""
    cfg = make_cfg()
    pipe = proc_pipe(cfg, make_items(seed=1))
    pipe.submit(10)
    deadline = time.time() + 30
    while not shm_blocks(pipe.tag) and time.time() < deadline:
        time.sleep(0.05)
    assert shm_blocks(pipe.tag)
    assert pipe.close(timeout=10)
    assert shm_blocks(pipe.tag) == [] and not pipe.proc.is_alive()


@pytest.mark.integration
def test_close_after_worker_killed():
    """组批进程被强行结束（kill -9）之后：close() 照样删掉它建的块，result() 报“意外退出”而不是一直等。"""
    cfg = make_cfg()
    pipe = proc_pipe(cfg, make_items(seed=1))
    pipe.submit(10)
    deadline = time.time() + 30
    while not shm_blocks(pipe.tag) and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    os.kill(pipe.proc.pid, signal.SIGKILL); pipe.proc.join(5)
    try:
        B = pipe.result()       # 结果可能已在管道里（那就照常拿到），也可能没有
        B.release()
    except RuntimeError as e:
        assert "意外退出" in str(e)
    pipe.close(timeout=5)
    assert shm_blocks(pipe.tag) == []


def fn_raise_at_1(st, src, v, cfg, stop=None, **kw):
    if v == 1:
        raise ValueError("boom at 1")
    return v


def fn_unpicklable_error(st, src, v, cfg, stop=None, **kw):
    class Local(Exception):
        pass
    raise Local("local exception type")


def fn_sleep(st, src, v, cfg, stop=None, **kw):
    time.sleep(0.15)
    return v


@pytest.mark.integration
@pytest.mark.perf
def test_proc_exception_propagates():
    pipe = T.PrepProcessPipeline(ListSource([]), make_cfg(), fn=fn_raise_at_1, **PREP_KW)
    pipe.submit(0); assert pipe.result() == 0
    pipe.submit(1)
    with pytest.raises(ValueError, match="boom at 1") as ei:
        pipe.result()
    assert any("组批进程里的调用栈" in n for n in getattr(ei.value, "__notes__", []))
    t0 = time.time()
    assert pipe.close(timeout=5) and time.time() - t0 < 2.0
    with pytest.raises(RuntimeError):
        pipe.submit(2)
    assert shm_blocks(pipe.tag) == []


@pytest.mark.integration
def test_proc_unpicklable_exception():
    pipe = T.PrepProcessPipeline(ListSource([]), make_cfg(), fn=fn_unpicklable_error, **PREP_KW)
    pipe.submit(0)
    with pytest.raises(RuntimeError, match="local exception type"):
        pipe.result()
    assert pipe.close(timeout=5)


@pytest.mark.integration
def test_proc_actor_error_item_propagates():
    """采集进程报错（kind == "error"）在组批进程里抛 RuntimeError，主线程照样拿到同类异常与原文。"""
    pipe = proc_pipe(make_cfg(), [("error", 3, "Traceback: engine died")])
    pipe.submit(0)
    with pytest.raises(RuntimeError, match="采集进程 3 出错"):
        pipe.result()
    assert pipe.close(timeout=5)
    assert shm_blocks(pipe.tag) == []


@pytest.mark.integration
@pytest.mark.perf
def test_proc_shutdown_while_waiting_for_trajectories():
    pipe = proc_pipe(make_cfg(), [])
    pipe.submit(0)
    assert pipe.ready.wait(60)
    time.sleep(0.5)
    assert pipe.proc.is_alive()
    t0 = time.time()
    assert pipe.close(timeout=5)
    assert time.time() - t0 < 2.0 and pipe.proc.exitcode == 0


@pytest.mark.integration
def test_proc_sigterm_to_worker_exits_cleanly():
    """整个进程组收到 SIGTERM 时组批进程也会收到：它只置停止信号、自己退出（退出码 0），主进程的 result() 报意外退出。"""
    pipe = proc_pipe(make_cfg(), [])
    pipe.submit(0)
    assert pipe.ready.wait(60)
    time.sleep(0.3)
    os.kill(pipe.proc.pid, signal.SIGTERM)
    pipe.proc.join(5)
    assert not pipe.proc.is_alive() and pipe.proc.exitcode == 0
    with pytest.raises(RuntimeError, match="意外退出"):
        pipe.result()
    pipe.close(timeout=5)


@pytest.mark.integration
@pytest.mark.perf
def test_proc_overlap_timing():
    """组批 0.15 秒、PPO 0.2 秒：进程版 1 深流水线 3 批约 0.75 秒，之后两批取结果几乎不等。"""
    pipe = T.PrepProcessPipeline(ListSource([]), make_cfg(), fn=fn_sleep, **PREP_KW)
    try:
        pipe.submit(-1); assert pipe.result() == -1     # 预热：进程启动、导入
        waits = []; version = 0
        t0 = time.time()
        pipe.submit(version)
        for i in range(3):
            tw = time.time(); v = pipe.result(); waits.append(time.time() - tw)
            assert v == version
            if i + 1 < 3:
                pipe.submit(version + 1)
            time.sleep(0.2)
            version += 1
        t_async = time.time() - t0
    finally:
        assert pipe.close(timeout=5)
    print(f"proc async {t_async:.3f}s, waits {[round(w, 3) for w in waits]}")
    assert abs(t_async - 0.75) < 0.15, t_async
    assert waits[0] >= 0.14 and max(waits[1:]) < 0.05, waits


@pytest.mark.integration
def test_proc_one_deep_guard():
    pipe = T.PrepProcessPipeline(ListSource([]), make_cfg(), fn=fn_sleep, **PREP_KW)
    try:
        pipe.submit(0)
        with pytest.raises(RuntimeError):
            pipe.submit(1)
        assert pipe.result() == 0
        with pytest.raises(RuntimeError):
            pipe.result()
    finally:
        assert pipe.close(timeout=5)


@pytest.mark.unit
def test_bridge_rejected():
    src = (ROOT / "python" / "sts2rl" / "train.py").read_text(encoding="utf-8")
    assert "async_prep_proc 不能与 bridge_port" in src


# ---------------------------------------------------------------- 真引擎 CPU 冒烟（可选）

ENGINE_DLL = ROOT / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"
DOTNET_HOME = Path(os.environ.get("STS2_DOTNET_HOME", Path.home() / ".dotnet9"))     # 放 dotnet 的目录（sts2env.env 认 ~/.dotnet/dotnet）
needs_engine = pytest.mark.skipif(not (ENGINE_DLL.exists() and (DOTNET_HOME / "dotnet").exists()), reason="没有引擎或 dotnet")


def _smoke_env(tmp_path: Path) -> dict:
    home = tmp_path / "home"; home.mkdir(exist_ok=True)
    if not (home / ".dotnet").exists():
        (home / ".dotnet").symlink_to(DOTNET_HOME)
    return dict(os.environ, HOME=str(home), PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")


SMOKE_ARGS = ["--actors", "2", "--envs-per-actor", "2", "--batch-steps", "384", "--minibatch", "128", "--epochs", "1",
              "--eval-runs", "0", "--collate-workers", "2", "--async-prep-proc", "true", "--save-every", "1000"]


def _log_lines(run_dir: Path) -> list[dict]:
    import json
    p = run_dir / "log.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _children(pid: int) -> list[int]:
    try:
        out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(pid)], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [int(x) for x in out.split()]


@pytest.mark.e2e
@needs_engine
def test_real_engine_smoke_proc(tmp_path):
    run_dir = tmp_path / "run"
    p = subprocess.Popen([sys.executable, "-m", "sts2rl.train", *SMOKE_ARGS, "--run-dir", str(run_dir), "--total-steps", str(384 * 5)],
                         cwd=ROOT / "python", env=_smoke_env(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = p.communicate(timeout=600)
    finally:
        if p.poll() is None:
            p.kill()
    tail = (out + err)[-4000:]
    assert p.returncode == 0, tail
    assert "async_prep_proc" in out, tail
    recs = _log_lines(run_dir)
    assert len(recs) >= 5, tail
    assert all("t_prep_wait" in r for r in recs) and all(r["episodes"] >= 0 for r in recs)
    assert recs[-1]["version"] >= 5 and (run_dir / "latest.pt").exists()
    print("\n" + "\n".join(f"v{r['version']}: t_collect={r['t_collect']} t_prep={r['t_prep']} t_prep_wait={r['t_prep_wait']} "
                           f"t_ppo={r['t_ppo']} sps={r['sps']} lag={r['lag']}" for r in recs))
    # 训练进程退出后不留共享内存块. 只看它自己的块(sts2prep_<pid>_*): 并行 xdist 의 다른 작업 프로세스 블록은 제외
    assert list(SHM_DIR.glob(f"{T.SHM_PREFIX}_{p.pid}_*")) == []


@pytest.mark.e2e
@needs_engine
def test_real_engine_sigterm_proc(tmp_path):
    """训练中途收到一次 SIGTERM：走 finally（组批进程停下、共享内存块删掉、存 latest.pt），退出码 0，不留子进程。"""
    run_dir = tmp_path / "run"
    p = subprocess.Popen([sys.executable, "-m", "sts2rl.train", *SMOKE_ARGS, "--run-dir", str(run_dir), "--total-steps", "100000000"],
                         cwd=ROOT / "python", env=_smoke_env(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 300
        while len(_log_lines(run_dir)) < 2 and time.time() < deadline and p.poll() is None:
            time.sleep(0.5)
        assert p.poll() is None and len(_log_lines(run_dir)) >= 2
        kids = _children(p.pid)
        assert kids
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=120)
    finally:
        if p.poll() is None:
            p.kill(); p.wait()
    assert p.returncode == 0, out[-4000:]
    assert (run_dir / "latest.pt").exists()
    assert list(SHM_DIR.glob(f"{T.SHM_PREFIX}_{p.pid}_*")) == []
    time.sleep(2)
    alive = [k for k in kids if Path(f"/proc/{k}").exists() and "zombie" not in Path(f"/proc/{k}/status").read_text()]
    assert alive == [], alive


# ---------------------------------------------------------------- 可信轨迹跳过 rep_actions（dedup_mode）与共享内存按对象去重

def tag_items(items, dm="all", skip=lambda it: False):
    """给采集端送出的轨迹标上采样时的去重模式（actor._DEDUP_MODE）；skip(item) 为真的不标（模拟旧采集端）。"""
    for _, _, it in items:
        if not skip(it):
            it["dedup_mode"] = dm
    return items


def _count_rep_actions(monkeypatch) -> list:
    calls = []
    orig = T.rep_actions
    monkeypatch.setattr("sts2rl.prep.rep_actions", lambda *a, **k: calls.append(len(a[1])) or orig(*a, **k))
    return calls


def _same_batch_but_tag(a: T.PreparedBatch, b: T.PreparedBatch) -> None:
    """两批除轨迹字典（trajs、ended、run_items）里的 dedup_mode 标注之外逐位相同。"""
    for k in T.PreparedBatch.__dataclass_fields__:
        if k in ("t_collect", "t_prep", "trajs", "ended", "run_items"):
            continue
        same(getattr(a, k), getattr(b, k), k)
    strip = lambda ts: [{k: v for k, v in t.items() if k != "dedup_mode"} for t in ts]
    for k in ("trajs", "ended", "run_items"):
        same(strip(getattr(a, k)), strip(getattr(b, k)), k)


@pytest.mark.integration
@pytest.mark.parametrize("kw", [{}, {"macro_seg_adv": True}, {"macro_cross_segment": False, "run_group": 1, "long_keep_steps": None}])
def test_trusted_dedup_skips_rep_actions_bitwise(kw, monkeypatch):
    """dd = "all"：全部轨迹标了 dedup_mode == "all"（含跨段拼出的延后局外轨迹、成组放行的轨迹）时不调 rep_actions，
    组出的批与不标注（照旧调 rep_actions）的逐位相同。"""
    cfg = make_cfg(**kw)
    calls = _count_rep_actions(monkeypatch)
    a, _ = run_sync(cfg, make_items(seed=1), 10, 4, dd="all")
    assert len(calls) == 4 and all(c > 0 for c in calls)
    calls.clear()
    b, _ = run_sync(cfg, tag_items(make_items(seed=1)), 10, 4, dd="all")
    assert calls == []
    for x, y in zip(a, b):
        _same_batch_but_tag(x, y)
        assert all(t.get("dedup_mode") == "all" for t in y.trajs)
    if cfg.macro_cross_segment:
        assert any(t.get("deferred") for B in b for t in B.trajs)


@pytest.mark.integration
@pytest.mark.parametrize("bad", ["missing", "mismatch", "one_segment"])
def test_untrusted_dedup_falls_back(bad, monkeypatch):
    """有一部分轨迹没标（旧采集端）、模式不同，或整局里只有一段没标（延后局外轨迹因此记 None）：照旧调 rep_actions，结果逐位相同。"""
    cfg = make_cfg()
    a, _ = run_sync(cfg, make_items(seed=2), 10, 3, dd="all")
    items = make_items(seed=2)
    if bad == "missing":
        tag_items(items, skip=lambda it: it["mode"] == T.MODE_COMBAT)
    elif bad == "mismatch":
        tag_items(items); tag_items(items, "combat", skip=lambda it: it["mode"] != T.MODE_COMBAT)
    else:
        seg_gids = {it["gid"] for _, _, it in items if it.get("segment")}
        first = {}
        tag_items(items, skip=lambda it: it.get("gid") in seg_gids and first.setdefault(it["gid"], id(it)) == id(it))
    calls = _count_rep_actions(monkeypatch)
    b, _ = run_sync(cfg, items, 10, 3, dd="all")
    assert len(calls) == 3 and all(c > 0 for c in calls)
    for x, y in zip(a, b):
        _same_batch_but_tag(x, y)
    if bad == "one_segment":
        assert any(t.get("deferred") and t["dedup_mode"] is None for B in b for t in B.trajs)


@pytest.mark.integration
def test_macro_defer_and_group_release_keep_dedup_mode():
    """macro_defer 拼出的延后局外轨迹：各段 dedup_mode 一致时沿用，不一致或有段没有时为 None；group_release 原样保留。"""
    cfg = make_cfg()
    items = [it for _, _, it in make_items(seed=3)]
    gid = next(it["gid"] for it in items if it.get("segment") and it["macro"].any())
    segs = [it for it in items if it.get("gid") == gid]
    assert len(segs) >= 2 and not segs[-1].get("segment")
    for case, tags in (("same", ["all"] * len(segs)), ("mixed", ["all"] * (len(segs) - 1) + ["ooc"]),
                       ("missing", [None] + ["all"] * (len(segs) - 1))):
        pending, out = {}, None
        for it, tg in zip(segs, tags):
            it = {**it, "fresh": np.ones(it["len"], bool)}
            it.pop("dedup_mode", None)
            if tg is not None:
                it["dedup_mode"] = tg
            out = T.macro_defer(it, pending, 10, cfg)
        assert out is not None and out["deferred"]
        assert out["dedup_mode"] == ("all" if case == "same" else None), case
        rel = T.group_release([out, None], 10, cfg, {})
        assert rel == [out] and rel[0]["dedup_mode"] == out["dedup_mode"]


@pytest.mark.integration
@pytest.mark.parametrize("prefetch", [0, 64])
def test_trusted_dedup_sync_vs_proc_identical(prefetch):
    """dd = "all" 且全部轨迹可信：组批进程送回的批与同步的批逐位相同。"""
    cfg = make_cfg()
    a, _ = run_sync(cfg, tag_items(make_items(seed=1)), 10, 3, dd="all")
    b, _, tag = run_proc(cfg, tag_items(make_items(seed=1)), 10, 3, prefetch_items=prefetch, dd="all")
    try:
        for x, y in zip(a, b):
            same_proc_batch(x, y)
    finally:
        for x in b:
            x.release()
    assert shm_blocks(tag) == []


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


@pytest.mark.unit
def test_shm_collect_dedups_same_object_only():
    """同一个 ndarray 对象出现在几处只拷一次；不同的对象哪怕是同一块内存的视图（a[:]、a.view()、reshape）也各拷各的。"""
    a = np.arange(4096, dtype=np.int64)
    v1, v2 = a[:], a.view()
    w = a.reshape(64, 64)
    small = np.arange(10)
    x = {"a": a, "again": a, "nest": {"a": a, "t": (a, v1)}, "v1": v1, "v2": v2, "w": w, "small": small}
    arrs = []
    p = T._shm_collect(x, arrs, {})
    assert len(arrs) == 4 and arrs[0] is a and arrs[1] is v1 and arrs[2] is v2 and arrs[3] is w
    assert p["a"] == p["again"] == p["nest"]["a"] == p["nest"]["t"][0] and p["nest"]["t"][1] == p["v1"]
    assert p["small"] is small
    assert len({r[0] for r in _refs(p, [])}) == 4 and len(_refs(p, [])) == 8
    arrs2 = []          # 不给 seen：每次调用各自去重（同一次调用里照样合并）
    T._shm_collect(x, arrs2)
    assert len(arrs2) == 4


@pytest.mark.integration
def test_pack_dedups_shared_arrays_roundtrip():
    """pack_batch：actions 与 per_step["ppo_a"] 等同一对象只占一份共享内存，还原后逐位相同、仍是同一个视图对象；release 之后 /dev/shm 不留块。"""
    cfg = make_cfg()
    B = run_sync(cfg, tag_items(make_items(seed=1)), 10, 1, dd="all")[0][0]
    shared = {"actions": "ppo_a", "beh_logp": "ppo_olp", "adv_n": "ppo_adv", "ret": "ppo_ret", "w_pi": "ppo_w", "old_logp": "ppo_klp"}
    for k, ps in shared.items():
        assert getattr(B, k) is B.per_step[ps], k
    name = f"{T.SHM_PREFIX}_test_{os.getpid()}_dedup"
    meta, h = T.pack_batch(B, name); h.close()
    P = None
    try:
        refs = _refs(meta["fields"], [])
        nb = lambda r: -(-int(np.prod(r[1])) * np.dtype(r[2]).itemsize // T.SHM_ALIGN) * T.SHM_ALIGN
        naive = sum(nb(r) for r in refs)            # 改动之前：每处引用各拷一份
        uniq = {r[0]: nb(r) for r in refs}
        assert meta["size"] == sum(uniq.values()) and len(meta["offs"]) == len(uniq)
        saved = naive - meta["size"]
        assert saved >= sum(getattr(B, k).nbytes for k in shared if getattr(B, k).nbytes >= T.SHM_MIN_BYTES)
        print(f"\n共享内存 {meta['size'] / 2**20:.2f} MB（按引用各拷一份 {naive / 2**20:.2f} MB，省 {saved / 2**20:.2f} MB）")
        P = T.unpack_batch(pickle.loads(pickle.dumps(("ok", 0, meta), protocol=5))[2])
        same_proc_batch(B, P)
        for k, ps in shared.items():
            if getattr(B, k).nbytes >= T.SHM_MIN_BYTES:
                assert getattr(P, k) is P.per_step[ps], k
    finally:
        if P is not None:
            P.release()
        T._shm_unlink_name(name)
    assert not (SHM_DIR / name).exists()


@pytest.mark.integration
@pytest.mark.perf
def test_prep_time_trusted_vs_rep_actions_262k():
    """26 万步、dd = "all"：可信轨迹跳过 rep_actions 前后的 t_prep（各跑两次取最小），批逐位相同。只报告，断言跳过不更慢。"""
    def run(tagged: bool):
        cfg = make_cfg(batch_steps=262_144, macro_cross_segment=False, run_group=1, max_policy_lag=10, long_keep_steps=None)
        items = make_big_items(262_144 + 262_144 // 4)
        if tagged:
            tag_items(items)
        return T.collect_and_prep(T.PrepState(), ListSource(items), 10, cfg, **{**PREP_KW, "dd": "all"})
    base = [run(False) for _ in range(2)]
    fast = [run(True) for _ in range(2)]
    _same_batch_but_tag(base[0], fast[0])
    t_rep = min(timeit_rep(base[0]) for _ in range(3))
    tb, tf = min(b.t_prep for b in base), min(b.t_prep for b in fast)
    print(f"\n262k 步 dd=all：t_prep 重算 {tb * 1000:.0f} ms → 跳过 {tf * 1000:.0f} ms（省 {(tb - tf) * 1000:.0f} ms）；"
          f"rep_actions 单独 {t_rep * 1000:.0f} ms；N={base[0].N}")
    assert tf < tb


def timeit_rep(B) -> float:
    t0 = time.perf_counter()
    T.rep_actions(B.data, B.actions, T.dedup_rows(B.data, "all"))
    return time.perf_counter() - t0
