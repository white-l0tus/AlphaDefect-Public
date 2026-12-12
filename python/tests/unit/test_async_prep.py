"""배치 준비 설정, 가변 길이 행 선택, 공유 메모리 참조를 검증한다."""
from __future__ import annotations

import numpy as np
import pytest

from tests.support.engine import ROOT
from tests.support.batches import (
    _ragged,
    _refs,
)
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402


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


@pytest.mark.unit
def test_config_proc_flag():
    assert TrainConfig().async_prep_proc is False
    assert TrainConfig.from_args([]).async_prep_proc is False
    assert TrainConfig.from_args(["--async-prep-proc", "true"]).async_prep_proc is True
    assert TrainConfig.from_args(["--async-prep-proc", "false"]).async_prep_proc is False
    c = TrainConfig.from_args(["--async-prep-proc", "true", "--async-prep", "false"])
    assert c.async_prep_proc is True and c.async_prep is False


@pytest.mark.unit
def test_bridge_rejected():
    src = (ROOT / "python" / "sts2rl" / "train.py").read_text(encoding="utf-8")
    assert "async_prep_proc 不能与 bridge_port" in src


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
