"""组批提速（2026-12-12）的逐位对照：只算非零元素的 squash、查表的 token_role、散列分组的 greedy._row_ids、
直接拼进一块内存的 infer.pack_host / unpack_device。每一项都与原来的写法（或逐个拷贝的 Batch.to）逐位相同。

  OMP_NUM_THREADS=1 python -m pytest -q python/tests/unit/test_collate_fast.py
"""
from __future__ import annotations


import numpy as np
import pytest

from tests.support.collate_fast import bits


from sts2env.protocol import TokenKind, Zone  # noqa: E402
from sts2rl import features as F  # noqa: E402
from sts2rl import greedy  # noqa: E402
from sts2rl.features import collate_ragged  # noqa: E402
from tests.support.inference import frames  # noqa: E402


def squash_ref(x):
    return np.sign(x) * np.log1p(np.minimum(np.abs(x), 1e4))


EDGE = [0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf, 1e-30, -1e-30, 1e-45, 1e4, 1e5, -1e5, 0.5, -0.5, 3, -3, 9999.5, 10000.5, 2.0 ** 31, -2.0 ** 40]


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("density", [0.0, 0.05, 0.13, 0.49, 0.6, 1.0])
def test_squash_sparse_bit_exact(dtype, density):
    rng = np.random.default_rng(int(density * 100))
    x = (rng.integers(-40, 700, (700, 30)) * (rng.random((700, 30)) < density)).astype(dtype)
    x[rng.random(x.shape) < 0.01 * density] += 0.25
    x.reshape(-1)[:len(EDGE)] = np.asarray(EDGE, dtype)       # 特殊值：正负零、NaN、无穷、极小值、截断边界
    assert x.size >= F._SQUASH_SPARSE_MIN
    with np.errstate(all="ignore"):
        got, ref = F.squash(x), squash_ref(x)
    assert got.dtype == ref.dtype == dtype and got.shape == ref.shape and bits(got) == bits(ref)
    assert got is not x and not np.shares_memory(got, x)


@pytest.mark.unit
def test_squash_small_noncontiguous_and_int_inputs_unchanged():
    rng = np.random.default_rng(0)
    for x in (rng.normal(size=(5, 4)).astype(np.float32),                        # 小数组
              np.asfortranarray(rng.normal(size=(300, 30)).astype(np.float32)),  # 不是 C 连续
              rng.normal(size=(600, 30)).astype(np.float32)[:, ::2],             # 跨步视图
              rng.integers(-5, 5, (400, 20))):                                   # 整数
        got, ref = F.squash(x), squash_ref(x)
        assert got.dtype == ref.dtype and bits(got) == bits(ref)


@pytest.mark.unit
def test_token_role_lut_matches_slow_path():
    k, z = np.meshgrid(np.arange(F._ROLE_KINDS), np.arange(F._ROLE_ZONES), indexing="ij")
    k, z = k.reshape(-1).astype(np.int32), z.reshape(-1).astype(np.int32)
    got, ref = F.token_role(k, z), F._token_role_slow(k, z)
    assert got.dtype == ref.dtype == np.int64 and np.array_equal(got, ref)
    assert set(np.unique(ref)) >= {-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4}      # 表里每种角色都有
    # 出了表的范围（负数、太大）：照逐项比较的写法，结果相同
    for bad in (-1, F._ROLE_KINDS, 1 << 20):
        k2 = k.copy(); k2[7] = bad
        assert np.array_equal(F.token_role(k2, z), F._token_role_slow(k2, z))
        z2 = z.copy(); z2[9] = bad
        assert np.array_equal(F.token_role(k, z2), F._token_role_slow(k, z2))
    # 真实取值：跨步的列视图（collate_ragged 的用法）、短数组
    r = frames(3, 40)
    for a, b in ((r.tok_ints[:, 0], r.tok_ints[:, 2]), (r.tok_ints[:5, 0], r.tok_ints[:5, 2])):
        assert np.array_equal(F.token_role(a, b), F._token_role_slow(a, b))
    assert int(TokenKind.ORACLE) < F._ROLE_KINDS and max(int(x) for x in Zone) < F._ROLE_ZONES


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """两组编号划出的等价类相同（编号本身可以不同）。"""
    pa = np.unique(np.stack([a, b], 1), axis=0)
    return len(pa) == len(np.unique(a)) == len(np.unique(b))


@pytest.mark.unit
def test_row_ids_hash_path_same_partition_as_sorting(monkeypatch):
    rng = np.random.default_rng(1)
    n = 3000
    c1 = rng.integers(0, 3, (n, 5)).astype(np.int64)
    c2 = rng.integers(0, 2, (n, 30)).astype(np.float32) * (rng.random((n, 30)) < 0.1)
    c2[::7, 3] = -0.0        # 字节不同的 0：按字节比较要分开
    c3 = rng.integers(0, 2, n).astype(np.int64)
    monkeypatch.setattr(greedy, "_HASH_MIN_ROWS", 10 ** 9)
    slow = greedy._row_ids(c1, c2, c3)
    monkeypatch.setattr(greedy, "_HASH_MIN_ROWS", 1)
    fast = greedy._row_ids(c1, c2, c3)
    assert fast.dtype == slow.dtype == np.int64 and fast.shape == slow.shape
    assert len(np.unique(slow)) < n and _same_partition(fast, slow)
    # 散列全部相同（碰撞）：逐字节核对不过，退回按字节串排序，编号与原来逐个相同
    monkeypatch.setattr(greedy, "_hash_mult", lambda k: np.zeros(k, np.uint64))
    assert np.array_equal(greedy._row_ids(c1, c2, c3), slow)
    assert greedy._row_ids(c1[:0], c2[:0], c3[:0]).shape == (0,)


@pytest.mark.unit
def test_collate_squash_fields_match_reference_formula():
    """collate_ragged 里的记录特征、候选特征（去重后留下的行）就是原式 squash 的 float32 结果，且不与输入共用内存。"""
    r = frames(5, 300)
    bt = collate_ragged(r, dedup="off")
    assert bt.tok_feats.dtype == np.float32 and bits(bt.tok_feats) == bits(squash_ref(r.tok_feats).astype(np.float32))
    assert bits(bt.cand_feats) == bits(squash_ref(F._pad_cf(r.cand_feats)).astype(np.float32))
    assert not np.shares_memory(bt.tok_feats, r.tok_feats) and not np.shares_memory(bt.cand_feats, r.cand_feats)
