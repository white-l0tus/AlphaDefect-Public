"""组批提速（2026-12-12）的逐位对照：只算非零元素的 squash、查表的 token_role、散列分组的 greedy._row_ids、
直接拼进一块内存的 infer.pack_host / unpack_device。每一项都与原来的写法（或逐个拷贝的 Batch.to）逐位相同。

  OMP_NUM_THREADS=1 python -m pytest -q python/tests/integration/test_collate_fast.py
"""
from __future__ import annotations


import numpy as np
import pytest
import torch

from tests.support.collate_fast import bits

from sts2rl import greedy  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.infer import batch_to_packed, pack_host, unpack_device  # noqa: E402
from sts2rl.model import unified_packed_meta  # noqa: E402
from tests.support.frames import select_frame, strikes_frame  # noqa: E402
from tests.support.inference import frames  # noqa: E402


def dup_frames(seed: int, n: int) -> Ragged:
    """n 帧，其中三分之二带重复候选（test_action_dedup 的打击帧、选牌帧），其余为战斗、局外混合帧。"""
    base = frames(seed, n)
    rng = np.random.default_rng(seed)
    obs, modes = [], []
    for i in range(n):
        if i % 3 == 0:
            obs.append(None); modes.append(int(base.modes()[i]))
        elif i % 3 == 1:
            k = int(rng.integers(2, 6))
            obs.append(strikes_frame(k, k + int(rng.integers(0, 2)))); modes.append(int(rng.integers(2)))
        else:
            obs.append(select_frame()); modes.append(1)
    parts = [base.select(np.array([i])) if o is None else Ragged.from_obs([o], np.array([m])) for i, (o, m) in enumerate(zip(obs, modes))]
    return Ragged.concat(parts)


@pytest.mark.integration
@pytest.mark.parametrize("seed,n", [(0, 6), (1, 64), (2, 200), (3, 700)])
def test_dedup_classes_and_collate_same_with_and_without_hashing(monkeypatch, seed, n):
    """动作去重的等价类、整批组出的每个数组：散列分组与按字节串排序逐位相同；等价类与逐帧的 equivalence_classes 相同。"""
    r = dup_frames(seed, n)
    out = {}
    for name, min_rows in (("sort", 10 ** 9), ("hash", 1)):
        monkeypatch.setattr(greedy, "_HASH_MIN_ROWS", min_rows)
        out[name] = (greedy.equivalence_classes_ragged(r, np.ones(len(r), bool)), collate_ragged(r, dedup="all", xmem=True))
    assert np.array_equal(out["sort"][0], out["hash"][0]) and (out["sort"][0] != np.arange(len(r.cand_ints))).any()
    from sts2env.protocol import Obs
    per = []
    for i in range(len(r)):
        t, c = slice(r.tok_off[i], r.tok_off[i + 1]), slice(r.cand_off[i], r.cand_off[i + 1])
        o = Obs(r.header[i], r.tok_ints[t], r.tok_feats[t], r.tok_priv[t], r.cand_ints[c], r.cand_feats[c])
        per.append(np.asarray(greedy.equivalence_classes(o), np.int64) + r.cand_off[i])
    assert np.array_equal(out["hash"][0], np.concatenate(per))
    a, b = out["sort"][1], out["hash"][1]
    assert a.cand_mult is not None and len(a.cand_ints) < len(r.cand_ints)
    for k, v in a.__dict__.items():
        w = b.__dict__[k]
        if isinstance(v, np.ndarray):
            assert v.dtype == w.dtype and v.shape == w.shape and bits(v) == bits(w), k
        elif k == "groups":
            assert len(v) == len(w) and all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(v, w))
        else:
            assert v == w, k


@pytest.mark.integration
@pytest.mark.parametrize("n,xmem,dedup", [(5, True, "all"), (300, True, "all"), (300, False, "off")])
def test_pack_host_unpack_matches_batch_to(n, xmem, dedup):
    r = frames(n, n)
    bt = collate_ragged(r, dedup=dedup, xmem=xmem)
    extra = unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step)
    ref = bt.to("cpu")
    blocks, layout, rest = pack_host(bt, pin=False, extra=extra)
    assert set(blocks) == {v.dtype.str for v in bt.__dict__.values() if isinstance(v, np.ndarray)} | {"<i8"}
    got = unpack_device(blocks, layout, rest, "cpu")
    old = batch_to_packed(bt, "cpu", pin=False)
    assert set(got) == set(old) | set(extra) and set(old) == set(ref) - {"identity_group_idx"}
    for k, v in old.items():
        w = got[k]
        if torch.is_tensor(v):
            assert v.dtype == w.dtype and v.shape == w.shape and torch.equal(v, w) and torch.equal(w, ref[k]), k
        elif k == "groups":
            assert len(v) == len(w) and all(torch.equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(v, w))
        else:
            assert v == w, k
    for k, v in extra.items():
        if isinstance(v, np.ndarray):
            assert got[k].dtype == torch.int64 and np.array_equal(got[k].numpy(), v), k
        else:
            assert got[k] == v, k
