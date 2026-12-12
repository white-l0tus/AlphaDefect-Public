"""BatchPolicy 출력 호스트 버퍼 풀: 직접 전방과의 비트 일치, 겹친 submit/collect, 버퍼 증가·재사용, 반환 배열의 비별칭."""
import numpy as np
import pytest
import torch

from sts2eval import policy_batch
from sts2eval.contract import EpisodeKind
from sts2eval.policy_batch import BatchPolicy
from sts2rl.features import Ragged, collate_ragged
from tests.support.architecture import A1, bare_frame, deck_only_frame, rich_combat_frame
from tests.support.sts2eval_rust_driver import policy

pytestmark = pytest.mark.unit


def wire(o):
    return o.header, o.tok_ints, o.tok_feats, o.tok_priv, o.cand_ints, o.cand_feats


def batches():
    """크기가 늘었다 줄었다 하는 배치들."""
    return [[bare_frame()],
            [rich_combat_frame(0), bare_frame()],
            [rich_combat_frame(i) for i in range(9)] + [deck_only_frame()],
            [deck_only_frame()],
            [rich_combat_frame(i) for i in range(40)],
            [bare_frame(), rich_combat_frame(3)]]


def baseline(server, obs):
    """풀을 거치지 않고 같은 배치를 직접 전방한 프레임별 출력."""
    ragged = Ragged.from_obs(obs, np.full(len(obs), int(EpisodeKind.RUN)))
    batch = collate_ragged(ragged, **server.policy.contract.collate_kwargs()).to("cpu")
    with server.policy._ctx():
        logits, value, aux, fh, _ = (t.cpu().numpy().copy() for t in server.runner(batch))
    off = ragged.cand_off
    if len(fh) != off[-1]:
        dense = np.zeros((off[-1], 5), np.float32)
        dense[off[batch.cand_step] + batch.cand_slot] = fh
        fh = dense
    return [(logits[i, :e - s], float(value[i]), aux[i], fh[s:e]) for i, (s, e) in enumerate(zip(off, off[1:]))]


def assert_same(got, want):
    assert len(got) == len(want)
    for (lg, v, aux, fh), (lg0, v0, aux0, fh0) in zip(got, want):
        assert v == v0
        for a, e in ((lg, lg0), (aux, aux0), (fh, fh0)):
            assert a.dtype == e.dtype == np.float32 and a.shape == e.shape and a.tobytes() == e.tobytes()


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(policy_batch, "_HOST_MIN_NUMEL", 16)    # 작은 하한: 배치가 커질 때 버퍼가 자라게 한다
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield BatchPolicy(policy(tmp_path, A1))
    torch.set_num_threads(threads)


def test_sequential_parity_growth_and_reuse(server):
    sizes, seen = [], []
    for obs in batches() + batches():
        job = server.submit([wire(o) for o in obs])
        buf = job.buf
        got = server.collect(job)
        assert_same(got, baseline(server, obs))
        assert server.host.free == [buf] and server.collect(job) is got and server.ready(job)
        sizes.append(buf.numel())
        seen.append(buf)
    assert sizes == sorted(sizes) and sizes[0] < sizes[len(batches()) - 1]
    # 한 번 가장 큰 배치를 받은 뒤에는 같은 버퍼만 쓴다
    assert len({id(b) for b in seen[len(batches()):]}) == 1


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_overlapping_inflight_parity(server, order):
    for start in (0, 3, 0, 3):
        group = batches()[start:start + 3]
        jobs = [server.submit([wire(o) for o in obs]) for obs in group]
        assert len({job.buf.data_ptr() for job in jobs}) == len(jobs)
        for i in order:
            assert_same(server.collect(jobs[i]), baseline(server, group[i]))
        assert len(server.host.free) == 3


def test_results_do_not_alias_pool(server):
    first_obs, second_obs = batches()[2], [rich_combat_frame(i + 20) for i in range(10)]
    first = server.collect(server.submit([wire(o) for o in first_obs]))
    saved = [(lg.copy(), v, aux.copy(), fh.copy()) for lg, v, aux, fh in first]
    pool = server.host.free[0]
    second = server.collect(server.submit([wire(o) for o in second_obs]))
    pool.numpy()[:] = np.nan
    assert_same(first, saved)
    assert_same(second, baseline(server, second_obs))
    for arrays in (first, second):
        for lg, _, aux, fh in arrays:
            assert not any(np.shares_memory(a, pool.numpy()) for a in (lg, aux, fh))
    assert not np.shares_memory(first[0][0].base, second[0][0].base)


def test_grid_guard_skips_undersized_batches(server, monkeypatch):
    calls = []
    monkeypatch.setattr(policy_batch, "assert_not_bf16_grid", lambda x, what, min_n: calls.append(x.numel()) or True)
    server.collect(server.submit([wire(bare_frame())] * 8))
    assert not calls and server.next_check == 1
    server.collect(server.submit([wire(bare_frame())] * 32))
    assert calls and min(calls) >= 32 and server.next_check == 1001
