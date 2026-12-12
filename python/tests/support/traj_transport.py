"""traj_transport 공용 테스트 도구."""
from __future__ import annotations
import os
import pickle
import threading
import time
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import numpy as np
import pytest


import tests.support.batches as A  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402


# ---------------------------------------------------------------- 도구

def strict_same(a, b, path="") -> None:
    """a(큐가 주는 것)와 b(소켓이 주는 것): 형·dtype·shape·바이트(NaN 의 비트까지)·쓰기 가능 여부가 같다."""
    assert type(a) is type(b), f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, Ragged):
        assert set(vars(a)) == set(vars(b)), path
        for k in vars(a):
            strict_same(getattr(a, k), getattr(b, k), f"{path}.{k}")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, f"{path}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        assert a.flags.writeable == b.flags.writeable and b.flags.aligned, path
        if a.dtype.hasobject:
            strict_same(a.tolist(), b.tolist(), path)
        else:
            assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes(), path
    elif isinstance(a, np.generic):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), path
    elif isinstance(a, dict):
        assert list(a) == list(b), f"{path}: 키(순서 포함) {list(a)} vs {list(b)}"
        for k in a:
            strict_same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            strict_same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes(), path
    else:
        assert a == b, f"{path}: {a!r} vs {b!r}"


def via_queue(item):
    return pickle.loads(bytes(ForkingPickler.dumps(item)))


def rich_items(seed: int = 3) -> list[tuple]:
    """합성 궤적에 실제 건이 갖는 나머지 모양을 더한다: surv_ragged, phi_label, prof, 분단, NaN, 대역 외로 못 가는 배열들."""
    rng = np.random.default_rng(seed)
    items = A.make_items(seed=seed, n_groups=12, n_combat=30)
    rag = [it[2]["ragged"] for it in items]
    weird = np.array([np.nan, -np.nan, np.inf, -0.0, 1e-45], np.float32)
    weird.view(np.uint32)[0] = 0x7FC12345       # 내용이 있는 NaN
    for i, (_, _, d) in enumerate(items):
        d["surv_ragged"] = rag[(i + 1) % len(rag)] if i % 3 == 0 else None
        d["phi_label"] = {"act": i % 3, "y": float(rng.random()), "x": rng.normal(size=4).astype(np.float32)} if i % 4 == 0 else None
        d["wp"] = d.get("wp")
        d["prof"] = {"t_env": 0.25, "t_feat": float(rng.random()), "t_infer": 0.0, "t_post": 1e-9, "t_wall": float("nan")}
        d["reward"], d["boot"], d["win"], d["death"], d["gid"] = float("nan") if i % 5 == 0 else -1.5, 0.0, bool(i % 2), None, os.urandom(8).hex()
        d["choices"], d["bosses"], d["cards"] = {"a": [1, 2], 3: (4.5, None)}, ["QUEEN_BOSS"], {}
        d["weird_f4"], d["f2"], d["f8"] = weird.copy(), rng.normal(size=(3, 2)).astype(np.float16), rng.normal(size=7)
        d["u1"], d["i2"], d["u8"] = rng.integers(0, 255, (5, 3)).astype(np.uint8), np.arange(-3, 3, dtype=np.int16), np.arange(4, dtype=np.uint64)
        d["empty1"], d["empty2"], d["zero_d"] = np.zeros(0, np.float32), np.zeros((0, 5), np.int32), np.array(3.5, np.float32)
        d["three_d"], d["big_endian"] = rng.normal(size=(2, 3, 4)).astype(np.float32), np.arange(5, dtype=">i4")
        base = rng.integers(0, 9, (6, 4)).astype(np.int32)
        d["strided"], d["row_view"], d["fortran"] = base[:, ::2], base[2:5], np.asfortranarray(base)
        d["scalar_np"], d["obj"], d["nested"] = np.int64(7), np.array(["a", None, 1.5], dtype=object), [rng.random(3), (rng.integers(0, 3, 2), None)]
        d["alias_a"] = d["alias_b"] = rng.normal(size=9).astype(np.float32)
        d["readonly"] = np.arange(6, dtype=np.float32); d["readonly"].flags.writeable = False
    return items


def unix_names(pid: int | None = None) -> list[str]:
    tag = f"@sts2traj_{pid or os.getpid()}_"
    return [ln for ln in Path("/proc/net/unix").read_text().splitlines() if tag in ln]


def sock_fds() -> int:
    """이 프로세스가 연 소켓 수(spawn 이 남기는 자원 추적기 파이프 등은 세지 않는다)."""
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            n += os.readlink(f"/proc/self/fd/{fd}").startswith("socket:")
        except OSError:
            pass
    return n


def conn_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("feeder") and t.is_alive()]


@pytest.fixture(autouse=True)
def no_leaks():
    """테스트마다: 이 프로세스가 만든 추상 소켓 이름·취수 스레드·소켓 서술자가 남지 않는다."""
    fds = sock_fds()
    yield
    deadline = time.time() + 3
    while time.time() < deadline and (unix_names() or conn_threads() or sock_fds() > fds):
        time.sleep(0.05)
    assert unix_names() == [] and conn_threads() == []
    assert sock_fds() <= fds
