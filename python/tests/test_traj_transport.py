"""궤적 전송(TrainConfig.traj_transport = "sock", sts2rl/traj_transport.py)의 테스트.

  python -m pytest -q python/tests/test_traj_transport.py

엔진·그래픽 카드 없이(합성 궤적, test_async_prep 의 도구를 빌린다) 다음을 본다:
  - 부호화 → 복원이 multiprocessing.Queue 가 주는 것(pickle 왕복)과 모든 키·dtype·shape·NaN 비트·None·Ragged(surv_ragged)·phi_label·prof·오류 건에서 같다
  - 대역 외 배열은 쓰기 가능·64 바이트 정렬, INBAND_KEYS 의 값은 프레임 버퍼를 붙잡지 않는다
  - Feeder(TrajSock): 연결(수집 프로세스)별 순서 보존, 역압(버퍼가 차면 보내는 쪽이 queue.Full, 이어 보내도 빠지거나 겹치지 않는다),
    2 초 안의 정지, 보내다 끊긴 프레임·죽은 수집 프로세스·깨진 머리·받는 쪽 재시작
  - collect_and_prep / PrepProcessPipeline(async_prep_proc)의 결과가 큐 대역과 비트 단위로 같다
  - 남는 소켓(추상 이름·파일 서술자)·스레드·공유 메모리가 없다
STS2_TRAJ_PKL 에 녹화한 실제 궤적(tools/perf/traj_transport_bench.py --record)을 주면 그것으로도 왕복을 대조한다.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import queue
import socket
import sys
import threading
import time
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_async_prep as A  # noqa: E402
from sts2rl import traj_transport as TT  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from sts2rl.prep import Feeder  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unix 소켓의 추상 이름공간은 리눅스 전용")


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


class Fed:
    """Feeder(TrajSock) 하나와 그 정리."""

    def __init__(self, cap: int = 64):
        self.sock = TT.TrajSock()
        self.feeder = Feeder(self.sock, cap)

    def sender(self) -> TT.TrajSock:
        return pickle.loads(pickle.dumps(self.sock))        # 수집 프로세스가 받는 것과 같다(주소만)

    def close(self) -> float:
        t0 = time.perf_counter()
        self.feeder.stop.set(); self.feeder.thread.join(5)
        assert not self.feeder.thread.is_alive()
        return time.perf_counter() - t0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def send_all(sock: TT.TrajSock, items, done: threading.Event | None = None) -> threading.Thread:
    def run():
        try:
            for it in items:
                sock.put(it)
        finally:
            sock.close()
            if done is not None:
                done.set()
    th = threading.Thread(target=run, daemon=True, name="test-sender")
    th.start()
    return th


def raw_conn(sock: TT.TrajSock) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock.addr)
    return s


# ---------------------------------------------------------------- 부호화

@pytest.mark.unit
def test_codec_matches_queue_pickle_bitwise():
    items = rich_items()
    assert any(it[2].get("segment") for it in items) and any(it[2]["surv_ragged"] is not None for it in items)
    for i, it in enumerate(items):
        ref, got = via_queue(it), TT.decode_frame(TT.encode(it))
        strict_same(ref, got, f"item{i}")
        assert got[2]["alias_a"] is got[2]["alias_b"]
        strict_same(via_queue(got), ref, f"item{i} 재전송")       # 복원한 것을 다시 큐로 보내도 같다(뷰 배열의 pickle)


@pytest.mark.unit
def test_error_and_plain_items_roundtrip():
    for it in (("error", 7, "Traceback (most recent call last):\n  engine died\n" * 50), ("traj", 0, {}), ("traj", 1, {"len": 0, "wp": None}),
               ("traj", 2, {"len": 1, "x": np.zeros(1, np.float32)})):
        strict_same(via_queue(it), TT.decode_frame(TT.encode(it)))


@pytest.mark.unit
def test_out_of_band_arrays_writable_aligned_and_views():
    it = rich_items()[0]
    frame = TT.encode(it)
    hdr = TT._HDR.unpack_from(frame, 0)
    assert hdr[1] >= 20 and hdr[2] < 16384        # 배열 대부분은 대역 외, 뼈대는 작다
    got = TT.decode_frame(frame)[2]
    r = got["ragged"]
    for a in (r.header, r.tok_ints, r.tok_feats, r.cand_ints, got["logp"], got["values"], got["fh_y"], got["f2"], got["u1"]):
        assert a.flags.writeable and a.flags.c_contiguous and not a.flags.owndata
        assert a.__array_interface__["data"][0] % TT.ALIGN == 0
        a[...] = 0          # 쓸 수 있다
    for k in ("empty1", "empty2", "zero_d", "three_d", "big_endian", "strided", "fortran", "obj"):
        assert got[k].flags.owndata or got[k].base is not None       # 뼈대 안의 일반 pickle 로 왔다(값은 위에서 대조)
    assert got["readonly"].flags.writeable       # 큐(pickle)와 같다: 읽기 전용 표시는 건너가지 않는다


@pytest.mark.unit
def test_inband_keys_do_not_pin_frame():
    it = next(x for x in rich_items() if x[2]["surv_ragged"] is not None and x[2]["phi_label"] is not None)
    hdr_len = TT._HDR.size
    frame = TT.encode(it)
    magic, narr, skel_len, n = TT._HDR.unpack_from(frame, 0)
    body = TT.alloc_body(n)
    body[:] = memoryview(frame)[hdr_len:]
    whole = np.frombuffer(body, np.uint8)
    got = TT.decode(narr, skel_len, body)[2]
    assert np.shares_memory(got["ragged"].tok_feats, whole)
    sr = got["surv_ragged"]
    for a in (sr.header, sr.tok_ints, sr.tok_feats, sr.cand_ints, got["phi_label"]["x"]):
        assert not np.shares_memory(a, whole)
    strict_same(via_queue(it)[2]["surv_ragged"], sr)


@pytest.mark.unit
def test_bad_frames_rejected():
    frame = TT.encode(("traj", 0, {"x": np.arange(100, dtype=np.float32)}))
    with pytest.raises(ValueError):
        TT.decode_frame(b"XXXX" + frame[4:])
    with pytest.raises(ValueError):
        TT.decode_frame(frame[:-8])
    magic, narr, skel_len, n = TT._HDR.unpack_from(frame, 0)
    body = TT.alloc_body(n + 64)
    body[:n] = memoryview(frame)[TT._HDR.size:]
    with pytest.raises(ValueError):
        TT.decode(narr, skel_len, body)


@pytest.mark.integration
def test_trajsock_pickles_to_address_only():
    s = TT.TrajSock()
    s2 = pickle.loads(pickle.dumps(s))
    assert s2.addr == s.addr and s2._sock is None and len(pickle.dumps(s)) < 200
    mp.get_context("spawn")       # 수집 프로세스에 넘기는 경로(ForkingPickler)도 같다
    assert pickle.loads(bytes(ForkingPickler.dumps(s))).addr == s.addr


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("STS2_TRAJ_PKL"), reason="STS2_TRAJ_PKL(녹화한 실제 궤적) 없음")
def test_recorded_trajectories_roundtrip():
    with open(os.environ["STS2_TRAJ_PKL"], "rb") as f:
        items = pickle.load(f)
    assert len(items) >= 100
    with Fed(cap=8) as fed:
        send_all(fed.sender(), items)
        for i, it in enumerate(items):
            strict_same(via_queue(it), fed.feeder.get(10), f"item{i}")


# ---------------------------------------------------------------- Feeder(TrajSock)

@pytest.mark.unit
def test_config_default_and_validation():
    assert TrainConfig().traj_transport == "queue"
    assert TrainConfig.from_args(["--traj-transport", "sock"]).traj_transport == "sock"
    bad = TrainConfig(); bad.traj_transport = "pipe"
    with pytest.raises(SystemExit, match="traj_transport"):
        T.check_entry(bad)


@pytest.mark.integration
def test_feeder_delivers_identical_items_in_order_per_connection():
    items = rich_items()
    parts = [items[k::3] for k in range(3)]
    with Fed(cap=16) as fed:
        ths = [send_all(fed.sender(), [(kind, k, d) for kind, _, d in part]) for k, part in enumerate(parts)]
        got = {0: [], 1: [], 2: []}
        for _ in items:
            kind, rank, d = fed.feeder.get(10)
            got[rank].append((kind, rank, d))
        for th in ths:
            th.join(5)
        with pytest.raises(queue.Empty):
            fed.feeder.get(0.3)
        n, getting, putting = fed.feeder.activity
        assert n == len(items) and getting > 0 and putting >= 0
    for k, part in enumerate(parts):
        assert len(got[k]) == len(part)
        for i, ((kind, _, d), out) in enumerate(zip(part, got[k])):
            strict_same(via_queue((kind, k, d)), out, f"conn{k}[{i}]")


@pytest.mark.integration
def test_backpressure_and_resumed_put():
    """버퍼가 차면 수신이 멈추고 보내는 쪽 put 이 queue.Full; 같은 건으로 다시 부르면 이어 보내고, 빠지거나 겹치는 건이 없다."""
    n_items, big = 60, 1 << 20
    items = [("traj", 0, {"len": 1, "i": i, "x": np.full(big, i % 251, np.uint8)}) for i in range(n_items)]
    with Fed(cap=2) as fed:
        s = fed.sender()
        sent = fulls = 0
        t0 = time.time()
        while sent < n_items and not fulls:
            try:
                s.put(items[sent], timeout=0.3); sent += 1
            except queue.Full:
                fulls += 1
        assert fulls == 1 and 3 <= sent < 40, sent      # 받는 쪽이 쥔 것 = 버퍼 2 + 수신 중 1, 나머지는 커널 소켓 버퍼
        assert time.time() - t0 < 10
        time.sleep(0.5)
        assert fed.feeder.buf.qsize() == 2 and fed.feeder.activity[0] == 2
        out = []
        def drain():
            while len(out) < n_items:
                out.append(fed.feeder.get(10))
        th = threading.Thread(target=drain, daemon=True); th.start()
        while sent < n_items:
            try:
                s.put(items[sent], timeout=0.3); sent += 1
            except queue.Full:
                fulls += 1
        th.join(20); s.close()
        assert not th.is_alive() and [o[2]["i"] for o in out] == list(range(n_items))
        for it, o in zip(items, out):
            assert o[2]["x"].shape == (big,) and int(o[2]["x"][0]) == it[2]["i"] % 251 and int(o[2]["x"][-1]) == it[2]["i"] % 251


@pytest.mark.integration
@pytest.mark.perf
def test_put_timeout_without_receiver_then_delivers():
    sock = TT.TrajSock()
    s = pickle.loads(pickle.dumps(sock))
    it = ("traj", 4, {"len": 2, "x": np.arange(50000, dtype=np.float32)})
    t0 = time.time()
    with pytest.raises(queue.Full):
        s.put(it, timeout=0.4)
    assert 0.3 < time.time() - t0 < 2.0
    feeder = Feeder(sock, 4)
    try:
        s.put(it, timeout=5)
        strict_same(via_queue(it), feeder.get(5))
    finally:
        s.close(); feeder.stop.set(); feeder.thread.join(5)


@pytest.mark.integration
@pytest.mark.perf
def test_clean_shutdown_under_two_seconds():
    """연결이 여럿 붙어 있고(한가한 것, 프레임 중간에 멈춘 것, 버퍼가 차서 막힌 것) 버퍼가 가득일 때 정지: 2 초 안에 스레드가 모두 끝나고
    듣는 소켓이 없어진다. 막혀 있던 보내는 쪽은 queue.Full 로 돌아온다."""
    fed = Fed(cap=1)
    idle = raw_conn(fed.sock)
    half = raw_conn(fed.sock)
    frame = TT.encode(("traj", 0, {"x": np.zeros(1 << 20, np.uint8)}))
    half.sendall(frame[:len(frame) // 2])
    s = fed.sender()
    blocked = []
    def push():
        try:
            for i in range(200):
                s.put(("traj", 1, {"i": i, "x": np.zeros(1 << 20, np.uint8)}), timeout=3)
        except queue.Full:
            blocked.append("full")
    th = threading.Thread(target=push, daemon=True); th.start()
    time.sleep(1.0)
    assert fed.feeder.buf.full() and len(conn_threads()) == 4      # 취수 스레드 + 연결 3
    took = fed.close()
    assert took < 2.0, took
    assert conn_threads() == [] and unix_names() == []
    with pytest.raises(ConnectionRefusedError):
        raw_conn(fed.sock)
    th.join(10)
    assert blocked == ["full"]
    s.close(); idle.close(); half.close()


@pytest.mark.integration
def test_truncated_frame_and_garbage_header():
    """보내다 끊긴 프레임은 조용히 버리고 다른 연결은 계속 받는다; 머리가 깨진 연결은 오류 건(rank -1)을 내고 닫힌다."""
    good = [("traj", 5, {"len": 1, "i": i, "x": np.arange(1000 + i, dtype=np.float32)}) for i in range(20)]
    with Fed(cap=64) as fed:
        dead = raw_conn(fed.sock)
        dead.sendall(TT.encode(("traj", 9, {"i": "whole"})))
        frame = TT.encode(("traj", 9, {"x": np.zeros(300000, np.uint8)}))
        dead.sendall(frame[:100000]); dead.close()
        s = fed.sender()
        for it in good[:10]:
            s.put(it, timeout=5)
        out = [fed.feeder.get(5) for _ in range(11)]
        assert sorted(str(o[2]["i"]) for o in out) == sorted(["whole"] + [str(i) for i in range(10)])
        bad = raw_conn(fed.sock)
        bad.sendall(b"NOPE" + bytes(TT._HDR.size - 4))
        kind, rank, text = fed.feeder.get(5)
        assert kind == "error" and rank == -1 and "머리" in text
        for it in good[10:]:
            s.put(it, timeout=5)
        rest = [fed.feeder.get(5) for _ in range(10)]
        for it, o in zip(good[10:], rest):
            strict_same(via_queue(it), o)
        with pytest.raises(queue.Empty):
            fed.feeder.get(0.3)
        s.close(); bad.close()


@pytest.mark.integration
def test_corrupt_skeleton_becomes_error_item():
    frame = bytearray(TT.encode(("traj", 0, {"x": np.arange(10, dtype=np.float32)})))
    magic, narr, skel_len, n = TT._HDR.unpack_from(frame, 0)
    start = TT._HDR.size + 24 * narr
    frame[start:start + skel_len] = b"\x00" * skel_len
    with Fed() as fed:
        c = raw_conn(fed.sock)
        c.sendall(frame)
        kind, rank, text = fed.feeder.get(5)
        assert kind == "error" and rank == -1 and "Traceback" in text
        c.close()


def _producer(rank: int, sock, stop, n: int, big: int, resume=None) -> None:
    from sts2rl import actor
    actor._STOP = stop
    try:
        for i in range(n):
            # 느리게 시작한 상대 프로세스가 전송하기 전에 400건을 모두 보내지 않도록 한다.
            if i == 20 and resume is not None:
                assert resume.wait(60)
            if stop.is_set():
                return
            actor._put(sock, ("traj", rank, {"len": 1, "i": i, "x": np.full(big, (rank * 31 + i) % 251, np.uint8)}))
    finally:
        sock.cancel_join_thread()


@pytest.mark.integration
def test_killed_actor_process_does_not_disturb_others():
    """수집 프로세스 둘(spawn, actor._put 그대로). 하나를 보내는 도중에 SIGKILL: 다른 하나의 건은 순서대로 다 오고, 죽은 쪽은 온 데까지만
    순서대로 온다(오류 건·반쪽 건 없음). 받는 쪽을 멈추면 살아 있는 수집 프로세스는 정지 신호로 스스로 끝난다."""
    ctx = mp.get_context("spawn")
    sock, stop = TT.TrajSock(), ctx.Event()
    n, big = 400, 1 << 19
    resume = ctx.Event()
    procs = [ctx.Process(target=_producer, args=(0, sock, stop, n, big, resume), daemon=True),
             ctx.Process(target=_producer, args=(1, sock, stop, 10 ** 9, big), daemon=True)]
    feeder = Feeder(sock, 4)
    try:
        for p in procs:
            p.start()
        got = {0: [], 1: []}
        killed = False
        while len(got[0]) < n:
            kind, rank, d = feeder.get(60)
            assert kind == "traj", d
            assert d["x"].shape == (big,) and int(d["x"][0]) == int(d["x"][-1]) == (rank * 31 + d["i"]) % 251
            got[rank].append(d["i"])
            if not killed and len(got[0]) >= 20 and len(got[1]) >= 20:
                procs[1].kill(); procs[1].join(10); killed = True
                resume.set()
        assert killed and got[0] == list(range(n)) and got[1] == list(range(len(got[1])))
        procs[0].join(20)
        assert procs[0].exitcode == 0
    finally:
        stop.set(); feeder.stop.set(); feeder.thread.join(5)
        for p in procs:
            if p.is_alive():
                p.kill()
            p.join(10)
    assert unix_names() == []


@pytest.mark.integration
def test_actor_stops_when_receiver_is_gone():
    """받는 쪽이 없어진 뒤(학습 종료) 수집 프로세스는 정지 신호를 보고 1–2 초 안에 끝난다(actor._put 의 반복과 같다)."""
    ctx = mp.get_context("spawn")
    sock, stop = TT.TrajSock(), ctx.Event()
    p = ctx.Process(target=_producer, args=(0, sock, stop, 10 ** 9, 1 << 18), daemon=True)
    feeder = Feeder(sock, 2)
    p.start()
    try:
        for _ in range(5):
            feeder.get(60)
        feeder.stop.set(); feeder.thread.join(5)
        time.sleep(0.5)
        assert p.is_alive()
        stop.set()
        p.join(5)
        assert p.exitcode == 0
    finally:
        feeder.stop.set()
        if p.is_alive():
            p.kill(); p.join(5)


# ---------------------------------------------------------------- 조립 결과의 일치

PARITY_KW = [{}, {"combat_value_frac": 1.0, "luck_cv_apply": True, "run_group": 1}, {"macro_seg_adv": True},
             {"macro_cross_segment": False, "run_group": 1, "long_keep_steps": None}]


@pytest.mark.integration
@pytest.mark.parametrize("kw", PARITY_KW)
def test_collect_and_prep_identical_to_queue(kw):
    cfg = A.make_cfg(**kw)
    a, st_a = A.run_sync(cfg, A.make_items(seed=1), 10, 4)
    with Fed(cap=64) as fed:
        th = send_all(fed.sender(), A.make_items(seed=1))
        st = T.PrepState()
        b = [T.collect_and_prep(st, fed.feeder, 10 + i, cfg, **A.PREP_KW) for i in range(4)]
        th.join(10)
    assert len(a) == len(b) == 4
    for x, y in zip(a, b):
        A.same_batch(x, y)
    assert st.group_c == st_a.group_c and len(st.macro_pending) == len(st_a.macro_pending) and len(st.group_pending) == len(st_a.group_pending)


@pytest.mark.integration
@pytest.mark.perf
@pytest.mark.parametrize("kw", PARITY_KW[:2])
def test_prep_process_identical_to_queue(kw):
    """async_prep_proc: 조립 프로세스 안의 Feeder 가 소켓을 연다(주 프로세스는 주소만 넘긴다). 결과는 동기 조립과 비트 단위로 같다."""
    cfg = A.make_cfg(**kw)
    a, st_a = A.run_sync(cfg, A.make_items(seed=1), 10, 4)
    sock = TT.TrajSock()
    pipe = T.PrepProcessPipeline(sock, cfg, prefetch_items=64, **A.PREP_KW)
    th = send_all(pickle.loads(pickle.dumps(sock)), A.make_items(seed=1))
    b = []
    try:
        pipe.submit(10)
        for i in range(4):
            x = pipe.result()
            if i < 3:
                pipe.submit(11 + i)
            b.append(x)
        assert pipe.profile.get("feeder_items", 0) > 0
    finally:
        t0 = time.time()
        assert pipe.close(timeout=10)
        took = time.time() - t0
        th.join(10)
    try:
        assert took < 2.0 and pipe.proc.exitcode == 0
        for x, y in zip(a, b):
            A.same_proc_batch(x, y)
        assert b[-1].group_c == st_a.group_c and b[-1].n_macro_pending == len(st_a.macro_pending)
    finally:
        for x in b:
            x.release()
    assert A.shm_blocks(pipe.tag) == [] and unix_names() == []


@pytest.mark.integration
def test_prep_process_error_item_and_shutdown():
    sock = TT.TrajSock()
    pipe = T.PrepProcessPipeline(sock, A.make_cfg(), prefetch_items=8, **A.PREP_KW)
    s = pickle.loads(pickle.dumps(sock))
    try:
        s.put(("error", 3, "Traceback: engine died"), timeout=60)
        pipe.submit(0)
        with pytest.raises(RuntimeError, match="采集进程 3 出错"):
            pipe.result()
    finally:
        s.close()
        assert pipe.close(timeout=5)
    assert A.shm_blocks(pipe.tag) == []
