"""궤적 전송(config.traj_transport = "sock", 2026-12-12): 수집 프로세스 → 학습 쪽 취수(prep.Feeder)를 multiprocessing.Queue 대신
수집 프로세스마다 하나씩의 Unix 스트림 소켓으로 보낸다.

기본 전송("queue")은 모든 수집 프로세스가 파이프 하나에 쓰고 취수 스레드 하나가 읽는다: 한 건(평균 수백 KiB)을 64 KiB 파이프 조각으로
여러 번 읽어 BytesIO 에 모으고 통째로 pickle.loads 하는 일이 전부 그 스레드 하나(와 GIL)에 걸린다. Vast 4×4090(수집 88 프로세스)에서
100 만 스텝을 받는 데 약 55 초가 걸려 수집 프로세스 절반이 가득 찬 큐에 막혀 있었다.

여기서는
  - 보내는 쪽: 한 건을 "뼈대(pickle, 약 1–2 KiB) + 배열표 + numpy 배열의 원시 바이트"로 나눠 한 프레임으로 보낸다(배열은 pickle 스트림에
    들어가지 않고 persistent_id 의 번호로만 남는다). 뼈대는 큐와 같은 pickle 이라 dtype·shape·NaN·None·Ragged 의 복원 결과가 큐와 같다.
  - 받는 쪽: 연결마다 스레드 하나가 프레임 본문을 recv_into(MSG_WAITALL) 한 번으로 미리 잡은 버퍼에 받고(커널 복사 동안 GIL 을 놓는다),
    배열은 그 버퍼 위의 뷰로 복원한다(복사 없음, 쓰기 가능, 64 바이트 정렬). 복원(뼈대 pickle + 배열 뷰, 건당 약 0.06 ms)은 수신 스레드가 아니라
    버퍼에서 꺼내는 스레드(Feeder.get)가 한다: 수신 스레드는 GIL 을 거의 잡지 않는다.
  - 한 수집 프로세스의 건들은 한 연결·한 스레드를 지나므로 보낸 순서 그대로 도착한다(분단 제출의 단 순서 보존).
  - 역압: 취수 버퍼(건수 상한)가 차면 수신 스레드가 멈추고, 소켓 버퍼가 차서 보내는 쪽 send 가 막힌다. 받는 쪽이 쥐는 것은
    버퍼 상한 + 연결당 한 건이다.
  - 주소는 리눅스 추상 이름공간(파일이 없다): 어느 쪽이 어떻게 죽어도 남는 소켓 파일·공유 메모리가 없다.

오래 붙잡히는 작은 값(INBAND_KEYS: 학습 쪽 버퍼에 수백–수십만 개가 남는 표본)은 프레임 버퍼의 뷰가 되면 프레임 전체(수백 KiB)를
붙잡으므로 뼈대 안에 일반 pickle 로 넣어 제 메모리를 갖게 한다."""
from __future__ import annotations

import io
import os
import pickle
import queue
import socket
import struct
import sys
import threading
import time
import traceback

import numpy as np

MAGIC = b"STJ1"
_HDR = struct.Struct("<4sIQQ")      # 매직, 대역 외 배열 수, 뼈대 바이트 수, 본문 바이트 수
ALIGN = 64                          # 본문 안에서 각 배열의 시작 정렬(받는 쪽 버퍼도 이 경계에 맞춘다)
MAX_BODY = 1 << 36                  # 이보다 큰 본문은 프로토콜 오류로 본다
POLL = 0.25                         # 받는 쪽이 정지 신호를 확인하는 주기(초)
INBAND_KEYS = ("wp", "phi_label", "surv_ragged", "surv_det")
_PAD = bytes(ALIGN)
IOV_MAX = 512                       # sendmsg 한 번에 넘기는 조각 수(리눅스 한도 1024)
# 대역 외로 보내는 배열의 dtype(고정 표의 번호로 싣는다). 그 밖의 dtype·3 차원 이상·0 차원·빈 배열·C 연속이 아닌 배열·ndarray 의 하위 클래스는
# 뼈대 안에 일반 pickle 로 들어간다(값은 같고 복사만 한 번 더 한다)
_DTYPES = [np.dtype(c) for c in ("?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8")]
_CODE = {d: i for i, d in enumerate(_DTYPES)}
_ITEM = [d.itemsize for d in _DTYPES]
_ndarray, _frombuffer = np.ndarray, np.frombuffer


def _up(n: int) -> int:
    return (n + ALIGN - 1) & -ALIGN


class _Pickler(pickle.Pickler):
    """뼈대용: 대역 외로 보낼 배열을 만나면 self.arrays 에 모으고 스트림에는 번호만 남긴다."""

    def persistent_id(self, o):
        if type(o) is not _ndarray:
            return None
        if o.dtype not in _CODE or not 0 < o.ndim < 3 or not o.size or not o.flags.c_contiguous:
            return None
        i = self.seen.get(id(o))       # 같은 배열이 두 번 나오면 복원해도 같은 객체다(pickle 의 메모와 같다)
        if i is None:
            i = self.seen[id(o)] = len(self.arrays)
            self.arrays.append(o)
        return i


class _Own:
    """INBAND_KEYS 의 값: 제 프레임으로 한 번 더 싸서 싣는다. 복원하면 원래 객체가 그 자리에 바로 들어가고, 그 안의 배열은 건의 프레임이 아니라
    제 (작은) 버퍼를 본다."""
    __slots__ = ("raw",)

    def __init__(self, value):
        self.raw = _frombuffer(b"".join(encode_parts(value)), np.uint8)

    def __reduce__(self):
        return decode_frame, (self.raw,)


def encode_parts(item) -> list:
    """한 건(("traj", rank, dict) 또는 ("error", rank, 문자열))을 프레임 하나로: 이어 붙이면 프레임이 되는 바이트 조각들(배열은 복사하지 않고
    그 메모리를 그대로 가리킨다). 본문 = 배열표(배열마다 u64 × 3: dtype 번호 | 차원 수 << 8, 첫 차원, 둘째 차원) + 뼈대 + 정렬한 배열들."""
    if type(item) is tuple and len(item) == 3 and type(item[2]) is dict and any(item[2].get(k) for k in INBAND_KEYS):
        item = (item[0], item[1], {k: _Own(v) if k in INBAND_KEYS and v else v for k, v in item[2].items()})
    f = io.BytesIO()
    p = _Pickler(f)      # multiprocessing.Queue(ForkingPickler)와 같은 기본 프로토콜: 뼈대에 남는 값의 복원 결과가 큐와 같다
    p.arrays, p.seen = arrays, _ = [], {}
    p.dump(item)
    skel = f.getvalue()
    table = []
    for a in arrays:
        table += (_CODE[a.dtype] | a.ndim << 8, a.shape[0], a.shape[1] if a.ndim == 2 else 0)
    off = 24 * len(arrays) + len(skel)
    parts = [b"", struct.pack(f"<{len(table)}Q", *table), skel]
    for a in arrays:
        pad = _up(off) - off
        if pad:
            parts.append(_PAD[:pad])
        parts.append(memoryview(a).cast("B"))
        off += pad + a.nbytes
    parts[0] = _HDR.pack(MAGIC, len(arrays), len(skel), off)
    return parts


def encode(item) -> bytes:
    return b"".join(encode_parts(item))


def alloc_body(n: int) -> memoryview:
    """본문 n 바이트를 받을 쓰기 가능한 버퍼(시작 주소가 ALIGN 의 배수, 0 으로 채우지 않는다)."""
    base = np.empty(n + ALIGN, np.uint8)
    shift = -base.__array_interface__["data"][0] % ALIGN
    return memoryview(base)[shift:shift + n]


def decode(narr: int, skel_len: int, body: memoryview):
    """encode 의 본문 → 원래 건. 대역 외 배열은 body 위의 뷰다(body 가 쓰기 가능하면 배열도 쓰기 가능, 시작이 ALIGN 에 맞는다)."""
    table = struct.unpack_from(f"<{3 * narr}Q", body, 0)
    off = 24 * narr
    skel = body[off:off + skel_len]
    off += skel_len
    arrays = []
    for i in range(0, 3 * narr, 3):
        code, d0, d1 = table[i], table[i + 1], table[i + 2]
        off = (off + ALIGN - 1) & -ALIGN
        k = code & 255
        if code >> 8 == 1:
            arrays.append(_frombuffer(body, _DTYPES[k], d0, off))
            off += d0 * _ITEM[k]
        else:
            arrays.append(_frombuffer(body, _DTYPES[k], d0 * d1, off).reshape(d0, d1))
            off += d0 * d1 * _ITEM[k]
    if off != len(body):
        raise ValueError(f"궤적 프레임 길이가 맞지 않는다(본문 {len(body)}, 해석한 끝 {off})")
    up = pickle.Unpickler(io.BytesIO(skel))
    up.persistent_load = arrays.__getitem__
    return up.load()


def decode_frame(frame):
    """encode 가 만든 프레임 전체(바이트열류)를 복원한다. 본문을 제 버퍼로 한 번 복사한다(실제 수신은 serve 가 머리와 본문을 따로 받는다)."""
    frame = memoryview(frame)
    magic, narr, skel_len, n = _HDR.unpack_from(frame, 0)
    if magic != MAGIC or n != len(frame) - _HDR.size:
        raise ValueError("궤적 프레임 머리가 맞지 않는다")
    body = alloc_body(n)
    body[:] = frame[_HDR.size:]
    return decode(narr, skel_len, body)


class Frame:
    """받은 프레임 하나(아직 복원하지 않은 본문). 수신 스레드는 받기만 하고(GIL 을 거의 잡지 않는다), 복원은 꺼내 쓰는 스레드가 load() 로 한다:
    수신 스레드 여럿이 건마다 GIL 을 주고받으며 복원하면 건당 GIL 시간이 3 배쯤 든다(8 코어 실측, 수신 스레드 8: 226 → 약 70 μs)."""
    __slots__ = ("narr", "skel_len", "body")

    def __init__(self, narr: int, skel_len: int, body: memoryview):
        self.narr, self.skel_len, self.body = narr, skel_len, body

    def load(self):
        """원래 건을 돌려준다. 복원에 실패하면 학습 쪽이 알 수 있게 오류 건을 돌려준다."""
        try:
            return decode(self.narr, self.skel_len, self.body)
        except Exception:
            return ("error", -1, traceback.format_exc())


class TrajSock:
    """소켓 전송의 양 끝을 잇는 주소. 수집 프로세스에는 큐 자리에 그대로 넘긴다(put / cancel_join_thread, 프로세스마다 제 연결을 연다);
    받는 쪽은 prep.Feeder 가 listen() 으로 연다. 직렬화하면 주소만 간다."""

    def __init__(self, name: str | None = None):
        if not sys.platform.startswith("linux"):
            raise RuntimeError("traj_transport=sock 은 리눅스(Unix 소켓의 추상 이름공간)에서만 쓴다")
        self.addr = "\0" + (name or f"sts2traj_{os.getpid()}_{os.urandom(6).hex()}")
        self._reset()

    def _reset(self) -> None:
        self._sock = None
        self._item = None       # 보내는 중인 건(put 이 시간 초과로 나갔다가 같은 건으로 다시 불리면 이어 보낸다)
        self._parts = None      # 그 건의 프레임 조각(encode_parts)
        self._todo = None       # 아직 안 보낸 조각(이 연결에서); None 이면 프레임의 처음부터

    def __getstate__(self):
        return {"addr": self.addr}

    def __setstate__(self, state):
        self.addr = state["addr"]
        self._reset()

    # ---- 받는 쪽
    def listen(self) -> socket.socket:
        lis = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            lis.bind(self.addr)
            lis.listen(4096)
        except BaseException:
            lis.close()
            raise
        return lis

    # ---- 보내는 쪽(수집 프로세스)
    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._todo = None       # 끊긴 연결에 보내다 만 프레임은 받는 쪽이 버린다: 새 연결에서 처음부터 다시 보낸다

    def put(self, item, timeout: float | None = None) -> None:
        """한 건을 보낸다. 받는 쪽이 밀려 timeout 초 안에 다 못 보내면 queue.Full(multiprocessing.Queue.put 과 같다); 같은 건으로 다시 부르면
        이어서 보낸다(그 사이에 건의 배열을 고치면 안 된다: 복사하지 않고 그 메모리를 바로 보낸다). 받는 쪽이 아직(또는 이제) 없으면 다시 연결을
        시도하며 같은 식으로 기다린다. timeout 이 None 이면 다 보낼 때까지 기다리되, 연결할 곳이 없는데 부모 프로세스도 없으면 그만둔다."""
        deadline = None if timeout is None else time.monotonic() + timeout
        if self._item is not item:
            if self._todo is not None:
                self._drop()        # 앞의 건을 보내다 말았다(정지 등): 스트림이 프레임 중간이라 이 연결은 못 쓴다
            self._parts, self._item = [memoryview(p) for p in encode_parts(item)], item
        while True:
            wait = None if deadline is None else deadline - time.monotonic()
            if wait is not None and wait <= 0:
                raise queue.Full
            try:
                if self._sock is None:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)     # 커널이 wmem_max 로 깎는다
                        s.settimeout(wait)
                        s.connect(self.addr)
                    except BaseException:
                        s.close()
                        raise
                    self._sock = s
                self._sock.settimeout(wait)
                if self._todo is None:
                    self._todo = list(self._parts)
                todo = self._todo
                while todo:
                    sent = self._sock.sendmsg(todo[:IOV_MAX])
                    i = 0
                    while sent and sent >= len(todo[i]):
                        sent -= len(todo[i]); i += 1
                    del todo[:i]
                    if sent:
                        todo[0] = todo[0][sent:]
                self._item = self._parts = self._todo = None
                return
            except TimeoutError:
                raise queue.Full from None
            except OSError:         # 받는 쪽이 아직 없다 / 끊겼다
                self._drop()
                if deadline is None and os.getppid() == 1:
                    return
                time.sleep(0.05 if wait is None else max(0.0, min(0.05, deadline - time.monotonic())))

    def cancel_join_thread(self) -> None:      # multiprocessing.Queue 와 같은 자리에서 불린다: 보내는 쪽 연결을 닫는다
        self._drop()
        self._item = self._parts = None

    close = cancel_join_thread


def _recv_exact(conn: socket.socket, view: memoryview, stop: threading.Event) -> bool:
    """view 를 꽉 채워 받는다. 연결이 끊기거나 정지 신호가 오면 거짓. conn 은 SO_RCVTIMEO 를 건 블로킹 소켓이다:
    MSG_WAITALL 이라 본문 전체가 시스템 호출 한 번(GIL 을 놓은 채)으로 들어오고, POLL 초마다 깨어 정지 신호를 본다."""
    got, n = 0, len(view)
    while got < n:
        try:
            r = conn.recv_into(view[got:], n - got, socket.MSG_WAITALL)
        except (BlockingIOError, InterruptedError):
            if stop.is_set():
                return False
            continue
        except OSError:
            return False
        if r == 0:
            return False
        got += r
    return True


def _reader(conn: socket.socket, deliver, stop: threading.Event) -> None:
    head = memoryview(bytearray(_HDR.size))
    try:
        while not stop.is_set():
            if not _recv_exact(conn, head, stop):
                return
            start = time.perf_counter()
            magic, nbuf, skel_len, n = _HDR.unpack(head)
            if magic != MAGIC or n > MAX_BODY or 24 * nbuf + skel_len > n:
                deliver(("error", -1, f"궤적 소켓: 프레임 머리가 맞지 않는다(매직 {magic!r}, 버퍼 {nbuf}, 뼈대 {skel_len}, 본문 {n})"), 0.0)
                return
            body = alloc_body(n)
            if not _recv_exact(conn, body, stop):      # 보내다 끊긴 프레임(수집 프로세스 종료)은 버린다
                return
            item = Frame(nbuf, skel_len, body)
            del body
            if not deliver(item, time.perf_counter() - start):
                return
    except Exception:       # 버퍼를 못 잡는 등: 학습 쪽이 알 수 있게 오류 건으로 넘긴다
        deliver(("error", -1, traceback.format_exc()), 0.0)
    finally:
        conn.close()


def serve(lis: socket.socket, deliver, stop: threading.Event) -> None:
    """받는 쪽 주 루프(취수 스레드): 연결을 받아 연결마다 수신 스레드를 하나씩 띄운다. deliver(Frame 또는 오류 건, 받는 데 든 초) 는 그것을 취수 버퍼에
    넣고 참을 돌려준다(정지되면 거짓); Frame 은 꺼내 쓰는 쪽이 load() 로 복원한다. stop 이 서면 듣는 소켓을 닫고 수신 스레드가 모두 끝나기를 기다린 뒤 돌아온다(POLL 의 몇 배 안)."""
    readers: list[threading.Thread] = []
    lis.settimeout(POLL)
    try:
        while not stop.is_set():
            try:
                conn, _ = lis.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("@ll", 0, int(POLL * 1e6)))
            th = threading.Thread(target=_reader, args=(conn, deliver, stop), daemon=True, name="feeder-conn")
            th.start()
            readers = [t for t in readers if t.is_alive()]
            readers.append(th)
    finally:
        lis.close()
        for th in readers:
            th.join()
