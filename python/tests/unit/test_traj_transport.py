"""궤적 전송(TrainConfig.traj_transport = "sock", sts2rl/traj_transport.py)의 테스트.

  python -m pytest -q python/tests/unit/test_traj_transport.py

엔진·그래픽 카드 없이(합성 궤적, tests.support.batches의 도구를 빌린다) 다음을 본다:
  - 부호화 → 복원이 multiprocessing.Queue 가 주는 것(pickle 왕복)과 모든 키·dtype·shape·NaN 비트·None·Ragged(surv_ragged)·phi_label·prof·오류 건에서 같다
  - 대역 외 배열은 쓰기 가능·64 바이트 정렬, INBAND_KEYS 의 값은 프레임 버퍼를 붙잡지 않는다
  - Feeder(TrajSock): 연결(수집 프로세스)별 순서 보존, 역압(버퍼가 차면 보내는 쪽이 queue.Full, 이어 보내도 빠지거나 겹치지 않는다),
    2 초 안의 정지, 보내다 끊긴 프레임·죽은 수집 프로세스·깨진 머리·받는 쪽 재시작
  - collect_and_prep / PrepProcessPipeline(async_prep_proc)의 결과가 큐 대역과 비트 단위로 같다
  - 남는 소켓(추상 이름·파일 서술자)·스레드·공유 메모리가 없다
STS2_TRAJ_PKL 에 녹화한 실제 궤적(tools/perf/traj_transport_bench.py --record)을 주면 그것으로도 왕복을 대조한다.
"""
from __future__ import annotations
import sys

import numpy as np
import pytest

from tests.support.traj_transport import (  # noqa: F401
    no_leaks,
    rich_items,
    strict_same,
    via_queue,
)

from sts2rl import traj_transport as TT  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unix 소켓의 추상 이름공간은 리눅스 전용")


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


# ---------------------------------------------------------------- Feeder(TrajSock)

@pytest.mark.unit
def test_config_default_and_validation():
    assert TrainConfig().traj_transport == "queue"
    assert TrainConfig.from_args(["--traj-transport", "sock"]).traj_transport == "sock"
    bad = TrainConfig(); bad.traj_transport = "pipe"
    with pytest.raises(SystemExit, match="traj_transport"):
        T.check_entry(bad)
