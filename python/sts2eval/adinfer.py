"""ADINFER 소켓 계약의 Python 쪽 상수와 도우미(설계서 3.3절). 전송 이벤트 루프는 Rust 배포본(`infer_server.py`)이 가진다.

- ADINFER1: 헬로 `b"ADINFER1" + (34, 22, 14)` u32 3개. 요청 = 프레임. tactical_calc 꺼진 체크포인트는 예전과 바이트 동일.
- ADINFER2: 헬로 `b"ADINFER2" + (34, 22, 14, 24, 16)` u32 5개. 요청 끝에 `f32[24]`(프레임 전역 블록)와 `f32[C × 16]`(후보 블록)이 더 붙는다.
  서버는 체크포인트의 `tactical_calc` 가 0이면 ADINFER1, 1과 2는 블록 폭이 같아 모두 ADINFER2로 뜬다. 클라이언트는 두 매직을 모두 받고 폭이 다르면 즉시 실패한다.
- 전송 계층이 `BatchPolicy.submit` 에 넘기는 프레임 튜플: 6개 `(header, tok_ints, tok_feats, tok_priv|None, cand_ints, cand_feats)`
  (ADINFER1) 또는 8개 `(…, tac_glob[24], tac_cand[C, 16])`(ADINFER2).
"""
from __future__ import annotations

import struct
from pathlib import Path

from sts2env.protocol import HEADER_INTS, TAC_CAND, TAC_GLOB

MAGIC1, MAGIC2 = b"ADINFER1", b"ADINFER2"
FRAME_WIDTHS = (HEADER_INTS, 22, 14)        # 프레임 헤더·기록 특징(형식 27)·후보 특징(형식 27) 폭


def hello(tactical_calc: int = 0) -> bytes:
    """서버가 접속자에게 보내는 헬로. 0 이면 예전 ADINFER1 과 바이트 동일."""
    if not tactical_calc:
        return MAGIC1 + struct.pack("<III", *FRAME_WIDTHS)
    return MAGIC2 + struct.pack("<IIIII", *FRAME_WIDTHS, TAC_GLOB, TAC_CAND)


def parse_hello(data: bytes) -> int:
    """헬로 바이트 → 전술 블록 유무(0/1). 스키마 판은 체크포인트에서 읽는다. 매직·폭이 다르면 ValueError."""
    if data[:8] == MAGIC1 and data[8:] == struct.pack("<III", *FRAME_WIDTHS):
        return 0
    if data[:8] == MAGIC2 and data[8:] == struct.pack("<IIIII", *FRAME_WIDTHS, TAC_GLOB, TAC_CAND):
        return 1
    raise ValueError(f"ADINFER 헬로 불일치: {data!r}")


def checkpoint_tactical_calc(path) -> int:
    """체크포인트 config.model.tactical_calc(0/1/2). 읽을 수 없는 파일(없음·형식 다름)은 0 으로 본다(ADINFER1, 예전 동작)."""
    try:
        import torch
        blob = torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)
        return int(blob["config"]["model"].get("tactical_calc", 0))
    except Exception:
        return 0
