"""ADINFER 소켓 계약의 Python 쪽 상수와 도우미(설계서 3.3절). 전송 이벤트 루프는 Rust 배포본(`infer_server.py`)이 가진다.

- ADINFER1: 헬로 `b"ADINFER1" + (34, 22, 14)` u32 3개. 요청 = 프레임. tactical_calc 꺼진 체크포인트는 예전과 바이트 동일.
- ADINFER2: 헬로 `b"ADINFER2" + (34, 22, 14, 24, 16)` u32 5개. 요청 끝에 `f32[24]`(프레임 전역 블록)와 `f32[C × 16]`(후보 블록)이 더 붙는다.
  서버는 체크포인트의 `tactical_calc` 가 0이면 ADINFER1, 1과 2는 블록 폭이 같아 모두 ADINFER2로 뜬다. 클라이언트는 두 매직을 모두 받고 폭이 다르면 즉시 실패한다.
  스키마 v3(턴 탐색)는 후보 블록 폭이 19이고, 폭 뒤에 `b"TACV"`, u32 3, u32 노드 상한이 반드시 이어진다(클라이언트가 그 상한으로 탐색한다).
- 전송 계층이 `BatchPolicy.submit` 에 넘기는 프레임 튜플: 6개 `(header, tok_ints, tok_feats, tok_priv|None, cand_ints, cand_feats)`
  (ADINFER1) 또는 8개 `(…, tac_glob[24], tac_cand[C, 16 또는 19])`(ADINFER2).
"""
from __future__ import annotations

import struct
from pathlib import Path

from sts2env.protocol import HEADER_INTS, TAC_CAP, TAC_GLOB, TAC_VER_TURN, check_tac_cap, tac_cand_width

MAGIC1, MAGIC2, MAGIC_VER = b"ADINFER1", b"ADINFER2", b"TACV"
FRAME_WIDTHS = (HEADER_INTS, 22, 14)        # 프레임 헤더·기록 특징(형식 27)·후보 특징(형식 27) 폭


def hello(tactical_calc: int = 0, cap: int = TAC_CAP) -> bytes:
    """서버가 접속자에게 보내는 헬로. 0 이면 예전 ADINFER1 과 바이트 동일. cap 은 v3 에서만 쓴다."""
    if not tactical_calc:
        return MAGIC1 + struct.pack("<III", *FRAME_WIDTHS)
    dims = MAGIC2 + struct.pack("<IIIII", *FRAME_WIDTHS, TAC_GLOB, tac_cand_width(tactical_calc))
    return dims if tactical_calc < TAC_VER_TURN else dims + MAGIC_VER + struct.pack("<II", tactical_calc, check_tac_cap(cap))


def parse_hello(data: bytes) -> int:
    """헬로 바이트 → 전술 블록 유무(0/1). v1·v2 의 판은 체크포인트에서 읽고, 폭이 다른 v3 만 3을 돌려준다. 매직·폭이 다르면 ValueError."""
    if data[:8] == MAGIC1 and data[8:] == struct.pack("<III", *FRAME_WIDTHS):
        return 0
    if data == hello(1):
        return 1
    if len(data) == 40 and data[:36] == hello(TAC_VER_TURN)[:36] and _cap_ok(struct.unpack("<I", data[36:])[0]):
        return TAC_VER_TURN
    raise ValueError(f"ADINFER 헬로 불일치: {data!r}")


def _cap_ok(cap: int) -> bool:
    try:
        return bool(check_tac_cap(cap))
    except ValueError:
        return False


def checkpoint_hello(path) -> bytes:
    """이 체크포인트를 실은 서버가 보낼 헬로. 읽을 수 없는 파일은 ADINFER1 로 본다(예전 동작)."""
    tac, cap = _checkpoint_tactical(path)
    return hello(tac, cap)


def checkpoint_tactical_calc(path) -> int:
    """체크포인트 config.model.tactical_calc(0/1/2/3). 읽을 수 없는 파일(없음·형식 다름)은 0 으로 본다(ADINFER1, 예전 동작)."""
    return _checkpoint_tactical(path)[0]


def _checkpoint_tactical(path) -> tuple[int, int]:
    """(스키마 판, 노드 상한)."""
    try:
        import torch
        cfg = torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)["config"]
        return int(cfg["model"].get("tactical_calc", 0)), int(cfg.get("tactical_calc_cap", TAC_CAP))
    except Exception:
        return 0, TAC_CAP
