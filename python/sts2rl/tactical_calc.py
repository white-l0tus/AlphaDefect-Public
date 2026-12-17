"""Rust 결정적 전술 계산기의 Python 쪽(트랙 B, 설계서 `design_rust_calc_tactical_20261210.md` 3.2·3.5·3.6절). ModelConfig.tactical_calc.

Rust 어댑터가 프레임 옆에 붙이는 전술 확장 블록 두 배열을 0 초기화한 잔차로 읽는다. 형식 27 프레임 바이트는 한 바이트도 바뀌지 않는다.

- glob_tc [G, 24] float32 (프레임당 1행, 전역 기록 glob_tok 순서로 펼친다): 0–22열은 `Linear(23, d)`, 23열은 v1에서 권능 번호 0–12, v2에서 권능 없는 공포 13까지 읽는다.
  전역 기록 임베딩에 더해진다(인코더 앞, `dc` 와 같은 자리) → 정책·V·V_pub 이 모두 본다.
- cand_tc [C, 16] float32 (후보 행 순서, 중복 제거 시 대표 행만): `Linear(16, d)` 로 후보 행동 임베딩에 더한다.
- v3(턴 탐색)는 cand_tc 끝에 3열이 더 붙어 [C, 19]·`Linear(19, d)` 다. 나머지는 v2 와 같다. v2 체크포인트는 새 3열을 0으로 늘려 싣는다
  (model_state.expand_tactical_state) → 올린 순간의 출력이 v2 와 비트 단위로 같다.
- 파라미터는 v1에서 52·d, 공포 공통 임베딩을 더한 v2에서 55·d, v3에서 58·d. 전부 0 초기화, 편향 없음 → 켜고 막 올린 순간의 출력은 꺼진 설정과 같다.

학습 옵티마이저에서는 `dc` 뒤 맨 끝 Adam 그룹 "tc"(optim_setup.TC_GROUP), Muon 제외(`tc.`).
`tactical_calc=0` 이면 collate_ragged 는 이 모듈의 계산을 하지 않고 Batch 의 두 필드는 None 이다(기존 배치와 비트 단위로 같다).

블록 마스킹(절제, 설계서 6.4절): `BLOCKS` 의 이름으로 입력 일부를 0으로 가린다(`zero_blocks`). 평가 계약의 `tc_zero` 와 collate_ragged 의 `tc_zero` 인자가 쓴다.
블록 드롭(`drop_frames`): 학습 수집에서 프레임 단위로 블록을 0으로 만든다(v2·v3는 23열 유지)(설계서 3.7절, TrainConfig.tac_drop_p).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from sts2env.protocol import TAC_CAND, TAC_CAND_TURN, TAC_GLOB, TAC_VERS, ActionKind, tac_cand_width

GLOB_TC, CAND_TC, N_DOM = TAC_GLOB, TAC_CAND, 13       # 24, 16, 권능 번호 0(없음)–12
GLOB_LIN = GLOB_TC - 1                                  # 0–22열은 선형, 23열은 권능 임베딩 색인

# 절제 블록(설계서 6.4절 표): 이름 → (glob_tc 열 목록, cand_tc 열 목록, 포션 행 전체 가림)
BLOCKS: dict[str, tuple[tuple[int, ...], tuple[int, ...], bool]] = {
    "all": (tuple(range(GLOB_TC)), tuple(range(TAC_CAND_TURN)), False),      # v1·v2 블록(16열)에는 있는 열만 적용된다
    "survive": (tuple(range(2, 11)), tuple(range(5, 10)), False),
    "kill": (tuple(range(11, 16)), tuple(range(10, 14)), False),
    "potion_rows": ((), (), True),
    "dominion_corr": ((3, 21, 22), (3, 4, 6), False),
    "dominion_emb": ((23,), (), False),
}


def check_blocks(names) -> tuple[str, ...]:
    """절제 블록 이름 목록 검증(정렬·중복 제거한 튜플)."""
    names = tuple(sorted(set(names or ())))
    bad = [n for n in names if n not in BLOCKS]
    if bad:
        raise ValueError(f"알 수 없는 tc 절제 블록 {bad}: {sorted(BLOCKS)} 중에서 고른다")
    return names


def zero_blocks(glob: np.ndarray, cand: np.ndarray, cand_kind: np.ndarray, names) -> tuple[np.ndarray, np.ndarray]:
    """glob [G, 24]·cand [C, 16 또는 19] 의 사본에서 `names` 블록을 0으로 가린다. cand_kind = 후보 행의 동작 종류(cand_ints[:, 0])."""
    names = check_blocks(names)
    if not names:
        return glob, cand
    glob, cand = glob.copy(), cand.copy()
    for n in names:
        gc, cc, potion = BLOCKS[n]
        if gc:
            glob[:, list(gc)] = 0
        if cc:
            cand[:, [k for k in cc if k < cand.shape[1]]] = 0
        if potion:
            cand[np.asarray(cand_kind) == int(ActionKind.USE_POTION)] = 0
    return glob, cand


def drop_frames(glob: np.ndarray, cand: np.ndarray, cand_off: np.ndarray, p: float, rng: np.random.Generator, ver: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """프레임별로 확률 p 로 블록을 0으로 만든 사본(v2·v3는 23열 유지). glob [N, 24], cand [ΣM, 16 또는 19], cand_off [N+1]."""
    if not 0.0 <= p < 1.0:
        raise ValueError("tac_drop_p 는 [0, 1) 이어야 한다")
    drop = rng.random(len(glob)) < p
    if not drop.any():
        return glob, cand
    glob, cand = glob.copy(), cand.copy()
    glob[drop, :GLOB_LIN if ver >= 2 else None] = 0
    rows = np.repeat(drop, np.diff(cand_off))
    cand[rows] = 0
    return glob, cand


class TacticalCalcProj(nn.Module):
    """glob_tc → d(선형 23열 + 권능 임베딩), cand_tc → d. 모두 편향 없는 0 초기화(Linear 모듈이라 optim_setup.MUON_DENY_PREFIX 의 "tc." 로 Muon 에서 뺀다).
    0 초기화라 켜고 막 올린 순간 모든 출력이 tactical_calc=0 과 같고, 기울기는 입력 특징 × 상류 기울기로 곧바로 흐른다
    (Embedding 은 padding_idx=0: 권능 없음 행은 기울기를 받지 않아 0 으로 남는다 → 패딩 행·권능 없는 프레임의 기여가 정확히 0).
    생성 중에는 CPU 난수 상태를 보존한다(바깥 난수열이 꺼진 설정과 같다)."""

    def __init__(self, d: int, ver: int = 1):
        super().__init__()
        if ver not in TAC_VERS:
            raise ValueError(f"전술 스키마 오류 {ver}")
        self.ver = ver
        with torch.random.fork_rng(devices=[]):
            self.glob = nn.Linear(GLOB_LIN, d, bias=False)
            self.cand = nn.Linear(tac_cand_width(ver), d, bias=False)
            self.dom = nn.Embedding(N_DOM if ver == 1 else 14, d, padding_idx=0)
            if ver >= 2:
                self.gm = nn.Embedding(2, d, padding_idx=0)
                nn.init.zeros_(self.gm.weight)
        nn.init.zeros_(self.glob.weight)
        nn.init.zeros_(self.cand.weight)
        nn.init.zeros_(self.dom.weight)

    @staticmethod
    def _need(b: dict, key: str) -> torch.Tensor:
        x = b.get(key)
        if x is None:
            raise RuntimeError(f"tactical_calc 망에는 {key} 가 있는 배치가 필요합니다(Rust 전술 확장 블록 + features.collate_ragged(tactical_calc=True) 또는 features.TACTICAL_CALC)")
        return x

    def glob_add(self, b: dict, dtype: torch.dtype) -> torch.Tensor:
        """[G, d]: 전역 기록 임베딩에 더할 양(b["glob_tok"] 순서). 권능 색인은 반올림 → clamp → long(데이터 의존 분기 없음: CUDA Graph 안전)."""
        x = self._need(b, "glob_tc").to(self.glob.weight.dtype)
        dom = x[:, GLOB_LIN].round()
        if self.ver == 1:  # v2의 권능 없는 공포 프레임을 기존 교사에 전달한다.
            dom = torch.where(dom == 13, torch.zeros_like(dom), dom)
        dom = dom.clamp(0, self.dom.num_embeddings - 1).long()
        out = self.glob(x[:, :GLOB_LIN]) + self.dom(dom)
        if self.ver >= 2:
            out = out + self.gm((dom > 0).long())
        return out.to(dtype)

    def cand_add(self, b: dict, act: torch.Tensor) -> torch.Tensor:
        """[C, d]: 후보 행동 임베딩에 더할 양."""
        x = self._need(b, "cand_tc")
        if x.shape[1] > self.cand.in_features:      # v3 학생의 배치를 읽는 v1·v2 교사: 앞 16열의 뜻은 모든 판에서 같다
            x = x[:, :self.cand.in_features]
        return self.cand(x.to(self.cand.weight.dtype)).to(act.dtype)


def dedup_violations(r, mode: str = "all") -> int:
    """중복 제거 묶음(`features.dedup_classes`) 안에서 cand_tc 행이 대표 행과 다른 후보 수(0 이어야 한다, 설계서 6.2절 "중복 제거 묶음 안의 cand_tc 행이 서로 같다").
    collate_ragged 는 대표 행의 cand_tc 만 남기므로 묶음 안 행이 다르면 정보가 조용히 사라진다. Rust 통합 테스트·센서스가 부른다."""
    from .features import dedup_classes
    if r.tac_cand is None:
        raise ValueError("tac_cand 가 없는 Ragged")
    cls = dedup_classes(r, mode)
    bad = ~np.all(r.tac_cand == r.tac_cand[cls], axis=1)
    return int(bad.sum())
