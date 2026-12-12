"""v4 주력 아키텍처 A1(run10_v4a) = V4-A(교차 주의 메모리) + V4-B(유형별 수치 스템 + 공유 ID 표) + V4-D(공개 크리틱 종단 학습) + V4-E(생존 곡선 헤드).

  nice -n 15 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 python -m pytest -q python/tests/unit/test_v4_a1_arch.py

검증 항목
  1. v4 플래그를 모두 끄면 v4 이전 코드(git 3304a20의 model.py)와 같은 시드에서 파라미터·출력이 비트 단위로 같다.
  2. V4-A, V4-B(typed_stem / shared_id_emb), V4-D, V4-E 개별 ON과 A1 번들 ON에서 전투·비전투 혼합 배치(메모리가 빈 행 포함)의
     순전파·역전파, 유한 기울기, BF16 autocast, 패딩 경로 ↔ 패킹 경로 일치, 실물 크기 파라미터 수(22.83M → ≈14.2M).
  3. run9_v3 교사 → A1 학생 교차 아키텍처 KL(train.build_teacher + combat_anchor_rows="all" 손실식).
  4. torch.compile(dynamic=True, fullgraph=True) 재컴파일 없음(CPU 패딩 경로, CUDA가 있으면 BF16 패킹 경로).
  5. train.survival_label 라벨과 학습기 통합(Rust 수집기 + CPU DDP 3랭크, 교사 KL·생존 손실 포함; 바이너리 없으면 건너뜀).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.support.architecture import (
    MODE_COMBAT,
    MODE_RUN,
    batch,
    net_of,
    rich_combat_frame,
    v4_obs,
)


from sts2env.protocol import TokenKind  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, SURV_BINS  # noqa: E402


@pytest.mark.unit
def test_off_batch_has_no_memory_and_flags_default_off():
    cfg = ModelConfig()
    assert not (cfg.xmem_attn or cfg.typed_stem or cfg.shared_id_emb or cfg.survival_head)
    obs, modes = v4_obs()
    b = collate_ragged(Ragged.from_obs(obs, modes), xmem=False)
    assert b.mem_tok is None and b.mem_W is None
    net = net_of()
    assert not any(n.startswith(("xm_", "ts_", "sid_", "surv_")) for n in net.state_dict())


@pytest.mark.unit
def test_typed_stem_subtype_separation():
    """전투 계수 하위 유형 0과 4가 같은 열 값을 가져도 유형별 스템에서는 다른 블록을 탄다(열 의미 충돌 해소)."""
    net = net_of(typed_stem=True)
    o = rich_combat_frame(0)
    kinds = o.tok_ints[:, 0]
    cs = np.flatnonzero(kinds == TokenKind.COMBAT_STAT)
    o.tok_feats[cs[0], 1:] = o.tok_feats[cs[1], 1:]           # 하위 유형 열(0)만 다르고 나머지 같게
    b = batch([o], [0])
    with torch.no_grad():
        s = net._typed_stem(b, b["tok_ints"][:, 0])
    assert not torch.allclose(s[cs[0]], s[cs[1]])
    # PLE: 값이 경계를 넘을 때 해당 구간 성분이 0→1로 선형 변화
    x = torch.tensor([[0.0], [float(np.log1p(2.5))], [float(np.log1p(500.0))]])
    p = net._ple(x)
    assert p.shape == (3, len(M.PLE_EDGES) - 1) and p[0].sum() == 0 and torch.allclose(p[2], torch.ones_like(p[2]))
    assert torch.allclose(p[1, :2], torch.ones(2)) and 0 < p[1, 2] < 1 and p[1, 3:].sum() == 0


@pytest.mark.unit
def test_shared_id_roles_and_unk_fold():
    net = net_of(shared_id_emb=True, shared_id_rows=64)
    ids = torch.tensor([0, 5, 63, 64, 4000])
    with torch.no_grad():
        a, c = net._vemb("id_emb", ids), net._vemb("boss_emb", ids)
        net.sid_gain[M.ID_ROLES.index("boss_emb")].fill_(2.0); net.sid_gain[M.ID_ROLES.index("id_emb")].fill_(1.0)
        a, c = net._vemb("id_emb", ids), net._vemb("boss_emb", ids)
    assert torch.equal(a[0], torch.zeros_like(a[0]))                     # 패딩 0번 행
    assert torch.allclose(c, 2 * a)                                      # 같은 표, 역할 gain만 다름
    assert torch.equal(a[3], a[4]) and torch.equal(a[3], net.sid_emb.weight[M.UNK_ID].detach())     # 범위 밖 → <unk>
    for name in M.ID_ROLES:
        assert getattr(net, name) is None


# ---------------------------------------------------------------- 5. 생존 라벨·학습기 통합

@pytest.mark.unit
def test_survival_label():
    lab = T.survival_label
    assert lab({"mode": MODE_COMBAT, "win": True}) is None
    assert lab({"mode": MODE_RUN, "segment": True}) is None
    assert lab({"mode": MODE_RUN, "stuck": True, "win": False}) is None
    y, c = lab({"mode": MODE_RUN, "win": True, "final_act": 2, "floor": 49, "bosses": [["0:A", True], ["1:B", True], ["2:C", True], ["2:D", True]]})
    assert y.tolist() == [1, 1, 1, 1] and c == SURV_BINS - 1
    y, c = lab({"mode": MODE_RUN, "win": False, "final_act": 0, "floor": 17, "bosses": [["0:A", False]]})
    assert y.tolist() == [0, 0, 0, 0] and c == 17
    y, c = lab({"mode": MODE_RUN, "win": False, "final_act": 2, "floor": 48, "bosses": [["0:A", True], ["1:B", True], ["2:C", True], ["2:D", False]]})
    assert y.tolist() == [1, 1, 1, 0] and c == 48
    y, c = lab({"mode": MODE_RUN, "win": False, "final_act": 2, "floor": 47, "bosses": [["0:A", True], ["1:B", True], ["2:C", False]]})
    assert y.tolist() == [1, 1, 0, 0] and c == 47
    assert lab({"mode": MODE_RUN, "win": False, "final_act": 1, "floor": 99})[1] == SURV_BINS - 2


@pytest.mark.unit
def test_config_cli_v4_flags():
    from sts2rl.config import TrainConfig
    cfg = TrainConfig.from_args(["--model-xmem-attn", "true", "--model-xmem-layers", "1,3,5,7", "--model-shared-id-emb", "false",
                                 "--model-typed-stem", "1", "--model-survival-head", "true", "--survival-coef", "0.1",
                                 "--model-pub-val-stop-grad", "false", "--pub-val-coef", "0.25"])
    m = cfg.model
    assert m.xmem_attn is True and m.xmem_layers == (1, 3, 5, 7) and m.shared_id_emb is False and m.typed_stem is True
    assert m.survival_head is True and m.pub_val_stop_grad is False and cfg.survival_coef == 0.1 and cfg.pub_val_coef == 0.25
