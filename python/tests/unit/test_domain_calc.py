"""Proposal 3 도메인 계산기(ModelConfig.domain_calc, sts2rl/domain_calc.py).

- 끈 설정: collate_ragged 결과가 비트 단위로 같고 계산기 모듈을 부르지 않는다(glob_dc·cand_dc 는 None)
- 특징 값: 2단계 초기하(재섞기 포함)·사본 수를 손으로 센 값과 대조, 특권 열(tok_priv) 불변, 중복 제거와 행 수 일치
- 0단계 항등: 끈 검사점을 켠 망에 실으면 logits·value·phi·v_pub·v_pub_hl 이 fp32 에서 정확히 같다(합성 망 + 실물 v5200_full.pt)
- 무손실 재개: dc 는 pub_hl 뒤 Adam 꼬리 그룹, Muon 밖. opt·opt_sf·muon(sf) 상태가 비트 단위로 보존된다(합성 + 실물 v5200 실제 재개 경로)
- 기울기: 0 초기화 사영에도 역전파 한 번에 dc.* 기울기가 0이 아니다
- CUDAGraphActorRunner 의 정적 버퍼(CPU)와 원본 순전파의 패리티, 패킹 주의 경로(학습기 fast)의 패리티
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tests.support.domain import (  # noqa: F401
    MODE_COMBAT,
    MODE_RUN,
    _combat,
    _ids,
    _net,
    _obs,
    _ooc_card_frame,
    _restore_globals,
)


from sts2env.protocol import Zone  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from tests.support.frames import card, make_obs, END, select_frame, strikes_frame  # noqa: E402


@pytest.mark.unit
def test_next_hand_hypergeometric():
    X, Y, _ = _ids()
    atk = lambda z, **f: card(X, z, f0=1.0, f5=6.0, f6=0.0, **f)
    blk = lambda z, **f: card(Y, z, f0=1.0, f5=0.0, f6=5.0, **f)
    # A: 뽑을 더미 5장(방어 스킬 2, 공격 3)에서 3장: P(방어 ≥ 1) = 1 − C(3,3)/C(5,3) = 0.9, P(공격 ≥ 1) = 1(비표적 2장 < 3)
    a = make_obs([blk(Zone.DRAW), blk(Zone.DRAW)] + [atk(Zone.DRAW)] * 3, [END])
    a.header[33] = 3
    # B: 뽑을 더미 2장(공격) → 재섞기: 버린 더미 4장(방어 2) + 보존 아닌 손패 방어 1장 = 5장(방어 3)에서 2장
    #    P0 = C(2,2)/C(5,2) = 0.1 → P(방어 ≥ 1) = 0.9; 보존(f10) 손패 방어는 재섞기에 들지 않는다
    b = make_obs([atk(Zone.DRAW)] * 2 + [blk(Zone.DISCARD)] * 2 + [atk(Zone.DISCARD)] * 2 + [blk(Zone.HAND), blk(Zone.HAND, f10=1.0)], [END])
    b.header[33] = 4
    g = collate_ragged(Ragged.from_obs([a, b], np.zeros(2, np.int64)), domain_calc=True).glob_dc
    np.testing.assert_allclose(g[0, :3], [0.9, 1.0, 0.9], atol=1e-6)
    np.testing.assert_allclose(g[0, 5], np.log1p(3 * 10 / 5) / 4, atol=1e-6)         # 기대 방어 = 3 × 평균(2 × 5 / 5)
    assert g[0, 12] == 0 and g[0, 19] == 1 and g[0, 18] == pytest.approx(0.3)
    np.testing.assert_allclose(g[1, 0], 0.9, atol=1e-6)
    assert g[1, 12] == 1                                                              # 재섞기
    np.testing.assert_allclose(g[1, 5], np.log1p(2 * 0 + 2 * (3 * 5) / 5) / 4, atol=1e-6)
    # 다음 손패 0장이면 확률 0, 전투 밖이면 0–19 전부 0
    a.header[33] = 0
    sel = select_frame()
    g2 = collate_ragged(Ragged.from_obs([a, sel], np.array([0, 1])), domain_calc=True).glob_dc
    assert np.all(g2[0, :5] == 0) and np.all(g2[1, :20] == 0)


@pytest.mark.unit
def test_deck_curve_and_candidate_copies():
    X, Y, _ = _ids()
    o = _ooc_card_frame()
    b = collate_ragged(Ragged.from_obs([o], np.array([MODE_RUN])), domain_calc=True)
    cd = b.cand_dc
    # 제시된 X: 덱 사본 3(강화 1) → 미강화 2/5, 강화 1/5, 전체 3/5, 같은 유형(공격) 3/4, 유효
    np.testing.assert_allclose(cd[0, [0, 1, 2, 3, 7]], [0.4, 0.2, 0.6, 0.75, 1.0], atol=1e-6)
    # 덱의 강화된 X 자신: 자기를 빼고 사본 2(강화 0), 같은 유형 2/3
    np.testing.assert_allclose(cd[1, [0, 1, 2, 3, 7]], [0.4, 0.0, 0.4, 2 / 3, 1.0], atol=1e-6)
    assert np.all(cd[2] == 0)                                                         # 카드가 아닌 후보
    g = b.glob_dc[0]
    # 덱 4장(공격 3·방어 1)에서 5장(=4장 전부): P(방어 0) = 0, P(공격 0) = 0; 강화 비율 1/4
    assert g[26] == 0 and g[27] == 0 and g[30] == pytest.approx(0.25)
    assert np.all(g[:20] == 0)
    # 전투 중 프레임의 후보는 0
    cb = collate_ragged(Ragged.from_obs([_combat()], np.array([MODE_COMBAT])), domain_calc=True).cand_dc
    assert np.all(cb == 0)


@pytest.mark.unit
def test_public_only_and_dedup_rows():
    obs, modes = _obs()
    r = Ragged.from_obs(obs, modes)
    base = collate_ragged(r, domain_calc=True)
    rng = np.random.default_rng(0)
    r2 = dataclasses.replace(r, tok_priv=rng.random(r.tok_priv.shape).astype(np.float32) * 7)      # 뽑기 순서·예추첨 등 특권 열
    alt = collate_ragged(r2, domain_calc=True)
    assert np.array_equal(base.glob_dc, alt.glob_dc) and np.array_equal(base.cand_dc, alt.cand_dc)
    # 중복 제거: 대표 후보만 남고 cand_dc 행도 같이 거른다
    s = Ragged.from_obs([strikes_frame(), _ooc_card_frame()], np.array([MODE_COMBAT, MODE_RUN]))
    full, dd = collate_ragged(s, domain_calc=True), collate_ragged(s, domain_calc=True, dedup="all")
    assert len(dd.cand_dc) == len(dd.cand_step) < len(full.cand_dc)
    keep = FEAT.dedup_classes(s, "all")
    assert np.array_equal(dd.cand_dc, full.cand_dc[keep == np.arange(len(keep))])


@pytest.mark.unit
def test_contract_and_teacher_flags():
    from sts2eval.contract import EvalContract
    net = _net(0, dc=False)
    cfg = TrainConfig(model=net.cfg)
    blob = {"config": cfg.to_dict(), "obs_format": 27, "version": 1}
    c0 = EvalContract.from_checkpoint(blob)
    assert "domain_calc" not in c0.as_dict() and c0.collate_kwargs()["domain_calc"] is False
    blob1 = {**blob, "config": {**blob["config"], "model": {**blob["config"]["model"], "domain_calc": True}}}
    c1 = EvalContract.from_checkpoint(blob1)
    assert c1.as_dict()["domain_calc"] is True and c1.collate_kwargs()["domain_calc"] is True and c1.fingerprint() != c0.fingerprint()
    # 교사 생성이 학생의 조립 전역값을 바꾸지 않는다
    from sts2rl.ckpt_io import build_teacher
    FEAT.DOMAIN_CALC = True
    student = dataclasses.replace(net.cfg, domain_calc=True)
    build_teacher({"config": {"model": dataclasses.asdict(net.cfg)}, "state": net.state_dict()}, student, "cpu")
    assert FEAT.DOMAIN_CALC is True
    with pytest.raises(SystemExit):
        build_teacher({"config": {"model": {**dataclasses.asdict(net.cfg), "domain_calc": True}}, "state": {}}, net.cfg, "cpu")
