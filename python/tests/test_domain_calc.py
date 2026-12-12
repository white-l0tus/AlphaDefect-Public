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
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone  # noqa: E402
from sts2rl import domain_calc as DC  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import optim_setup as O  # noqa: E402
from sts2rl.actor_cg import CUDAGraphActorRunner  # noqa: E402
from sts2rl.ckpt_io import load_resume_weights, save_checkpoint  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402
from sts2rl.muon import Muon, select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
from test_action_dedup import card, make_obs, END, select_frame, strikes_frame  # noqa: E402
from test_cand_attn import _train_groups, mixed_obs, packed_cpu, randomize_zero  # noqa: E402
from test_public_value_hl import assert_identical  # noqa: E402
from test_v4_a1_arch import A1, RUN9, SMALL, bare_frame, deck_only_frame, rich_combat_frame  # noqa: E402

MODE_COMBAT, MODE_RUN = 0, 1
CKPT = Path(os.environ.get("STS2_DC_CKPT", Path.home() / "refactor_gate_cache" / "ckpt" / "v5200_full.pt"))
OUT_KEYS = ("v_pub", "v_pub_hl", "aux", "surv", "g")


@pytest.fixture(autouse=True)
def _restore_globals():
    """PolicyValueNet 생성이 바꾸는 조립 전역값(ATTEND·XMEM·DOMAIN_CALC)을 테스트마다 되돌린다."""
    saved = FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC
    yield
    FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC = saved


def _ids():
    """내용 목록에서 유형이 확실한 카드 ID(공격·스킬·저주, 기본 카드 아님)."""
    typ, _rar, junk = DC.card_tables()
    pick = lambda t: int(np.flatnonzero((typ == t) & ~junk)[0]) if t not in (DC.T_CURSE,) else int(np.flatnonzero(typ == t)[0])
    return pick(DC.T_ATTACK), pick(DC.T_SKILL), pick(DC.T_CURSE)


def _combat(hand_next=5, seed=0):
    o = rich_combat_frame(seed)
    o.header[31] = o.header[33] = hand_next
    return o


def _ooc_card_frame():
    """전투 밖 카드 보상: 덱에 공격 X 3장(1장 강화)·스킬 Y 1장, 제시된 X 1장. 후보 = X 고르기, 덱의 강화된 X 고르기, 건너뛰기."""
    X, Y, _ = _ids()
    cards = [card(X, Zone.DECK, f3=1.0), card(X, Zone.DECK), card(X, Zone.DECK), card(Y, Zone.DECK, f0=2.0, f5=0.0, f6=5.0),
             card(X, Zone.OFFER)]
    cands = [(ActionKind.PICK_CARD_REWARD, ("card", 4), None, X, None), (ActionKind.SELECT_CARD, ("card", 0), None, 0, None),
             (ActionKind.CARD_REWARD_ALT, None, None, 0, None)]
    return make_obs(cards, cands, decision=DecisionKind.CARD_REWARD, in_combat=False, n_enemies=0)


def _obs():
    obs, modes = mixed_obs()
    obs = obs + [_combat(5, 0), deck_only_frame(), _ooc_card_frame(), _combat(4, 1), bare_frame()]
    return obs, np.concatenate([modes, [MODE_RUN, MODE_RUN, MODE_RUN, MODE_COMBAT, MODE_COMBAT]])


def _batch(obs, modes, dc, **kw):
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), domain_calc=dc, **kw).to("cpu")


def _net(seed=0, dc=False, **kw):
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(**{**SMALL, **RUN9, **kw, "domain_calc": dc})).eval()
    randomize_zero(net, seed)       # 다른 0 초기화 층도 값을 줘서 경로를 모두 덮는다(dc.* 도 여기서 값을 받는다: 0단계 비교에서는 다시 싣는다)
    return net


# ================================================================ 조립

@pytest.mark.integration
def test_default_off_bit_identical(monkeypatch):
    obs, modes = _obs()
    r = Ragged.from_obs(obs, modes)
    assert FEAT.DOMAIN_CALC is False or FEAT.DOMAIN_CALC is True       # 전역값은 존재한다
    FEAT.DOMAIN_CALC = False
    on = collate_ragged(r, domain_calc=True)

    def boom(*a, **k):
        raise AssertionError("domain_calc=False 인데 계산기를 불렀다")
    monkeypatch.setattr(DC, "compute", boom)
    off = collate_ragged(r)                         # 기본값(DOMAIN_CALC=False)
    off2 = collate_ragged(r, domain_calc=False)
    assert off.glob_dc is None and off.cand_dc is None and off2.glob_dc is None
    assert "glob_dc" not in {k for k, v in off.to("cpu").items() if v is not None}
    for f in dataclasses.fields(FEAT.Batch):
        a, b = getattr(off, f.name), getattr(on, f.name)
        if f.name in ("glob_dc", "cand_dc"):
            continue
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b), f.name
        elif f.name == "groups":
            assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b, strict=True))
        else:
            assert a == b, f.name
    assert on.glob_dc.shape == (len(on.glob_tok), DC.GLOB_DC) and on.glob_dc.dtype == np.float32
    assert on.cand_dc.shape == (len(on.cand_step), DC.CAND_DC) and on.cand_dc.dtype == np.float32
    assert np.isfinite(on.glob_dc).all() and np.isfinite(on.cand_dc).all()
    # 망 생성이 전역 기본값을 설정 따라 맞춘다
    _net(dc=True); assert FEAT.DOMAIN_CALC is True
    _net(dc=False); assert FEAT.DOMAIN_CALC is False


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


@pytest.mark.integration
def test_attend_and_xmem_collate():
    obs, modes = _obs()
    for kw in (dict(attend=True), dict(xmem=True), dict(attend=True, xmem=True)):
        b = collate_ragged(Ragged.from_obs(obs, modes), domain_calc=True, **kw)
        assert b.glob_dc.shape[0] == len(b.glob_tok) and b.cand_dc.shape[0] == len(b.cand_step)


@pytest.mark.integration
@pytest.mark.perf
def test_assembly_speed_128_frames():
    """CPU 조립 비용(목표 1 ms 미만, 공유 VM 잡음을 감안해 테스트는 5 ms 상한만 건다)."""
    import time
    frames = [_combat(5, i % 7) for i in range(96)] + [_ooc_card_frame()] * 32
    r = Ragged.from_obs(frames, np.ones(128, np.int64))
    step_t = np.repeat(np.arange(128), np.diff(r.tok_off))
    gt = np.flatnonzero(r.tok_ints[:, 0] == TokenKind.GLOBAL)
    for _ in range(5):
        DC.compute(r, step_t, gt)
    ts = []
    for _ in range(30):
        t = time.perf_counter(); DC.compute(r, step_t, gt); ts.append(time.perf_counter() - t)
    best = min(ts) * 1e3
    print(f"domain_calc.compute 128 frames / {len(r.tok_ints)} tokens: best {best:.3f} ms, median {np.median(ts) * 1e3:.3f} ms")
    assert best < 5.0


# ================================================================ 망: 0단계 항등·기울기

def _outs(net, b, fn="forward_all"):
    with torch.no_grad():
        if fn == "forward_all":
            lg, v, phi, ex = net.forward_all(b, private_value=True)
            return {"logits": lg, "value": v, "phi": phi, **{k: ex[k] for k in OUT_KEYS if k in ex}}
        if fn == "forward_actor":
            return dict(zip(("logits", "value", "phi"), net.forward_actor(b)))
        return dict(zip(("logits", "value"), net.forward_infer(b)))


def _assert_same(a: dict, b: dict):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), (k, float((a[k] - b[k]).nan_to_num().abs().max()))


@pytest.mark.integration
@pytest.mark.parametrize("arch", ["run9", "a1", "plain"])
def test_step0_exact_identity(arch):
    kw = {"run9": {}, "a1": dict(A1), "plain": dict(unified_cand=False, cand_attn=False, cand_edge_bias=False, cand_zero_sum=False)}[arch]
    off = _net(0, dc=False, **kw)
    blob = {"state": off.state_dict(), "config": {"model": dataclasses.asdict(off.cfg)}}
    on = PolicyValueNet(dataclasses.replace(off.cfg, domain_calc=True)).eval()
    load_resume_weights(on, blob)                       # value_pub_hl 경로(공개 HL 검사점): 빠진 키는 dc.* 뿐이어야 한다
    assert float(on.dc.glob.weight.detach().abs().sum()) == 0 and float(on.dc.cand.weight.detach().abs().sum()) == 0
    on2 = PolicyValueNet(dataclasses.replace(off.cfg, domain_calc=True)).eval()
    load_state(on2, off.state_dict())                   # load_state 경로(_NEW_HEADS)
    obs, modes = _obs()
    xm = bool(kw.get("xmem_attn"))
    b_off, b_on = _batch(obs, modes, False, xmem=xm), _batch(obs, modes, True, xmem=xm)
    assert float(b_on["glob_dc"].abs().sum()) > 0 and float(b_on["cand_dc"].abs().sum()) > 0
    for fn in ("forward_all", "forward_actor", "forward_infer"):
        ref = _outs(off, b_off, fn)
        _assert_same(ref, _outs(on, b_on, fn))
        _assert_same(ref, _outs(on2, b_on, fn))
    # 켠 망은 계산기 없는 배치를 거부한다
    with pytest.raises(RuntimeError, match="domain_calc 망에는"):
        on.forward_all(b_off)


@pytest.mark.integration
def test_nonzero_gradient_flow():
    net = _net(0, dc=True).train()
    with torch.no_grad():
        net.dc.glob.weight.zero_(); net.dc.cand.weight.zero_()
    obs, modes = _obs()
    b = _batch(obs, modes, True)
    lg, v, phi, ex = net.forward_all(b)
    lp = torch.log_softmax(lg.float(), -1)
    loss = -torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].sum() + v.float().square().sum()
    loss.backward()
    gg, gc = net.dc.glob.weight.grad, net.dc.cand.weight.grad
    assert gg is not None and gc is not None
    assert int(gg.count_nonzero()) > 0 and int(gc.count_nonzero()) > 0
    assert torch.isfinite(gg).all() and torch.isfinite(gc).all()
    # 계산기 열이 0인 열(전투 밖 0–19 등)만 있는 것은 아니다: 다음 손패·덱 곡선 열 모두 기울기를 받는다
    assert int(gg[:, :20].count_nonzero()) > 0 and int(gg[:, 26:].count_nonzero()) > 0


@pytest.mark.integration
@pytest.mark.parametrize("v4", [False, True])
@torch.no_grad()
def test_cuda_graph_runner_cpu_parity(v4):
    flags = dict(A1, layers=8, xmem_layers=(1, 3, 5, 7)) if v4 else dict(layers=8)
    net = _net(0, dc=True, **flags)
    with torch.no_grad():       # 0이 아닌 사영으로 정적 버퍼의 glob_dc·cand_dc 배치를 실제로 검증한다
        g = torch.Generator().manual_seed(7)
        net.dc.glob.weight.copy_(torch.randn(net.dc.glob.weight.shape, generator=g) * 0.3)
        net.dc.cand.weight.copy_(torch.randn(net.dc.cand.weight.shape, generator=g) * 0.3)
    runner = CUDAGraphActorRunner(net, [(4, 32, 40, 128, 8)])
    for obs, modes in (([_combat(5, 0), bare_frame()], [1, 1]), ([_ooc_card_frame(), select_frame()], [1, 1]),
                       ([_combat(3, 1), _ooc_card_frame(), deck_only_frame()], [0, 1, 1]), ([bare_frame()] * 4, [0] * 4)):
        b = collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), xmem=v4, domain_calc=True).to("cpu")
        lg, v, phi, _ = net.forward_all(b, private_value=True)
        for a, e in zip(runner(b), (lg, v, phi)):
            torch.testing.assert_close(a, e, atol=1e-6, rtol=0)
    stage, = runner.stages.values()
    assert stage.inputs["glob_dc"].shape[0] == 128 and stage.inputs["cand_dc"].shape[0] == 4 * 8       # 기록 수 S 버퍼, 후보 B × M 버퍼
    assert runner.fallbacks == 0


@pytest.mark.integration
def test_packed_attention_path_parity():
    """학습기 fast=True(打包注意力) 경로도 전역 기록의 dc 가산을 똑같이 본다(CPU 대체 SDPA)."""
    net = _net(1, dc=True, unified_cand=False, cand_attn=False, cand_edge_bias=False, cand_zero_sum=False)
    obs, modes = _obs()
    b = _batch(obs, modes, True)
    ref = net.forward_all(b, private_value=True)
    fast = packed_cpu(net)
    out = fast.forward_all(b, private_value=True)
    for x, y in zip(ref[:3], out[:3]):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=0)


# ================================================================ 무손실 재개(옵티마이저)

@pytest.mark.integration
def test_dc_group_is_adam_tail_and_not_muon():
    net = _net(0, dc=True)
    cfg = dataclasses.replace(TrainConfig(), model=net.cfg, optimizer="muon")
    plan = O.plan_ownership(net, cfg, 0)
    names = plan.group_names()
    assert names[-2:] == ("pub_hl", "dc") and plan.switch_layout[-2:] == ("pub_hl", "dc")
    assert set(dict(plan.layout)["dc"]) == {"dc.glob.weight", "dc.cand.weight"}
    assert not any(n.startswith("dc.") for n, _ in plan.muon_items)
    assert all(plan.stepper[n] == O.MAIN for n in ("dc.glob.weight", "dc.cand.weight"))
    assert "dc." in O.muon_deny()[0]
    assert "dc" not in {n for n, _ in O.SWITCH_GROUPS}
    # SWITCH_GROUPS 안(pub_hl 앞)에 두었다면 재개 정렬이 SystemExit 로 막힌다: 꼬리에 둔 이유
    sd = {"state": {}, "param_groups": [{"params": [0]}, {"params": [1]}]}
    with pytest.raises(SystemExit):
        O.align_opt_groups(sd, ["pub_hl"], ["dc", "pub_hl"], [1, 1, 1])
    O.align_opt_groups(sd, ["pub_hl"], ["pub_hl", "dc"], [1, 1, 1])


@pytest.mark.integration
@pytest.mark.parametrize("schedule_free", [False, True])
def test_lossless_resume_into_domain_calc(tmp_path, schedule_free):
    """공개 HL(value_pub_hl)이 있는 끈 검사점(v5200·v7000 형) → domain_calc=True: opt·opt_sf·muon(sf) 상태와 그룹 초매개변수 보존."""
    old = _net(0, dc=False, d=64, pub_val_stop_grad=True).train()
    cfg = TrainConfig(model=old.cfg, lr=0.001, optimizer="muon", sf_adam=schedule_free, sf_muon=schedule_free)

    def optimizers(net, blob=None):
        groups = _train_groups(net, net.cfg)["groups"]
        adam = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr)

        def align(key, **kwargs):
            return O.align_opt_groups(blob[key], O.switch_groups_of(blob["config"]["model"]), O.switch_groups_of(vars(net.cfg)),
                                      list(map(len, groups)), **kwargs)
        if blob:
            adam.load_state_dict(align("opt"))
        if schedule_free:
            sf = align("opt_sf", fresh=dict(k=0, weight_sum=0., lr_max=-1.)) if blob else None
            adam, _ = AdamScheduleFree.from_adam(adam, cfg.lr, sf_state=sf)
        muon = Muon(select(net), cfg.lr, sf=schedule_free)
        if blob:
            assert muon.load_state_dict(blob["muon"]) == len(muon.params)
        return adam, muon

    obs, modes = _obs()

    def step(net, opt, muon):
        b = _batch(obs, modes, net.cfg.domain_calc)
        opt.zero_grad(set_to_none=True)
        lg, v, _, ex = net.forward_all(b)
        lp = torch.log_softmax(lg.float(), -1)
        loss = (v - 1).square().mean() + (ex["v_pub"] - 1).square().mean() - torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].mean()
        loss = loss + 1e-4 * sum(p.mean() for p in net.parameters())
        loss.backward()
        muon.step(torch.ones(()))
        for p in muon.params:
            p.grad = None
        opt.step()

    opt, muon = optimizers(old)
    for _ in range(2):
        step(old, opt, muon)
    path = tmp_path / "latest.pt"
    save_checkpoint(path, old, opt, cfg, 2, 0., 2, extra={"muon": muon.state_dict(), **({"opt_sf": opt.state_dict()} if schedule_free else {})})
    blob = torch.load(path, weights_only=False)
    assert not any(k.startswith("dc.") for k in blob["state"]) and "pub_hl" in O.switch_groups_of(blob["config"]["model"])
    new = PolicyValueNet(dataclasses.replace(old.cfg, domain_calc=True)).train()
    cfg.model = new.cfg
    load_resume_weights(new, blob)
    restored, restored_muon = optimizers(new, blob)
    named = dict(new.named_parameters())
    for name, p in old.named_parameters():
        assert torch.equal(p, named[name])
        assert_identical(opt.state.get(p), restored.state.get(named[name]))
    assert_identical(opt.state_dict()["param_groups"], restored.state_dict()["param_groups"][:-1])
    assert_identical(muon.state_dict(), restored_muon.state_dict())
    tail = restored.param_groups[-1]
    assert [id(p) for p in tail["params"]] == [id(named["dc.glob.weight"]), id(named["dc.cand.weight"])]
    assert all(not restored.state.get(p) for p in tail["params"])            # 새 그룹은 상태 없이 시작
    if schedule_free:
        assert tail["k"] == 0 and tail["weight_sum"] == 0.0
    assert not any(p is named["dc.glob.weight"] for p in restored_muon.params)
    step(new, restored, restored_muon)
    assert float(new.dc.glob.weight.detach().abs().sum()) > 0 and float(new.dc.cand.weight.detach().abs().sum()) > 0


# ================================================================ 실물 v5200_full.pt(있을 때만)

@pytest.mark.e2e
@pytest.mark.skipif(not CKPT.exists(), reason=f"{CKPT} 없음(REFACTOR_GATE 캐시)")
def test_real_checkpoint_resume_and_step0(tmp_path):
    """실제 재개 경로(plan_ownership → build_adam → load_resume → finish_optimizers)를 같은 검사점으로 끈 망·켠 망 두 번 밟아
    모든 기존 상태(가중치, SF-Adam, Muon(sf), sf_restart 표지)가 비트 단위로 같고, 0단계 출력이 정확히 같은지 본다."""
    from sts2rl.catalog import Catalog
    from sts2rl.ckpt_io import load_resume
    from sts2rl.optim_setup import build_adam, finish_optimizers, plan_ownership
    blob = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    conf = tmp_path / "config.json"
    conf.write_text(json.dumps({k: v for k, v in blob["config"].items() if k != "run_dir"}), encoding="utf-8")
    (tmp_path / "run").mkdir()
    os.symlink(CKPT, tmp_path / "run" / "latest.pt")
    vocab_n = Catalog().vocab_size
    res = {}
    for dc in (False, True):
        cfg = TrainConfig.from_args(["--config", str(conf), "--model-domain-calc", str(dc).lower(), "--run-dir", str(tmp_path / "run")])
        cfg.model.xmem_layers = tuple(cfg.model.xmem_layers)
        torch.manual_seed(cfg.seed)
        net = PolicyValueNet(cfg.model)
        plan = plan_ownership(net, cfg, 0)
        groups = plan.param_groups(net)
        opt, _ = build_adam(net, cfg, plan, torch.device("cpu"))
        rs = load_resume(net, opt, groups, cfg, tmp_path / "run" / "latest.pt", torch.device("cpu"), vocab_n)
        opt, muon, _, tag = finish_optimizers(net, opt, cfg, plan, groups, plan.group(net, "ca"), rs.blob, rs.cn_remap)
        res[dc] = (net.eval(), opt, muon, tag, plan)
    (n0, o0, m0, t0, p0), (n1, o1, m1, t1, p1) = res[False], res[True]
    assert p1.group_names() == p0.group_names() + ("dc",) and p1.muon_items == p0.muon_items
    assert t0 == t1
    named1 = dict(n1.named_parameters())
    for name, p in n0.named_parameters():
        assert torch.equal(p, named1[name]), name
        assert_identical(o0.state.get(p), o1.state.get(named1[name]))
    assert_identical(o0.state_dict()["param_groups"], o1.state_dict()["param_groups"][:-1])
    assert_identical(m0.state_dict(), m1.state_dict())
    assert all(float(named1[k].detach().abs().sum()) == 0 for k in ("dc.glob.weight", "dc.cand.weight"))
    # 0단계: 같은 프레임에서 끈 배치·켠 배치의 출력이 정확히 같다
    obs, modes = _obs()
    kw = dict(attend=bool(n0.cfg.macro_attend), xmem=bool(n0.cfg.xmem_attn))
    _assert_same(_outs(n0, _batch(obs, modes, False, **kw)), _outs(n1, _batch(obs, modes, True, **kw)))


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


@pytest.mark.integration
@pytest.mark.slow
def test_compiled_forward_backward_cpu():
    """학습기 컴파일 경로(torch.compile(forward_all, dynamic=True))에서도 eager 와 같은 출력, 유한한 기울기, dc.* 기울기 0 아님."""
    net = _net(2, dc=True).train()
    with torch.no_grad():
        net.dc.glob.weight.zero_(); net.dc.cand.weight.zero_()
    obs, modes = _obs()
    b = _batch(obs, modes, True)
    ref = net.forward_all(b)
    fwd = torch.compile(net.forward_all, dynamic=True)
    out = fwd(b)
    for x, y in zip(ref[:3], out[:3]):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=0)
    lg, v = out[0], out[1]
    lp = torch.log_softmax(lg.float(), -1)
    (-torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].sum() + v.float().square().sum()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    assert int(net.dc.glob.weight.grad.count_nonzero()) > 0 and int(net.dc.cand.weight.grad.count_nonzero()) > 0
