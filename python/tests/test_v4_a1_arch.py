"""v4 주력 아키텍처 A1(run10_v4a) = V4-A(교차 주의 메모리) + V4-B(유형별 수치 스템 + 공유 ID 표) + V4-D(공개 크리틱 종단 학습) + V4-E(생존 곡선 헤드).

  nice -n 15 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 python -m pytest -q python/tests/test_v4_a1_arch.py

검증 항목
  1. v4 플래그를 모두 끄면 v4 이전 코드(git 3304a20의 model.py)와 같은 시드에서 파라미터·출력이 비트 단위로 같다.
  2. V4-A, V4-B(typed_stem / shared_id_emb), V4-D, V4-E 개별 ON과 A1 번들 ON에서 전투·비전투 혼합 배치(메모리가 빈 행 포함)의
     순전파·역전파, 유한 기울기, BF16 autocast, 패딩 경로 ↔ 패킹 경로 일치, 실물 크기 파라미터 수(22.83M → ≈14.2M).
  3. run9_v3 교사 → A1 학생 교차 아키텍처 KL(train.build_teacher + combat_anchor_rows="all" 손실식).
  4. torch.compile(dynamic=True, fullgraph=True) 재컴파일 없음(CPU 패딩 경로, CUDA가 있으면 BF16 패킹 경로).
  5. train.survival_label 라벨과 학습기 통합(Rust 수집기 + CPU DDP 3랭크, 교사 KL·생존 손실 포함; 바이너리 없으면 건너뜀).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone, CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_PRIV  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, SURV_BINS, SURV_MILESTONES, unified_packed_meta  # noqa: E402
from test_action_dedup import _tok, card, make_obs, play, END  # noqa: E402
from test_cand_attn import deck_only_frame, mixed_obs, no_cand_frame, one_cand_frame, packed_cpu, randomize_zero, select_frame, varied_frame  # noqa: E402

PRE_V4_COMMIT = os.environ.get("STS2_PRE_V4_COMMIT", "3304a20")     # v4 직전 AlphaDefect-Public 커밋
MODE_COMBAT, MODE_RUN = 0, 1

# run9_v3 의 모델 설정(실물: d=256, 8층, 22,832,436 파라미터; 경량화 보고서 1.1절과 정확히 일치)
RUN9 = dict(n_zones=19, content_enchant=True, content_upgrade=True, obs_v16=True, obs_v17=True, obs_v18=True, obs_v19=True, obs_v26=True,
            obs_v27=True, future_content=True, value_hl=True, combat_aux=True, future_head=True, public_value_head=True, public_value_hl=True,
            unified_cand=True, cand_attn=True, cand_attn_cross=False, cand_edge_bias=True, cand_zero_sum=True)
RUN9_FULL = dict(RUN9, vocab_size=4096, d=256, layers=8, heads=4, ff_mult=4)
SMALL = dict(d=32, heads=2, layers=4)
XM = dict(xmem_attn=True, xmem_layers=(1, 3))       # 4층 소형 망에서 "1·3층 뒤"(실물 8층은 기본 (1, 3, 5, 7))
A1 = dict(XM, typed_stem=True, shared_id_emb=True, survival_head=True, pub_val_stop_grad=False)
ARMS = {
    "xmem": XM,
    "typed_stem": dict(typed_stem=True),
    "shared_id": dict(shared_id_emb=True),
    "pub_e2e": dict(pub_val_stop_grad=False),
    "survival": dict(survival_head=True),
    "a1": A1,
}


# ---------------------------------------------------------------- 프레임·배치·망

def rich_combat_frame(seed=0):
    """메모리 역할이 모두 나오는 전투 프레임: 손패·뽑을·버린·소멸 더미 카드, 유물, 적 파워, 적 행동 예고 2단계, 플레이어 전투 계수(하위 유형 0, 4),
    카드에 붙은 고난(능력 종류). 후보는 출격 3개 + 턴 종료."""
    rng = np.random.default_rng(seed)
    toks = [_tok(TokenKind.GLOBAL, 0, Zone.NONE, f0=1.0, f1=20.0, f3=120.0, f4=55.0, f5=80.0, f6=3.0, f7=3.0, f9=2.0, f12=14.0),
            _tok(TokenKind.CREATURE, 7, Zone.ALLY, f0=55.0, f1=80.0, f2=5.0, f5=1.0, f16=3.0, f17=12.0),
            _tok(TokenKind.CREATURE, 300, Zone.ENEMY, 0, 0, f0=40.0, f1=60.0, f3=1.0, f6=9.0, f7=2.0, f8=18.0),
            _tok(TokenKind.CREATURE, 301, Zone.ENEMY, 0, 1, f0=22.0, f1=30.0, f3=1.0, f6=5.0, f7=1.0, f8=5.0)]
    hand = []
    for i in range(4):
        hand.append(len(toks)); toks.append(_tok(TokenKind.CARD, 101 + i % 3, Zone.HAND, -1, 0, f0=float(i % 3), f4=1.0, f5=6.0 + i, f16=6.0 + i))
    for z, n in ((Zone.DRAW, 5 + seed % 3), (Zone.DISCARD, 3), (Zone.EXHAUST, 1)):
        for i in range(n):
            toks.append(_tok(TokenKind.CARD, 101 + int(rng.integers(0, 4)), z, -1, 0, f0=1.0, f5=float(rng.integers(0, 9))))
    for i in range(3):
        toks.append(_tok(TokenKind.RELIC, 500 + i, Zone.ALLY, -1, 0, f0=float(i)))
    toks.append(_tok(TokenKind.POWER, 600, Zone.NONE, 2, 0, f0=2.0, f1=1.0))      # 적 0의 파워
    toks.append(_tok(TokenKind.POWER, 601, Zone.NONE, 1, 0, f0=3.0))              # 플레이어 파워
    toks.append(_tok(TokenKind.POWER, 602, Zone.NONE, hand[0], 0, f0=1.0))        # 카드에 붙은 고난
    toks.append(_tok(TokenKind.MOVE, 700, Zone.NONE, 2, 0, f0=0.0, f1=1.0, f6=18.0))
    toks.append(_tok(TokenKind.MOVE, 701, Zone.NONE, 2, 0, f0=1.0, f1=0.5, f6=9.0))
    toks.append(_tok(TokenKind.MOVE, 702, Zone.NONE, 3, 0, f0=0.0, f1=1.0, f6=5.0))
    toks.append(_tok(TokenKind.COMBAT_STAT, 0, Zone.NONE, 1, 0, f0=0.0, f1=2.0, f5=2.0))
    toks.append(_tok(TokenKind.COMBAT_STAT, 0, Zone.NONE, 1, 0, f0=4.0, f1=3.0, f2=1.0))
    ti = np.stack([t[0] for t in toks]); tf = np.stack([t[1] for t in toks])
    cands = [(ActionKind.PLAY_CARD, hand[i], 2, 101 + i % 3, {4: 6.0 + i, 5: 1.0, 6: 6.0 + i, 8: float(i), 10: 12.0 - i, 11: 43.0 + i, 12: float(i == 2)})
             for i in range(3)] + [(ActionKind.END_TURN, -1, -1, 0, {10: 12.0, 11: 43.0})]
    ci = np.zeros((len(cands), CAND_INTS), np.int32); cf = np.zeros((len(cands), CAND_FEATS), np.float32)
    for k, (act, a, b, key, cfe) in enumerate(cands):
        ci[k] = [act, a, b, key, 0]
        for col, v in cfe.items():
            cf[k, col] = v
    h = np.zeros(HEADER_INTS, np.int32)
    h[0] = 29; h[1] = int(DecisionKind.COMBAT); h[2] = len(ti); h[3] = len(ci); h[6] = 1; h[7] = 20; h[8] = 55; h[9] = 80; h[10] = 120; h[11] = 1
    h[16] = 900; h[17] = 901
    return Obs(h, ti, tf, np.zeros((len(ti), TOK_PRIV), np.float32), ci, cf)


def bare_frame():
    """메모리가 비는 전투 프레임: 전역·생물·손패 1장뿐(더미·유물·파워·예고 없음)."""
    return make_obs([card()], [play(0), END])


def v4_obs():
    """전투·비전투(局外 선택, 덱 전용 단계) 혼합 + 메모리가 빈 행(bare, no_cand, one_cand) + 메모리가 많은 행."""
    obs, modes = mixed_obs()
    obs = obs + [rich_combat_frame(0), bare_frame(), deck_only_frame(), rich_combat_frame(1)]
    modes = np.concatenate([modes, [MODE_RUN, MODE_COMBAT, MODE_RUN, MODE_COMBAT]])
    return obs, modes


def batch(obs, modes, xmem=True, **kw):
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), xmem=xmem, **kw).to("cpu")


def net_of(seed=0, randomize=True, **kw) -> PolicyValueNet:
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(**{**SMALL, **RUN9, **kw})).eval()
    if randomize:
        randomize_zero(net, seed)       # 0으로 초기화된 층(ca_out, fh_res 등)도 값을 줘서 모든 경로를 덮는다
    return net


def policy_value_loss(net, b, out):
    logits, v, _phi, ex = out
    lp = torch.log_softmax(logits.float(), -1)
    pol = torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp)).sum()
    loss = pol + v.float().square().sum() + (ex["v_pub"].float().square().sum() if "v_pub" in ex else 0)
    if "surv" in ex:
        so = ex["surv"].float()
        y = torch.zeros(so.shape[0], SURV_MILESTONES, device=so.device); y[::2] = 1.0
        c = torch.arange(so.shape[0], device=so.device) % SURV_BINS
        loss = loss + F.binary_cross_entropy_with_logits(so[:, :SURV_MILESTONES], y) + F.cross_entropy(so[:, SURV_MILESTONES:], c)
    return loss


def grads(net):
    return {n: p.grad for n, p in net.named_parameters() if p.grad is not None}


# ---------------------------------------------------------------- 1. 모두 끄면 v4 이전과 비트 단위 동일

def _pre_v4_module():
    name = "sts2rl._model_pre_v4"
    if name in sys.modules:
        return sys.modules[name]
    try:
        src = subprocess.run(["git", "-C", str(ROOT), "show", f"{PRE_V4_COMMIT}:python/sts2rl/model.py"], capture_output=True, text=True,
                             check=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError) as e:
        pytest.skip(f"v4 이전 model.py({PRE_V4_COMMIT})를 git에서 읽지 못했습니다: {e}")
    import importlib.util
    import tempfile
    path = Path(tempfile.mkdtemp()) / "model_pre_v4.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


@pytest.mark.integration
@pytest.mark.parametrize("arch", ["run9_v3", "legacy_grouped"])
def test_all_v4_off_bitwise_vs_pre_v4(arch):
    base = _pre_v4_module()
    assert not hasattr(base.ModelConfig(), "xmem_attn")
    kw = dict(SMALL, **RUN9) if arch == "run9_v3" else dict(d=32, heads=2, layers=2)
    torch.manual_seed(0); nb = base.PolicyValueNet(base.ModelConfig(**kw)).eval()
    explicit = dict(xmem_attn=False, typed_stem=False, shared_id_emb=False, survival_head=False)
    torch.manual_seed(0); nn_ = PolicyValueNet(ModelConfig(**kw, **explicit)).eval()
    sb, sn = nb.state_dict(), nn_.state_dict()
    assert list(sb) == list(sn)                                         # 파라미터 집합·순서 불변
    assert all(torch.equal(sb[k], sn[k]) for k in sb)                   # 같은 시드의 초기값 비트 동일
    randomize_zero(nb); randomize_zero(nn_)
    obs, modes = v4_obs()
    for dedup in ("off", "all"):
        b_old = collate_ragged(Ragged.from_obs(obs, modes), dedup=dedup, xmem=False).to("cpu")
        b_new = collate_ragged(Ragged.from_obs(obs, modes), dedup=dedup, xmem=True).to("cpu")      # 망이 안 읽는 mem_* 가 있어도 같다
        with torch.no_grad():
            for b in (b_old, b_new):
                oa, na = nb.forward_all(b_old), nn_.forward_all(b)
                for x, y in zip(oa[:3], na[:3]):
                    assert torch.equal(x, y), (arch, dedup)
                assert set(oa[3]) == set(na[3]) and all(torch.equal(oa[3][k], na[3][k]) for k in oa[3] if torch.is_tensor(oa[3][k]))
                for x, y in zip(nb.forward_infer(b_old), nn_.forward_infer(b)):
                    assert torch.equal(x, y)
    # 학습 모드(train): 특권 가치 경로까지 같은 값, 같은 기울기
    nb.train(); nn_.train()
    b = batch(obs, modes, xmem=False)
    lo, ln = policy_value_loss(nb, b, nb.forward_all(b)), policy_value_loss(nn_, b, nn_.forward_all(b))
    assert torch.equal(lo, ln)
    lo.backward(); ln.backward()
    go, gn = grads(nb), grads(nn_)
    assert set(go) == set(gn) and all(torch.equal(go[k], gn[k]) for k in go)


@pytest.mark.unit
def test_off_batch_has_no_memory_and_flags_default_off():
    cfg = ModelConfig()
    assert not (cfg.xmem_attn or cfg.typed_stem or cfg.shared_id_emb or cfg.survival_head)
    obs, modes = v4_obs()
    b = collate_ragged(Ragged.from_obs(obs, modes), xmem=False)
    assert b.mem_tok is None and b.mem_W is None
    net = net_of()
    assert not any(n.startswith(("xm_", "ts_", "sid_", "surv_")) for n in net.state_dict())


# ---------------------------------------------------------------- 메모리 배치 구성

@pytest.mark.integration
def test_memory_collate_roles_and_empty_rows():
    obs, modes = v4_obs()
    r = Ragged.from_obs(obs, modes)
    bt = collate_ragged(r, xmem=True)
    n_mem = np.bincount(bt.mem_flat // bt.mem_W, minlength=len(obs))
    assert n_mem[-1] > 0
    empty = [i for i in range(len(obs)) if n_mem[i] == 0]
    assert len(empty) >= 3 and any(bool(bt.has_cand[i]) for i in empty)        # 후보는 있는데 메모리가 빈 행 포함
    # rich_combat_frame(0) 은 6번 단계: 덱(3, 전투 밖에만 있음)을 뺀 역할 전부, 소유자(플레이어 1, 적 슬롯 2·3, 카드 10), 하위 코드(예고 0·1, 전투 계수 4·8)
    step = 6
    sel = (bt.mem_flat // bt.mem_W) == step
    assert set(bt.mem_role[sel].tolist()) == {0, 1, 2, 4, 5, 6, 7}
    assert 3 in set(bt.mem_role[(bt.mem_flat // bt.mem_W) == 1].tolist())      # select_frame(비전투)의 덱
    assert {1, 2, 3, 10} <= set(bt.mem_owner[sel].tolist())
    assert {0, 1, 4, 8, 9} <= set(bt.mem_sub[sel].tolist())
    # 메모리 토큰은 전부 비활성(core가 아님), 같은 단계 안에서 깔개 위치가 겹치지 않는다
    core = set(bt.core_idx[bt.core_mask].tolist())
    assert not core & set(bt.mem_tok.tolist())
    assert len(set(bt.mem_flat.tolist())) == len(bt.mem_flat) and bt.mem_flat.max() < len(obs) * bt.mem_W
    # 메모리가 하나도 없는 배치: 폭 1, 토큰 0개
    bz = collate_ragged(Ragged.from_obs([bare_frame(), one_cand_frame()], np.array([0, 1])), xmem=True)
    assert bz.mem_W == 1 and len(bz.mem_tok) == 0


# ---------------------------------------------------------------- 2. 요소별·번들 ON: 순전파·역전파·유한 기울기·BF16·경로 일치

EXPECT_GRAD = {
    "xmem": ("xm_kv.weight", "xm_null", "xm_role.weight", "xm_owner.weight", "xm_sub.weight", "xm_read.0.q.weight", "xm_read.1.gate"),
    "typed_stem": ("ts_in.weight", "ts_out.weight", "ts_ple.weight", "ts_cple.weight"),
    "shared_id": ("sid_emb.weight", "sid_gain"),
    "pub_e2e": ("encoder.layers.0.linear1.weight",),
    "survival": ("surv_head.0.weight", "surv_head.2.weight"),
    "a1": ("xm_kv.weight", "ts_in.weight", "sid_emb.weight", "sid_gain", "surv_head.2.weight"),
}


@pytest.mark.integration
@pytest.mark.parametrize("arm", list(ARMS))
def test_arm_forward_backward_finite(arm):
    net = net_of(**ARMS[arm]).train()
    obs, modes = v4_obs()
    b = batch(obs, modes)
    out = net.forward_all(b)
    logits, v, _phi, ex = out
    assert logits.shape == (len(obs), b["width"]) and torch.isfinite(v).all() and torch.isfinite(ex["v_pub"]).all()
    assert torch.isfinite(logits[b["has_cand"]].max(-1).values).all()
    if net.cfg.survival_head:
        assert ex["surv"].shape == (len(obs), SURV_MILESTONES + SURV_BINS) and torch.isfinite(ex["surv"]).all()
    loss = policy_value_loss(net, b, out)
    loss.backward()
    g = grads(net)
    assert all(torch.isfinite(t).all() for t in g.values()), arm
    for k in EXPECT_GRAD[arm]:
        assert k in g and g[k].count_nonzero() > 0, (arm, k)
    # 공개 가치 헤드만의 기울기: stop-grad 해제(V4-D) 시 트렁크까지, 아니면 value_pub 에만
    net.zero_grad(set_to_none=True)
    net.forward_all(b)[3]["v_pub"].square().mean().backward()
    g = grads(net)
    trunk = any(k.startswith("encoder.") and t.count_nonzero() > 0 for k, t in g.items())
    assert trunk == (not net.cfg.pub_val_stop_grad), arm
    if not net.cfg.pub_val_stop_grad and net.cfg.xmem_attn:
        assert g["xm_kv.weight"].count_nonzero() > 0          # V4-D + V4-A: 공개 가치 기울기가 메모리 경로까지 흐른다
    if not net.cfg.pub_val_stop_grad and net.cfg.shared_id_emb:
        assert g["sid_emb.weight"].count_nonzero() > 0


@pytest.mark.integration
@pytest.mark.parametrize("arm", list(ARMS))
def test_arm_eval_infer_consistency_and_bf16(arm):
    net = net_of(**ARMS[arm])
    obs, modes = v4_obs()
    b = batch(obs, modes)
    with torch.no_grad():
        lg, v, _phi, ex = net.forward_all(b)
        li, vi = net.forward_infer(b)
    assert torch.equal(lg, li) and torch.equal(v, vi) and torch.equal(v, ex["v_pub"])
    # BF16 autocast(학습기와 같은 설정): 순·역전파 유한, fp32와 근사
    net.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = net.forward_all(b)
    loss = policy_value_loss(net, b, out)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(t).all() for t in grads(net).values())
    fin = torch.isfinite(lg)
    torch.testing.assert_close(out[0].float()[fin], lg[fin], atol=0.15, rtol=0.05)


@pytest.mark.integration
@pytest.mark.parametrize("arm", ["xmem", "typed_stem", "shared_id", "a1"])
@pytest.mark.parametrize("precomputed", [False, True])
def test_packed_path_matches_padded(arm, precomputed):
    """학습기의 패킹 경로(_attend_packed, CPU에서는 test_cand_attn.packed_cpu로 SDPA만 단계별 조밀 연산으로 바꿈) = 액터·평가의 패딩 경로."""
    obs, modes = v4_obs()
    ref = net_of(**ARMS[arm])
    pk = packed_cpu(net_of(**ARMS[arm]))
    b = batch(obs, modes)
    bp = dict(b)
    if precomputed:     # 학습기처럼 조립 스레드에서 미리 계산한 upk_* 와 모양 참조(mem_width_ref)를 붙인다
        bt = collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), xmem=True)
        bp.update({k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v)
                   for k, v in unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step).items()})
        bp["mem_width_ref"] = torch.empty(bt.mem_W, 0)
        bp["upk_max_ref"] = torch.empty(bp["upk_max"], 0)
    with torch.no_grad():
        a, c = ref.forward_all(b), pk.forward_all(bp)
    fin = torch.isfinite(a[0])
    assert torch.equal(fin, torch.isfinite(c[0]))
    torch.testing.assert_close(c[0][fin], a[0][fin], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(c[1], a[1], atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(c[3]["g"], a[3]["g"], atol=2e-5, rtol=1e-4)


@pytest.mark.integration
def test_grouped_multi_matches_single():
    """B ≥ MIN_GROUPED 의 다중 그룹 패딩 경로(_attend_multi_uc, 그룹마다 메모리 행을 골라 읽음) = 단일 그룹 경로."""
    obs, modes = v4_obs()
    obs, modes = obs + [varied_frame(14, 3), varied_frame(30, 4)], np.concatenate([modes, [MODE_COMBAT, MODE_RUN]])     # 핵심 기록 12개 초과: 다른 그룹
    reps = -(-FEAT.MIN_GROUPED // len(obs))
    big, bm = obs * reps, np.tile(modes, reps)
    net = net_of(**A1)
    b = batch(big, bm)
    assert len(b["groups"]) > 1
    with torch.no_grad():
        lg, v = net.forward_infer(b)
        ls, vs = net.forward_infer(batch(obs, modes))
    n = len(obs)
    for k in range(reps):
        fin = torch.isfinite(ls)
        torch.testing.assert_close(lg[k * n:(k + 1) * n][fin], ls[fin], atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(v[k * n:(k + 1) * n], vs, atol=2e-5, rtol=1e-4)


@pytest.mark.integration
def test_empty_memory_batch_finite():
    """배치 전체에 메모리가 하나도 없어도(폭 1, null 키만) NaN 없이 순·역전파."""
    net = net_of(**A1).train()
    obs, modes = [bare_frame(), one_cand_frame(), no_cand_frame()], np.array([0, 1, 0])
    b = batch(obs, modes)
    assert b["mem_W"] == 1 and b["mem_tok"].numel() == 0
    out = net.forward_all(b)
    loss = policy_value_loss(net, b, out)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(t).all() for t in grads(net).values())
    assert grads(net)["xm_null"].count_nonzero() > 0


@pytest.mark.integration
def test_memory_read_sees_inactive_tokens():
    """메모리 읽기가 실제로 주의 밖 토큰을 본다: 뽑을 더미 카드 하나의 특징만 바꿔도(5슬롯 평균 경로는 그대로 두기 위해 같은 ID) 출력이 바뀌는데,
    xmem을 끈 망에서는 그 변화가 평균으로만 들어간다. 여기서는 xm_read 게이트를 0으로 만들면 차이가 메모리 경로 몫만큼 줄어드는지 본다."""
    obs = [rich_combat_frame(0)]
    other = rich_combat_frame(0)
    k = int(np.flatnonzero((other.tok_ints[:, 0] == TokenKind.MOVE))[0])
    other.tok_feats[k, 6] = 99.0        # 적 예고의 총피해만 변경
    net = net_of(**XM)
    with torch.no_grad():
        d_on = (net.forward_infer(batch(obs, [0]))[0] - net.forward_infer(batch([other], [0]))[0]).abs().max()
        for r in net.xm_read:
            r.gate.zero_()
        d_off = (net.forward_infer(batch(obs, [0]))[0] - net.forward_infer(batch([other], [0]))[0]).abs().max()
    assert d_on > 0 and not torch.isclose(d_on, d_off)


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


# ---------------------------------------------------------------- 실물 크기 파라미터 수

def _n(**kw):
    return sum(p.numel() for p in PolicyValueNet(ModelConfig(**RUN9_FULL, **kw)).parameters())


@pytest.mark.integration
def test_param_counts_full_size():
    n9 = _n()
    assert n9 == 22_832_436                                              # run9_v3 (경량화 보고서 1.1절)
    n_sid = _n(shared_id_emb=True)
    assert 9.6e6 < n9 - n_sid < 9.9e6                                    # 공유 ID 표: ≈ −9.76M
    n_a1 = _n(**{**A1, "xmem_layers": (1, 3, 5, 7)})
    assert 13.5e6 < n_a1 < 14.5e6, n_a1                                  # A1 ≈ 14.18M (공유 표 13.07M + 메모리 0.67M + 스템 0.36M + 생존 0.08M)
    assert 0.5e6 < _n(xmem_attn=True) - n9 < 0.8e6
    assert 0.2e6 < _n(typed_stem=True) - n9 < 0.5e6


# ---------------------------------------------------------------- 3. run9_v3 교사 → A1 학생 교차 아키텍처 KL

def _blob(net):
    return {"state": net.state_dict(), "config": {"model": vars(net.cfg)}, "content_names": list(net.content_names), "version": 3800}


@pytest.mark.integration
def test_cross_arch_teacher_kl(tmp_path):
    teacher_src = net_of(seed=1)                                         # run9_v3 구조(모든 v4 플래그 끔)
    path = tmp_path / "teacher.pt"
    torch.save(_blob(teacher_src), path)
    student = net_of(seed=2, randomize=False, **A1).train()
    assert FEAT.XMEM is True                                              # 학생 생성이 기본 조립 설정을 켠다
    tb = torch.load(path, map_location="cpu", weights_only=False)
    t_cfg = T.teacher_model_config(tb, student.cfg)
    assert not (t_cfg.xmem_attn or t_cfg.typed_stem or t_cfg.shared_id_emb or t_cfg.survival_head)
    teacher = T.build_teacher(tb, student.cfg, torch.device("cpu"))
    assert FEAT.XMEM is True and FEAT.ATTEND is False                     # 교사 생성이 학생의 조립 설정을 바꾸지 않는다
    for k, v in teacher_src.state_dict().items():
        assert torch.equal(teacher.state_dict()[k], v)
    obs, modes = v4_obs()
    b = collate_ragged(Ragged.from_obs(obs, modes)).to("cpu")             # 기본값(XMEM=True)으로 조립: 학생과 교사가 같은 배치를 읽는다
    assert b["mem_tok"] is not None
    with torch.no_grad():
        t_lg = teacher(b)[0]
        torch.testing.assert_close(t_lg, teacher_src(batch(obs, modes, xmem=False))[0])
    logits = student.forward_all(b)[0].float()
    # train.py 의 앵커 KL 식(combat_anchor_rows="all")
    t_lp = torch.log_softmax(t_lg.float(), -1); s_lp = torch.log_softmax(logits, -1)
    cm = torch.ones_like(b["macro"]).float()
    kl_row = torch.where(t_lp > -1e30, t_lp.exp() * (t_lp - s_lp), torch.zeros_like(t_lp)).nan_to_num(0.0).sum(-1)
    l_anc = (kl_row * cm).sum() / cm.sum().clamp_min(1)
    assert torch.isfinite(l_anc) and l_anc > 0
    l_anc.backward()
    g = grads(student)
    assert all(torch.isfinite(t).all() for t in g.values())
    assert g["sid_emb.weight"].count_nonzero() > 0 and g["xm_kv.weight"].count_nonzero() > 0
    assert not any(p.grad is not None for p in teacher.parameters())
    # 몇 걸음이면 KL이 줄어든다(교사 정책을 따라간다)
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    first = float(l_anc)
    for _ in range(25):
        opt.zero_grad()
        s_lp = torch.log_softmax(student.forward_all(b)[0].float(), -1)
        l = (torch.where(t_lp > -1e30, t_lp.exp() * (t_lp - s_lp), torch.zeros_like(t_lp)).nan_to_num(0.0).sum(-1)).mean()
        l.backward(); opt.step()
    assert float(l) < 0.5 * first
    # 교사가 메모리 망인데 학생이 아니면 거부(배치의 mem_* 는 학생 설정을 따름)
    with pytest.raises(SystemExit):
        T.build_teacher(_blob(net_of(seed=3, **XM)), ModelConfig(**SMALL, **RUN9), torch.device("cpu"))
    net_of()            # 다른 테스트를 위해 기본 조립 설정 복원(XMEM False)


# ---------------------------------------------------------------- 4. torch.compile(dynamic=True)

@pytest.mark.integration
@pytest.mark.slow
def test_compile_cpu_padded_a1():
    from torch._dynamo.utils import counters
    net = net_of(**A1).train()
    obs, modes = v4_obs()
    backend = os.environ.get("STS2_RUN9_COMPILE_BACKEND", "inductor")
    torch._dynamo.reset()
    initial = counters["stats"]["unique_graphs"]
    try:
        compiled = torch.compile(net.forward_all, backend=backend, fullgraph=True, dynamic=True)
        for i in range(4):
            obs[0] = varied_frame(14 + i, seed=i)      # 후보 폭이 다른 차원(단계 수 등)과 우연히 같아지지 않게(듀크 사이징)
            obs[6] = rich_combat_frame(i)
            b = batch(obs, modes)
            b["width_ref"] = torch.empty(b["width"])
            b["mem_width_ref"] = torch.empty(b["mem_W"], 0)
            eager = net.forward_all(b)
            with torch._dynamo.config.patch(error_on_recompile=True):
                out = compiled(b)
            torch.testing.assert_close(out[:3], eager[:3], atol=1e-4, rtol=1e-4)
            policy_value_loss(net, b, out).backward()
            assert all(torch.isfinite(t).all() for t in grads(net).values())
            assert counters["stats"]["unique_graphs"] - initial == 1
    finally:
        torch._dynamo.reset()
        net_of()


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 필요(학습기의 패킹 경로 + BF16)")
def test_compile_cuda_packed_bf16_a1():
    """학습기와 같은 조건: fast(패킹 + 중첩 텐서 SDPA), packed_learner_layout, BF16 autocast, torch.compile(dynamic=True).
    배치 모양이 바뀌어도 재컴파일 없이(첫 두 번 이후) 유한한 순·역전파, eager와 근사."""
    from sts2rl.model import batch_to, packed_learner_layout
    dev = torch.device("cuda")
    net = net_of(**A1).to(dev).train()
    net.fast = True
    obs, modes = v4_obs()
    fwd = torch.compile(net.forward_all, dynamic=True, fullgraph=True)      # 그래프 브레이크가 있으면 실패
    torch._dynamo.reset()
    try:
        for i in range(5):
            o = list(obs) * (2 + i)
            m = np.tile(modes, 2 + i)
            o[0] = varied_frame(8 + i, seed=i)
            bt = collate_ragged(Ragged.from_obs(o, m), xmem=True, dense_candidates=False)
            d = dict(bt.__dict__)
            d.update(unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step))
            d.update(M.cand_attn_meta(bt.core_idx, bt.core_mask, bt.cand_step, bt.cand_slot, bt.width, cross=False))
            del d["ca_dense_flat"], d["ca_dense_W"]
            packed_learner_layout(d, False)
            b = {k: batch_to(k, v, lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)) for k, v in d.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if i >= 2:
                    with torch._dynamo.config.patch(error_on_recompile=True):
                        out = fwd(b)
                else:
                    out = fwd(b)
                eager = net.forward_all(b)
            fin = torch.isfinite(eager[0])
            torch.testing.assert_close(out[0].float()[fin], eager[0].float()[fin], atol=0.1, rtol=0.05)
            net.zero_grad(set_to_none=True)
            policy_value_loss(net, b, out).backward()
            assert all(torch.isfinite(t).all() for t in grads(net).values())
    finally:
        torch._dynamo.reset()
        net_of()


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


@pytest.mark.integration
def test_optimizer_groups_cover_all_params():
    """train.main 의 그룹 구성 규칙(SWITCH_GROUPS 끝에 xm/ts/surv, 공유 ID 표는 주 그룹)이 모든 파라미터를 정확히 한 번 덮는다.
    실제 A1 망에 train.main 과 같은 계획(optim_setup.plan_ownership)으로 주 Adam 을 만들어 덮임을 센다: 주 그룹 안 중복 0,
    주 그룹 밖은 fh_opt 소유(fh_)뿐, 스위치 그룹 배열 = switch_groups_of(설정)."""
    import dataclasses
    from collections import Counter
    from sts2rl import optim_setup as O
    from sts2rl.config import TrainConfig
    assert [n for n, _ in T.SWITCH_GROUPS][-3:] == ["xm", "ts", "surv"]
    cfgd = dict(SMALL, **RUN9, **A1)
    assert T.switch_groups_of(cfgd)[-4:] == ["xm", "ts", "surv", "pub_hl"]
    mc = ModelConfig(**cfgd)
    torch.manual_seed(0)
    net = PolicyValueNet(mc)
    cfg = dataclasses.replace(TrainConfig(), model=mc, optimizer="muon", sf_adam=True, survival_coef=0.1)
    plan = O.plan_ownership(net, cfg, 0)
    opt, _ = O.build_adam(net, cfg, plan, torch.device("cpu"))
    count = Counter(id(p) for g in opt.param_groups for p in g["params"])
    named = dict(net.named_parameters())
    assert max(count.values()) == 1
    outside = sorted(n for n, p in named.items() if id(p) not in count)
    assert outside and outside == sorted(plan.outside) and all(n.startswith("fh_") for n in outside)
    assert list(plan.group_names()[-4:]) == ["xm", "ts", "surv", "pub_hl"] and plan.switch_layout == tuple(T.switch_groups_of(cfgd))
    sid = [n for n in named if n.startswith("sid_")]
    assert sid and set(sid) <= set(plan.layout[0][1])          # 공유 ID 표는 주 그룹


@pytest.mark.unit
def test_config_cli_v4_flags():
    from sts2rl.config import TrainConfig
    cfg = TrainConfig.from_args(["--model-xmem-attn", "true", "--model-xmem-layers", "1,3,5,7", "--model-shared-id-emb", "false",
                                 "--model-typed-stem", "1", "--model-survival-head", "true", "--survival-coef", "0.1",
                                 "--model-pub-val-stop-grad", "false", "--pub-val-coef", "0.25"])
    m = cfg.model
    assert m.xmem_attn is True and m.xmem_layers == (1, 3, 5, 7) and m.shared_id_emb is False and m.typed_stem is True
    assert m.survival_head is True and m.pub_val_stop_grad is False and cfg.survival_coef == 0.1 and cfg.pub_val_coef == 0.25


@pytest.mark.integration
def test_run10_v4a_config_draft():
    p = ROOT.parent / "experiments/fool114/config_run10_v4a.json"
    if not p.exists():
        pytest.skip("config_run10_v4a.json 없음")
    raw = json.loads(p.read_text(encoding="utf-8"))
    from sts2rl.config import TrainConfig
    cfg = TrainConfig.from_args(["--config", str(p)])
    m = cfg.model
    assert m.xmem_attn and m.typed_stem and m.shared_id_emb and m.survival_head and not m.pub_val_stop_grad
    assert m.layers == 8 and tuple(m.xmem_layers) == (1, 3, 5, 7)
    assert cfg.pub_val_coef == 0.25 and cfg.survival_coef > 0 and cfg.combat_anchor_rows == "all" and cfg.combat_anchor_coef > 0
    assert set(raw["model"]) <= {f.name for f in __import__("dataclasses").fields(ModelConfig)}
    n = sum(p_.numel() for p_ in PolicyValueNet(ModelConfig(**raw["model"])).parameters())
    assert 13.5e6 < n < 14.5e6
    net_of()


@pytest.mark.e2e
@pytest.mark.parametrize("device", ["cpu"])
def test_rust_ddp_a1_teacher_survival(tmp_path, device):
    """학습기 통합(바이너리 있을 때): Rust 수집기 + CPU DDP 3랭크로 A1 학생을 스크래치 학습, run9 구조 교사 KL(all), 생존 손실, 공개 크리틱 종단 학습.
    약 20 버전 동안 NaN 건너뜀 0, 손실 유한, 생존 라벨 손실이 기록되는지 확인한다.
    생존 갱신은 끝난 런 8개부터 돈다. env 8개 × 런 상한 400스텝이므로 3,200스텝을 넘겨야(192 × 20) 부하와 무관하게 8개가 끝난다."""
    from test_rust_collector import DEFAULT_BIN
    from sts2rl.config import TrainConfig
    binary = Path(os.environ.get("STS2_RUST_BIN", DEFAULT_BIN))
    if not binary.is_file():
        pytest.skip("Pillar 1 fool-envd release build required")
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), env_backend="rust", rust_bin=str(binary), character="FOOL",
                      actors=1, envs_per_actor=8, run_fraction=1.0, run_segment_steps=8, boss_fraction=0.0, solver_share=0.0,
                      route_summary=True, eval_runs=0, learner_threads=1, actor_threads=1, epochs=1, batch_steps=192, minibatch=96,
                      total_steps=192 * 20, learner_device="cpu,cpu,cpu", pub_val_coef=0.25, survival_coef=0.1,
                      combat_anchor_coef=0.1, combat_anchor_rows="all", max_steps_run=400)
    for k, v in {**SMALL, **RUN9, **A1, "heads": 4, "layers": 2, "xmem_layers": (0, 1)}.items():
        setattr(cfg.model, k, v)
    teacher_cfg = ModelConfig(**{**SMALL, **RUN9, "heads": 4, "layers": 2})
    torch.manual_seed(0)
    teacher = PolicyValueNet(teacher_cfg)
    tpath = tmp_path / "teacher.pt"
    torch.save(_blob(teacher), tpath)
    cfg.combat_anchor_ckpt = str(tpath)
    (tmp_path / "run").mkdir()
    cpath = tmp_path / "run" / "config.json"
    cpath.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_NUM_THREADS="1")
    r = subprocess.run([sys.executable, str(ROOT / "python/train_defect.py"), "--config", str(cpath)], cwd=str(ROOT / "python"),
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    logs = [json.loads(row) for row in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    # 배치는 batch_steps 를 넘길 수 있어 총 스텝을 채우는 버전 수는 부하에 따라 조금 줄어든다
    assert [row["version"] for row in logs] == list(range(1, len(logs) + 1)) and len(logs) >= 10
    for row in logs:
        assert row["nan_skipped"] == 0
        assert all(math.isfinite(row[k]) for k in ("loss_v", "loss_pi", "loss_v_pub"))
    assert any("loss_surv_ms" in row for row in logs)
    for row in logs:
        if "loss_surv_ms" in row:
            assert math.isfinite(row["loss_surv_ms"]) and math.isfinite(row["loss_surv_floor"])
    blob = torch.load(tmp_path / "run" / "latest.pt", weights_only=False)
    assert any(k.startswith("xm_") for k in blob["state"]) and "sid_emb.weight" in blob["state"]
    assert "id_emb.weight" not in blob["state"]


@pytest.mark.e2e
def test_engine_ddp_a1_teacher_survival_resume(tmp_path):
    """학습기 통합(C# 엔진): A1 학생 스크래치 + v4 이전 구조 교사 KL(combat_anchor_rows="all") + 생존 손실 + 공개 크리틱 종단 학습,
    CPU DDP 2랭크, Muon + 스케줄프리 Adam/Muon + EMA(실전 옵티마이저 구성). 2 버전 학습 후 재시작해 1 버전 더(옵티마이저 그룹 정렬·검사점 왕복)."""
    from test_async_prep import SMOKE_ARGS, _log_lines, _smoke_env, ENGINE_DLL, DOTNET_HOME
    if not (ENGINE_DLL.exists() and (DOTNET_HOME / "dotnet").exists()):
        pytest.skip("没有引擎或 dotnet")
    common = dict(d=64, layers=2, heads=4, public_value_head=True, unified_cand=True, cand_attn=True, cand_attn_cross=False,
                  cand_edge_bias=True, cand_zero_sum=True)
    torch.manual_seed(0)
    teacher = PolicyValueNet(ModelConfig(**common))
    tpath = tmp_path / "teacher.pt"
    torch.save(_blob(teacher), tpath)
    cfg = {"learner_device": "cpu,cpu", "learner_threads": 1, "optimizer": "muon", "sf_adam": True, "sf_muon": True, "ema_decay": 0.9,
           "pub_val_coef": 0.25, "survival_coef": 0.1, "combat_anchor_coef": 1.0, "combat_anchor_rows": "all",
           "combat_anchor_until": 50, "combat_anchor_ckpt": str(tpath), "run_fraction": 1.0, "max_steps_run": 300,
           "model": dict(common, xmem_attn=True, xmem_layers=[0, 1], typed_stem=True, shared_id_emb=True, survival_head=True,
                         pub_val_stop_grad=False)}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    run_dir = tmp_path / "run"
    env = _smoke_env(tmp_path)
    for total in (384 * 2, 384 * 3):
        p = subprocess.run([sys.executable, "-m", "sts2rl.train", "--config", str(config), *SMOKE_ARGS, "--async-prep-proc", "false",
                            "--run-dir", str(run_dir), "--total-steps", str(total)],
                           cwd=ROOT / "python", env=env, capture_output=True, text=True, timeout=900)
        assert p.returncode == 0, (p.stdout + p.stderr)[-6000:]
    out = p.stdout
    assert "战斗锚定" in out and "unified_cand=True" in out
    logs = _log_lines(run_dir)
    assert len(logs) >= 3 and logs[-1]["version"] >= 3
    for row in logs:
        assert row["nan_skipped"] == 0
        assert all(math.isfinite(row[k]) for k in ("loss_v", "loss_pi", "loss_v_pub"))
        assert "surv_n" in row and math.isfinite(row["loss_surv_ms"]) and math.isfinite(row["loss_surv_floor"])
    print("surv_n", [r["surv_n"] for r in logs], "loss_surv_ms", [round(r["loss_surv_ms"], 4) for r in logs],
          "loss_v_pub", [round(r["loss_v_pub"], 4) for r in logs], "versions", [r["version"] for r in logs])
    blob = torch.load(run_dir / "latest.pt", weights_only=False)
    st = blob["state"]
    assert "sid_emb.weight" in st and "id_emb.weight" not in st and any(k.startswith("xm_read.") for k in st)
    assert any(k.startswith("ts_") for k in st) and any(k.startswith("surv_head.") for k in st)
    assert all(torch.isfinite(v).all() for v in st.values() if v.is_floating_point())
