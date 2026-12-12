"""v4 주력 아키텍처 A1(run10_v4a) = V4-A(교차 주의 메모리) + V4-B(유형별 수치 스템 + 공유 ID 표) + V4-D(공개 크리틱 종단 학습) + V4-E(생존 곡선 헤드).

  nice -n 15 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 python -m pytest -q python/tests/integration/test_v4_a1_arch.py

검증 항목
  1. v4 플래그를 모두 끄면 v4 이전 코드(git 3304a20의 model.py)와 같은 시드에서 파라미터·출력이 비트 단위로 같다.
  2. V4-A, V4-B(typed_stem / shared_id_emb), V4-D, V4-E 개별 ON과 A1 번들 ON에서 전투·비전투 혼합 배치(메모리가 빈 행 포함)의
     순전파·역전파, 유한 기울기, BF16 autocast, 패딩 경로 ↔ 패킹 경로 일치, 실물 크기 파라미터 수(22.83M → ≈14.2M).
  3. run9_v3 교사 → A1 학생 교차 아키텍처 KL(train.build_teacher + combat_anchor_rows="all" 손실식).
  4. torch.compile(dynamic=True, fullgraph=True) 재컴파일 없음(CPU 패딩 경로, CUDA가 있으면 BF16 패킹 경로).
  5. train.survival_label 라벨과 학습기 통합(Rust 수집기 + CPU DDP 3랭크, 교사 KL·생존 손실 포함; 바이너리 없으면 건너뜀).
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.support.architecture import (
    A1,
    MODE_COMBAT,
    MODE_RUN,
    RUN9,
    SMALL,
    XM,
    _blob,
    bare_frame,
    batch,
    net_of,
    rich_combat_frame,
    v4_obs,
)

ROOT = Path(__file__).resolve().parents[3]


from sts2env.protocol import TokenKind  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import model as M  # noqa: E402
from sts2rl import train as T  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, SURV_BINS, SURV_MILESTONES, unified_packed_meta  # noqa: E402
from tests.support.models import no_cand_frame, one_cand_frame, packed_cpu, randomize_zero, varied_frame  # noqa: E402

PRE_V4_COMMIT = os.environ.get("STS2_PRE_V4_COMMIT", "3304a20")     # v4 직전 AlphaDefect-Public 커밋
RUN9_FULL = dict(RUN9, vocab_size=4096, d=256, layers=8, heads=4, ff_mult=4)
ARMS = {
    "xmem": XM,
    "typed_stem": dict(typed_stem=True),
    "shared_id": dict(shared_id_emb=True),
    "pub_e2e": dict(pub_val_stop_grad=False),
    "survival": dict(survival_head=True),
    "a1": A1,
}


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
