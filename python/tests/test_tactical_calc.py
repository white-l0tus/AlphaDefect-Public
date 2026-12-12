"""Rust 결정적 전술 계산기 트랙 B(ModelConfig.tactical_calc, sts2rl/tactical_calc.py, 설계서 `design_rust_calc_tactical_20261210.md`) + Gate 0-d 센서스 도구.

- 끈 설정: collate_ragged 결과가 비트 단위로 같고 블록은 None, 와이어·계약 지문·reset 요청이 예전과 같다
- 모델: 13,312 파라미터, 0 초기화, 0단계 항등(domain_calc 켬·끔 둘 다, forward_all·forward_actor·forward_infer), 기울기, 난수 보존
- 재개 5곳: switch_groups_of · TC_GROUP(dc 뒤) · MUON_DENY_PREFIX · load_resume_weights · _NEW_HEADS (합성 + 실물 v8000_full.pt 실제 재개 경로)
- CUDAGraphActorRunner CPU 패리티(0 아닌 tc 가중치), 와이어 u32 = 0/1, ADINFER2, 계약 지문 불변(기준 커밋 f342b24 에서 계산한 골든 값)
- tools/tactical_census.py: 합성 프레임·런 기록
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import stat
import struct
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sts2env import protocol as P  # noqa: E402
from sts2env.env import EngineError  # noqa: E402
from sts2env.protocol import TAC_CAND, TAC_GLOB, ActionKind, Obs  # noqa: E402
from sts2eval import adinfer  # noqa: E402
from sts2eval.contract import CAPS_CSHARP, CAPS_RUST_ENVD, CapabilityError, ContractError, EpisodeKind, EvalContract, ResetSpec  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import optim_setup as O  # noqa: E402
from sts2rl import tactical_calc as TC  # noqa: E402
from sts2rl.actor_cg import CUDAGraphActorRunner  # noqa: E402
from sts2rl.ckpt_io import load_resume_weights, save_checkpoint  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state  # noqa: E402
from sts2rl.muon import Muon, select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
from test_cand_attn import _train_groups, randomize_zero  # noqa: E402
from test_domain_calc import _combat, _net, _obs, _ooc_card_frame  # noqa: E402
from test_public_value_hl import assert_identical  # noqa: E402
from test_sts2eval_policy import combat_frame  # noqa: E402
from test_v4_a1_arch import A1, RUN9, SMALL, bare_frame, deck_only_frame, rich_combat_frame  # noqa: E402

CKPT_DIR = Path(os.environ.get("STS2_TC_CKPT_DIR", ROOT.parents[0] / "sts2" / "checkpoints" / "dread_v8000_dc"))
V8000 = Path(os.environ.get("STS2_TC_CKPT", Path.home() / "sts2" / "checkpoints" / "dread_v8000_dc" / "v8000_full.pt"))
V5200 = Path(os.environ.get("STS2_DC_CKPT", Path.home() / "refactor_gate_cache" / "ckpt" / "v5200_full.pt"))
OUT_KEYS = ("v_pub", "v_pub_hl", "aux", "surv", "g")
# 기준 커밋 f342b24(domain_calc·tc 둘 다 없는 코드)에서 같은 입력으로 계산한 계약 지문(골든): tactical_calc 가 꺼져 있으면 지문이 비트 단위로 같아야 한다
GOLDEN_FP = {"dc0": "c9cf1eb8c23f0ba5", "dc1": "bc753435a1cd991a", "v8000": "19ec843e41feee06"}


@pytest.fixture(autouse=True)
def _restore_globals():
    saved = FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC, FEAT.TACTICAL_CALC
    yield
    FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC, FEAT.TACTICAL_CALC = saved


# ================================================================ 합성 블록·배치 도우미

def attach_tc(frames, seed=0, dom=None):
    """프레임마다 유한한 합성 블록(범위 [−1, 2], valid=1, 23열 권능 번호)을 붙인다."""
    rng = np.random.default_rng(seed)
    out = []
    for i, o in enumerate(frames):
        g = rng.uniform(-1, 2, TAC_GLOB).astype(np.float32)
        g[0] = 1.0
        g[23] = float(rng.integers(0, 13) if dom is None else dom)
        c = rng.uniform(-1, 2, (len(o.cand_ints), TAC_CAND)).astype(np.float32)
        c[:, 0] = 1.0
        out.append(dataclasses.replace(o, tac_glob=g, tac_cand=c))
    return out


def tc_batch(obs, modes, tc, **kw):
    obs = attach_tc(obs) if tc else obs
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), tactical_calc=tc, **kw).to("cpu")


def mcfg(dc=False, tc=0, **kw):
    return ModelConfig(**{**SMALL, **RUN9, **kw, "domain_calc": dc, "tactical_calc": tc})


def make_net(seed=0, dc=False, tc=0, **kw):
    torch.manual_seed(seed)
    net = PolicyValueNet(mcfg(dc, tc, **kw)).eval()
    randomize_zero(net, seed)
    return net


def outs(net, b, fn="forward_all"):
    with torch.no_grad():
        if fn == "forward_all":
            lg, v, phi, ex = net.forward_all(b, private_value=True)
            return {"logits": lg, "value": v, "phi": phi, **{k: ex[k] for k in OUT_KEYS if k in ex}}
        if fn == "forward_actor":
            return dict(zip(("logits", "value", "phi"), net.forward_actor(b)))
        return dict(zip(("logits", "value"), net.forward_infer(b)))


def same(a: dict, b: dict, bytewise=False):
    assert a.keys() == b.keys()
    for k in a:
        if bytewise:
            assert a[k].dtype == b[k].dtype and torch.equal(a[k].contiguous().view(torch.uint8), b[k].contiguous().view(torch.uint8)), k
        else:
            assert torch.equal(a[k], b[k]), (k, float((a[k] - b[k]).nan_to_num().abs().max()))


def resume_kwargs(net):
    return dict(attend=bool(net.cfg.macro_attend), xmem=bool(net.cfg.xmem_attn))


# ================================================================ 1. 끈 설정은 변하지 않는다 / 조립

@pytest.mark.integration
def test_off_is_bit_identical_and_ignores_blocks():
    obs, modes = _obs()
    blocks = attach_tc(obs)
    r_plain, r_tc = Ragged.from_obs(obs, modes), Ragged.from_obs(blocks, modes)
    assert r_plain.tac_glob is None and r_plain.tac_cand is None and r_tc.tac_glob.shape == (len(obs), TAC_GLOB)
    FEAT.TACTICAL_CALC = False
    off = collate_ragged(r_plain)
    off_with_blocks = collate_ragged(r_tc)             # 블록이 실려 있어도 끈 설정에서는 무시된다
    assert off.glob_tc is None and off.cand_tc is None and off_with_blocks.glob_tc is None
    assert "glob_tc" not in {k for k, v in off.to("cpu").items() if v is not None}
    on = collate_ragged(r_tc, tactical_calc=True)
    for f in dataclasses.fields(FEAT.Batch):
        a, b, c = getattr(off, f.name), getattr(on, f.name), getattr(off_with_blocks, f.name)
        if f.name in ("glob_tc", "cand_tc"):
            continue
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype == c.dtype and np.array_equal(a, b) and np.array_equal(a, c), f.name
        elif f.name == "groups":
            assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b, strict=True))
        else:
            assert a == b == c, f.name
    # 망 생성이 전역 기본값을 설정 따라 맞춘다
    make_net(tc=1); assert FEAT.TACTICAL_CALC is True
    make_net(tc=0); assert FEAT.TACTICAL_CALC is False


@pytest.mark.integration
def test_assembly_rows_dedup_and_missing_block():
    obs, modes = _obs()
    obs = attach_tc(obs, seed=3)
    r = Ragged.from_obs(obs, modes)
    for dedup in ("off", "all"):
        b = collate_ragged(r, tactical_calc=True, dedup=dedup)
        step_of_glob = np.searchsorted(r.tok_off, b.glob_tok, side="right") - 1
        assert np.array_equal(b.glob_tc, np.stack([o.tac_glob for o in obs])[step_of_glob])
        assert b.glob_tc.shape == (len(b.glob_tok), TAC_GLOB) and b.glob_tc.dtype == np.float32
        assert b.cand_tc.shape == (len(b.cand_step), TAC_CAND) and b.cand_tc.dtype == np.float32
        if dedup == "off":
            assert np.array_equal(b.cand_tc, np.concatenate([o.tac_cand for o in obs]))
    keep = FEAT.dedup_classes(r, "all") == np.arange(len(r.cand_ints))
    assert keep.sum() < len(keep)        # 합성 프레임에 중복 후보(같은 일격 여러 장)가 있다
    d = collate_ragged(r, tactical_calc=True, dedup="all")
    assert np.array_equal(d.cand_tc, np.concatenate([o.tac_cand for o in obs])[keep])
    # 블록이 없는 Ragged 는 즉시 실패한다(조용히 0 으로 채우지 않는다)
    with pytest.raises(ValueError, match="전술 확장 블록"):
        collate_ragged(Ragged.from_obs(_obs()[0], modes), tactical_calc=True)
    # 일부 프레임에만 있으면 Ragged 를 만드는 순간 실패
    mixed = obs[:3] + _obs()[0][3:6]
    with pytest.raises(ValueError, match="일부 프레임"):
        Ragged.from_obs(mixed, modes[:6])
    # 후보 수가 맞지 않는 블록
    bad = dataclasses.replace(obs[0], tac_cand=obs[0].tac_cand[:-1])
    with pytest.raises(ValueError):
        Ragged.from_obs([bad], modes[:1])


@pytest.mark.unit
def test_off_instances_have_unchanged_dict():
    """꺼진 설정: Obs·Ragged 인스턴스의 __dict__ 에 tac 키가 없다(리팩터 게이트가 vars() 로 해시하는 값이 예전과 같다). 켜면 키가 생긴다."""
    obs, modes = _obs()
    assert not ({"tac_glob", "tac_cand"} & set(vars(obs[0]))) and not ({"tac_glob", "tac_cand"} & set(vars(Ragged.from_obs(obs, modes))))
    assert obs[0].tac_glob is None and Ragged.from_obs(obs, modes).tac_cand is None
    on = attach_tc(obs)
    assert {"tac_glob", "tac_cand"} <= set(vars(on[0])) and {"tac_glob", "tac_cand"} <= set(vars(Ragged.from_obs(on, modes)))
    assert dataclasses.replace(on[0], tac_glob=None, tac_cand=None).tac_glob is None


@pytest.mark.unit
def test_ragged_ops_carry_blocks():
    obs, modes = _obs()
    obs = attach_tc(obs, seed=5)
    r = Ragged.from_obs(obs, modes)
    idx = np.array([4, 0, 2])
    s = r.select(idx)
    assert np.array_equal(s.tac_glob, r.tac_glob[idx])
    assert np.array_equal(s.tac_cand, np.concatenate([obs[i].tac_cand for i in idx]))
    both = Ragged.concat([r.select(np.arange(3)), r.select(np.arange(3, len(obs)))])
    assert np.array_equal(both.tac_glob, r.tac_glob) and np.array_equal(both.tac_cand, r.tac_cand)
    with pytest.raises(ValueError):
        Ragged.concat([r, Ragged.from_obs(_obs()[0], modes)])
    assert np.array_equal(r.drop_kind(int(P.TokenKind.FUTURE_CONTENT)).tac_glob, r.tac_glob)
    # 局外 주의 확장(attend=True)이 보스 기록을 보충해도 블록은 그대로 배치된다
    b = collate_ragged(r, attend=True, tactical_calc=True, dedup="off")
    has_glob = np.array([(o.tok_ints[:, 0] == int(P.TokenKind.GLOBAL)).any() for o in obs])      # 전역 기록이 없는 프레임은 glob_tc 행도 없다
    assert np.array_equal(b.cand_tc, r.tac_cand) and np.array_equal(b.glob_tc, r.tac_glob[has_glob])
    # 국면 뷰(deck_view)는 영 블록
    v = FEAT.deck_view(obs[1])
    assert v.tac_glob is not None and not v.tac_glob.any() and v.tac_cand.shape == (0, TAC_CAND)
    Ragged.from_obs([obs[0], v], np.array([1, 1]))


@pytest.mark.unit
def test_dedup_violations_checker():
    from test_action_dedup import strikes_frame
    f = attach_tc([strikes_frame(4, 4)], seed=1)[0]
    r0 = Ragged.from_obs([f], np.ones(1))
    cls = FEAT.dedup_classes(r0, "all")
    assert list(cls[:4]) == [0, 0, 0, 0]                                 # 같은 일격 네 장은 한 묶음
    c = f.tac_cand.copy()
    c[1:4] = c[0]                                                        # 대표 행과 같은 블록이면 위반 0
    assert TC.dedup_violations(Ragged.from_obs([dataclasses.replace(f, tac_cand=c)], np.ones(1))) == 0
    c[2, 4] += 0.5                                                       # 같은 묶음인데 블록이 다르면 정보가 조용히 사라진다
    assert TC.dedup_violations(Ragged.from_obs([dataclasses.replace(f, tac_cand=c)], np.ones(1))) == 1


@pytest.mark.unit
def test_block_masking_and_drop():
    g = np.arange(2 * TAC_GLOB, dtype=np.float32).reshape(2, TAC_GLOB) + 1
    c = np.arange(3 * TAC_CAND, dtype=np.float32).reshape(3, TAC_CAND) + 1
    kind = np.array([ActionKind.PLAY_CARD, ActionKind.USE_POTION, ActionKind.END_TURN])
    gz, cz = TC.zero_blocks(g, c, kind, ("survive",))
    assert not gz[:, 2:11].any() and (gz[:, 11:] == g[:, 11:]).all() and (gz[:, :2] == g[:, :2]).all()
    assert not cz[:, 5:10].any() and (cz[:, 10:] == c[:, 10:]).all() and (g == np.arange(2 * TAC_GLOB).reshape(2, -1) + 1).all()
    gz, cz = TC.zero_blocks(g, c, kind, ("potion_rows",))
    assert not cz[1].any() and (cz[0] == c[0]).all() and (cz[2] == c[2]).all() and (gz == g).all()
    gz, cz = TC.zero_blocks(g, c, kind, ("dominion_emb",))
    assert not gz[:, 23].any() and (gz[:, :23] == g[:, :23]).all()
    gz, cz = TC.zero_blocks(g, c, kind, ("all",))
    assert not gz.any() and not cz.any()
    gz, cz = TC.zero_blocks(g, c, kind, ("dominion_corr", "kill"))
    assert not gz[:, [3, 21, 22, 11, 12, 13, 14, 15]].any() and not cz[:, [3, 4, 6, 10, 11, 12, 13]].any()
    with pytest.raises(ValueError, match="알 수 없는"):
        TC.check_blocks(["nope"])
    # collate 의 tc_zero 는 같은 결과(배치 안)
    obs, modes = _obs()
    r = Ragged.from_obs(attach_tc(obs), modes)
    b0 = collate_ragged(r, tactical_calc=True)
    bz = collate_ragged(r, tactical_calc=True, tc_zero=("all",))
    assert not bz.glob_tc.any() and not bz.cand_tc.any() and b0.glob_tc.any()
    # 프레임 드롭
    off = np.array([0, 3, 5])
    gd, cd = TC.drop_frames(np.ones((2, TAC_GLOB), np.float32), np.ones((5, TAC_CAND), np.float32), np.array([0, 3, 5]), 0.999999, np.random.default_rng(0))
    assert not gd.any() and not cd.any()
    gd, cd = TC.drop_frames(np.ones((2, TAC_GLOB), np.float32), np.ones((5, TAC_CAND), np.float32), np.array([0, 3, 5]), 0.0, np.random.default_rng(0))
    assert gd.all() and cd.all()
    with pytest.raises(ValueError):
        TC.drop_frames(g, c, off, 1.0, np.random.default_rng(0))


# ================================================================ 2. 모델: 크기·0 초기화·0단계 항등·기울기

@pytest.mark.integration
def test_param_count_zero_init_and_rng_preserved():
    m = TC.TacticalCalcProj(256)
    assert sum(p.numel() for p in m.parameters()) == 13_312 == 52 * 256
    assert sorted(dict(m.named_parameters())) == ["cand.weight", "dom.weight", "glob.weight"]
    assert all(float(p.abs().sum()) == 0 for p in m.parameters())
    assert m.glob.weight.shape == (256, 23) and m.cand.weight.shape == (256, 16) and m.dom.weight.shape == (13, 256)
    torch.manual_seed(7); a = torch.rand(3)
    torch.manual_seed(7); TC.TacticalCalcProj(64); b = torch.rand(3)
    assert torch.equal(a, b)                    # 생성이 바깥 난수열을 건드리지 않는다
    # state_dict 키 순서: tc 는 dc 뒤 맨 끝
    net = make_net(dc=True, tc=1)
    keys = list(net.state_dict())
    assert keys[-3:] == ["tc.glob.weight", "tc.cand.weight", "tc.dom.weight"] and keys.index("dc.glob.weight") < keys.index("tc.glob.weight")
    assert [k for k in keys if k.startswith("dc.")] == ["dc.glob.weight", "dc.cand.weight"]
    with pytest.raises(ValueError, match="tactical_calc"):
        PolicyValueNet(mcfg(tc=2))


@pytest.mark.integration
@pytest.mark.parametrize("dc", [False, True])
@pytest.mark.parametrize("arch", ["run9", "a1", "plain"])
def test_step0_exact_identity(arch, dc):
    kw = {"run9": {}, "a1": dict(A1), "plain": dict(unified_cand=False, cand_attn=False, cand_edge_bias=False, cand_zero_sum=False)}[arch]
    off = make_net(0, dc=dc, tc=0, **kw)
    blob = {"state": off.state_dict(), "config": {"model": dataclasses.asdict(off.cfg)}}
    on = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval()
    load_resume_weights(on, blob)                       # 허용 누락은 tc.* 뿐이어야 한다(dc 가 있으면 dc.* 는 그대로 적재)
    assert all(float(p.detach().abs().sum()) == 0 for p in on.tc.parameters())
    on2 = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval()
    load_state(on2, off.state_dict())                   # load_state 경로(_NEW_HEADS)
    obs, modes = _obs()
    xm = bool(kw.get("xmem_attn"))
    b_off = collate_ragged(Ragged.from_obs(obs, modes), xmem=xm, domain_calc=dc, tactical_calc=False).to("cpu")
    b_on = collate_ragged(Ragged.from_obs(attach_tc(obs), modes), xmem=xm, domain_calc=dc, tactical_calc=True).to("cpu")
    assert float(b_on["glob_tc"].abs().sum()) > 0 and float(b_on["cand_tc"].abs().sum()) > 0
    for fn in ("forward_all", "forward_actor", "forward_infer"):
        ref = outs(off, b_off, fn)
        same(ref, outs(on, b_on, fn))
        same(ref, outs(on2, b_on, fn))
    with pytest.raises(RuntimeError, match="tactical_calc 망에는"):         # 켠 망은 블록 없는 배치를 거부한다
        on.forward_all(b_off)


@pytest.mark.integration
def test_nonzero_gradient_flow():
    net = make_net(0, dc=True, tc=1).train()
    with torch.no_grad():
        for p in net.tc.parameters():
            p.zero_()
    obs, modes = _obs()
    b = tc_batch(obs, modes, True, domain_calc=True)
    lg, v, phi, ex = net.forward_all(b)
    lp = torch.log_softmax(lg.float(), -1)
    (-torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].sum() + v.float().square().sum()).backward()
    for n, p in net.tc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and int(p.grad.count_nonzero()) > 0, n
    assert int(net.tc.glob.weight.grad[:, :20].count_nonzero()) > 0
    assert float(net.tc.dom.weight.grad[0].abs().sum()) == 0         # 권능 없음(0) 행은 padding_idx 라 기울기가 없다


@pytest.mark.unit
def test_dominion_index_clamps_and_padding_contributes_zero():
    m = TC.TacticalCalcProj(8)
    with torch.no_grad():
        m.dom.weight.copy_(torch.arange(13 * 8, dtype=torch.float32).reshape(13, 8))
        m.dom.weight[0].zero_()
    g = torch.zeros(4, 24)
    g[:, 23] = torch.tensor([0.0, 3.0, 12.4, 99.0])                   # 0, 3, 반올림 12, 범위 밖은 12 로 자른다
    out = m.glob_add({"glob_tc": g}, torch.float32)
    assert not out[0].any() and torch.equal(out[1], m.dom.weight[3]) and torch.equal(out[2], m.dom.weight[12]) and torch.equal(out[3], m.dom.weight[12])


@pytest.mark.integration
@pytest.mark.parametrize("v4", [False, True])
@torch.no_grad()
def test_cuda_graph_runner_cpu_parity_nonzero_tc(v4):
    flags = dict(A1, layers=8, xmem_layers=(1, 3, 5, 7)) if v4 else dict(layers=8)
    net = make_net(0, dc=True, tc=1, **flags)
    g = torch.Generator().manual_seed(7)
    for p in net.tc.parameters():       # 0 이 아닌 tc 가중치(권능 임베딩 0 행은 제외): 정적 버퍼의 glob_tc·cand_tc 배치와 권능 색인 경로를 실제로 검증한다
        p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    net.tc.dom.weight[0].zero_()
    runner = CUDAGraphActorRunner(net, [(4, 32, 40, 128, 8)])
    cases = (([_combat(5, 0), bare_frame()], [1, 1]), ([_ooc_card_frame(), rich_combat_frame()], [1, 1]),
             ([_combat(3, 1), _ooc_card_frame(), deck_only_frame()], [0, 1, 1]), ([bare_frame()] * 4, [0] * 4))
    for obs, modes in cases:
        b = collate_ragged(Ragged.from_obs(attach_tc(obs, seed=len(obs)), np.asarray(modes)), xmem=v4, domain_calc=True, tactical_calc=True).to("cpu")
        lg, v, phi, _ = net.forward_all(b, private_value=True)
        for a, e in zip(runner(b), (lg, v, phi)):
            torch.testing.assert_close(a, e, atol=1e-6, rtol=0)
        # 블록이 실제로 출력을 바꾼다(0 블록과 다르다): 입력 경로가 죽어 있지 않다
        z = collate_ragged(Ragged.from_obs(attach_tc(obs, seed=len(obs)), np.asarray(modes)), xmem=v4, domain_calc=True, tactical_calc=True, tc_zero=("all",)).to("cpu")
        assert not torch.equal(net.forward_all(z, private_value=True)[0], lg)
    stage, = runner.stages.values()
    assert stage.inputs["glob_tc"].shape == (128, TAC_GLOB) and stage.inputs["cand_tc"].shape == (4 * 8, TAC_CAND)
    assert runner.fallbacks == 0
    # 패딩 행 기여 0: 마지막 호출의 정적 버퍼에서 실제 기록·후보 밖 행은 0
    n_glob, n_cand = len(b["glob_tok"]), len(b["cand_step"])
    assert not stage.inputs["glob_tc"][n_glob:].any()
    assert not stage.inputs["cand_tc"][n_cand:].any()


@pytest.mark.integration
def test_packed_attention_path_parity():
    from test_cand_attn import packed_cpu
    net = make_net(1, dc=True, tc=1, unified_cand=False, cand_attn=False, cand_edge_bias=False, cand_zero_sum=False)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in net.tc.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    obs, modes = _obs()
    b = tc_batch(obs, modes, True, domain_calc=True)
    ref = net.forward_all(b, private_value=True)
    out = packed_cpu(net).forward_all(b, private_value=True)
    for x, y in zip(ref[:3], out[:3]):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=0)


@pytest.mark.integration
@pytest.mark.slow
def test_compiled_forward_backward_cpu():
    net = make_net(2, dc=True, tc=1).train()
    with torch.no_grad():
        for p in net.tc.parameters():
            p.zero_()
    obs, modes = _obs()
    b = tc_batch(obs, modes, True, domain_calc=True)
    ref = net.forward_all(b)
    out = torch.compile(net.forward_all, dynamic=True)(b)
    for x, y in zip(ref[:3], out[:3]):
        torch.testing.assert_close(x, y, atol=1e-5, rtol=0)
    lg, v = out[0], out[1]
    lp = torch.log_softmax(lg.float(), -1)
    (-torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].sum() + v.float().square().sum()).backward()
    assert int(net.tc.glob.weight.grad.count_nonzero()) > 0 and int(net.tc.cand.weight.grad.count_nonzero()) > 0


# ================================================================ 3. 옵티마이저·재개 5곳

@pytest.mark.unit
def test_five_hooks_unit():
    base = {"public_value_head": True, "value_hl": True, "public_value_hl": True, "domain_calc": True}
    assert O.switch_groups_of(base)[-1] == "dc"
    assert O.switch_groups_of({**base, "tactical_calc": 1})[-2:] == ["dc", "tc"]           # 1. dc 뒤 맨 끝
    assert O.switch_groups_of({**base, "domain_calc": False, "tactical_calc": 1})[-2:] == ["pub_hl", "tc"]
    assert O.switch_groups_of({**base, "tactical_calc": 0}) == O.switch_groups_of(base)
    assert O.TC_GROUP[0] == "tc" and "tc" not in {n for n, _ in O.SWITCH_GROUPS}
    assert "tc." in O.muon_deny()[0]                                                       # 3. Muon 제외
    from sts2rl.model_state import _NEW_HEADS
    assert _NEW_HEADS["tc."] is None                                                      # 5. 새 헤드
    net = make_net(0, dc=True, tc=1)
    cfg = dataclasses.replace(TrainConfig(), model=net.cfg, optimizer="muon")
    plan = O.plan_ownership(net, cfg, 0)                                                   # 2. 소유권 표
    assert plan.group_names()[-3:] == ("pub_hl", "dc", "tc") and plan.switch_layout[-3:] == ("pub_hl", "dc", "tc")
    assert set(dict(plan.layout)["tc"]) == {"tc.glob.weight", "tc.cand.weight", "tc.dom.weight"}
    assert set(dict(plan.layout)["dc"]) == {"dc.glob.weight", "dc.cand.weight"}
    assert not any(n.startswith("tc.") for n, _ in plan.muon_items)
    assert all(plan.stepper[n] == O.MAIN for n in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight"))
    # 꼬리 밖에 두면 재개 정렬이 SystemExit
    sd = {"state": {}, "param_groups": [{"params": [0]}, {"params": [1]}, {"params": [2]}]}
    with pytest.raises(SystemExit):
        O.align_opt_groups(sd, ["pub_hl", "dc"], ["pub_hl", "tc", "dc"], [1, 1, 1, 1])        # 음성 대조: tc 를 dc 앞에
    with pytest.raises(SystemExit):
        O.align_opt_groups(sd, ["pub_hl", "dc"], ["tc", "pub_hl", "dc"], [1, 1, 1, 1])
    O.align_opt_groups(sd, ["pub_hl", "dc"], ["pub_hl", "dc", "tc"], [1, 1, 1, 1])
    # 4. load_resume_weights: 허용 누락(tc.*) / 반대(망에 없고 검사점에 있으면 버림) / 그 밖의 누락은 RuntimeError
    off = make_net(0, dc=True, tc=0)
    blob = {"state": off.state_dict(), "config": {"model": dataclasses.asdict(off.cfg)}}
    on = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval()
    load_resume_weights(on, blob)
    drop = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=0)).eval()
    load_resume_weights(drop, {"state": on.state_dict(), "config": {"model": dataclasses.asdict(on.cfg)}})      # tc. 층을 버린다
    broken = {k: v for k, v in blob["state"].items() if k != "act_emb.weight"}          # tc.* 가 아닌 다른 키가 빠지면 여전히 거부
    with pytest.raises(RuntimeError, match="체크포인트 불일치"):
        load_resume_weights(PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval(), {**blob, "state": broken})
    # 수정 4 없이 적재하면(strict=False 그대로) 누락 집합이 허용 집합과 달라 RuntimeError 가 난다는 것을 재현한다
    missing, unexpected = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval().load_state_dict(blob["state"], strict=False)
    assert set(missing) == {"tc.glob.weight", "tc.cand.weight", "tc.dom.weight"} and not unexpected and set(missing) != set()


def _optimizers(net, cfg, schedule_free, blob=None):
    groups = _train_groups(net, net.cfg)["groups"]
    adam = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr)

    def align(key, **kwargs):
        return O.align_opt_groups(blob[key], O.switch_groups_of(blob["config"]["model"]), O.switch_groups_of(vars(net.cfg)), list(map(len, groups)), **kwargs)
    if blob:
        adam.load_state_dict(align("opt"))
    if schedule_free:
        sf = align("opt_sf", fresh=dict(k=0, weight_sum=0., lr_max=-1.)) if blob else None
        adam, _ = AdamScheduleFree.from_adam(adam, cfg.lr, sf_state=sf)
    muon = Muon(select(net), cfg.lr, sf=schedule_free)
    if blob:
        assert muon.load_state_dict(blob["muon"]) == len(muon.params)
    return adam, muon


@pytest.mark.integration
@pytest.mark.parametrize("schedule_free", [False, True])
def test_lossless_resume_dc_checkpoint_into_tc(tmp_path, schedule_free):
    """dc 꼬리 그룹이 이미 있는 검사점(v8000_dc 형)에서 tc 를 켜고 재개: 기존 그룹(dc 포함)·상태 비트 보존, tc 는 맨 끝 새 그룹."""
    old = make_net(0, dc=True, tc=0, d=64, pub_val_stop_grad=True).train()
    cfg = TrainConfig(model=old.cfg, lr=0.001, optimizer="muon", sf_adam=schedule_free, sf_muon=schedule_free)
    obs, modes = _obs()

    def step(net, opt, muon):
        b = collate_ragged(Ragged.from_obs(attach_tc(obs) if net.cfg.tactical_calc else obs, modes), domain_calc=True, tactical_calc=bool(net.cfg.tactical_calc)).to("cpu")
        opt.zero_grad(set_to_none=True)
        lg, v, _, ex = net.forward_all(b)
        lp = torch.log_softmax(lg.float(), -1)
        loss = (v - 1).square().mean() + (ex["v_pub"] - 1).square().mean() - torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].mean()
        (loss + 1e-4 * sum(p.mean() for p in net.parameters())).backward()
        muon.step(torch.ones(()))
        for p in muon.params:
            p.grad = None
        opt.step()

    opt, muon = _optimizers(old, cfg, schedule_free)
    for _ in range(2):
        step(old, opt, muon)
    path = tmp_path / "latest.pt"
    save_checkpoint(path, old, opt, cfg, 2, 0., 2, extra={"muon": muon.state_dict(), **({"opt_sf": opt.state_dict()} if schedule_free else {})})
    blob = torch.load(path, weights_only=False)
    assert any(k.startswith("dc.") for k in blob["state"]) and not any(k.startswith("tc.") for k in blob["state"])
    assert O.switch_groups_of(blob["config"]["model"])[-1] == "dc"
    new = PolicyValueNet(dataclasses.replace(old.cfg, tactical_calc=1)).train()
    cfg.model = new.cfg
    load_resume_weights(new, blob)
    restored, restored_muon = _optimizers(new, cfg, schedule_free, blob)
    named = dict(new.named_parameters())
    for name, p in old.named_parameters():
        assert torch.equal(p, named[name])
        assert_identical(opt.state.get(p), restored.state.get(named[name]))
    assert_identical(opt.state_dict()["param_groups"], restored.state_dict()["param_groups"][:-1])      # dc 그룹까지 그대로
    assert_identical(muon.state_dict(), restored_muon.state_dict())
    tail = restored.param_groups[-1]
    assert [id(p) for p in tail["params"]] == [id(named[k]) for k in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight")]
    assert [id(p) for p in restored.param_groups[-2]["params"]] == [id(named["dc.glob.weight"]), id(named["dc.cand.weight"])]
    assert all(not restored.state.get(p) for p in tail["params"])
    if schedule_free:
        assert tail["k"] == 0 and tail["weight_sum"] == 0.0
    assert not any(p is named[k] for k in named if k.startswith("tc.") for p in restored_muon.params)
    step(new, restored, restored_muon)
    assert all(float(p.detach().abs().sum()) > 0 for p in new.tc.parameters() if p is not new.tc.dom.weight)


# ================================================================ 4. 실물 v8000_full.pt 재개(실제 경로)

@pytest.fixture(scope="module")
def real_resume(tmp_path_factory):
    ckpt = V8000 if V8000.exists() else V5200
    if not ckpt.exists():
        pytest.skip(f"{V8000} 도 {V5200} 도 없다")
    from sts2rl.catalog import Catalog
    from sts2rl.ckpt_io import load_resume
    from sts2rl.optim_setup import build_adam, build_opt_surv, finish_optimizers, plan_ownership, restore_fh_opt
    tmp = tmp_path_factory.mktemp("tc_real")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    conf = tmp / "config.json"
    conf.write_text(json.dumps({k: v for k, v in blob["config"].items() if k != "run_dir"}), encoding="utf-8")
    (tmp / "run").mkdir()
    os.symlink(ckpt, tmp / "run" / "latest.pt")
    vocab_n = Catalog().vocab_size
    res = {}
    for tc in (False, True):
        cfg = TrainConfig.from_args(["--config", str(conf), "--model-tactical-calc", "1" if tc else "0", "--run-dir", str(tmp / "run"),
                                     *([] if (blob["config"].get("env_backend") == "rust" and blob["config"].get("eval_runs") == 0) else ["--eval-runs", "0", "--env-backend", "rust"])])
        cfg.model.xmem_layers = tuple(cfg.model.xmem_layers)
        torch.manual_seed(cfg.seed)
        net = PolicyValueNet(cfg.model)
        plan = plan_ownership(net, cfg, 0)
        groups = plan.param_groups(net)
        opt, opt_phi = build_adam(net, cfg, plan, torch.device("cpu"))
        rs = load_resume(net, opt, groups, cfg, tmp / "run" / "latest.pt", torch.device("cpu"), vocab_n)
        opt, muon, _, tag = finish_optimizers(net, opt, cfg, plan, groups, plan.group(net, "ca"), rs.blob, rs.cn_remap)
        fh_opt, _ = restore_fh_opt(net, cfg, plan, rs.blob, torch.device("cpu"))
        opt.no_step_params = plan.no_step(net)          # train.main 의 시작 단언 직전과 같다
        res[tc] = dict(net=net.eval(), opt=opt, muon=muon, tag=tag, plan=plan, rs=rs, cfg=cfg, groups=groups, opt_phi=opt_phi, fh_opt=fh_opt,
                       opt_surv=build_opt_surv(net, plan), own_clip=plan.clip_groups(net))
    return ckpt, blob, res


@pytest.mark.e2e
def test_real_checkpoint_resume_bit_identical(real_resume):
    ckpt, blob, res = real_resume
    print(f"\n실물 재개 검사점: {ckpt}")
    a, b = res[False], res[True]
    base_has_dc = any(k.startswith("dc.") for k in blob["state"])
    names0, names1 = a["plan"].group_names(), b["plan"].group_names()
    assert names1 == names0 + ("tc",) and names1[-1] == "tc"
    if base_has_dc:
        assert names1[-2] == "dc"                           # v8000: tc 는 dc 바로 뒤 맨 끝
    assert a["plan"].muon_items == b["plan"].muon_items and a["tag"] == b["tag"]
    n0, n1 = a["net"], b["net"]
    named1 = dict(n1.named_parameters())
    for name, p in n0.named_parameters():
        assert torch.equal(p, named1[name]), name                                               # 가중치
        assert_identical(a["opt"].state.get(p), b["opt"].state.get(named1[name]))               # SF-Adam 파라미터별 상태
    sd0, sd1 = a["opt"].state_dict()["param_groups"], b["opt"].state_dict()["param_groups"]
    assert_identical(sd0, sd1[:-1])                                                              # dc 를 포함한 기존 그룹의 k·weight_sum·lr_max·초매개변수
    assert_identical(a["muon"].state_dict(), b["muon"].state_dict())                             # Muon(sf) 전 상태
    tail = b["opt"].param_groups[-1]
    assert [id(p) for p in tail["params"]] == [id(named1[k]) for k in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight")]
    assert all(not b["opt"].state.get(p) for p in tail["params"]) and tail.get("k", 0) == 0 and tail.get("weight_sum", 0.0) == 0.0
    if base_has_dc:
        dc_group = b["opt"].param_groups[-2]
        assert [id(p) for p in dc_group["params"]] == [id(named1["dc.glob.weight"]), id(named1["dc.cand.weight"])]
        assert dc_group.get("k") == a["opt"].param_groups[-1].get("k") and dc_group.get("k", 0) > 0     # dc 그룹은 손대지 않는다
    assert all(float(named1[k].detach().abs().sum()) == 0 for k in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight"))
    # 소유권: tc.* 는 MAIN, 같은 계획이 옵티마이저와 맞는다
    assert all(b["plan"].stepper[k] == O.MAIN for k in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight"))
    assert not any(n.startswith("tc.") for n, _ in b["plan"].muon_items)
    for r in (a, b):
        O.verify_ownership(r["plan"], r["net"], r["opt"], muon=r["muon"], fh_opt=r["fh_opt"], opt_surv=r["opt_surv"], opt_phi=r["opt_phi"], own_clip=r["own_clip"])
    # audit_first_version: 한 스텝도 밟지 않은 상태에서 스냅샷 대조는 변경 없음(오류 목록이 비어 있다)
    snap = O.snapshot_steps(b["opt"])
    assert O.audit_first_version(b["plan"], n1, b["opt"], snap) == []
    # 한 스텝도 밟지 않고 다시 저장해도 같다: 같은 상태 사전(비트)
    assert_identical(a["opt"].state_dict()["state"], {k: v for k, v in b["opt"].state_dict()["state"].items() if k in a["opt"].state_dict()["state"]})


@pytest.mark.e2e
def test_real_checkpoint_step0_outputs_bit_identical(real_resume):
    ckpt, blob, res = real_resume
    n0, n1 = res[False]["net"], res[True]["net"]
    obs, modes = _obs()
    kw = dict(attend=bool(n0.cfg.macro_attend), xmem=bool(n0.cfg.xmem_attn), domain_calc=bool(n0.cfg.domain_calc))
    b0 = collate_ragged(Ragged.from_obs(obs, modes), tactical_calc=False, **kw).to("cpu")
    b1 = collate_ragged(Ragged.from_obs(attach_tc(obs, seed=11), modes), tactical_calc=True, **kw).to("cpu")
    assert float(b1["glob_tc"].abs().sum()) > 0
    for fn in ("forward_all", "forward_actor", "forward_infer"):
        same(outs(n0, b0, fn), outs(n1, b1, fn), bytewise=True)           # 부호 비트까지 같다
    # 평가·교사가 쓰는 load_state 경로의 다른 두 가중치(sf_x, ema)도 같다
    for key in ("sf_x", "ema"):
        if not blob.get(key):
            continue
        state = blob[key] if key == "sf_x" else {k: (blob["ema"][k].to(v.dtype) if k in blob["ema"] else v) for k, v in blob["state"].items()}
        a = PolicyValueNet(n0.cfg).eval(); load_state(a, state, blob.get("content_names"))
        b = PolicyValueNet(n1.cfg).eval(); load_state(b, state, blob.get("content_names"))
        same(outs(a, b0), outs(b, b1), bytewise=True)


@pytest.mark.e2e
def test_real_checkpoint_one_step_gradients(real_resume):
    ckpt, blob, res = real_resume
    n0, n1 = res[False]["net"].train(), res[True]["net"].train()
    obs, modes = _obs()
    kw = dict(attend=bool(n0.cfg.macro_attend), xmem=bool(n0.cfg.xmem_attn), domain_calc=bool(n0.cfg.domain_calc))
    b0 = collate_ragged(Ragged.from_obs(obs, modes), tactical_calc=False, **kw).to("cpu")
    b1 = collate_ragged(Ragged.from_obs(attach_tc(obs, seed=11), modes), tactical_calc=True, **kw).to("cpu")
    for net, b in ((n0, b0), (n1, b1)):
        net.zero_grad(set_to_none=True)
        lg, v, _, ex = net.forward_all(b)
        lp = torch.log_softmax(lg.float(), -1)
        (-torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))[:, 0].sum() + v.float().square().sum() + ex["v_pub"].float().square().sum()).backward()
    for name, p in n1.tc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and int(p.grad.count_nonzero()) > 0, name
    g1 = dict(n1.named_parameters())
    worst = 0.0
    for name, p in n0.named_parameters():
        if p.grad is None:
            assert g1[name].grad is None, name
            continue
        worst = max(worst, float((p.grad - g1[name].grad).abs().max()))
    assert worst <= 1e-6, worst
    n0.eval(); n1.eval()


@pytest.mark.e2e
def test_real_checkpoint_ema_path(real_resume):
    """EMA 소비 경로(설계서 7절 3번): train.build_side_models 의 ema 가 tc.* 에서 현재 파라미터(0)로 시작하고 기존 키는 검사점 ema 그대로다."""
    ckpt, blob, res = real_resume
    if not blob.get("ema"):
        pytest.skip("ema 없음")
    from sts2rl.train import build_side_models
    outs_ = {}
    for tc in (False, True):
        r = res[tc]
        cfg = r["cfg"]
        sm = build_side_models(cfg, r["net"], r["rs"].blob, r["rs"].ema_loaded, torch.device("cpu"), 0)
        outs_[tc] = sm.ema
    if outs_[False] is None:
        pytest.skip("ema_decay=0")
    assert set(outs_[True]) - set(outs_[False]) == {"tc.glob.weight", "tc.cand.weight", "tc.dom.weight"}
    for k, v in outs_[False].items():
        assert torch.equal(v, outs_[True][k]), k
    assert all(float(outs_[True][k].abs().sum()) == 0 for k in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight"))


@pytest.mark.e2e
def test_real_checkpoint_contract_fingerprint_unchanged():
    ck = V8000
    if not ck.exists():
        pytest.skip(f"{ck} 없음")
    blob = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
    if blob.get("version") != 8000:
        pytest.skip("골든 지문은 v8000_full.pt 의 것이다")
    c = EvalContract.from_checkpoint(blob)
    assert c.fingerprint() == GOLDEN_FP["v8000"] and c.tactical_calc == 0 and "tactical_calc" not in c.as_dict() and "tc_zero" not in c.as_dict()


# ================================================================ 5. 평가 계약·ADINFER2

def _blob(dc=False, tc=0, character=None):
    mc = ModelConfig(**{**SMALL, **RUN9, "domain_calc": dc, "tactical_calc": tc})
    cfg = TrainConfig(model=mc).to_dict()
    if character:
        cfg["character"] = character
    return {"config": cfg, "obs_format": 27, "version": 1}


@pytest.mark.unit
def test_contract_fingerprint_invariant_when_off():
    """tactical_calc=0 이면 기존 지문이 기준 커밋 f342b24 에서 계산한 값과 비트 단위로 같다(골든)."""
    for dc in (False, True):
        c = EvalContract.from_checkpoint(_blob(dc))
        assert c.fingerprint() == GOLDEN_FP[f"dc{int(dc)}"]
        assert "tactical_calc" not in c.as_dict() and "tc_zero" not in c.as_dict()
        assert c.collate_kwargs() == {"attend": c.attend, "dedup": c.dedup, "xmem": c.xmem, "domain_calc": dc}
        req = EvalContract.from_checkpoint(_blob(dc, 0, "FOOL")).reset_request(ResetSpec(EpisodeKind.RUN, "SEED000001", game_mode="dread"), CAPS_RUST_ENVD)
        assert "tactical_calc" not in req
    # 키가 없던 옛 config(tactical_calc 필드가 생기기 전)도 같다
    blob = _blob(True)
    del blob["config"]["model"]["tactical_calc"]
    assert EvalContract.from_checkpoint(blob).fingerprint() == GOLDEN_FP["dc1"]


@pytest.mark.integration
def test_contract_tactical_on_and_ablation_override():
    c0 = EvalContract.from_checkpoint(_blob(True, 0, "FOOL"))
    c1 = EvalContract.from_checkpoint(_blob(True, 1, "FOOL"))
    assert c1.as_dict()["tactical_calc"] == 1 and c1.fingerprint() != c0.fingerprint() and "tc_zero" not in c1.as_dict()
    assert c1.collate_kwargs()["tactical_calc"] is True and "tc_zero" not in c1.collate_kwargs()
    req = c1.reset_request(ResetSpec(EpisodeKind.RUN, "SEED000001"), CAPS_RUST_ENVD)
    assert req["tactical_calc"] is True
    with pytest.raises(CapabilityError, match="tactical_calc"):                 # C# 백엔드로는 평가할 수 없다
        c1.reset_request(ResetSpec(EpisodeKind.RUN, "SEED000001"), CAPS_CSHARP)
    assert "tactical_calc" not in CAPS_CSHARP and "tactical_calc" in CAPS_RUST_ENVD
    z = c1.with_override(reason="절제", tc_zero=("survive", "all", "survive"))
    assert z.tc_zero == ("all", "survive") and z.fingerprint() not in (c1.fingerprint(), c0.fingerprint())
    assert z.collate_kwargs()["tc_zero"] == ("all", "survive") and z.as_dict()["tc_zero"] == ["all", "survive"]
    with pytest.raises(ContractError):
        c1.with_override(reason="x", tc_zero=("bogus",))
    with pytest.raises(ContractError, match="tactical_calc 체크포인트"):
        c0.with_override(reason="x", tc_zero=("all",))
    with pytest.raises(ContractError, match="사유"):
        dataclasses.replace(c1, tc_zero=("all",))


def _runner(tc, seed=0, d=32, tmp=None):
    from sts2eval.policy import PolicyRunner
    net = make_net(seed, dc=False, tc=tc, d=d)
    if tc:
        g = torch.Generator().manual_seed(11)
        with torch.no_grad():
            for p in net.tc.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            net.tc.dom.weight[0].zero_()
    cfg = TrainConfig(model=net.cfg)
    contract = EvalContract.from_checkpoint({"config": cfg.to_dict(), "obs_format": 27, "version": 1})
    return PolicyRunner(net, contract, device="cpu"), net


@pytest.mark.integration
def test_policy_runner_blocks_contract_and_ablation():
    from sts2eval.policy import FrameError
    runner, net = _runner(1)
    frames = attach_tc([combat_frame(3, fmt=27), combat_frame(2, fmt=27)], seed=4)
    kinds = [EpisodeKind.RUN] * 2
    out = runner.forward(frames, kinds)
    b = collate_ragged(Ragged.from_obs(frames, np.ones(2)), **runner.contract.collate_kwargs()).to("cpu")
    with torch.no_grad():
        ref = net.forward_all(b, private_value=True)[0].float().numpy()
    np.testing.assert_array_equal(out.logits, ref)
    with pytest.raises(FrameError, match="전술 확장 블록"):                      # 블록 없는 프레임
        runner.forward([combat_frame(3, fmt=27)], kinds[:1])
    with pytest.raises(FrameError, match="폭·행 수"):
        runner.forward([dataclasses.replace(frames[0], tac_cand=frames[0].tac_cand[:-1])], kinds[:1])
    # 절제: tc_zero=("all",) 은 영 블록과 같고 가중치가 0 이 아니면 켠 블록과 다르다
    zr = runner.__class__(net, runner.contract.with_override(reason="절제", tc_zero=("all",)), device="cpu")
    zeros = [dataclasses.replace(f, tac_glob=np.zeros_like(f.tac_glob), tac_cand=np.zeros_like(f.tac_cand)) for f in frames]
    np.testing.assert_array_equal(zr.forward(frames, kinds).logits, runner.forward(zeros, kinds).logits)
    assert not np.array_equal(zr.forward(frames, kinds).logits, out.logits)
    # 계약과 망 구조가 다르면 거부
    from sts2eval.policy import PolicyRunner
    with pytest.raises(ContractError, match="tactical_calc"):
        PolicyRunner(net, EvalContract.from_checkpoint(_blob(False, 0)), device="cpu")
    off_runner, _ = _runner(0)
    off_runner.forward([combat_frame(3, fmt=27)], kinds[:1])               # tc 없는 체크포인트는 블록 없는 프레임을 그대로 받는다
    off_runner.forward(frames, kinds)                                      # 블록이 실려 있어도 무시한다


@pytest.mark.integration
def test_adinfer_hello_bytes_and_batchpolicy_frames(tmp_path):
    from sts2eval.policy_batch import BatchPolicy
    h1 = b"ADINFER1" + struct.pack("<III", 34, 22, 14)
    assert adinfer.hello(0) == h1 and len(h1) == 20
    h2 = adinfer.hello(1)
    assert h2 == b"ADINFER2" + struct.pack("<IIIII", 34, 22, 14, 24, 16) and len(h2) == 28
    assert adinfer.parse_hello(h1) == 0 and adinfer.parse_hello(h2) == 1
    with pytest.raises(ValueError):
        adinfer.parse_hello(b"ADINFER2" + struct.pack("<IIIII", 34, 22, 14, 24, 15))
    with pytest.raises(ValueError):
        adinfer.parse_hello(b"ADINFER1" + struct.pack("<III", 34, 22, 15))
    # 체크포인트에서 읽기(읽을 수 없으면 ADINFER1)
    assert adinfer.checkpoint_tactical_calc(tmp_path / "missing.pt") == 0
    p0, p1 = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save({"config": {"model": {"tactical_calc": 0}}}, p0)
    torch.save({"config": {"model": {"tactical_calc": 1}}}, p1)
    assert (adinfer.checkpoint_tactical_calc(p0), adinfer.checkpoint_tactical_calc(p1)) == (0, 1)
    # ADINFER2 프레임 튜플: BatchPolicy.submit 결과가 PolicyRunner.forward 와 같다
    runner, net = _runner(1)
    bp = BatchPolicy(runner, buckets=[(4, 32, 40, 256, 16)])
    frames = attach_tc([combat_frame(3, fmt=27), combat_frame(2, fmt=27)], seed=2)

    def wire(o):
        return (o.header, o.tok_ints, o.tok_feats[:, :22], None, o.cand_ints, o.cand_feats[:, :14], o.tac_glob, o.tac_cand)
    bp.warmup()
    got = bp.collect(bp.submit([wire(o) for o in frames]))
    want = runner.forward(frames, [EpisodeKind.RUN] * 2)
    for k, (lg, v, aux, fh) in enumerate(got):
        np.testing.assert_allclose(lg, want.logits[k, :len(lg)], rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="6개"):                                   # 섞인 튜플
        bp.submit([wire(frames[0]), wire(frames[1])[:6]])
    from sts2eval.policy import FrameError
    with pytest.raises(FrameError):                                               # tc 계약에 6개 튜플(블록 없음)
        bp.submit([wire(frames[0])[:6]])
    # tc 꺼진 서버는 6개 튜플을 그대로 받는다(ADINFER1 동작 그대로)
    off_bp = BatchPolicy(_runner(0)[0], buckets=[(4, 32, 40, 256, 16)])
    off_bp.warmup()
    assert len(off_bp.collect(off_bp.submit([wire(frames[0])[:6]]))) == 1


# ================================================================ 6. 와이어: 수집기·평가 풀

def make_body(obs, ids, section=None, n_ext=None, tag=b"TAC1", widths=(TAC_GLOB, TAC_CAND), nbytes=None, tail=b""):
    """fool-envd poll 응답 본문(형식 27)을 합성한다. section 이 주어지면 확장 구획 1개를 붙인다."""
    n = len(obs)
    b = bytearray(struct.pack("<I", n))
    b += np.asarray(ids, "<i4").tobytes() + np.zeros(n, "u1").tobytes()
    headers = np.stack([o.header for o in obs]).astype("<i4")
    headers[:, 0] = 27
    b += headers.tobytes()
    b += np.concatenate([[0], np.cumsum([len(o.tok_ints) for o in obs])]).astype("<i8").tobytes()
    b += np.concatenate([[0], np.cumsum([len(o.cand_ints) for o in obs])]).astype("<i8").tobytes()
    b += np.concatenate([o.tok_ints for o in obs]).astype("<i4").tobytes()
    b += np.concatenate([o.tok_feats[:, :22] for o in obs]).astype("<f4").tobytes()
    b += np.concatenate([o.tok_priv for o in obs]).astype("<f4").tobytes()
    b += np.concatenate([o.cand_ints for o in obs]).astype("<i4").tobytes()
    b += np.concatenate([o.cand_feats[:, :14] for o in obs]).astype("<f4").tobytes()
    b += struct.pack("<I", 0) + struct.pack("<I", 0)                       # 부가 기록, 오류 기록
    if section is None and n_ext is None:
        return bytes(b) + struct.pack("<I", 0) + tail                      # 끝의 "확장 구획 수" u32 = 0(예전 본문과 바이트 동일)
    g, c = section
    payload = struct.pack("<II", *widths) + np.asarray(g, "<f4").tobytes() + np.asarray(c, "<f4").tobytes()
    b += struct.pack("<I", 1 if n_ext is None else n_ext) + tag + struct.pack("<I", len(payload) if nbytes is None else nbytes)
    return bytes(b) + payload + tail


def _frames27(k=3):
    frames = [combat_frame(3, fmt=27), combat_frame(2, fmt=27), combat_frame(4, fmt=27)][:k]
    return frames


@pytest.mark.unit
def test_wire_decode_batch_off_and_on():
    from sts2env.rust_collector import decode_batch
    frames = attach_tc(_frames27(), seed=9)
    ids = [5, 2, 7]
    plain = make_body(frames, ids)
    # u32 = 0(끔): 예전과 같은 본문이 그대로 해석되고 블록은 없다
    for i, o in decode_batch(plain, set(ids)):
        k = ids.index(i)
        assert o.tac_glob is None and o.tac_cand is None
        np.testing.assert_array_equal(o.tok_ints, frames[k].tok_ints)
        np.testing.assert_array_equal(o.cand_ints, frames[k].cand_ints)
    # u32 = 1(켬): 합성 glob_tc + cand_tc 구획
    g = np.stack([f.tac_glob for f in frames])
    c = np.concatenate([f.tac_cand for f in frames])
    body = make_body(frames, ids, section=(g, c))
    got = dict(decode_batch(body, set(ids), tactical_calc=True))
    for k, i in enumerate(ids):
        np.testing.assert_array_equal(got[i].tac_glob, frames[k].tac_glob)
        np.testing.assert_array_equal(got[i].tac_cand, frames[k].tac_cand)
        assert got[i].tac_glob.dtype == np.float32 and got[i].tac_cand.shape == (len(frames[k].cand_ints), TAC_CAND)
    # 와이어 스위치 불일치·변형은 즉시 명시적 오류
    with pytest.raises(EngineError, match="invalid Rust format 27"):
        decode_batch(body, set(ids), tactical_calc=False)              # 끈 쪽에 구획이 오면 예전과 같은 오류
    with pytest.raises(EngineError, match="extension sections"):
        decode_batch(plain, set(ids), tactical_calc=True)              # 켠 쪽에 구획이 없다(옛 바이너리)
    with pytest.raises(EngineError, match="extension sections"):
        decode_batch(make_body(frames, ids, section=(g, c), n_ext=2), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="tag"):
        decode_batch(make_body(frames, ids, section=(g, c), tag=b"TAC2"), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="width"):
        decode_batch(make_body(frames, ids, section=(g, c), widths=(TAC_GLOB, 15)), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="byte count"):
        decode_batch(make_body(frames, ids, section=(g, c), nbytes=12), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="truncated|payload|invalid"):
        decode_batch(body[:-4], set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="invalid Rust format 27"):
        decode_batch(body + b"\0", set(ids), tactical_calc=True)
    bad = g.copy(); bad[1, 3] = np.nan
    with pytest.raises(EngineError, match="payload"):
        decode_batch(make_body(frames, ids, section=(bad, c)), set(ids), tactical_calc=True)


@pytest.mark.integration
def test_wire_envpool_decoder_matches():
    from sts2eval.envpool import _decode_envd
    frames = attach_tc(_frames27(2), seed=4)
    ids = [0, 1]
    g, c = np.stack([f.tac_glob for f in frames]), np.concatenate([f.tac_cand for f in frames])
    out = _decode_envd(make_body(frames, ids, section=(g, c)), set(ids), True)
    for (i, o), f in zip(out, frames):
        np.testing.assert_array_equal(o.tac_glob, f.tac_glob)
        np.testing.assert_array_equal(o.tac_cand, f.tac_cand)
    assert all(o.tac_glob is None for _, o in _decode_envd(make_body(frames, ids), set(ids), False))
    with pytest.raises(EngineError):
        _decode_envd(make_body(frames, ids), set(ids), True)
    with pytest.raises(EngineError):
        _decode_envd(make_body(frames, ids, section=(g, c)), set(ids), False)


@pytest.mark.unit
def test_single_frame_extra_tac_parse():
    g = np.arange(TAC_GLOB, dtype=np.float32)
    c = np.ones((2, TAC_CAND), np.float32)
    pg, pc = P.parse_tac({"ver": 1, "g": g.tolist(), "c": c.tolist()}, 2)
    assert np.array_equal(pg, g) and np.array_equal(pc, c)
    assert P.parse_tac({"ver": 1, "g": g.tolist(), "c": []}, 0)[1].shape == (0, TAC_CAND)
    for bad in ({"ver": 2, "g": g.tolist(), "c": c.tolist()}, {"ver": 1, "g": g[:5].tolist(), "c": c.tolist()}, {"ver": 1, "g": g.tolist(), "c": c[:1].tolist()}):
        with pytest.raises(ValueError):
            P.parse_tac(bad, 2)


@pytest.mark.unit
def test_frame_guard_checks_blocks():
    from sts2eval.envpool import FrameGuard, FrameGuardError
    from sts2eval.contract import EpisodeKind
    c1 = EvalContract.from_checkpoint(_blob(False, 1))
    fg = FrameGuard(c1)
    o = attach_tc([combat_frame(3, fmt=27)])[0]
    fg.check(o, int(EpisodeKind.RUN))
    with pytest.raises(FrameGuardError, match="전술 확장 블록"):
        fg.check(dataclasses.replace(o, tac_glob=None, tac_cand=None), int(EpisodeKind.RUN))
    FrameGuard(EvalContract.from_checkpoint(_blob(False, 0))).check(dataclasses.replace(o, tac_glob=None, tac_cand=None), int(EpisodeKind.RUN))


def _fake_envd(tmp_path):
    script = tmp_path / "fake_envd.py"
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, struct, sys
        for line in sys.stdin.buffer:
            req = json.loads(line)
            with open(sys.argv[0] + ".log", "a") as f:
                f.write(json.dumps(req) + "\\n")
            if req["op"] == "configure":
                sys.stdout.buffer.write(struct.pack("<I", 2) + b"{{}}"); sys.stdout.buffer.flush()
            if req["op"] == "poll":
                break
        """))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _collector(monkeypatch, tmp_path, tc, p_drop=0.0):
    import sts2env.rust_collector as RC
    script = _fake_envd(tmp_path)
    monkeypatch.setattr(RC, "find_rust_envd", lambda explicit=None: str(script))
    cfg = TrainConfig(env_backend="rust", envs_per_actor=2, tac_drop_p=p_drop)
    cfg.model.tactical_calc = tc
    col = RC.RustCollector(cfg, subprocess_devnull())
    return RC, col, script


def subprocess_devnull():
    import subprocess
    return subprocess.DEVNULL


@pytest.mark.integration
def test_collector_configure_and_reset_requests(monkeypatch, tmp_path):
    cfgs = {}
    for tc in (0, 1):
        sub = tmp_path / f"tc{tc}"
        sub.mkdir()
        RC, col, script = _collector(monkeypatch, sub, tc)
        col.send(0, {"op": "reset", "mode": "run", "seed": "S"})
        cfgs[tc] = (json.loads((Path(str(script) + ".log")).read_text().splitlines()[0]), dict(col.pending[0]))
        col.process.stdin.close(); col.process.stdout.close(); col.process.wait(timeout=5)
    off_req, off_pending = cfgs[0]
    on_req, on_pending = cfgs[1]
    assert off_req["config"]["expected"] == {"protocol": 2, "format": 27, "game_version": "v0.114.0"}            # 끔: 예전과 같다
    assert on_req["config"]["expected"] == {"protocol": 2, "format": 27, "game_version": "v0.114.0", "tactical_calc_ver": 1}
    assert "tactical_calc" not in off_pending and on_pending["tactical_calc"] is True
    assert {k: v for k, v in on_pending.items() if k != "tactical_calc"} == off_pending


@pytest.mark.integration
def test_collector_recv_ready_decodes_and_drops_blocks(monkeypatch, tmp_path):
    frames = attach_tc(_frames27(2), seed=6)
    ids = [0, 1]
    g, c = np.stack([f.tac_glob for f in frames]), np.concatenate([f.tac_cand for f in frames])
    body = make_body(frames, ids, section=(g, c))
    for p_drop, dropped in ((0.0, False), (0.999999, True)):
        sub = tmp_path / f"p{int(dropped)}"
        sub.mkdir()
        RC, col, _ = _collector(monkeypatch, sub, 1, p_drop)
        col.write = lambda req: None
        col.read = lambda: body
        col.pending = {0: {"op": "reset"}, 1: {"op": "reset"}}
        res = dict(col.recv_ready(0.0))
        for k in ids:
            if dropped:
                assert not res[k].tac_glob.any() and not res[k].tac_cand.any() and res[k].tac_cand.shape == frames[k].tac_cand.shape
            else:
                np.testing.assert_array_equal(res[k].tac_glob, frames[k].tac_glob)
        col.process.stdin.close(); col.process.stdout.close(); col.process.wait(timeout=5)


# ================================================================ 7. 설정·교사·기타 배선

@pytest.mark.unit
def test_train_config_flags_and_teacher():
    base = ["--env-backend", "rust", "--eval-runs", "0"]
    cfg = TrainConfig.from_args(base + ["--model-tactical-calc", "1", "--tac-drop-p", "0.05"])
    assert cfg.model.tactical_calc == 1 and cfg.tac_drop_p == 0.05
    assert TrainConfig.from_args([]).model.tactical_calc == 0 and TrainConfig.from_args([]).tac_drop_p == 0.0
    for argv in (["--model-tactical-calc", "1", "--eval-runs", "0"],                       # C# 백엔드에는 블록이 없다
                 ["--env-backend", "rust", "--model-tactical-calc", "1"],                  # 학습 중 평가기는 C# 엔진: 블록이 없다
                 base + ["--tac-drop-p", "0.05"],                                           # 블록 없는 망에는 드롭이 무의미
                 base + ["--model-tactical-calc", "2"],
                 base + ["--model-tactical-calc", "1", "--tac-drop-p", "1.0"]):
        with pytest.raises(SystemExit):
            TrainConfig.from_args(argv)
    from sts2rl.ckpt_io import build_teacher
    net = make_net(0, tc=0)
    FEAT.TACTICAL_CALC = True
    build_teacher({"config": {"model": dataclasses.asdict(net.cfg)}, "state": net.state_dict()}, dataclasses.replace(net.cfg, tactical_calc=1), "cpu")
    assert FEAT.TACTICAL_CALC is True                                                      # 교사 생성이 학생의 조립 전역값을 바꾸지 않는다
    with pytest.raises(SystemExit):
        build_teacher({"config": {"model": {**dataclasses.asdict(net.cfg), "tactical_calc": 1}}, "state": {}}, net.cfg, "cpu")


@pytest.mark.integration
def test_infer_socket_refuses_blocks():
    from sts2rl.infer import encode_ragged
    obs, modes = _obs()
    encode_ragged(Ragged.from_obs(obs, modes))                          # 블록 없는 Ragged 는 예전과 같다
    with pytest.raises(NotImplementedError, match="ADINFER2"):
        encode_ragged(Ragged.from_obs(attach_tc(obs), modes))


@pytest.mark.integration
def test_shm_and_bridge_roundtrip_carry_blocks():
    from sts2rl import bridge
    from sts2rl.shm_batch import _shm_collect, _shm_restore
    obs, modes = _obs()
    r = Ragged.from_obs(attach_tc(obs, seed=8), modes)
    arrs: list = []
    packed = _shm_collect(r, arrs, min_bytes=1)
    buf = bytearray(sum(-(-a.nbytes // 64) * 64 + 64 for a in arrs) + 64)
    offs, pos = [], 0
    for a in arrs:
        offs.append(pos); np.ndarray(a.shape, a.dtype, buffer=buf, offset=pos)[...] = a; pos += -(-a.nbytes // 64) * 64 + 64
    back = _shm_restore(packed, buf, offs)
    assert np.array_equal(back.tac_glob, r.tac_glob) and np.array_equal(back.tac_cand, r.tac_cand)
    body = bridge.encode({"r": r})
    hl, pl = struct.unpack("<QQ", body[4:20])
    dec = bridge.decode(body[20:20 + hl], body[20 + hl:20 + hl + pl])
    assert np.array_equal(dec["r"].tac_glob, r.tac_glob) and np.array_equal(dec["r"].tac_cand, r.tac_cand)
    plain = bridge.decode(*(lambda b: (b[20:20 + struct.unpack("<QQ", b[4:20])[0]], b[20 + struct.unpack("<QQ", b[4:20])[0]:]))(bridge.encode({"r": Ragged.from_obs(obs, modes)})))
    assert plain["r"].tac_glob is None


# ================================================================ 8. Gate 0-d 센서스 도구

def _census():
    spec = importlib.util.spec_from_file_location("tactical_census", ROOT / "tools" / "tactical_census.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _g(**kw):
    g = [0.0] * 24
    g[0] = 1.0
    for k, v in kw.items():
        g[int(k[1:])] = v
    return g


def _turn(c, t, hp=50, mhp=80, ss=False, v=0.5, **g):
    return {"c": c, "t": t, "hp": hp, "mhp": mhp, "g": _g(**g), "ss": ss, "v": v, "n": 3}


def _run(win=False, died=True, turns=(), last=0, **kw):
    return {"win": win, "stuck": False, "floor": 10, "act": 1, "died_in_combat": died, "last_combat": last, "turns": list(turns), "by_dom": {}, "frames": 3, **kw}


@pytest.mark.unit
def test_census_classify_runs():
    T = _census()
    # 놓친 생존 계획(카드 계획이 있었는데 사망): eot_lethal=0, 한 스텝 생존 없음 → 다중 카드
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.4, g8=0.0), _turn(0, 1, g2=1.6, g8=0.0, ss=False)]))
    assert f["miss_survival_plan"] and f["miss_survival_multi"] and not f["miss_potion_save"] and not f["miss_kill_all"]
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.6, g8=0.0, ss=True)]))
    assert f["miss_survival_plan"] and not f["miss_survival_multi"]
    # 포션으로만 살 수 있었음
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.6, g8=1.0, g10=1.0)]))
    assert f["miss_potion_save"] and not f["miss_survival_plan"]
    # 어쩔 수 없는 사망: 계획 없음, 포션도 소용없음
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.6, g8=1.0, g10=0.0)]))
    assert not any(v for k, v in f.items() if k != "died_in_combat")
    # 놓친 전체 처치: 앞선 턴에서 kill_all=1 이었는데 전투가 끝나지 않고 사망. 다른 전투의 턴은 세지 않는다
    f = T.classify_run(_run(last=1, turns=[_turn(0, 0, g11=1.0, g8=1.0), _turn(1, 0, g11=1.0, g8=1.0), _turn(1, 1, g8=1.0)]))
    assert f["miss_kill_all"] and not f["miss_survival_plan"]
    f = T.classify_run(_run(last=1, turns=[_turn(0, 0, g11=1.0, g8=1.0), _turn(1, 0, g8=1.0)]))
    assert not f["miss_kill_all"]
    f = T.classify_run(_run(last=0, turns=[_turn(0, 0, g11=0.0, g12=1.0, g8=1.0)]))
    assert f["miss_potion_kill"] and not f["miss_kill_all"]
    # Dread 교정 치명: 교정 손실 ≥ HP, 교정을 뺀 손실 < HP(2열 − 3열 × 최대 HP / HP)
    f = T.classify_run(_run(turns=[_turn(0, 0, hp=40, mhp=80, g2=1.2, g3=0.2, g8=1.0, g21=0.2)]))     # 1.2 − 0.2 × 2 = 0.8
    assert f["dread_corrected_lethal"]
    f = T.classify_run(_run(turns=[_turn(0, 0, hp=40, mhp=80, g2=1.2, g3=0.0, g8=1.0)]))
    assert not f["dread_corrected_lethal"]
    # 승리·전투 밖 사망은 모두 False
    assert not any(T.classify_run(_run(win=True, died=False, turns=[_turn(0, 0, g8=0.0)])).values())


@pytest.mark.unit
def test_census_verdict_no_go_and_go():
    T = _census()
    rng = np.random.default_rng(0)
    # 드문 놓침: 1000런 중 2런(0.2% < 0.5%), 잔차에 블록 정보 없음 → NO-GO
    runs = []
    for i in range(1000):
        died = i % 3 == 0
        turns = [_turn(0, t, g2=float(rng.uniform(0, 1)), g8=1.0, v=float(rng.uniform(0.3, 0.7))) for t in range(3)]
        runs.append(_run(win=not died, died=died, turns=turns))
    runs[0]["turns"][-1]["g"][8] = 0.0
    runs[3]["turns"][-1]["g"][11] = 1.0
    s = T.analyze(runs)
    assert s["runs"] == 1000 and s["missed"]["survival_or_kill_union"]["n"] == 2 and abs(s["gate"]["missed_union_rate"] - 0.002) < 1e-12
    assert s["gate"]["verdict"] == "NO-GO" and s["info_gain"]["delta_r2"] is not None and s["info_gain"]["delta_r2"] < T.THRESH_R2
    # 흔한 놓침: 런의 2% → GO
    for i in range(0, 60, 3):
        runs[i]["turns"][-1]["g"][8] = 0.0
    s2 = T.analyze(runs)
    assert s2["missed"]["survival_or_kill_union"]["rate"] >= 0.01 and s2["gate"]["verdict"].startswith("GO")
    assert "NO-GO" not in T.render(s2) and "NO-GO" in T.render(s)


@pytest.mark.unit
def test_census_info_gain_detects_explained_residual():
    T = _census()
    rng = np.random.default_rng(1)
    runs = []
    for i in range(400):
        x = float(rng.uniform(0, 1))
        win = rng.random() < 0.3 + 0.5 * x                  # 승패가 블록 열 하나(g4)에 의존, V_pub 은 그것을 모른다
        runs.append(_run(win=bool(win), died=not win, turns=[_turn(0, 0, g4=x, g8=1.0, v=0.5)]))
    ig = T.info_gain(runs)
    assert ig["delta_r2"] > 0.05 and ig["n_turns"] == 400
    flat = [_run(win=bool(rng.random() < 0.5), turns=[_turn(0, 0, g4=float(rng.uniform()), g8=1.0, v=0.5)]) for _ in range(400)]
    assert T.info_gain(flat)["delta_r2"] < 0.02
    assert T.info_gain(runs[:10])["delta_r2"] is None                   # 표본이 작으면 건너뛴다


@pytest.mark.integration
def test_census_hook_turns_corrections_and_cli(tmp_path):
    T = _census()
    hook = T.make_hook()
    run = SimpleNamespace(state={})
    hook.on_run_start(run)

    def obs(hp, g, cand_rows, in_combat=True, kinds=None):
        k = kinds or [ActionKind.PLAY_CARD] * (len(cand_rows) - 1) + [ActionKind.END_TURN]
        ci = np.zeros((len(cand_rows), 5), np.int32)
        ci[:, 0] = k
        return SimpleNamespace(in_combat=in_combat, hp=hp, max_hp=80, tac_glob=np.asarray(g, np.float32), tac_cand=np.asarray(cand_rows, np.float32), cand_ints=ci)

    def crow(**kw):
        r = [0.0] * 16
        r[0] = 1.0
        for k, v in kw.items():
            r[int(k[1:])] = v
        return r
    out = SimpleNamespace(extras={"v_pub": 0.4})
    # 전투 0, 턴 0: 두 프레임(카드 → 턴 종료). 첫 프레임이 턴 요약이 된다. 교정(d_kills ≠ 0)이 있는 프레임 1개
    hook.on_step(run, obs(50, _g(g2=0.7, g8=1.0, g23=3.0), [crow(c5=0.9), crow(c5=0.7, c3=0.5), crow(c5=1.2)]), out, 0)
    hook.on_step(run, obs(50, _g(g2=0.9, g23=3.0), [crow(c5=0.5), crow(c5=0.9)]), out, 1)      # END_TURN
    hook.on_step(run, obs(50, [0.0] * 24, [crow()], kinds=[ActionKind.PLAY_CARD]), out, 0)       # 블록 없는 프레임(적 턴 선택): 건너뛴다
    hook.on_step(run, obs(30, _g(g2=1.3, g8=0.0, g23=3.0), [crow(c5=1.1), crow(c5=1.3)]), out, 1)       # 턴 1: 한 스텝 생존 없음
    res = hook.on_run_end(run, None, {"win": False, "stuck": False, "floor": 7, "act": 1, "err": None})
    assert res["died_in_combat"] and len(res["turns"]) == 2 and res["turns"][0]["g"][23] == 3.0 and res["turns"][0]["v"] == pytest.approx(0.4)
    assert res["turns"][0]["ss"] and not res["turns"][1]["ss"]
    assert res["by_dom"]["3"] == [3, 1]                                  # 권능 3: 프레임 3개 중 교정 활성 1개
    f = T.classify_run(res)
    assert f["miss_survival_plan"] and f["miss_survival_multi"]
    # 블록 없는 풀은 즉시 실패
    run2 = SimpleNamespace(state={}); hook.on_run_start(run2)
    bad = obs(50, _g(), [crow()]); bad.tac_glob = None
    with pytest.raises(RuntimeError, match="전술 확장 블록"):
        hook.on_step(run2, bad, out, 0)
    # 전투 밖 프레임이 전투를 끊고, 다음 전투는 새 번호를 받는다
    hook.on_step(run2, obs(50, _g(g8=1.0), [crow(), crow()]), out, 1)
    hook.on_step(run2, obs(50, _g(), [crow()], in_combat=False, kinds=[ActionKind.MAP_MOVE]), out, 0)
    hook.on_step(run2, obs(50, _g(g8=1.0), [crow(), crow()]), out, 1)
    r2 = hook.on_run_end(run2, None, {"win": True, "stuck": False, "floor": 3, "act": 1, "err": None})
    assert [t["c"] for t in r2["turns"]] == [0, 1] and not r2["died_in_combat"]
    # CLI: analyze 가 jsonl 을 읽고 요약을 쓴다
    path = tmp_path / "census.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (res, r2)) + "\n")
    assert T.main(["analyze", str(path), "--json", str(tmp_path / "s.json")]) == 0
    s = json.loads((tmp_path / "s.json").read_text())
    assert s["runs"] == 2 and s["correction_active"]["by_dominion"]["3"]["frames"] == 3


class _FakePool:
    """합성 프레임을 내는 환경 풀(Rust 없이 PyDriver·센서스 `run` 경로 전체를 돈다). 런마다 전투 프레임 K개 뒤 사망 종료 프레임."""
    backend, caps = "fake", CAPS_RUST_ENVD | {"any_character"}        # 합성 체크포인트의 캐릭터는 IRONCLAD

    def __init__(self, contract, k=4):
        self.contract, self.k, self.n = contract, k, 3
        self.pos, self.kind, self.tag, self.queue, self.resets = {}, {}, {}, [], []

    def __len__(self):
        return self.n

    def reset(self, slot, spec):
        self.pos[slot], self.kind[slot], self.tag[slot] = 0, spec.kind, spec.tag
        self.resets.append(self.contract.reset_request(spec, self.caps))
        self.queue.append(slot)

    def step(self, slot, action):
        self.pos[slot] += 1
        self.queue.append(slot)

    def kill(self, slot, reason):
        pass

    def last_request(self, slot):
        return None

    def fingerprint(self):
        return {"backend": self.backend}

    def close(self):
        pass


@pytest.mark.integration
def test_census_run_end_to_end_with_fake_pool(tmp_path, monkeypatch):
    """`tactical_census run`: 풀 계약만 tactical_calc=1(Rust 가 블록을 낸다), 정책 계약·행동은 체크포인트 그대로(블록을 읽지 않는다)."""
    import sts2eval.envpool as EP
    from sts2eval.envpool import Frame
    from test_sts2eval_policy import small_net, write_ckpt
    T = _census()
    ckpt = tmp_path / "frozen.pt"
    write_ckpt(ckpt, small_net(public_value_head=True))
    seen = {}

    class Pool(_FakePool):
        def poll(self, timeout=None):
            out, queue = [], self.queue
            self.queue = []
            for slot in queue:
                o = attach_tc([combat_frame(3, fmt=29)], seed=slot * 10 + self.pos[slot])[0]
                if self.pos[slot] >= self.k:
                    h = o.header.copy(); h[4] = 1; h[5] = 0; h[8] = 0
                    o = dataclasses.replace(o, header=h)
                out.append(Frame(slot, o, self.kind[slot], self.tag[slot]))
            return out

    def fake_open(backend, n, contract, **kw):
        seen["backend"], seen["contract"] = backend, contract
        seen["pool"] = Pool(contract)
        return seen["pool"]
    monkeypatch.setattr(EP, "open_pool", fake_open)
    out = tmp_path / "census"
    assert T.main(["run", "--ckpt", str(ckpt), "--out", str(out), "--runs", "5", "--game-mode", "dread", "--envs", "3"]) == 0
    assert seen["backend"] == "rust-envd" and seen["contract"].tactical_calc == 1                       # 풀 계약은 블록을 요구한다
    assert all(r["tactical_calc"] is True and r["game_mode"] == "dread" for r in seen["pool"].resets) and len(seen["pool"].resets) == 5
    rows = [json.loads(ln) for ln in (out / "census.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and all(r["died_in_combat"] and not r["win"] and len(r["turns"]) >= 1 for r in rows)
    assert all(t["v"] is not None for r in rows for t in r["turns"]) and all(t["g"][23] in range(13) for r in rows for t in r["turns"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["runs"] == 5 and summary["died_in_combat"]["n"] == 5 and summary["gate"]["verdict"]
    assert (out / "seeds.json").exists()
    # 이미 tactical_calc 를 읽는 체크포인트는 센서스 대상이 아니다
    ck1 = tmp_path / "tc.pt"
    write_ckpt(ck1, small_net(public_value_head=True, tactical_calc=1))
    with pytest.raises(SystemExit, match="이미 tactical_calc"):
        T.main(["run", "--ckpt", str(ck1), "--out", str(tmp_path / "x"), "--runs", "1"])


@pytest.mark.unit
def test_census_seeds_deterministic_and_outside_pools():
    T = _census()
    a, b = T.census_seeds(50), T.census_seeds(50)
    assert a == b and len(set(a)) == 50 and all(len(s) == 10 for s in a)
    assert T.census_seeds(10, start=50) != a[:10] and not (set(a) & T.pool_seeds())
    assert T.census_seeds(5, exclude={a[0]})[0] != a[0]
