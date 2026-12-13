"""Rust 결정적 전술 계산기 트랙 B(ModelConfig.tactical_calc, sts2rl/tactical_calc.py, 설계서 `design_rust_calc_tactical_20261210.md`) + Gate 0-d 센서스 도구.

- 끈 설정: collate_ragged 결과가 비트 단위로 같고 블록은 None, 와이어·계약 지문·reset 요청이 예전과 같다
- 모델: 13,312 파라미터, 0 초기화, 0단계 항등(domain_calc 켬·끔 둘 다, forward_all·forward_actor·forward_infer), 기울기, 난수 보존
- 재개 5곳: switch_groups_of · TC_GROUP(dc 뒤) · MUON_DENY_PREFIX · load_resume_weights · _NEW_HEADS (합성 + 실물 v8000_full.pt 실제 재개 경로)
- CUDAGraphActorRunner CPU 패리티(0 아닌 tc 가중치), 와이어 u32 = 0/1, ADINFER2, 계약 지문 불변(기준 커밋 f342b24 에서 계산한 골든 값)
- tools/tactical_census.py: 합성 프레임·런 기록
"""
from __future__ import annotations

import dataclasses
import json
import stat
import struct
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.support.tactical_calc import (  # noqa: F401
    ROOT,
    _blob,
    _census,
    _frames27,
    _g,
    _restore_globals,
    attach_tc,
    make_body,
    make_net,
    mcfg,
    outs,
    same,
)
from sts2env.env import EngineError  # noqa: E402
from sts2env.protocol import TAC_CAND, TAC_GLOB, ActionKind  # noqa: E402
from sts2eval import adinfer  # noqa: E402
from sts2eval.contract import CAPS_CSHARP, CAPS_RUST_ENVD, CapabilityError, ContractError, EpisodeKind, EvalContract, ResetSpec  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import optim_setup as O  # noqa: E402
from sts2rl import tactical_calc as TC  # noqa: E402
from sts2rl.actor_cg import CUDAGraphActorRunner  # noqa: E402
from sts2rl.ckpt_io import load_resume_weights, save_checkpoint  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import PolicyValueNet, load_state  # noqa: E402
from sts2rl.muon import Muon, select  # noqa: E402
from sts2rl.schedulefree import AdamScheduleFree  # noqa: E402
from tests.support.models import _train_groups  # noqa: E402
from tests.support.domain import _combat, _obs, _ooc_card_frame  # noqa: E402
from tests.support.value import assert_identical  # noqa: E402
from tests.support.checkpoints import combat_frame  # noqa: E402
from tests.support.architecture import A1, bare_frame, deck_only_frame, rich_combat_frame  # noqa: E402


def tc_batch(obs, modes, tc, **kw):
    obs = attach_tc(obs) if tc else obs
    return collate_ragged(Ragged.from_obs(obs, np.asarray(modes)), tactical_calc=tc, **kw).to("cpu")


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
        PolicyValueNet(mcfg(tc=3))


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
    from tests.support.models import packed_cpu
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
    assert adinfer.hello(2) == h2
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
    for tc in (0, 1, 2):
        sub = tmp_path / f"tc{tc}"
        sub.mkdir()
        RC, col, script = _collector(monkeypatch, sub, tc)
        col.send(0, {"op": "reset", "mode": "run", "seed": "S"})
        cfgs[tc] = (json.loads((Path(str(script) + ".log")).read_text().splitlines()[0]), dict(col.pending[0]))
        col.process.stdin.close(); col.process.stdout.close(); col.process.wait(timeout=5)
    assert cfgs[2][0]["config"]["expected"]["tactical_calc_ver"] == 2
    assert cfgs[2][1]["tactical_calc"] is True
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
    for ver, p_drop, dropped in ((1, 0.0, False), (1, 0.999999, True), (2, 0.999999, True)):
        sub = tmp_path / f"v{ver}p{int(dropped)}"
        sub.mkdir()
        RC, col, _ = _collector(monkeypatch, sub, ver, p_drop)
        col.write = lambda req: None
        col.read = lambda: body
        col.pending = {0: {"op": "reset"}, 1: {"op": "reset"}}
        res = dict(col.recv_ready(0.0))
        for k in ids:
            if dropped:
                assert not res[k].tac_glob[:23].any()
                assert res[k].tac_glob[23] == (frames[k].tac_glob[23] if ver == 2 else 0)
                assert not res[k].tac_cand.any() and res[k].tac_cand.shape == frames[k].tac_cand.shape
            else:
                np.testing.assert_array_equal(res[k].tac_glob, frames[k].tac_glob)
        col.process.stdin.close(); col.process.stdout.close(); col.process.wait(timeout=5)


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
    from tests.support.checkpoints import small_net, write_ckpt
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
