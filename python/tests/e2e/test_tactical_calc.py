"""Rust 결정적 전술 계산기 트랙 B(ModelConfig.tactical_calc, sts2rl/tactical_calc.py, 설계서 `design_rust_calc_tactical_20261210.md`) + Gate 0-d 센서스 도구.

- 끈 설정: collate_ragged 결과가 비트 단위로 같고 블록은 None, 와이어·계약 지문·reset 요청이 예전과 같다
- 모델: 13,312 파라미터, 0 초기화, 0단계 항등(domain_calc 켬·끔 둘 다, forward_all·forward_actor·forward_infer), 기울기, 난수 보존
- 재개 5곳: switch_groups_of · TC_GROUP(dc 뒤) · MUON_DENY_PREFIX · load_resume_weights · _NEW_HEADS (합성 + 실물 v8000_full.pt 실제 재개 경로)
- CUDAGraphActorRunner CPU 패리티(0 아닌 tc 가중치), 와이어 u32 = 0/1, ADINFER2, 계약 지문 불변(기준 커밋 f342b24 에서 계산한 골든 값)
- tools/tactical_census.py: 합성 프레임·런 기록
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import pytest
import torch

from tests.support.tactical_calc import (  # noqa: F401
    ROOT,
    _restore_globals,
    attach_tc,
    outs,
    same,
)
from sts2eval.contract import EvalContract  # noqa: E402
from sts2rl import optim_setup as O  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import PolicyValueNet, load_state  # noqa: E402
from tests.support.domain import _obs  # noqa: E402
from tests.support.value import assert_identical  # noqa: E402
V8000 = Path(os.environ.get("STS2_TC_CKPT", Path.home() / "sts2" / "checkpoints" / "dread_v8000_dc" / "v8000_full.pt"))
V5200 = Path(os.environ.get("STS2_DC_CKPT", Path.home() / "refactor_gate_cache" / "ckpt" / "v5200_full.pt"))
# 기준 커밋 f342b24(domain_calc·tc 둘 다 없는 코드)에서 같은 입력으로 계산한 계약 지문(골든): tactical_calc 가 꺼져 있으면 지문이 비트 단위로 같아야 한다
GOLDEN_FP = {"dc0": "c9cf1eb8c23f0ba5", "dc1": "bc753435a1cd991a", "v8000": "19ec843e41feee06"}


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
