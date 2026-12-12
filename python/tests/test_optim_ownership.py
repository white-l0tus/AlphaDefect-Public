"""F3 소유권 게이트(설계서 4.5절, 6.1절 F3, 부록 B.1) — sts2rl.optim_setup / sts2rl.optim_step (Wave 1 절편 1C).

① 계획 = 기준선: 계획이 내는 주 그룹·own_clip·Muon 대상·SF-Adam 제외 집합·fh_opt·opt_surv·opt_phi·no_step_params 가 기준 커밋
   `train.main()` 소스 조각(M3)과 한 줄짜리 식들의 결과와 파라미터 객체 단위로 같다(모델 스위치 격자 × 학습 설정 × rank 0/1).
   기준선 소스는 STS2_BASELINE_TRAIN / STS2_BASELINE_MUON(파일) 또는 `git show <BASELINE_COMMIT>:…` 에서 읽는다(1Z 가 main() 을 바꿔도 대조가 남는다).
① F3 스냅숏: tools/refactor_gate/baseline/f1f2f3.json 의 실제 main() 소유 스냅숏(V-A–V-F, cpu: 28 그룹, 옵티마이저별 그룹 → 이름,
   Muon 대상, no_step_params)을 이 모듈의 생성 함수만으로 다시 만들어 완전히 같은지, 기준선이 실제로 밟은 파라미터가 계획의 소유자 집합 안인지.
① 운영 모델(부록 B.1): 296 텐서 · 28 그룹 · Muon 66(11,239,168 원소) · fh_opt 8 · opt_surv 4 · LEGACY_DUAL phi_mlp 4.
② 부정 대조 5종(+α): 두 옵티마이저에 같은 파라미터, 파라미터 하나 빼기, surv_head 규칙 지우기(D.1 재현), 표 밖 옵티마이저,
   Muon 제외 목록에서 fh_ 빼기(규칙 충돌) — 전부 시작 단계(plan_ownership / verify_ownership)에서 OwnershipError.
③ 첫 버전 증분 감사: 0 기울기 스텝(컴파일 경로)으로 주 옵티마이저가 MAIN 밖을 밟으면 검출.
그 밖: 옮긴 함수의 이동 동일성(F0-e 방식 지문), 새 모듈 단독 임포트, muon.select 의 제외 목록 = 표, 옵티마이저 생성 정적 검사.
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import functools
import inspect
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

import sts2rl.features as _features  # noqa: E402
import sts2rl.muon as _muon  # noqa: E402
import sts2rl.optim_setup as O  # noqa: E402
import sts2rl.optim_step as S  # noqa: E402
import sts2rl.train as T  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from refactor_gate import fingerprints as FP  # noqa: E402
from refactor_gate import replay as RP  # noqa: E402
from refactor_gate.common import BASELINE_DIR, SCALE_MODEL, read_json, run10_config  # noqa: E402

BASELINE_COMMIT = "70b2df61777667ea79741e831f52fb9be6d1e080"     # feat/sts2rl-core-w0-close: F0–F7 기준선 트리
CPU = torch.device("cpu")
SCALE = {k: tuple(v) if isinstance(v, list) else v for k, v in SCALE_MODEL.items()}


# ============================================================================ 공통

@pytest.fixture(autouse=True)
def _keep_feature_globals():
    """PolicyValueNet.__init__ 이 바꾸는 features 전역(ATTEND, XMEM)을 테스트마다 되돌린다."""
    saved = (_features.ATTEND, _features.XMEM, _features.DOMAIN_CALC)
    yield
    _features.ATTEND, _features.XMEM, _features.DOMAIN_CALC = saved


def _mcfg(over: dict) -> ModelConfig:
    return ModelConfig(**{k: tuple(v) if isinstance(getattr(ModelConfig(), k, None), tuple) else v for k, v in over.items()})


def _net(mc: ModelConfig, seed: int = 0) -> PolicyValueNet:
    torch.manual_seed(seed)
    return PolicyValueNet(mc)


def _tcfg(mc: ModelConfig, **kw) -> TrainConfig:
    return dataclasses.replace(TrainConfig(), model=mc, **kw)


def _build(net, cfg, plan, *, attach=True):
    """main() 순서 그대로 계획에서 전부 만든다: 주 Adam·opt_phi → (SF-Adam) → Muon → fh_opt → opt_surv, no_step_params."""
    opt, opt_phi = O.build_adam(net, cfg, plan, CPU)
    if cfg.sf_adam:
        opt, _ = O.build_sf_adam(net, opt, cfg, plan, None)
    muon = O.build_muon(net, cfg, plan)
    if muon is not None and attach:
        muon.init_from_adam(opt)
        opt.muon = muon
    fh_opt = O.build_fh_opt(net, cfg, plan, CPU)
    opt_surv = O.build_opt_surv(net, plan)
    opt.no_step_params = plan.no_step(net)
    return {"opt": opt, "opt_phi": opt_phi, "muon": muon, "fh_opt": fh_opt, "opt_surv": opt_surv}


def _verify(plan, net, b, **kw):
    return O.verify_ownership(plan, net, b["opt"], muon=b["muon"], fh_opt=b["fh_opt"], opt_surv=b["opt_surv"], opt_phi=b["opt_phi"],
                              own_clip=plan.clip_groups(net), log=lambda s: None, **kw)


def _ids(ps) -> list[int]:
    return [id(p) for p in ps]


# ============================================================================ 기준선 소스(기준 커밋의 train.py / muon.py)

def _git_show(rel: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "show", f"{BASELINE_COMMIT}:{rel}"], capture_output=True, text=True, check=True,
                              timeout=30).stdout
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def _baseline_src(kind: str) -> str | None:
    env = os.environ.get({"train": "STS2_BASELINE_TRAIN", "muon": "STS2_BASELINE_MUON"}[kind], "")
    if env:
        return Path(env).read_text(encoding="utf-8")
    return _git_show(f"python/sts2rl/{kind}.py")


def _need_baseline():
    if _baseline_src("train") is None or _baseline_src("muon") is None:
        pytest.skip(f"기준선 소스가 없다(git show {BASELINE_COMMIT[:7]} 실패, STS2_BASELINE_TRAIN / STS2_BASELINE_MUON 미지정)")


M3_FROM = "    phi_params = list(net.phi_mlp.parameters())"
M3_TO = '    opt = torch.optim.Adam([{"params": g} for g in groups]'
# 기준선 main() 의 한 줄짜리 식들. 아래 _reference 가 이 식들을 그대로 쓰므로 기준선 소스에 글자 그대로 있어야 한다(없으면 대조가 무의미).
BASELINE_ANCHORS = (
    'opt = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr, eps=1e-5, fused=device.type == "cuda")',
    'opt_phi = torch.optim.Adam(phi_params, lr=cfg.lr, eps=1e-5, fused=device.type == "cuda") if cfg.phi_detach and rank == 0 else None',
    'opt, sf_msg = AdamScheduleFree.from_adam(opt, lr=cfg.sf_lr or cfg.lr, betas=(cfg.sf_beta1, cfg.sf_beta2), warmup_steps=cfg.sf_warmup,',
    'r=cfg.sf_r, weight_lr_power=cfg.sf_power, sf_state=sf_state,',
    'exclude={id(p) for _, p, _ in muon_select(net)} if cfg.optimizer == "muon" else None)',
    'muon = Muon(muon_select(net), cfg.muon_lr or cfg.lr, cfg.muon_momentum, cfg.muon_nesterov, cfg.muon_ns_steps,',
    'sf=cfg.sf_muon, sf_beta=cfg.sf_beta1, sf_warmup=cfg.sf_warmup, sf_power=cfg.sf_power, sf_r=cfg.sf_r)',
    'fh_opt = torch.optim.Adam(fh_params, lr=cfg.fh_lr, fused=device.type == "cuda") if fh_params else None',
    'opt_surv = (torch.optim.AdamW(net.surv_head.parameters(), lr=3e-4, weight_decay=0.0)',
    'if (cfg.model.survival_head and cfg.survival_coef > 0) else None)',
    'opt.no_step_params = list(surv_params)',
    'if rank == 0:',
)


@functools.lru_cache(maxsize=None)
def _m3_code():
    src = _baseline_src("train")
    a, z = src.index(M3_FROM), src.index(M3_TO)
    return compile(textwrap.dedent(src[a:z]), "<baseline main() M3>", "exec")


@functools.lru_cache(maxsize=None)
def _baseline_select():
    ns = {"__name__": "baseline_muon", "__builtins__": builtins}
    exec(compile(_baseline_src("muon"), "<baseline muon.py>", "exec"), ns)
    return ns["select"]


def _reference(net, cfg, rank: int) -> dict:
    """기준 커밋 main() 의 결과: M3 조각 실행 + 한 줄짜리 식들(BASELINE_ANCHORS)을 같은 입력으로."""
    ns = {"net": net, "cfg": cfg, "torch": torch, "__builtins__": builtins}
    exec(_m3_code(), ns)
    muon_items = _baseline_select()(net) if cfg.optimizer == "muon" else []
    if getattr(cfg.model, "domain_calc", False):
        # 의도한 차이(Proposal 3, 2026-12-09): 기준선 main() 에는 dc. 층이 없어 주 그룹(나머지 전부)에 들어간다. 계획은 그것을
        # pub_hl 뒤 맨 끝 그룹 "dc" 로 옮긴다(꺼진 검사점에서 켜고 재개할 때 align_opt_groups 가 기존 그룹을 그대로 두게). 나머지는 기준선 그대로
        dc = [p for n, p in net.named_parameters() if n.startswith("dc.")]
        ids = {id(p) for p in dc}
        ns["groups"] = [[p for p in ns["groups"][0] if id(p) not in ids]] + list(ns["groups"][1:]) + [dc]
    return {"groups": ns["groups"], "own_clip": ns["own_clip"], "fh": ns["fh_params"], "ca": ns["ca_params"],
            "phi": ns["phi_params"] if cfg.phi_detach and rank == 0 else [],
            "muon": muon_items, "exclude": {id(p) for _, p, _ in muon_items} if cfg.optimizer == "muon" else None,
            "surv": list(net.surv_head.parameters()) if rank == 0 and cfg.model.survival_head and cfg.survival_coef > 0 else [],
            "no_step": list(ns["surv_params"])}


def _assert_plan_matches_reference(net, cfg, rank, tag=""):
    ref = _reference(net, cfg, rank)
    plan = O.plan_ownership(net, cfg, rank)
    got = plan.param_groups(net)
    assert [_ids(g) for g in got] == [_ids(g) for g in ref["groups"]], f"{tag}: 주 그룹"
    oc = plan.clip_groups(net)
    assert (oc is None) == (ref["own_clip"] is None), f"{tag}: own_clip None 여부"
    if oc is not None:
        assert [_ids(g) for g in oc] == [_ids(g) for g in ref["own_clip"]], f"{tag}: own_clip"
    assert _ids(plan.params(net, O.FH)) == _ids(ref["fh"]), f"{tag}: fh_opt"
    assert _ids(plan.group(net, "ca")) == _ids(ref["ca"]), f"{tag}: ca 그룹"
    assert _ids(plan.params(net, O.PHI)) == _ids(ref["phi"]), f"{tag}: opt_phi"
    assert [(n, id(p), k) for n, p, k in plan.muon_select(net)] == [(n, id(p), k) for n, p, k in ref["muon"]], f"{tag}: Muon 대상"
    assert plan.muon_exclude(net) == ref["exclude"], f"{tag}: SF-Adam exclude"
    assert _ids(plan.params(net, O.SURV)) == _ids(ref["surv"]), f"{tag}: opt_surv"
    assert _ids(plan.no_step(net)) == _ids(ref["no_step"]), f"{tag}: no_step_params"
    return plan


@pytest.mark.integration
def test_baseline_anchors_present():
    """대조에 쓰는 기준선 식이 기준선 소스에 글자 그대로 있다(M3 조각의 시작·끝 포함)."""
    _need_baseline()
    src = _baseline_src("train")
    assert src.count(M3_FROM) == 1 and src.count(M3_TO) == 1
    missing = [a for a in BASELINE_ANCHORS if a not in src]
    assert not missing, missing
    assert "def select(net: nn.Module, min_dim: int = 64)" in _baseline_src("muon")


# 학습 쪽 설정 격자: (optimizer, head_own_clip, phi_detach, survival_coef) × rank
TRAIN_GRID = [dict(optimizer=o, head_own_clip=h, phi_detach=p, survival_coef=s)
              for o in ("muon", "adam") for h in (True, False) for p in (True, False) for s in (0.0, 0.1)]


def _model_grid():
    """F0-b 의 모델 격자(운영 설정, 전부 끔, 기본값, 불리언 스위치 하나씩, pub_hl 그룹)를 F1 축소 크기로."""
    return [(name, {**over, **SCALE}) for name, over in FP.model_grid()]


@pytest.mark.integration
@pytest.mark.parametrize("name,over", _model_grid(), ids=[n for n, _ in _model_grid()])
def test_plan_matches_baseline_main(name, over):
    """F3 ①: 모델 격자 × 학습 설정 32종 × rank 0/1 에서 계획 = 기준선 main() 의 그룹·Muon·fh·surv·phi·no_step·own_clip, 그리고 시작 단언 통과."""
    _need_baseline()
    mc = _mcfg(over)
    net = _net(mc)
    for kw in TRAIN_GRID:
        for rank in (0, 1):
            cfg = _tcfg(mc, sf_adam=kw["optimizer"] == "muon", **kw)
            plan = _assert_plan_matches_reference(net, cfg, rank, tag=f"{name} {kw} rank={rank}")
            if rank == 0 and kw["head_own_clip"]:          # 생성 + 시작 단언(나머지 조합은 계획 대조만: 속도)
                _verify(plan, net, _build(net, cfg, plan), scan=False)


# ============================================================================ 운영 모델(부록 B.1)

def _prod_cfg(tmp_path) -> TrainConfig:
    base = run10_config()
    cfgd = {"train": {k: v for k, v in base.items() if k != "model"}, "model": dict(base["model"])}
    cfgd["train"]["run_dir"] = str(tmp_path / "run")
    return TrainConfig.from_args(RP.child_argv(cfgd, tmp_path / "config.json"))


@pytest.mark.integration
def test_prod_model_b1(tmp_path):
    """운영 모델 설정(run10_v4a, 실물 크기): 기준선 main() 과 같고, 부록 B.1 의 집계와 같다."""
    _need_baseline()
    cfg = _prod_cfg(tmp_path)
    net = _net(cfg.model)
    plan = _assert_plan_matches_reference(net, cfg, 0, tag="prod")
    sizes = dict(zip(plan.group_names(), (len(ns) for _, ns in plan.layout)))
    assert len(plan.stepper) == 296 and len(plan.layout) == 28
    assert sizes == {"main": 125, "phi": 4, "macro": 8, "boss": 0, "move": 4, "v9": 3, "v10": 1, "pool_n": 1, "v11": 3, "v13": 9, "boss2": 0,
                     "v14": 2, "v15": 3, "v16": 4, "v17": 3, "v18": 3, "v19": 4, "fut": 5, "hl": 8, "aux": 4, "v26": 1, "v27": 1, "ca": 36,
                     "uc": 4, "xm": 36, "ts": 8, "surv": 4, "pub_hl": 4}
    assert sum(sizes.values()) == 288 and set(plan.outside) == {n for n in plan.order if n.startswith(("fh_pred.", "fh_res."))}
    assert len(plan.muon_items) == 66 and sum(p.numel() for _, p, _ in plan.muon_select(net)) == 11_239_168
    rep = _verify(plan, net, _build(net, cfg, plan), scan=True)
    assert rep["steppers"] == {"main": 218, "muon": 66, "fh_opt": 8, "opt_surv": 4, "opt_phi": 4} and rep["none"] == 0
    assert dict(plan.dual) == {O.PHI: ("phi_mlp.0.weight", "phi_mlp.0.bias", "phi_mlp.2.weight", "phi_mlp.2.bias")}
    assert sorted(len(g) for g in plan.own_clip) == [4, 4, 4, 8, 8]       # value_hl·value_hl_m 8, value_aux 4, value_pub 4, value_pub_hl 4, fh 8


# ============================================================================ F3 기준선 스냅숏(f1f2f3.json)

F3_BASE = BASELINE_DIR / "f1f2f3.json"


@functools.lru_cache(maxsize=None)
def _f3_base():
    return read_json(F3_BASE)


def _variant_cfg(variant: str, tmp_path) -> TrainConfig:
    ph = RP.phases_of(variant)[-1]          # 스냅숏은 마지막 단계(V-F: 재개 뒤)의 main() 것
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfgd = RP.variant_config(variant, "cpu", str(tmp_path / "run"), ph)
    return TrainConfig.from_args(RP.child_argv(cfgd, tmp_path / "config.json"))


@pytest.mark.integration
@pytest.mark.parametrize("variant", list(RP.VARIANTS))
def test_f3_baseline_snapshot(variant, tmp_path):
    """F3: 생성 함수만으로 만든 옵티마이저의 소유 스냅숏(클래스, 그룹 → 이름, 그룹 크기, no_step_params, opt.muon 유무, Muon 대상)이
    기준선 실제 main() 의 스냅숏과 완전히 같다(망 밖 옵티마이저 co_opt 는 비교에서 뺀다). 기준선이 실제로 밟은 파라미터는 계획의 소유자 집합 안이다."""
    base = _f3_base()["cases"][f"{variant}|cpu"]["ownership"]
    cfg = _variant_cfg(variant, tmp_path)
    own = RP.Ownership()
    import sts2rl.model as M
    saved = (M.PolicyValueNet.__init__, torch.optim.Optimizer.__init__, _muon.Muon.__init__)
    own.install()
    try:
        net = _net(cfg.model, cfg.seed)
        plan = O.plan_ownership(net, cfg, 0)
        b = _build(net, cfg, plan)
    finally:
        M.PolicyValueNet.__init__, torch.optim.Optimizer.__init__, _muon.Muon.__init__ = saved
    rep = own.report()
    keys = ("class", "groups", "group_sizes", "no_step_params", "has_muon")
    want = [{k: o[k] for k in keys} for o in base["optimizers"] if not any(n.startswith("<") for g in o["groups"] for n in g)]
    got = [{k: o[k] for k in keys} for o in rep["optimizers"]]
    assert got == want
    assert len(want[0]["groups"]) == 28 and rep["student_params"] == base["student_params"]
    assert [(m["targets"], m["target_params"]) for m in rep["muon"]] == [(m["targets"], m["target_params"]) for m in base["muon"]]
    _verify(plan, net, b, scan=False)
    # 기준선이 실제로 밟은 파라미터 ⊆ 계획의 소유자 집합(재개 전 Adam 은 SF-Adam 으로 바뀌어 밟지 않으므로 뺀다)
    role = {id(b["opt"]): O.MAIN, id(b["opt_phi"]): O.PHI, id(b["fh_opt"]): O.FH, id(b["opt_surv"]): O.SURV}
    net_opts = [o for o in base["optimizers"] if not any(n.startswith("<") for g in o["groups"] for n in g)]
    stepped = {}
    for o_obj, o_base in zip(own.opts, net_opts):
        who = role.get(id(o_obj))
        if who is None:
            continue
        stepped[who] = set(o_base["stepped"])
        assert stepped[who] <= set(plan.names(who)), (who, sorted(stepped[who] - set(plan.names(who))))
    assert stepped[O.FH] == set(plan.names(O.FH)) and stepped[O.SURV] == set(plan.names(O.SURV))
    dual = {n for _, ns in plan.dual for n in ns}
    whos = list(stepped)
    for i, a in enumerate(whos):
        for c in whos[i + 1:]:
            assert stepped[a] & stepped[c] <= dual, (a, c)


@pytest.mark.integration
def test_builder_hyperparameters_match_baseline(tmp_path):
    """생성 함수의 하이퍼파라미터(그룹별 lr·eps·fused·betas·weight_decay 등)가 기준선 식(BASELINE_ANCHORS)으로 만든 것과 같다(V-A, V-B)."""
    _need_baseline()
    for variant in ("V-A", "V-B"):
        cfg = _variant_cfg(variant, tmp_path / variant)
        net = _net(cfg.model)
        plan = O.plan_ownership(net, cfg, 0)
        b = _build(net, cfg, plan)
        ref = _reference(net, cfg, 0)
        device, rank, sf_state, groups, phi_params, fh_params, muon_select = CPU, 0, None, ref["groups"], ref["phi"], ref["fh"], _baseline_select()
        r_opt = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr, eps=1e-5, fused=device.type == "cuda")
        r_phi = torch.optim.Adam(phi_params, lr=cfg.lr, eps=1e-5, fused=device.type == "cuda") if cfg.phi_detach and rank == 0 else None
        if cfg.sf_adam:
            r_opt, _ = O.AdamScheduleFree.from_adam(r_opt, lr=cfg.sf_lr or cfg.lr, betas=(cfg.sf_beta1, cfg.sf_beta2), warmup_steps=cfg.sf_warmup,
                                                    r=cfg.sf_r, weight_lr_power=cfg.sf_power, sf_state=sf_state,
                                                    exclude={id(p) for _, p, _ in muon_select(net)} if cfg.optimizer == "muon" else None)
        r_muon = _muon.Muon(muon_select(net), cfg.muon_lr or cfg.lr, cfg.muon_momentum, cfg.muon_nesterov, cfg.muon_ns_steps,
                            sf=cfg.sf_muon, sf_beta=cfg.sf_beta1, sf_warmup=cfg.sf_warmup, sf_power=cfg.sf_power,
                            sf_r=cfg.sf_r) if cfg.optimizer == "muon" else None
        r_fh = torch.optim.Adam(fh_params, lr=cfg.fh_lr, fused=device.type == "cuda") if fh_params else None
        r_surv = (torch.optim.AdamW(net.surv_head.parameters(), lr=3e-4, weight_decay=0.0)
                  if (cfg.model.survival_head and cfg.survival_coef > 0) else None)

        def hp(o):
            return None if o is None else (type(o).__name__, [{k: v for k, v in g.items() if k != "params"} for g in o.param_groups],
                                           [_ids(g["params"]) for g in o.param_groups], dict(o.defaults))

        for mine, ref_o in ((b["opt"], r_opt), (b["opt_phi"], r_phi), (b["fh_opt"], r_fh), (b["opt_surv"], r_surv)):
            assert hp(mine) == hp(ref_o)
        if cfg.sf_adam:      # from_adam 이 만든 상태(exclude 반영)도 같다
            assert sorted(map(id, b["opt"].state)) == sorted(map(id, r_opt.state))
        if r_muon is not None:
            mu = b["muon"]
            assert [(n, id(p), k) for n, p, k in mu.items] == [(n, id(p), k) for n, p, k in r_muon.items]
            assert (mu.lr, mu.momentum, mu.nesterov, mu.ns_steps, mu.rms, mu.sf) == (r_muon.lr, r_muon.momentum, r_muon.nesterov, r_muon.ns_steps,
                                                                                    r_muon.rms, r_muon.sf)
            assert {k: v for k, v in vars(mu).items() if not isinstance(v, (list, dict, torch.Tensor))} == \
                   {k: v for k, v in vars(r_muon).items() if not isinstance(v, (list, dict, torch.Tensor))}


# ============================================================================ ② 부정 대조

def _small(**model):
    """작은 망(d=64, 2층): 운영 스위치(V-A 축소판의 모델) + 덮기."""
    mc = _mcfg({**run10_config()["model"], **SCALE, **model})
    return mc, _net(mc)


def _va_cfg(mc, **kw):
    base = {k: v for k, v in run10_config().items() if k != "model"}
    pick = {k: base[k] for k in ("optimizer", "sf_adam", "sf_muon", "head_own_clip", "phi_detach", "phi_coef", "survival_coef")}
    return _tcfg(mc, **{**pick, **kw})


@pytest.mark.integration
def test_positive_control_passes_with_scan():
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    rep = _verify(plan, net, _build(net, cfg, plan), scan=True)
    assert rep["steppers"][O.MUON] > 0 and rep["steppers"][O.SURV] == 4 and rep["steppers"][O.FH] == 8
    assert rep["warnings"] and all("LEGACY_DUAL" in w for w in rep["warnings"])


@pytest.mark.unit
def test_negative_same_param_two_optimizers():
    """② 같은 파라미터를 두 옵티마이저에 넣기."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan)
    b["fh_opt"] = torch.optim.Adam(plan.params(net, O.FH) + [net.value_mlp[0].bias], lr=cfg.fh_lr)
    with pytest.raises(O.OwnershipError, match=r"이중 소유 main ∩ fh_opt.*value_mlp\.0\.bias"):
        _verify(plan, net, b, scan=False)


@pytest.mark.unit
def test_negative_param_missing():
    """② 파라미터 하나 빼기(주 옵티마이저 그룹에서)."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    groups = plan.param_groups(net)
    groups[0] = [p for p in groups[0] if p is not net.value_mlp[0].bias]
    b = _build(net, cfg, plan)
    opt = torch.optim.Adam([{"params": g} for g in groups], lr=cfg.lr, eps=1e-5)
    opt, _ = O.AdamScheduleFree.from_adam(opt, lr=cfg.sf_lr or cfg.lr, exclude=plan.muon_exclude(net))
    opt.muon, opt.no_step_params = b["muon"], plan.no_step(net)
    b["opt"] = opt
    with pytest.raises(O.OwnershipError, match=r"누락 \['value_mlp\.0\.bias'\]"):
        _verify(plan, net, b, scan=False)


@pytest.mark.unit
def test_negative_surv_rule_removed_reproduces_d1(monkeypatch):
    """② surv_head 규칙 지우기(부록 D.1 재현): 계획은 surv_head 를 주 옵티마이저 소유로 보고 no_step 을 비우는데, opt_surv 는
    기준선 식(net.surv_head.parameters())으로 따로 만들어진다 → 주 옵티마이저 ∩ opt_surv 이중 소유로 시작 단계에서 멈춘다."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    monkeypatch.setattr(O, "STEPPER_RULES", tuple(r for r in O.STEPPER_RULES if r.owner != O.SURV))
    with pytest.raises(O.OwnershipError, match=r"전용 소유자 누락: \['surv_head"):     # 1차: 규칙표와 독립된 DEDICATED 교차 확인
        O.plan_ownership(net, cfg, 0)
    monkeypatch.setattr(O, "DEDICATED", ())                 # 그 교차 확인까지 없을 때(기존 기전): 기준선 식의 opt_surv 와 이중 소유
    plan = O.plan_ownership(net, cfg, 0)
    assert plan.no_step_names() == () and plan.names(O.SURV) == ()
    b = _build(net, cfg, plan)
    b["opt_surv"] = torch.optim.AdamW(net.surv_head.parameters(), lr=3e-4, weight_decay=0.0)
    with pytest.raises(O.OwnershipError, match=r"이중 소유 main ∩ opt_surv.*surv_head"):
        _verify(plan, net, b, scan=False)


@pytest.mark.unit
def test_negative_surv_rule_removed_builders_only(monkeypatch):
    """② (1C 리뷰) surv_head 규칙을 지운 채 생성 함수만 그대로 부르면 opt_surv 가 안 만들어지고(None) surv_head 는 MAIN 으로 빠진다.
    survival_head · survival_coef > 0 · rank 0 이면 전용 소유자(SURV) 누락으로 계획 단계에서 멈춘다. 계획이 어긋난 채 만들어져도
    (stepper 를 MAIN 으로 바꾼 계획 → 생성 → 시작 단언) 시작 단언이 따로 잡는다."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    assert cfg.model.survival_head and cfg.survival_coef > 0
    good = O.plan_ownership(net, cfg, 0)
    monkeypatch.setattr(O, "STEPPER_RULES", tuple(r for r in O.STEPPER_RULES if r.owner != O.SURV))
    with pytest.raises(O.OwnershipError, match=r"전용 소유자 누락: \['surv_head\.0\.weight'.*opt_surv"):
        O.plan_ownership(net, cfg, 0)
    drifted = dataclasses.replace(good, stepper={n: (O.MAIN if w == O.SURV else w) for n, w in good.stepper.items()})
    b = _build(net, cfg, drifted)
    assert b["opt_surv"] is None and drifted.no_step_names() == ()
    with pytest.raises(O.OwnershipError, match=r"전용 소유자 opt_surv: 옵티마이저 없음.*surv_head"):
        _verify(drifted, net, b, scan=False)
    # rank 1 이나 survival_coef = 0 이면 전용 소유자가 없어도 된다(소유자 NONE)
    monkeypatch.undo()
    for c, r in ((cfg, 1), (_va_cfg(mc, survival_coef=0.0), 0)):
        pl = O.plan_ownership(net, c, r)
        assert pl.dedicated == () and set(pl.names(O.NONE)) == {n for n in pl.order if n.startswith("surv_head.")}


@pytest.mark.unit
def test_frozen_param_excluded_from_effective_sets():
    """(1C 리뷰) 동결 파라미터(requires_grad=False)는 그룹 배열에 그대로 두되(체크포인트 위치 번호) 실효 스텝 집합에서는 빠진다 → 정상 통과."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    net.value_mlp[0].bias.requires_grad = False
    plan = O.plan_ownership(net, cfg, 0)
    assert "value_mlp.0.bias" in plan.layout[0][1] and "value_mlp.0.bias" not in plan.stepper
    rep = _verify(plan, net, _build(net, cfg, plan), scan=False)
    assert rep["steppers"][O.MAIN] == len(plan.names(O.MAIN))


@pytest.mark.unit
def test_negative_optimizer_outside_table():
    """② net 파라미터로 표 밖 옵티마이저 만들기: 살아 있는 옵티마이저 훑기(scan)가 잡는다."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan)
    rogue = torch.optim.SGD(net.value_mlp.parameters(), lr=0.1)
    with pytest.raises(O.OwnershipError, match=r"표 밖 옵티마이저 SGD.*value_mlp"):
        _verify(plan, net, b, scan=True)
    del rogue
    _verify(plan, net, b, scan=True)


def _select_without(prefix: str):
    """muon.select 의 제외 목록에서 prefix 를 뺀 판(1C: muon.py 본문의 목록, 1Z 뒤: optim_setup.muon_deny)."""
    src = textwrap.dedent(inspect.getsource(_muon.select))
    lit = f'"{prefix}", '
    if lit in src:
        ns = dict(vars(_muon))
        exec(compile(src.replace(lit, ""), "<patched muon.select>", "exec"), ns)
        return ("muon", ns["select"])
    p, s = O.muon_deny()
    return ("optim_setup", lambda: (tuple(x for x in p if x != prefix), s))


@pytest.mark.unit
def test_negative_muon_deny_without_fh(monkeypatch):
    """② Muon 제외 목록에서 fh_ 빼기: Muon 이 fh_opt 소유의 fh_pred.0.weight 를 골라 규칙 충돌 — plan_ownership 에서 예외.
    d=128 이어야 fh_pred.0(Linear(512, 64))이 Muon 모양 조건(두 차원 ≥ 64)을 만족한다."""
    mc = _mcfg({"d": 128, "layers": 1, "heads": 4, "ff_mult": 2, "future_head": True})
    net = _net(mc)
    cfg = _tcfg(mc, optimizer="muon", sf_adam=True)
    O.plan_ownership(net, cfg, 0)                                     # 원래 표로는 통과
    where, fn = _select_without("fh_")
    monkeypatch.setattr(_muon if where == "muon" else O, "select" if where == "muon" else "muon_deny", fn)
    with pytest.raises(O.OwnershipError, match=r"규칙 충돌: fh_pred\.0\.weight 은\(는\) fh_opt 소유"):
        O.plan_ownership(net, cfg, 0)


@pytest.mark.unit
def test_negative_muon_table_stricter_than_select(monkeypatch):
    """(+α) 표의 Muon 제외 목록이 muon.select 보다 엄격해도(두 원천이 어긋남) 계획에서 예외. 1Z 전까지 남는 muon.py 사본을 지킨다."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    monkeypatch.setattr(O, "MUON_DENY_PREFIX", O.MUON_DENY_PREFIX + ("value_mlp.",))
    if "muon_deny" in inspect.getsource(_muon.select):
        pytest.skip("muon.select 가 이미 optim_setup.muon_deny 를 읽는다(1Z 뒤): 두 원천이 하나")
    with pytest.raises(O.OwnershipError, match=r"value_mlp\.0\.weight 은\(는\) Muon 제외 대상"):
        O.plan_ownership(net, cfg, 0)


@pytest.mark.unit
def test_negative_muon_not_attached():
    """(+α) opt.muon 을 붙이지 않으면 주 옵티마이저가 Muon 대상까지 밟는다 → 이중 소유."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan, attach=False)
    with pytest.raises(O.OwnershipError, match=r"opt\.muon 이 Muon 객체와 다르다"):
        _verify(plan, net, b, scan=False)


@pytest.mark.unit
def test_unregistered_new_head_is_main_only():
    """새 헤드를 어느 표에도 등록하지 않고 넣으면 결과는 이중 소유가 아니라 주 옵티마이저(또는 Muon) 단독 소유다."""
    mc, net = _small()
    net.zz_new_head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    assert plan.stepper["zz_new_head.0.weight"] == O.MUON and plan.stepper["zz_new_head.2.weight"] == O.MAIN
    assert "zz_new_head.0.bias" in plan.layout[0][1]
    _verify(plan, net, _build(net, cfg, plan), scan=False)


# ============================================================================ ③ 첫 버전 증분 감사

def _zero_grad_step(net, b, own):
    """컴파일 경로처럼 손실에 안 쓰인 헤드까지 전부 0 기울기를 받는 한 스텝(옮긴 guarded_step 으로)."""
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    S.guarded_step(net, b["opt"], 1.0, own)


@pytest.mark.integration
def test_audit_first_version_passes_and_reports_main():
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan)
    before = O.snapshot_steps(b["opt"])
    _zero_grad_step(net, b, plan.clip_groups(net))
    stepped = O.audit_first_version(plan, net, b["opt"], before)
    assert set(stepped) == set(plan.names(O.MAIN))


@pytest.mark.integration
def test_audit_catches_d1_zero_grad_step():
    """③ no_step_params 가 없으면(부록 D.1 이전) 0 기울기로 SF-Adam 이 surv_head 를 밟는다 → 감사가 검출."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan)
    b["opt"].no_step_params = []
    before = O.snapshot_steps(b["opt"])
    _zero_grad_step(net, b, plan.clip_groups(net))
    with pytest.raises(O.OwnershipError, match=r"surv_head\.0\.weight"):
        O.audit_first_version(plan, net, b["opt"], before)


@pytest.mark.integration
def test_audit_catches_muon_params_stepped_by_main():
    """③ opt.muon 이 빠져 SF-Adam 이 Muon 대상을 밟아도 검출(재개 체크포인트의 과거 스텝 수와 무관하게 증분으로)."""
    mc, net = _small()
    cfg = _va_cfg(mc)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan, attach=False)
    _zero_grad_step(net, b, plan.clip_groups(net))         # 과거 스텝(재개 상태 흉내)
    before = O.snapshot_steps(b["opt"])
    _zero_grad_step(net, b, plan.clip_groups(net))
    with pytest.raises(O.OwnershipError, match=r"encoder\.layers\.0\.linear1\.weight"):
        O.audit_first_version(plan, net, b["opt"], before)


@pytest.mark.integration
def test_audit_plain_adam_counts_step():
    """순수 Adam(V-B)에서는 state['step'](텐서)으로 센다."""
    mc, net = _small()
    cfg = _va_cfg(mc, optimizer="adam", sf_adam=False, sf_muon=False)
    plan = O.plan_ownership(net, cfg, 0)
    b = _build(net, cfg, plan)
    before = O.snapshot_steps(b["opt"])
    _zero_grad_step(net, b, plan.clip_groups(net))
    assert set(O.audit_first_version(plan, net, b["opt"], before)) == set(plan.names(O.MAIN))
    b["opt"].no_step_params = []
    before = O.snapshot_steps(b["opt"])
    _zero_grad_step(net, b, plan.clip_groups(net))
    with pytest.raises(O.OwnershipError, match="surv_head"):
        O.audit_first_version(plan, net, b["opt"], before)


# ============================================================================ 이동 동일성 · 임포트 · 표 일치 · 정적 검사

MOVED = (("guarded_step", S), ("clip_groups_", S), ("skip_step", S), ("switch_groups_of", O), ("align_opt_groups", O))


@pytest.mark.integration
@pytest.mark.parametrize("name,mod", MOVED, ids=[n for n, _ in MOVED])
def test_moved_function_identical(name, mod):
    """옮긴 함수가 train.py 의 것과 바이트코드·AST·기본값·전역 해석까지 같다(F0-e 와 같은 지문)."""
    assert FP.func_record(getattr(mod, name), closure=True) | {"module": None} == FP.func_record(getattr(T, name), closure=True) | {"module": None}


@pytest.mark.integration
def test_moved_constants_and_function_attribute():
    assert O.SWITCH_GROUPS == T.SWITCH_GROUPS
    assert hasattr(S.guarded_step, "last_bad_host")


@pytest.mark.integration
@pytest.mark.parametrize("mod", ["sts2rl.optim_setup", "sts2rl.optim_step"])
def test_new_module_imports_alone(mod):
    """새 모듈은 새 인터프리터에서 단독으로 임포트된다(순환 임포트 0, F0-d)."""
    r = subprocess.run([sys.executable, "-c", f"import {mod}"], cwd=str(ROOT / "python"), capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "python")})
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.unit
def test_muon_select_deny_matches_table():
    """muon.select 의 제외 접두사·접미사 = optim_setup.muon_deny()(1Z 가 muon.select 를 표에 연결하기 전까지 남는 사본을 대조)."""
    src = inspect.getsource(_muon.select)
    if "muon_deny" in src:
        return              # 1Z 뒤: muon.select 가 표를 읽는다(원천 하나)
    strs = lambda t: isinstance(t, tuple) and t and all(isinstance(x, str) for x in t)
    consts = [c for c in _muon.select.__code__.co_consts if strs(c)]
    prefix, suffix = O.muon_deny()
    assert any(set(c) == set(prefix) for c in consts), (consts, prefix)
    assert suffix == ("_v29",) and '.endswith("_v29")' in src


# 옵티마이저 생성 정적 검사(설계서 4.5절 구조적 차단): optim_setup.py 밖에서 torch.optim.* / AdamScheduleFree(.from_adam) / Muon 을 부르면 안 된다.
# 허용: 망 밖 모듈의 옵티마이저(train.py 의 wp_opt, co_opt). PENDING_1Z: 1Z 에서 train.main() 의 생성 지점을 전부 optim_setup 호출로 바꿔 비웠다.
STATIC_ALLOWED = {("train.py", "wp_opt"), ("train.py", "co_opt")}
PENDING_1Z: set = set()


def _optimizer_sites(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    sites = set()

    def is_ctor(f) -> bool:
        if isinstance(f, ast.Attribute):
            if f.attr in ("from_adam", "AdamScheduleFree", "Muon"):
                return True
            v = f.value
            return isinstance(v, ast.Attribute) and v.attr == "optim" and isinstance(v.value, ast.Name) and v.value.id == "torch"
        return isinstance(f, ast.Name) and f.id in ("AdamScheduleFree", "Muon")

    named = set()
    for node in ast.walk(tree):          # 대입문 안의 생성 호출은 대입 대상 이름으로
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(tgt, ast.Tuple):
                tgt = tgt.elts[0]
            name = tgt.id if isinstance(tgt, ast.Name) else ast.unparse(tgt)
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Call) and is_ctor(sub.func):
                    sites.add((path.name, name))
                    named.add(id(sub))
    for node in ast.walk(tree):          # 그 밖(return, 인자 안 등)은 줄 번호로
        if isinstance(node, ast.Call) and is_ctor(node.func) and id(node) not in named:
            sites.add((path.name, f"<line {node.lineno}>"))
    return sites


@pytest.mark.integration
def test_no_optimizer_construction_outside_optim_setup():
    found = set()
    for f in sorted((ROOT / "python" / "sts2rl").glob("*.py")):
        if f.name in ("optim_setup.py", "schedulefree.py", "muon.py"):        # 생성 모듈 자신과 정의 모듈
            continue
        found |= _optimizer_sites(f)
    rogue = found - STATIC_ALLOWED - PENDING_1Z
    assert not rogue, f"optim_setup.py 밖의 옵티마이저 생성: {sorted(rogue)}"
    assert ("optim_setup.py", "opt") in _optimizer_sites(ROOT / "python" / "sts2rl" / "optim_setup.py")
