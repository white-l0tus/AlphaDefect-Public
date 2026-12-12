"""optim_ownership 공용 테스트 도구."""
from __future__ import annotations
import dataclasses
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

import sts2rl.features as _features  # noqa: E402
import sts2rl.optim_setup as O  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from refactor_gate.common import SCALE_MODEL, run10_config  # noqa: E402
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


# ============================================================================ ② 부정 대조

def _small(**model):
    """작은 망(d=64, 2층): 운영 스위치(V-A 축소판의 모델) + 덮기."""
    mc = _mcfg({**run10_config()["model"], **SCALE, **model})
    return mc, _net(mc)


def _va_cfg(mc, **kw):
    base = {k: v for k, v in run10_config().items() if k != "model"}
    pick = {k: base[k] for k in ("optimizer", "sf_adam", "sf_muon", "head_own_clip", "phi_detach", "phi_coef", "survival_coef")}
    return _tcfg(mc, **{**pick, **kw})
