"""Wave 2A(설계서 4.2절·5.3절): train.main() 준비 구간을 뺀 함수들의 계약.

- start_runtime 의 결과(Runtime)를 main() 이 필드 순서대로 풀어 받는다: 풀어 받는 이름의 순서가 필드 순서와 같다.
- load_resume → finish_optimizers 왕복: 체크포인트가 없으면 기본값(새 학습), 있으면 가중치·SF-Adam·Muon 상태와 진행 스칼라가 그대로 돌아오고,
  SF-Adam 전환 전 Adam 이 어디에도 남지 않는다(verify_ownership 의 표 밖 옵티마이저 검사, scan=True).
비트 동일성 자체는 Fast Gate(F1·F4·F5)가 실제 main() 으로 본다. 여기서는 함수 경계의 계약만 빠르게 확인한다.
"""
from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

import sts2rl.features as _features  # noqa: E402
import sts2rl.optim_setup as O  # noqa: E402
import sts2rl.train as T  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.ckpt_io import load_resume, save_checkpoint  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import PolicyValueNet  # noqa: E402
from sts2rl.optim_step import guarded_step  # noqa: E402
from refactor_gate import replay as RP  # noqa: E402
from refactor_gate.common import SCALE_MODEL, run10_config  # noqa: E402

pytestmark = pytest.mark.integration

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _keep_feature_globals():
    saved = (_features.ATTEND, _features.XMEM)
    yield
    _features.ATTEND, _features.XMEM = saved


def test_runtime_unpack_order():
    """main() 의 `(stop, actors, …) = start_runtime(…)` 대상 이름 = Runtime 필드(collect_and_prep 은 지역 _collect_and_prep)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(T.main)))
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id == "start_runtime"]
    assert len(hits) == 1
    got = [e.id for e in hits[0].targets[0].elts]
    want = ["_collect_and_prep" if f == "collect_and_prep" else f for f in T.Runtime._fields]
    assert got == want


def _cfg(tmp_path) -> TrainConfig:
    """운영 설정(run10_v4a: Muon + SF-Adam + sf_muon + fh + 생존 헤드)을 게이트의 CPU 축소 모델로(F1 V-A 와 같은 CLI 경로)."""
    base = run10_config()
    cfgd = {"train": {k: v for k, v in base.items() if k != "model"}, "model": {**base["model"], **SCALE_MODEL}}
    cfgd["train"]["run_dir"] = str(tmp_path / "run")
    cfg = TrainConfig.from_args(RP.child_argv(cfgd, tmp_path / "config.json"))
    assert cfg.optimizer == "muon" and cfg.sf_adam and cfg.model.d == SCALE_MODEL["d"]
    return cfg


def _prep(cfg, seed: int, ckpt: Path):
    """main() 의 M2–M5 순서(교사 없음, 단일 프로세스) 그대로: 망 → 계획 → 1단계 Adam → load_resume → finish_optimizers."""
    torch.manual_seed(seed)
    net = PolicyValueNet(cfg.model)
    plan = O.plan_ownership(net, cfg, 0)
    groups = plan.param_groups(net)
    opt, opt_phi = O.build_adam(net, cfg, plan, CPU)
    rs = load_resume(net, opt, groups, cfg, ckpt, CPU, Catalog().vocab_size)
    opt, muon, ca_group, tag = O.finish_optimizers(net, opt, cfg, plan, groups, plan.group(net, "ca"), rs.blob, rs.cn_remap)
    fh_opt, fh_sd = O.restore_fh_opt(net, cfg, plan, rs.blob, CPU)
    opt_surv = O.build_opt_surv(net, plan)
    opt.no_step_params = plan.no_step(net)
    return dict(net=net, plan=plan, opt=opt, opt_phi=opt_phi, muon=muon, ca_group=ca_group, tag=tag, fh_opt=fh_opt, fh_sd=fh_sd,
                opt_surv=opt_surv, rs=rs)


def _same(a, b, path="") -> None:
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), (path, list(a)[:5], list(b)[:5])
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    else:
        assert a == b, (path, a, b)


def _verify(p) -> None:
    O.verify_ownership(p["plan"], p["net"], p["opt"], muon=p["muon"], fh_opt=p["fh_opt"], opt_surv=p["opt_surv"], opt_phi=p["opt_phi"],
                       own_clip=p["plan"].clip_groups(p["net"]), scan=True, log=lambda s: None)


def test_load_resume_round_trip(tmp_path):
    cfg = _cfg(tmp_path)
    ckpt = tmp_path / "latest.pt"
    a = _prep(cfg, 0, ckpt)          # 새 학습: 기본값
    rs = a["rs"]
    assert (rs.version, rs.progress, rs.total_steps, rs.phi_steps, rs.warmup_left) == (0, cfg.progress_init, 0, 0, 0)
    assert rs.blob is None and rs.cn_remap is None and rs.ema_loaded is None
    assert a["tag"] == cfg.sf_restart and type(a["opt"]).__name__ == "AdamScheduleFree" and a["opt"].muon is a["muon"]
    _verify(a)                       # 전환 전 Adam 이 남지 않는다(scan)
    # 한 스텝 밟아 SF-Adam·Muon 상태를 만든 뒤 main() 의 ck_extra 와 같은 키로 저장
    g = torch.Generator().manual_seed(1)
    for p in a["net"].parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, generator=g) * 1e-2
    guarded_step(a["net"], a["opt"], cfg.max_grad_norm, a["plan"].clip_groups(a["net"]))
    vocab_n = Catalog().vocab_size
    save_checkpoint(ckpt, a["net"], a["opt"], cfg, 7, 0.25, 1234, 3, vocab_n,
                    {"muon": a["muon"].state_dict(), "opt_sf": a["opt"].state_dict(), "sf_restart": a["tag"],
                     **({"fh_opt": a["fh_opt"].state_dict(), "fh_sd": a["fh_sd"].detach().cpu()} if a["fh_opt"] is not None else {})})
    b = _prep(cfg, 1, ckpt)          # 다른 초기값에서 재개
    rs = b["rs"]
    assert (rs.version, rs.progress, rs.total_steps, rs.phi_steps, rs.warmup_left) == (7, 0.25, 1234, 3, 0)
    assert rs.blob is not None and rs.cn_remap is None and b["tag"] == a["tag"] == cfg.sf_restart     # 같은 표지: 평균 재시작 없음
    _same(a["net"].state_dict(), b["net"].state_dict(), "state")
    _same(a["opt"].state_dict(), b["opt"].state_dict(), "opt_sf")
    _same(a["muon"].state_dict(), b["muon"].state_dict(), "muon")
    if a["fh_opt"] is not None:
        _same(a["fh_opt"].state_dict(), b["fh_opt"].state_dict(), "fh_opt")
        _same(a["fh_sd"], b["fh_sd"], "fh_sd")
    assert all(pg["lr"] == (cfg.sf_lr or cfg.lr) for pg in b["opt"].param_groups if pg is not b["ca_group"])
    _verify(b)
