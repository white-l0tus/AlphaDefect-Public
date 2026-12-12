"""Proposal 3 도메인 계산기(ModelConfig.domain_calc, sts2rl/domain_calc.py).

- 끈 설정: collate_ragged 결과가 비트 단위로 같고 계산기 모듈을 부르지 않는다(glob_dc·cand_dc 는 None)
- 특징 값: 2단계 초기하(재섞기 포함)·사본 수를 손으로 센 값과 대조, 특권 열(tok_priv) 불변, 중복 제거와 행 수 일치
- 0단계 항등: 끈 검사점을 켠 망에 실으면 logits·value·phi·v_pub·v_pub_hl 이 fp32 에서 정확히 같다(합성 망 + 실물 v5200_full.pt)
- 무손실 재개: dc 는 pub_hl 뒤 Adam 꼬리 그룹, Muon 밖. opt·opt_sf·muon(sf) 상태가 비트 단위로 보존된다(합성 + 실물 v5200 실제 재개 경로)
- 기울기: 0 초기화 사영에도 역전파 한 번에 dc.* 기울기가 0이 아니다
- CUDAGraphActorRunner 의 정적 버퍼(CPU)와 원본 순전파의 패리티, 패킹 주의 경로(학습기 fast)의 패리티
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import pytest
import torch

from tests.support.domain import (  # noqa: F401
    _assert_same,
    _batch,
    _obs,
    _outs,
    _restore_globals,
)

from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import PolicyValueNet  # noqa: E402
from tests.support.value import assert_identical  # noqa: E402
CKPT = Path(os.environ.get("STS2_DC_CKPT", Path.home() / "refactor_gate_cache" / "ckpt" / "v5200_full.pt"))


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
