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
import dataclasses
import inspect
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.support.optim_ownership import (  # noqa: F401
    _build,
    _keep_feature_globals,
    _mcfg,
    _net,
    _small,
    _tcfg,
    _va_cfg,
    _verify,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import sts2rl.muon as _muon  # noqa: E402
import sts2rl.optim_setup as O  # noqa: E402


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
