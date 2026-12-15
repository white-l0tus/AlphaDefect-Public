"""V4/V5 생존 헤드 IPS 역길이 가중(w = L / k_s) 및 전투/비전투 분기(survival_split_ooc) 단위 테스트."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sts2eval.export_onnx import PublicExport
from sts2eval.policy import Precision
from sts2eval.policy_batch import BucketNet
from sts2rl import aux_phases, ckpt_io, optim_setup
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.model import ModelConfig, PolicyValueNet, decode_surv_hazard
from sts2rl.prep import pack_hazard
from tests.support.architecture import A1, RUN9, SMALL, batch, net_of, rich_combat_frame
from tests.support.tactical_calc import _restore_globals  # noqa: F401

pytestmark = pytest.mark.unit
CPU = torch.device("cpu")


def _ooc_frame(seed: int = 0, floor: int = 1):
    o = rich_combat_frame(seed)
    o.header[1] = 2      # DecisionKind.MAP (non-combat)
    o.header[7] = floor
    o.header[11] = 0     # in_combat = 0
    return o


def _combat_frame(seed: int = 0, floor: int = 1):
    o = rich_combat_frame(seed)
    o.header[1] = 1      # DecisionKind.COMBAT
    o.header[7] = floor
    o.header[11] = 1     # in_combat = 1
    return o


def test_ips_removes_length_sampling_bias_in_hazard_and_milestone():
    # 실제 조건부 1층 승률 = 70% (승리런 L=1200, 패배런 L=160에서 동일하게 k_s=24프레임 추출 시
    # 1층 프레임은 승리런에서 24/1200, 패배런에서 24/160 확률로 추출되어 비가중은 ~23.7%로 붕괴한다).
    # 기대 표본 비율: 승리 0.70 * (24/1200) = 0.014, 패배 0.30 * (24/160) = 0.045 -> 비가중 표본 승률 23.73%!
    n_win, n_loss = 140, 450
    w_win, w_loss = 1200.0 / 24.0, 160.0 / 24.0
    n = n_win + n_loss
    y_ms = torch.cat([torch.ones(n_win, 4), torch.zeros(n_loss, 4)])
    floors = torch.ones(n, dtype=torch.long)
    lasts = torch.cat([torch.full((n_win,), 49, dtype=torch.long), torch.full((n_loss,), 5, dtype=torch.long)])
    died = torch.cat([torch.zeros(n_win, dtype=torch.long), torch.ones(n_loss, dtype=torch.long)])
    weights = torch.cat([torch.full((n_win,), w_win), torch.full((n_loss,), w_loss)])

    def fit(use_w):
        init = torch.zeros(1, 60)
        init[:, 4:] = -4.6
        logits = init.clone().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.25)
        for _ in range(350):
            opt.zero_grad()
            z = logits.expand(n, -1)
            ms = torch.nn.functional.binary_cross_entropy_with_logits(z[:, :4], y_ms, reduction="none")
            if use_w:
                ms = (ms * weights[:, None]).sum() / (weights[:, None].expand_as(ms)).sum()
                fl = aux_phases.hazard_loss(z, floors, lasts, died, weight=weights)
            else:
                ms = ms.mean()
                fl = aux_phases.hazard_loss(z, floors, lasts, died)
            (ms + fl).backward()
            opt.step()
        p_ms = logits[0, 3].sigmoid().item()
        s_cum, _ = decode_surv_hazard(logits.detach(), torch.tensor([1]))
        return p_ms, s_cum[0, -1].item()

    unw_ms, unw_haz = fit(False)
    ips_ms, ips_haz = fit(True)
    assert unw_ms < 0.30 and unw_haz < 0.30
    assert ips_ms == pytest.approx(0.70, abs=0.02)
    assert ips_haz == pytest.approx(0.70, abs=0.02)


def test_pack_hazard_weights_optional_and_backward_compat():
    rag = Ragged.from_obs([_combat_frame()], np.ones(1, np.int32))
    legacy = pack_hazard([(rag, np.ones(4), 49, False)])
    assert "weights" not in legacy
    weighted = pack_hazard([(rag, np.ones(4), 49, False, 50.0), (rag, np.zeros(4), 10, True, 8.0)])
    np.testing.assert_allclose(weighted["weights"], [50.0, 8.0])


def test_survival_split_ooc_routing_grads_and_export():
    net = net_of(randomize=False, **A1, survival_mode="hazard", survival_split_ooc=True).train()
    c_obs, m_obs = _combat_frame(0, floor=3), _ooc_frame(1, floor=3)
    b = batch([c_obs, m_obs], [1, 1])
    assert b["macro"].tolist() == [False, True]

    # 초기 복제 상태에서는 동일 g에 대해 두 헤드 출력이 같아야 한다.
    g_test = torch.randn(2, net.cfg.d)
    torch.testing.assert_close(net.surv_head(g_test), net.surv_head_m(g_test))

    # 두 헤드의 편향을 다르게 바꾼 뒤 라우팅과 기울기 격리를 확인한다.
    with torch.no_grad():
        net.surv_head[-1].bias.fill_(1.0)
        net.surv_head_m[-1].bias.fill_(-1.0)
    _, _, _, ex = net.forward_all(b)
    torch.testing.assert_close(ex["surv"][0], net.surv_head(ex["g"][0:1].detach())[0])
    torch.testing.assert_close(ex["surv"][1], net.surv_head_m(ex["g"][1:2].detach())[0])

    # 전투 프레임 손실은 surv_head만, 비전투 프레임 손실은 surv_head_m만 갱신한다.
    net.zero_grad(set_to_none=True)
    ex["surv"][0].sum().backward(retain_graph=True)
    assert net.surv_head[-1].bias.grad.abs().sum() > 0
    assert net.surv_head_m[-1].bias.grad.abs().sum() == 0

    net.zero_grad(set_to_none=True)
    ex["surv"][1].sum().backward()
    assert net.surv_head[-1].bias.grad.abs().sum() == 0
    assert net.surv_head_m[-1].bias.grad.abs().sum() > 0
    assert all(p.grad is None for n, p in net.named_parameters() if not n.startswith(("surv_head.", "surv_head_m.")))

    # PublicExport(ONNX) 및 BucketNet(BatchPolicy) 경로 일치 확인
    net.eval()
    lg, v, _, ex_eval = net.forward_all(b)
    export = PublicExport(net, b, skip_aux=False)
    out = export(*(b[k] for k in export.inputs))
    torch.testing.assert_close(out[2], ex_eval["surv"])
    policy = SimpleNamespace(net=net, precision=Precision.FP32_STRICT, contract=SimpleNamespace(value_head="v_pub"))
    bout = BucketNet(policy, buckets=[(4, 64, 128, 512, 32)], surv=True)(b)
    torch.testing.assert_close(bout[5], ex_eval["surv"], atol=1e-5, rtol=0)


def test_survival_split_ooc_ownership_and_warmstart_resume(tmp_path):
    mc_old = ModelConfig(**SMALL, **RUN9, **A1, survival_mode="hazard", survival_split_ooc=False, char_adapter=8)
    cfg_old = TrainConfig(model=mc_old, survival_coef=0.1, optimizer="muon")
    net_old = PolicyValueNet(mc_old)
    plan_old = optim_setup.plan_ownership(net_old, cfg_old, rank=0)
    opt_old, _ = optim_setup.build_adam(net_old, cfg_old, plan_old, CPU)
    opt_surv_old = optim_setup.build_opt_surv(net_old, plan_old)
    fh_opt_old = optim_setup.build_fh_opt(net_old, cfg_old, plan_old, CPU)
    muon_old = optim_setup.build_muon(net_old, cfg_old, plan_old)
    opt_old.muon = muon_old
    opt_old.no_step_params = plan_old.no_step(net_old)
    optim_setup.verify_ownership(plan_old, net_old, opt_old, muon=muon_old, fh_opt=fh_opt_old, opt_surv=opt_surv_old)

    # surv_head를 1스텝 학습해 opt_surv 상태를 만든 뒤 풀 체크포인트 저장
    net_old.surv_head(torch.randn(4, mc_old.d)).sum().backward()
    opt_surv_old.step()
    ckpt_path = tmp_path / "v100_full.pt"
    ckpt_io.save_checkpoint(ckpt_path, net_old, opt_old, cfg_old, 100, 0.1, 1000,
                            extra=dict(opt_surv=opt_surv_old.state_dict(), muon=muon_old.state_dict()))

    # survival_split_ooc=True로 웜스타트 재개: 주 옵티마이저 그룹 수·배열(cx 포함) 불변 + surv_head→surv_head_m 복제 + 소유권 검증 통과
    mc_new = ModelConfig(**SMALL, **RUN9, **A1, survival_mode="hazard", survival_split_ooc=True, char_adapter=8)
    cfg_new = TrainConfig(model=mc_new, survival_coef=0.1, optimizer="muon")
    net_new = PolicyValueNet(mc_new)
    plan_new = optim_setup.plan_ownership(net_new, cfg_new, rank=0)
    assert plan_new.group_names() == plan_old.group_names()
    assert plan_new.group_names()[-1] == "cx"
    opt_new, _ = optim_setup.build_adam(net_new, cfg_new, plan_new, CPU)
    opt_surv_new = optim_setup.build_opt_surv(net_new, plan_new)
    fh_opt_new = optim_setup.build_fh_opt(net_new, cfg_new, plan_new, CPU)
    muon_new = optim_setup.build_muon(net_new, cfg_new, plan_new)
    opt_new.muon = muon_new
    opt_new.no_step_params = plan_new.no_step(net_new)
    optim_setup.verify_ownership(plan_new, net_new, opt_new, muon=muon_new, fh_opt=fh_opt_new, opt_surv=opt_surv_new)

    rs = ckpt_io.load_resume(net_new, opt_new, plan_new.param_groups(net_new), cfg_new, ckpt_path, CPU, 0)
    ckpt_io.restore_surv(net_new, opt_surv_new, rs.blob)
    for k, v in net_old.surv_head.state_dict().items():
        torch.testing.assert_close(net_new.surv_head.state_dict()[k], v)
        torch.testing.assert_close(net_new.surv_head_m.state_dict()[k], v)

    # 실제 hazard_update로 전투+비전투 혼합 배치에 IPS 가중을 적용해 양쪽 헤드가 모두 갱신되는지 확인
    rag = Ragged.from_obs([_combat_frame(0, 2), _ooc_frame(1, 2)], np.ones(2, np.int32))
    items = [(rag, np.ones(4), 49, False, 50.0), (rag, np.zeros(4), 6, True, 8.0)]
    stats = aux_phases.surv_update(net_new, opt_surv_new, items, cfg_new, CPU)
    assert stats["surv_n"] == 4 and stats["loss_surv_ms"] > 0
    assert net_new.surv_head[-1].bias.grad is not None and net_new.surv_head_m[-1].bias.grad is not None
    assert all(p.grad is None for n, p in net_new.named_parameters() if not n.startswith(("surv_head.", "surv_head_m.")))
