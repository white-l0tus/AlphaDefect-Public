"""tools/upgrade_ckpt_tc2_to_tc3.py: tc=2 풀 체크포인트 → tc=3, 옵티마이저·Schedule-Free 상태 보존.

입력은 소형 망을 실제 옵티마이저 생성 경로(Muon + SF-Adam + SF-Muon + fh_opt + opt_surv)로 두 스텝 학습시켜 save_checkpoint 로 쓴 풀 체크포인트다.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch

from sts2eval.contract import EvalContract
from sts2rl import optim_setup as OS
from sts2rl.ckpt_io import extract_infer_checkpoint, load_resume, save_checkpoint
from sts2rl.config import TrainConfig
from sts2rl.model import ModelConfig
from sts2rl.optim_step import guarded_step, skip_step
from tests.support.architecture import A1, RUN9
from tests.support.models import randomize_zero

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location("upgrade_ckpt_tc2_to_tc3", Path(__file__).resolve().parents[2] / "tools" / "upgrade_ckpt_tc2_to_tc3.py")
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)

FRAMES = 12
SECTIONS = ("state", "ema", "sf_x")


def _make_tc2_checkpoint(path: Path) -> None:
    mc = ModelConfig(**{**RUN9, **A1, "d": 64, "heads": 2, "layers": 4, "domain_calc": True, "tactical_calc": 2, "survival_mode": "hazard",
                        "combat_aux_v5": True, "cand_room_head": True, "combat_hp_dist": True})
    cfg = TrainConfig(model=mc, character="FOOL", env_backend="rust", eval_runs=0, obs_format=28, optimizer="muon", sf_adam=True, sf_muon=True,
                      survival_coef=0.1, head_own_clip=True)
    cpu = torch.device("cpu")
    with U._feature_globals(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        net = U.build_net(cfg)
        with torch.no_grad():
            randomize_zero(net, 7)
        plan = OS.plan_ownership(net, cfg, 0)
        groups, own_clip = plan.param_groups(net), plan.clip_groups(net)
        opt, _ = OS.build_adam(net, cfg, plan, cpu)
        opt, muon, _, _ = OS.finish_optimizers(net, opt, cfg, plan, groups, plan.group(net, "ca"), None)
        fh_opt, fh_sd = OS.restore_fh_opt(net, cfg, plan, None, cpu)
        opt_surv = OS.build_opt_surv(net, plan)
        opt.no_step_params = plan.no_step(net)
        batch = U.as_tc2_batch(U.synthetic_batch(cfg.to_dict(), 28, FRAMES, seed=3))
        net.train()
        for _ in range(2):
            net.zero_grad(set_to_none=True)
            logits, value, _, ex = net.forward_all(dict(batch), private_value=True)
            loss = -torch.log_softmax(logits, -1)[:, 0].mean() + value.square().mean()
            loss = loss + sum(0.1 * v.float().square().mean() for k, v in ex.items() if k != "g" and torch.is_tensor(v) and v.requires_grad)
            loss.backward()
            surv = [(p, p.grad.clone()) for p in plan.params(net, OS.SURV)]
            bad = guarded_step(net, opt, 1.0, own_clip)
            assert float(bad) == 0.0
            skip_step(fh_opt, bad, guarded_step.last_bad_host)
            for p, g in surv:
                p.grad = g
            opt_surv.step()
        state = net.state_dict()
        sf_x = opt.x_state(net)
        for n, p, _ in muon.items:
            sf_x[n] = muon.x_of(n, p).detach().cpu()
        extra = {"ema": {k: v.detach().float() + 0.01 for k, v in state.items() if v.is_floating_point() and k != "hl_beta"},
                 "opt_surv": opt_surv.state_dict(), "muon": muon.state_dict(), "opt_sf": opt.state_dict(), "sf_x": sf_x,
                 "fh_opt": fh_opt.state_dict(), "fh_sd": fh_sd}
        save_checkpoint(path, net, opt, cfg, version=600, progress=0.0, total_steps=12345, vocab_n=U.Catalog(cfg.game_version).vocab_size, extra=extra)


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def upgraded(tmp_path_factory):
    """(입력 경로, 출력 경로, upgrade_file 결과, 변환 전 입력 sha256). 변환은 모듈당 한 번."""
    d = tmp_path_factory.mktemp("tc2_tc3")
    src, dst = d / "v600_full.pt", d / "v600_full_tc3.pt"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _make_tc2_checkpoint(src)
        before = _sha(src)
        result = U.upgrade_file(src, dst, cap=1024, verify_frames=FRAMES, log=lambda s: None)
    finally:
        torch.set_num_threads(threads)
    return src, dst, result, before


@pytest.fixture
def blobs(upgraded):
    src, dst, _, _ = upgraded
    return _load(src), _load(dst)


def _target_pid(blob: dict) -> int:
    cfg = U.train_config(blob["config"])
    with U._feature_globals(), torch.random.fork_rng(devices=[]):
        plan = OS.plan_ownership(U.build_net(cfg), cfg, 0)
    return [n for _, ns in plan.layout for n in ns].index(U.TARGET)


# ================================================================ 무엇이 바뀌고 무엇이 그대로인가

def test_fixture_exercises_all_sections(blobs):
    src, _ = blobs
    assert {"state", "ema", "sf_x", "opt", "opt_sf", "muon", "opt_surv", "fh_opt"} <= set(src)
    assert src["muon"]["buf"] and src["muon"]["sf"]["z"] and src["opt_sf"]["state"] and src["opt_surv"]["state"] and src["fh_opt"]["state"]


def test_only_the_expected_leaves_change(blobs):
    src, dst = blobs
    pid = _target_pid(src)
    expected = {f"{s}.{U.TARGET}" for s in SECTIONS}
    expected |= {f"opt.state.{pid}.{k}" for k in ("exp_avg", "exp_avg_sq")} | {f"opt_sf.state.{pid}.{k}" for k in ("z", "exp_avg_sq")}
    expected |= {"config.model.tactical_calc", "config.tactical_calc_cap"}
    assert U.diff_paths(src, dst) == expected


@pytest.mark.parametrize("section", SECTIONS)
def test_weight_sections_are_zero_padded(blobs, section):
    old, new = (b[section][U.TARGET] for b in blobs)
    assert old.shape == (64, 16) and new.shape == (64, 19) and new.dtype == old.dtype
    assert torch.equal(new[:, :16], old) and not new[:, 16:].any() and old.any()


@pytest.mark.parametrize("opt_key, field", [("opt", "exp_avg"), ("opt", "exp_avg_sq"), ("opt_sf", "z"), ("opt_sf", "exp_avg_sq")])
def test_optimizer_tensors_are_zero_padded(blobs, opt_key, field):
    src, dst = blobs
    pid = _target_pid(src)
    old, new = src[opt_key]["state"][pid][field], dst[opt_key]["state"][pid][field]
    assert old.shape == (64, 16) and new.shape == (64, 19)
    assert torch.equal(new[:, :16], old) and not new[:, 16:].any()


def test_counters_and_metadata_are_untouched(blobs):
    src, dst = blobs
    pid = _target_pid(src)
    assert dst["opt_sf"]["param_groups"] == src["opt_sf"]["param_groups"]
    assert dst["opt"]["param_groups"] == src["opt"]["param_groups"]
    assert torch.equal(dst["opt"]["state"][pid]["step"], src["opt"]["state"][pid]["step"])
    for k in ("n", "sf_steps"):
        assert dst["opt_sf"]["state"][pid].get(k) == src["opt_sf"]["state"][pid].get(k)
    for k in ("version", "progress", "total_steps", "phi_steps", "vocab_n", "obs_format", "content_names", "catalog_version"):
        assert dst[k] == src[k]


def test_config_fields(blobs):
    _, dst = blobs
    assert dst["config"]["model"]["tactical_calc"] == 3
    assert dst["config"]["tactical_calc_cap"] == 1024
    assert "tactical_calc_cap" not in dst["config"]["model"]


def test_input_file_is_not_modified(upgraded):
    src, _, _, before = upgraded
    assert _sha(src) == before


def test_parameter_is_found_by_name_not_shape(blobs):
    """폭 16 인 다른 파라미터에 상태가 있어도 그것은 늘리지 않는다(실물에는 (256, 16) 이 셋이다)."""
    src, _ = blobs
    pid = _target_pid(src)
    cfg = U.train_config(src["config"])
    with U._feature_globals(), torch.random.fork_rng(devices=[]):
        names = [n for _, ns in OS.plan_ownership(U.build_net(cfg), cfg, 0).layout for n in ns]
    decoy = next(i for i in range(len(names)) if i != pid)
    swapped = {**src, "opt_sf": {**src["opt_sf"], "state": {**src["opt_sf"]["state"], decoy: {"z": torch.ones(64, 16)}}}}
    with pytest.raises(U.UpgradeError, match=rf"opt_sf\.state\[{decoy}\]\.z"):
        U.upgrade_blob(swapped, 1024)
    _, padded = U.upgrade_blob(src, 1024)
    assert len(padded) == 7 and {p for p, _, _ in padded if ".state." in p} == {
        f"opt.state.{pid}.exp_avg", f"opt.state.{pid}.exp_avg_sq", f"opt_sf.state.{pid}.z", f"opt_sf.state.{pid}.exp_avg_sq"}


# ================================================================ 출력 비트 동일

@pytest.mark.parametrize("section", SECTIONS)
def test_forward_is_bit_identical(blobs, section):
    src, dst = blobs
    batch = U.synthetic_batch(src["config"], 28, FRAMES, seed=11)
    assert batch["cand_tc"].shape[1] == 19 and (batch["cand_tc"][:, 16:].abs() > 1).all()
    assert batch["macro"].any() and not batch["macro"].all()
    with U._feature_globals():
        n2, n3 = U.build_net(U.train_config(src["config"])).eval(), U.build_net(U.train_config(dst["config"])).eval()
        n2.load_state_dict({**src["state"], **src[section]})
        n3.load_state_dict({**dst["state"], **dst[section]})
        a, b = U._outputs(n2, U.as_tc2_batch(batch)), U._outputs(n3, batch)
    assert a.keys() == b.keys()
    assert {"logits", "value", "v_scalar", "hl_logits", "v_pub", "v_pub_hl", "surv", "hp_dist"} <= a.keys()
    for k in a:
        fin = a[k].isfinite()
        assert torch.equal(a[k], b[k]), k
        assert float((a[k][fin] - b[k][fin]).abs().max()) == 0.0, k


def test_new_columns_are_wired_in(blobs):
    """위의 비트 동일이 '새 열을 아예 읽지 않아서'가 아님을 본다."""
    _, dst = blobs
    batch = U.synthetic_batch(dst["config"], 28, FRAMES, seed=11)
    with U._feature_globals():
        net = U.build_net(U.train_config(dst["config"])).eval()
        net.load_state_dict(dst["state"])
        before = U._outputs(net, batch)["logits"]
        with torch.no_grad():
            net.tc.cand.weight[:, 16:] = 0.05
        after = U._outputs(net, batch)["logits"]
    assert not torch.equal(before, after)


# ================================================================ 재개와 한 스텝

def test_resume_step_passed(upgraded):
    step = upgraded[2]["step"]
    assert set(step["loaded"]) == {"opt_sf", "fh_opt", "opt_surv", "muon"}
    assert step["version"] == 600
    assert step["sf_k"] == (2, 3) and step["muon_k"] == (2, 3)
    assert len(step["new_col_grad_abs_sum"]) == 3 and all(x > 0 for x in step["new_col_grad_abs_sum"])
    assert step["new_col_weight_abs_max"] > 0


def test_load_resume_accepts_upgraded_file_with_tc3_config(upgraded):
    _, dst, _, _ = upgraded
    cfg = U.train_config(_load(dst)["config"])
    with U._feature_globals():
        net = U.build_net(cfg)
        plan = OS.plan_ownership(net, cfg, 0)
        opt, _ = OS.build_adam(net, cfg, plan, torch.device("cpu"))
        rs = load_resume(net, opt, plan.param_groups(net), cfg, dst, torch.device("cpu"), U.Catalog(cfg.game_version).vocab_size)
    assert rs.version == 600 and rs.warmup_left == 0 and rs.ema_loaded[U.TARGET].shape == (64, 19)


def test_load_resume_refuses_tc2_file_with_tc3_config(upgraded):
    """이 도구가 필요한 이유: 변환하지 않은 파일은 엄격 적재에서 막힌다."""
    src, dst, _, _ = upgraded
    cfg = U.train_config(_load(dst)["config"])
    with U._feature_globals():
        net = U.build_net(cfg)
        plan = OS.plan_ownership(net, cfg, 0)
        opt, _ = OS.build_adam(net, cfg, plan, torch.device("cpu"))
        with pytest.raises(RuntimeError, match=r"tc\.cand\.weight"):
            load_resume(net, opt, plan.param_groups(net), cfg, src, torch.device("cpu"), U.Catalog(cfg.game_version).vocab_size)


# ================================================================ 평가 계약

@pytest.mark.parametrize("weights", SECTIONS)
def test_extract_infer_checkpoint_contract(blobs, weights):
    _, dst = blobs
    c = EvalContract.from_checkpoint(extract_infer_checkpoint(dst, weights=weights, validate=True))
    assert (c.tactical_calc, c.tactical_calc_cap, c.obs_format) == (3, 1024, 28)


@pytest.mark.parametrize("cap", [1, 256, 65536])
def test_non_default_cap(blobs, cap):
    up, _ = U.upgrade_blob(blobs[0], cap)
    assert up["config"]["tactical_calc_cap"] == cap
    U.verify_contract(up, cap)


@pytest.mark.parametrize("cap", [0, 65537])
def test_invalid_cap(blobs, cap):
    with pytest.raises(ValueError, match="tactical_calc_cap"):
        U.upgrade_blob(blobs[0], cap)


# ================================================================ 거부와 실패 경로

def _with_model(blob, **kw):
    return {**blob, "config": {**blob["config"], "model": {**blob["config"]["model"], **kw}}}


@pytest.mark.parametrize("tc", [0, 1, 3])
def test_refuses_non_tc2_input(blobs, tc):
    with pytest.raises(U.UpgradeError, match="tactical_calc=2"):
        U.upgrade_blob(_with_model(blobs[0], tactical_calc=tc), 1024)


@pytest.mark.parametrize("missing", ["opt", "opt_sf", "muon"])
def test_refuses_checkpoint_that_would_reset_an_optimizer(blobs, missing):
    with pytest.raises(U.UpgradeError):
        U.upgrade_blob({k: v for k, v in blobs[0].items() if k != missing}, 1024)


def test_refuses_muon_without_schedulefree_state(blobs):
    muon = {k: v for k, v in blobs[0]["muon"].items() if k != "sf"}
    with pytest.raises(U.UpgradeError, match="muon.sf"):
        U.upgrade_blob({**blobs[0], "muon": muon}, 1024)


def test_refuses_unknown_top_level_key(blobs):
    with pytest.raises(U.UpgradeError, match="opt_mystery"):
        U.upgrade_blob({**blobs[0], "opt_mystery": {}}, 1024)


def test_refuses_group_layout_mismatch(blobs):
    sd = blobs[0]["opt_sf"]
    with pytest.raises(U.UpgradeError, match="opt_sf"):
        U.upgrade_blob({**blobs[0], "opt_sf": {**sd, "param_groups": sd["param_groups"][:-1]}}, 1024)


def test_upgrade_blob_does_not_mutate_input(upgraded):
    src = upgraded[0]
    blob = _load(src)
    U.upgrade_blob(blob, 512)
    assert U.diff_paths(blob, _load(src)) == set()


def test_refuses_same_path_and_existing_output(upgraded):
    src, dst, _, before = upgraded
    with pytest.raises(U.UpgradeError, match="같은 경로"):
        U.upgrade_file(src, src, 1024)
    out_before = _sha(dst)
    with pytest.raises(U.UpgradeError, match="이미 있다"):
        U.upgrade_file(src, dst, 1024)
    assert _sha(src) == before and _sha(dst) == out_before


def test_failed_verification_leaves_no_output(upgraded, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise U.UpgradeError("주입한 실패")
    monkeypatch.setattr(U, "verify_step", boom)
    dst = tmp_path / "out.pt"
    assert U.main([str(upgraded[0]), str(dst), "--cap", "1024", "--verify-frames", str(FRAMES)]) == 1
    assert "주입한 실패" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
