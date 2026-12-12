"""vocab_size 확장(sts2rl/vocab_compat.py)과 적재 경로(infer.load_net, ckpt_io.load_resume, ckpt_io.build_teacher)."""
from __future__ import annotations

import sys
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))


import sts2rl.features as _features  # noqa: E402
import sts2rl.optim_setup as O  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.ckpt_io import build_teacher, load_resume, save_checkpoint  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.infer import load_net  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from sts2rl.model_state import UNK_ID, was_unk_ids  # noqa: E402
from sts2rl.optim_step import guarded_step  # noqa: E402
from sts2rl.vocab_compat import (VOCAB_PARAM_NAMES, expand_checkpoint, expand_vocab_state_dict, vocab_target_size)  # noqa: E402
from refactor_gate import replay as RP  # noqa: E402
from refactor_gate.common import SCALE_MODEL, run10_config  # noqa: E402
from tests.support.models import randomize_zero  # noqa: E402
from tests.support.architecture import batch, v4_obs  # noqa: E402

pytestmark = pytest.mark.integration

CPU = torch.device("cpu")
OLD, NEW = 4096, 4096 + 16
# 어휘 표를 전부 만드는 설정(fut_emb 는 future_content, orc_emb 는 oracle)
FLAGS = dict(content_enchant=True, content_upgrade=True, future_content=True, oracle=True, obs_v16=True, obs_v17=True, obs_v18=True,
             obs_v19=True, obs_v26=True, obs_v27=True, value_hl=True, combat_aux=True, future_head=True, public_value_head=True,
             public_value_hl=True, unified_cand=True, cand_attn=True, cand_edge_bias=True, xmem_attn=True, xmem_layers=(1,),
             typed_stem=True, survival_head=True)
SMALL = dict(d=32, heads=2, layers=2, **FLAGS)


@pytest.fixture(autouse=True)
def _keep_feature_globals():
    saved = (_features.ATTEND, _features.XMEM, _features.DOMAIN_CALC, _features.TACTICAL_CALC)
    yield
    _features.ATTEND, _features.XMEM, _features.DOMAIN_CALC, _features.TACTICAL_CALC = saved


def _net(vocab_size=OLD, seed=0) -> PolicyValueNet:
    torch.manual_seed(seed)
    net = PolicyValueNet(ModelConfig(vocab_size=vocab_size, **SMALL))
    with torch.no_grad():
        randomize_zero(net, seed)       # 0 초기화 층(boss_emb, content_proj 등)도 값을 줘서 모든 경로를 덮는다
        for name in VOCAB_PARAM_NAMES:  # 패딩 행(<pad>)은 실제처럼 0
            net.get_parameter(name)[0].zero_()
    return net.eval()


def _batch(new_ids: bool = False):
    obs, modes = v4_obs()
    b = batch(obs, modes)
    if new_ids:         # 확장 구간의 ID 를 기록·부가·후보에 넣는다
        ids = torch.arange(OLD, NEW)
        b["tok_ints"] = b["tok_ints"].clone()
        b["cand_ints"] = b["cand_ints"].clone()
        n = min(len(ids), b["tok_ints"].shape[0])
        b["tok_ints"][:n, 1] = ids[:n]
        b["tok_ints"][:n, 4] = ids[:n].flip(0)
        m = min(len(ids), b["cand_ints"].shape[0])
        b["cand_ints"][:m, 3] = ids[:m]
    return b


def _outputs(net, b):
    with torch.no_grad():
        logits, values = net(b)[:2]
    return logits, values


def _assert_parity(a, b):
    for x, y in zip(a, b):
        finite = torch.isfinite(x)
        assert torch.equal(finite, torch.isfinite(y))
        assert (x[finite] - y[finite]).abs().max().item() == 0.0


def _ckpt(tmp_path, net, **extra) -> Path:
    cfg = {"model": {**SMALL, "vocab_size": net.cfg.vocab_size}}
    path = tmp_path / "ckpt.pt"
    torch.save({"state": net.state_dict(), "config": cfg, "content_names": list(net.content_names), **extra}, path)
    return path


# ---------------------------------------------------------------- 감사

def test_every_vocab_sized_parameter_is_listed():
    """눈에 띄는 크기로 모델을 만들어 행 수가 그 크기인 항목이 VOCAB_PARAM_NAMES 와 같은지 본다(새 어휘 표를 빠뜨리면 실패)."""
    v = 3001
    net = PolicyValueNet(ModelConfig(vocab_size=v, d=32, heads=2, layers=2, **FLAGS))
    assert {n for n, t in net.state_dict().items() if t.dim() and t.shape[0] == v} == set(VOCAB_PARAM_NAMES)
    assert net.content_table.shape[0] == v and "content_table" not in net.state_dict()
    shared = PolicyValueNet(ModelConfig(vocab_size=v, shared_id_rows=2900, shared_id_emb=True, d=32, heads=2, layers=2, **FLAGS))
    assert {n for n, t in shared.state_dict().items() if t.dim() and t.shape[0] == v} == {"fut_emb.weight", "orc_emb.weight"}
    assert shared.sid_emb.weight.shape[0] == 2900


# ---------------------------------------------------------------- 확장 함수

def test_expand_keeps_old_rows_and_forward_parity():
    old = _net()
    before = {k: v.clone() for k, v in old.state_dict().items()}
    state, opt = expand_vocab_state_dict(old.state_dict(), OLD, NEW)
    assert opt is None
    new = PolicyValueNet(ModelConfig(vocab_size=NEW, **SMALL)).eval()
    new.load_state_dict(state)
    for name, t in before.items():
        assert torch.equal(old.state_dict()[name], t), name          # 입력은 고치지 않는다
        if name in VOCAB_PARAM_NAMES:
            assert state[name].shape[0] == NEW and torch.equal(state[name][:OLD], t) and not state[name][OLD:].any(), name
        else:
            assert torch.equal(state[name], t), name
    _assert_parity(_outputs(old, _batch()), _outputs(new, _batch()))
    assert all(torch.isfinite(v).all() for v in [_outputs(new, _batch(new_ids=True))[1]])


def test_expand_noop_shrink_and_seed():
    sd = _net().state_dict()
    opt = {"state": {}, "param_groups": []}
    assert expand_vocab_state_dict(sd, OLD, OLD, opt_state_dict=opt) == (sd, opt)
    assert expand_vocab_state_dict(sd, OLD, OLD)[0] is sd
    with pytest.raises(ValueError):
        expand_vocab_state_dict(sd, OLD, OLD - 1)
    with pytest.raises(ValueError):
        expand_vocab_state_dict(sd, OLD - 1, NEW)        # old_vocab 이 실제 행 수와 다르다
    a, b, c = (expand_vocab_state_dict(sd, OLD, NEW, init_std=0.02, seed=s)[0]["id_emb.weight"] for s in (1, 1, 2))
    assert torch.equal(a, b) and not torch.equal(a, c) and a[OLD:].any() and torch.equal(a[:OLD], sd["id_emb.weight"])


@pytest.mark.parametrize("by_name", [True, False])
def test_optimizer_state_padded_and_step_with_new_ids(by_name):
    old = _net().train()
    opt = torch.optim.AdamW(old.parameters(), lr=1e-3, amsgrad=True)
    _loss(old, _batch()).backward()
    opt.step()
    names = [n for n, _ in old.named_parameters()]
    state, opt_sd = expand_vocab_state_dict(old.state_dict(), OLD, NEW, opt_state_dict=opt.state_dict(),
                                            opt_param_names=names if by_name else None)
    new = PolicyValueNet(ModelConfig(vocab_size=NEW, **SMALL)).train()
    new.load_state_dict(state)
    opt2 = torch.optim.AdamW(new.parameters(), lr=1e-3, amsgrad=True)
    opt2.load_state_dict(opt_sd)
    for i, (n, p) in enumerate(new.named_parameters()):
        st, was = opt2.state.get(p), opt.state_dict()["state"].get(i)
        if was is None:
            continue
        for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            assert st[k].shape == p.shape, (n, k)
            if n in VOCAB_PARAM_NAMES:
                assert torch.equal(st[k][:OLD], was[k]) and not st[k][OLD:].any(), (n, k)
            else:
                assert torch.equal(st[k], was[k]), (n, k)
    rows = new.id_emb.weight[OLD:].detach().clone()
    opt2.zero_grad()
    _loss(new, _batch(new_ids=True)).backward()
    assert new.id_emb.weight.grad[OLD:].abs().sum() > 0 and new.cand_id_emb.weight.grad[OLD:].abs().sum() > 0
    opt2.step()
    assert not torch.equal(new.id_emb.weight[OLD:], rows)
    assert all(torch.isfinite(p).all() for p in new.parameters())


def _loss(net, b):
    logits, values = net(b)[:2]
    lp = torch.log_softmax(logits.float(), -1)
    return torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp)).sum() + values.float().square().sum()


def test_expand_checkpoint_covers_ema_and_config():
    net = _net()
    blob = {"state": net.state_dict(), "ema": dict(net.state_dict()), "config": {"model": {"vocab_size": OLD}}}
    out = expand_checkpoint(blob, NEW)
    assert out["config"]["model"]["vocab_size"] == NEW and blob["config"]["model"]["vocab_size"] == OLD
    for key in ("state", "ema"):
        assert out[key]["id_emb.weight"].shape[0] == NEW and blob[key]["id_emb.weight"].shape[0] == OLD
    assert expand_checkpoint(blob, OLD) is blob
    with pytest.raises(ValueError):
        expand_checkpoint(blob, OLD - 1)


def test_vocab_target_size():
    assert vocab_target_size(4096, 2559) == 4096 and vocab_target_size(4096, 4096) == 4096
    assert vocab_target_size(4096, 4097) == 4352 and vocab_target_size(1024, 2559) == 2560


# ---------------------------------------------------------------- 적재 경로

def test_load_net_parity_expand_and_shrink(tmp_path):
    net = _net()
    path = _ckpt(tmp_path, net, ema_state=dict(net.state_dict()), vocab_n=Catalog().vocab_size)
    same = load_net(str(path))
    assert same.cfg.vocab_size == OLD
    wide = load_net(str(path), vocab_size=NEW, ema=True)
    assert wide.cfg.vocab_size == NEW
    _assert_parity(_outputs(same, _batch()), _outputs(wide, _batch()))
    with pytest.raises(ValueError):
        load_net(str(path), vocab_size=OLD - 1)


def test_load_net_auto_expands_when_vocab_outgrows_table(tmp_path):
    """표(1024)가 지금 어휘(2559)보다 작으면 자동 확장. 내용 특징 열이 늘어도 이름으로 맞춰 옛 ID 의 출력은 같다."""
    net = _net(vocab_size=1024)
    wide = load_net(str(_ckpt(tmp_path, net)))
    assert wide.cfg.vocab_size == vocab_target_size(1024, Catalog().vocab_size)
    assert torch.equal(wide.id_emb.weight[:1024], net.id_emb.weight)
    a, b = _outputs(net, _batch()), _outputs(wide, _batch())
    for x, y in zip(a, b):
        finite = torch.isfinite(x)
        torch.testing.assert_close(x[finite], y[finite], rtol=0, atol=1e-6)


def test_load_net_zeroes_ids_added_after_checkpoint(tmp_path):
    n = Catalog().vocab_size
    net = _net()
    wide = load_net(str(_ckpt(tmp_path, net, vocab_n=n - 5)))
    unk = set(was_unk_ids())            # 옛 버전에서 <unk> 로 보이던 키는 0 대신 <unk> 행(model_state.zero_new_vocab)
    for i in range(n - 5, n):
        assert torch.equal(wide.id_emb.weight[i], net.id_emb.weight[UNK_ID] if i in unk else torch.zeros(net.cfg.d)), i
    assert torch.equal(wide.id_emb.weight[:n - 5], net.id_emb.weight[:n - 5])


def test_teacher_expands_to_student_size():
    net = _net()
    tb = {"state": net.state_dict(), "config": {"model": {**SMALL, "vocab_size": OLD}}, "content_names": list(net.content_names)}
    teacher = build_teacher(tb, ModelConfig(vocab_size=NEW, **SMALL), CPU)
    assert teacher.cfg.vocab_size == NEW and tb["config"]["model"]["vocab_size"] == OLD
    _assert_parity(_outputs(net, _batch()), _outputs(teacher, _batch()))


# ---------------------------------------------------------------- 학습 재개(웜스타트): main() 의 M2–M5 순서

def _cfg(tmp_path, sf: bool, shared: bool = False) -> TrainConfig:
    """운영 설정(run10_v4a)의 CPU 축소 모델. shared=False 면 어휘 표를 따로 만드는 v5200 계열 구성."""
    base = run10_config()
    cfgd = {"train": {k: v for k, v in base.items() if k != "model"}, "model": {**base["model"], **SCALE_MODEL, "shared_id_emb": shared}}
    cfgd["train"]["run_dir"] = str(tmp_path / "run")
    if not sf:
        cfgd["train"].update(sf_adam=False, sf_muon=False, sf_restart="")
    return TrainConfig.from_args(RP.child_argv(cfgd, tmp_path / "config.json"))


def _prep(cfg, seed: int, ckpt: Path):
    torch.manual_seed(seed)
    net = PolicyValueNet(cfg.model)
    plan = O.plan_ownership(net, cfg, 0)
    groups = plan.param_groups(net)
    opt, _ = O.build_adam(net, cfg, plan, CPU)
    rs = load_resume(net, opt, groups, cfg, ckpt, CPU, Catalog().vocab_size)
    opt, muon, _, _ = O.finish_optimizers(net, opt, cfg, plan, groups, plan.group(net, "ca"), rs.blob, rs.cn_remap)
    return net, plan, opt, muon, rs


def _step(net, plan, opt, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    for p in net.parameters():
        if p.requires_grad:
            p.grad = torch.randn(p.shape, generator=g) * 1e-2
    guarded_step(net, opt, cfg.max_grad_norm, plan.clip_groups(net))


@pytest.mark.parametrize("sf, shared", [(True, False), (False, False), (True, True)], ids=["sf_adam", "adam", "shared_id"])
def test_resume_expands_weights_ema_and_optimizer(tmp_path, sf, shared):
    cfg = _cfg(tmp_path, sf, shared)
    assert cfg.sf_adam is sf and cfg.model.vocab_size == OLD
    ckpt = tmp_path / "latest.pt"
    net, plan, opt, muon, _ = _prep(cfg, 0, ckpt)
    _step(net, plan, opt, cfg, 1)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items() if torch.is_floating_point(v)}
    save_checkpoint(ckpt, net, opt, cfg, 7, 0.25, 1234, 3, Catalog().vocab_size,
                    {"ema": ema, "sf_restart": cfg.sf_restart, **({"muon": muon.state_dict()} if muon is not None else {}),
                     **({"opt_sf": opt.state_dict()} if sf else {})})
    old_state = {n: {k: v.clone() for k, v in opt.state[p].items() if torch.is_tensor(v)} for n, p in net.named_parameters() if p in opt.state}

    cfg.model.vocab_size = NEW
    net2, plan2, opt2, _, rs = _prep(cfg, 5, ckpt)
    assert rs.version == 7 and rs.warmup_left == 0
    for name, v in net.state_dict().items():
        w = net2.state_dict()[name]
        if name in VOCAB_PARAM_NAMES:
            assert w.shape[0] == NEW and torch.equal(w[:OLD], v) and not w[OLD:].any(), name
            assert torch.equal(rs.ema_loaded[name][:OLD], ema[name]) and not rs.ema_loaded[name][OLD:].any(), name
        else:
            assert torch.equal(w, v), name
    checked = 0
    for name, p in net2.named_parameters():
        if name not in VOCAB_PARAM_NAMES or name not in old_state:
            continue
        for k in ("exp_avg", "exp_avg_sq", "z"):
            if k in old_state[name]:
                assert opt2.state[p][k].shape == p.shape, (name, k)
                assert torch.equal(opt2.state[p][k][:OLD], old_state[name][k]) and not opt2.state[p][k][OLD:].any(), (name, k)
                checked += 1
    tables = [n for n in VOCAB_PARAM_NAMES if n in net.state_dict()]
    assert tables == (["fut_emb.weight"] if shared else tables) and (shared or len(tables) >= 11)
    assert checked >= 2 * len(tables)
    _step(net2, plan2, opt2, cfg, 2)
    for n in tables:
        assert net2.state_dict()[n][OLD:].abs().sum() > 0, n

    cfg.model.vocab_size = OLD - 16
    with pytest.raises(ValueError):
        _prep(cfg, 6, ckpt)


@pytest.mark.parametrize("sf, shared, restart", [(True, False, False), (True, False, True), (True, True, False), (False, False, False)],
                         ids=["sf_adam", "sf_adam_restart", "shared_id", "adam"])
def test_zeroed_new_rows_stay_zero_after_warmstart(tmp_path, sf, shared, restart):
    """zero_new_vocab 으로 0 이 된 행은 옵티마이저의 z·모멘트도 0 이어야 한다. 아니면 기울기가 0 이어도 옛 값으로 되돌아간다."""
    cfg = _cfg(tmp_path, sf, shared)
    ckpt = tmp_path / "latest.pt"
    n = Catalog().vocab_size
    unk_ids = was_unk_ids()
    lo = max(unk_ids) - 2        # <unk> 행을 받는 ID 와 0 이 되는 ID 를 모두 포함
    unk = [i for i in unk_ids if i >= lo]
    zeroed = [i for i in range(lo, n) if i not in unk]
    assert unk and zeroed
    net, plan, opt, muon, _ = _prep(cfg, 0, ckpt)
    for seed in range(3):       # 새 행에도 0 이 아닌 z·모멘트를 만든다
        _step(net, plan, opt, cfg, seed)
    save_checkpoint(ckpt, net, opt, cfg, 7, 0.25, 1234, 3, lo,
                    {"ema": {k: v.detach().clone() for k, v in net.state_dict().items() if torch.is_floating_point(v)},
                     "sf_restart": "before" if restart else cfg.sf_restart,
                     **({"muon": muon.state_dict()} if muon is not None else {}), **({"opt_sf": opt.state_dict()} if sf else {})})
    assert not restart or cfg.sf_restart != "before" and cfg.sf_restart

    net2, plan2, opt2, _, rs = _prep(cfg, 5, ckpt)
    tables = [name for name, _ in net2.named_parameters() if name in ("sid_emb.weight", *VOCAB_PARAM_NAMES)
              and name.split(".")[0] in ("sid_emb", "id_emb", "aux_emb", "cand_id_emb", "fut_emb", "orc_emb")]
    assert tables
    keys = ("z", "exp_avg_sq") if sf else ("exp_avg", "exp_avg_sq")
    for name in tables:
        p = net2.get_parameter(name)
        assert not p[zeroed].any() and torch.equal(p[unk], p[[UNK_ID] * len(unk)]), name
        assert not rs.ema_loaded[name][zeroed].any(), name
        for k in keys:
            v = opt2.state[p][k]
            assert not v[zeroed].any() and torch.equal(v[unk], v[[UNK_ID] * len(unk)]), (name, k)
            assert v[:lo].any(), (name, k)      # 옛 행의 상태는 그대로

    rows = zeroed + unk
    for seed in range(15):
        g = torch.Generator().manual_seed(seed)
        for name, p in net2.named_parameters():
            if p.requires_grad:
                p.grad = torch.randn(p.shape, generator=g) * 1e-2
                if name in tables:
                    p.grad[rows] = 0
        guarded_step(net2, opt2, cfg.max_grad_norm, plan2.clip_groups(net2))
    for name in tables:
        assert not net2.get_parameter(name)[zeroed].any(), name


def test_resume_same_size_is_noop(tmp_path, capsys):
    cfg = _cfg(tmp_path, True)
    ckpt = tmp_path / "latest.pt"
    net, plan, opt, muon, _ = _prep(cfg, 0, ckpt)
    _step(net, plan, opt, cfg, 1)
    save_checkpoint(ckpt, net, opt, cfg, 1, 0.1, 10, 0, Catalog().vocab_size,
                    {"opt_sf": opt.state_dict(), "muon": muon.state_dict(), "sf_restart": cfg.sf_restart})
    capsys.readouterr()
    net2, *_ = _prep(cfg, 1, ckpt)
    assert "어휘 표 확장" not in capsys.readouterr().out
    assert all(torch.equal(v, net2.state_dict()[k]) for k, v in net.state_dict().items())
