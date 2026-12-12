"""动作去重（Action Deduplication，TrainConfig.action_dedup）的测试。

  python -m pytest -q python/tests/integration/test_action_dedup.py

合成帧（不需要引擎）覆盖全部断言；另有可选的真实帧 / 真实检查点测试：
  STS2_DEDUP_FRAMES=a.pkl,b.pkl   pickle 的 list[Obs]（引擎真实帧，各种决策类型）
  STS2_DEDUP_CKPT=ckpt.pt         训练检查点（逐位一致、重复候选打分相同的核对用）
  STS2_BASELINE_FEATURES=features.py   改动之前的 features.py（与它逐位对照默认关的组批）
"""
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.frames import (
    MODE_COMBAT,
    MODE_RUN,
    _baseline_features,
    _load_module,
    _modes_for,
    _real_frames,
    select_frame,
    small_net,
    strikes_frame,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from sts2rl import features  # noqa: E402
from sts2rl.actor import explore_choice, explore_logmu, explore_spec, is_macro  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, dedup_rows, dedup_valid  # noqa: E402
from sts2rl.greedy import equivalence_classes, equivalence_classes_ragged, rep_actions  # noqa: E402


REAL = _real_frames()
needs_real = pytest.mark.skipif(not REAL, reason="没给 STS2_DEDUP_FRAMES")


# ================================================================ 1. 默认关：逐位相同

@pytest.mark.integration
def test_default_off_identical_to_explicit_off_and_no_dup_on():
    obs = [strikes_frame(), select_frame(), strikes_frame(1, 1)]
    r = Ragged.from_obs(obs, np.array([MODE_COMBAT, MODE_RUN, MODE_RUN]))
    assert features.DEDUP == "off"
    b0, b1 = collate_ragged(r), collate_ragged(r, dedup="off")
    for k, v in b0.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(b1, k)) and v.dtype == getattr(b1, k).dtype, k
    assert b0.dedup == "off"
    # 没有重复候选的帧：打开去重也逐位相同
    rn = Ragged.from_obs([strikes_frame(1, 1)], np.array([MODE_COMBAT]))
    c0, c1 = collate_ragged(rn), collate_ragged(rn, dedup="all")
    for k, v in c0.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(c1, k)), k


@pytest.mark.integration
@pytest.mark.skipif(_baseline_features() is None, reason="没给 STS2_BASELINE_FEATURES")
@pytest.mark.parametrize("attend", [False, True])
def test_default_off_bitwise_vs_baseline(attend):
    base = _baseline_features()
    obs = (REAL[:400] if REAL else []) + [strikes_frame(), select_frame()]
    modes = np.array([MODE_RUN] * len(obs))
    rb = base.Ragged.from_obs(obs, modes); rn = Ragged.from_obs(obs, modes)
    bb, bn = base.collate_ragged(rb, attend=attend), collate_ragged(rn, attend=attend)
    for k, v in bb.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(bn, k)) and v.dtype == getattr(bn, k).dtype, k
        elif k == "groups":
            assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(v, bn.groups))
    net = small_net(macro_attend=attend, recycle=True, obs_v29=True)
    with torch.no_grad():
        l0, v0 = net(bb.to("cpu")); l1, v1 = net(bn.to("cpu"))
    assert torch.equal(l0, l1) and torch.equal(v0, v1)


@pytest.mark.integration
@needs_real
def test_vectorized_matches_reference_real_frames():
    r = Ragged.from_obs(REAL, _modes_for(REAL))
    vec = equivalence_classes_ragged(r)
    ref = np.concatenate([np.asarray(equivalence_classes(o)) + r.cand_off[i] for i, o in enumerate(REAL)])
    assert np.array_equal(vec, ref)


@pytest.mark.integration
@needs_real
def test_new_key_matches_old_key_on_real_frames():
    """等价键多了候选保留列、对象 A 的所属记录两项（只会更严）：真实帧上与改动前的键给出相同的类（merged_argmax 行为不变）。"""
    base = os.environ.get("STS2_BASELINE_GREEDY", "")
    if not base or not Path(base).exists():
        pytest.skip("没给 STS2_BASELINE_GREEDY")
    m = _load_module("baseline_greedy", base)
    for o in REAL:
        assert m.equivalence_classes(o) == equivalence_classes(o)


# ================================================================ 5. 采集 ↔ 学习：对数概率一致、强制探索不选重复候选

def _actor_step(net, obs, modes, dd, rng, explore=None, temper=None):
    """照 actor._actor_loop 的出手：组批、采样、局外强制探索（explore_choice / explore_logmu 带 valid）。返回 (动作, logp, logp_mu, forced)。"""
    b = collate_ragged(Ragged.from_obs(obs, modes), attend=net.cfg.macro_attend, dedup=dd)
    with torch.no_grad():
        logits, _ = net(b.to("cpu"))
        dist = torch.distributions.Categorical(logits=logits)
        acts = dist.sample(); logp = dist.log_prob(acts)
    acts, logp = acts.numpy().copy(), logp.numpy().copy()
    logp_mu = logp.copy(); forced = np.zeros(len(obs), bool)
    lsm = torch.log_softmax(logits.float(), -1).numpy()
    for k, o in enumerate(obs):
        if not explore or modes[k] != MODE_RUN or not is_macro(o) or (spec := explore_spec(o, [], explore, temper)) is None:
            continue
        pi_k = np.exp(lsm[k, :o.num_actions].astype(np.float64))
        vk = dedup_valid(o, dd, True)
        if (ex := explore_choice(o, int(acts[k]), [], explore, rng, spec, pi_k, valid=vk)) is not None:
            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
        logp_mu[k] = explore_logmu(pi_k, int(acts[k]), spec, valid=vk)
    return acts, logp, logp_mu, forced, logits


@pytest.mark.integration
@pytest.mark.parametrize("explore,temper", [(None, None), ({"card_select": 1.0}, None), ({"card_select": 0.7}, {"card_select": [2.0, 0.1]})])
@pytest.mark.parametrize("net_kw", [{}, {"recycle": True, "obs_v29": True, "future_head": True}])
def test_actor_learner_logprob_consistency(explore, temper, net_kw):
    net = small_net(**net_kw)
    rng = np.random.default_rng(3)
    obs = [strikes_frame(4), select_frame(), strikes_frame(2, 3), select_frame(), strikes_frame(1, 1)] * 6
    modes = np.array([MODE_RUN] * len(obs))
    dd = "all"
    all_a, all_lp = [], []
    for _ in range(20):
        a, lp, lmu, forced, logits = _actor_step(net, obs, modes, dd, rng, explore, temper)
        for k, o in enumerate(obs):
            cls = equivalence_classes(o)
            assert cls[int(a[k])] == int(a[k]), "选到了重复候选"
        assert np.isfinite(lp).all() and np.isfinite(lmu).all()
        all_a.append(a); all_lp.append(lp)
    # 学习端：同一批帧拼起来按小批组批（顺序打乱），重算对数概率
    data = Ragged.concat([Ragged.from_obs(obs, modes)] * len(all_a))
    acts = np.concatenate(all_a); old = np.concatenate(all_lp)
    fixed, n_fix = rep_actions(data, acts, dedup_rows(data, dd))
    assert n_fix == 0 and np.array_equal(fixed, acts)
    from sts2rl.train import chosen_cand_rows
    perm = np.random.default_rng(0).permutation(len(acts))
    worst = 0.0
    for s in range(0, len(perm), 64):
        idx = perm[s:s + 64]
        b = collate_ragged(data.select(idx), attend=net.cfg.macro_attend, dedup=dd).to("cpu")
        with torch.no_grad():
            lg, _, _, ex = net.forward_all(b)
        a_t = torch.from_numpy(acts[idx])
        new = torch.distributions.Categorical(logits=lg.float(), validate_args=False).log_prob(a_t).numpy()
        assert np.isfinite(new).all()
        worst = max(worst, float(np.abs(new - old[idx]).max()))
        # 未来读数头：所选候选的行（去重时用行号表）与暴力查找相同
        rows = chosen_cand_rows(b["cand_step"], a_t, lg.shape[0], b["cand_slot"], b["width"])
        for j in range(len(idx)):
            hit = np.flatnonzero((b["cand_step"].numpy() == j) & (b["cand_slot"].numpy() == int(a_t[j])))
            assert int(rows[j]) == (int(hit[0]) if len(hit) else -1)
        if "fh" in ex:
            assert ex["fh"].shape[0] == b["cand_step"].shape[0]
    assert worst < 1e-5, worst


@pytest.mark.integration
def test_actor_learner_logprob_same_batch_exact():
    """同一批、同一顺序：采集端记的对数概率与学习端重算的逐位相同（max_abs_diff < 1e-6，没有 −inf / NaN）。"""
    net = small_net(recycle=True, obs_v29=True)
    obs = [strikes_frame(4), select_frame(), strikes_frame(2, 3)] * 4
    modes = np.array([MODE_RUN] * len(obs))
    a, lp, _, _, _ = _actor_step(net, obs, modes, "all", np.random.default_rng(1), {"card_select": 1.0})
    b = collate_ragged(Ragged.from_obs(obs, modes), dedup="all").to("cpu")
    with torch.no_grad():
        lg, _ = net(b)
    new = torch.distributions.Categorical(logits=lg.float(), validate_args=False).log_prob(torch.from_numpy(a)).numpy()
    assert np.isfinite(new).all() and float(np.abs(new - lp).max()) < 1e-6


@pytest.mark.integration
def test_ppo_ratio_finite_after_dedup_with_stale_actions():
    """学习端打开去重、动作却是重复候选（采集端设置不一致）：rep_actions 换成代表后 log_prob 有限。"""
    net = small_net()
    obs = [strikes_frame(4)] * 3
    r = Ragged.from_obs(obs, np.array([MODE_COMBAT] * 3))
    acts = np.array([1, 2, 3])
    b = collate_ragged(r, dedup="all").to("cpu")
    with torch.no_grad():
        lg, _ = net(b)
    raw = torch.distributions.Categorical(logits=lg, validate_args=False).log_prob(torch.from_numpy(acts))
    assert torch.isinf(raw).all()
    fixed, n = rep_actions(r, acts, dedup_rows(r, "all"))
    assert n == 3
    lp = torch.distributions.Categorical(logits=lg, validate_args=False).log_prob(torch.from_numpy(fixed))
    assert torch.isfinite(lp).all()


@pytest.mark.integration
def test_learner_minibatches_use_process_default():
    """train.minibatches 走本进程的默认模式（set_dedup），批次带 dedup 字段。"""
    from sts2rl.train import minibatches
    obs = [strikes_frame(4), select_frame()] * 8
    data = Ragged.from_obs(obs, np.array([MODE_RUN] * len(obs)))
    old = features.DEDUP
    try:
        features.set_dedup("all")
        for _, b in minibatches(data, np.arange(len(obs)), 5, torch.device("cpu"), per_step={"ppo_a": np.zeros(len(obs), np.int64)}):
            assert b["dedup"] == "all" and b["ppo_a"].shape[0] == b["decision"].shape[0]
        n_on = sum(int(b["cand_step"].shape[0]) for _, b in minibatches(data, np.arange(len(obs)), 16, torch.device("cpu")))
    finally:
        features.set_dedup(old)
    n_off = sum(int(b["cand_step"].shape[0]) for _, b in minibatches(data, np.arange(len(obs)), 16, torch.device("cpu")))
    assert n_off == sum(o.num_actions for o in obs) and n_on == 8 * (3 + 3)


@pytest.mark.integration
def test_infer_engine_reads_net_dedup():
    from sts2rl.infer import InferEngine
    net = small_net()
    r = Ragged.from_obs([strikes_frame(4)], np.array([MODE_COMBAT]))
    net.action_dedup = "all"
    lg, _ = InferEngine(net).run(r)
    assert np.isinf(lg[0, 1:4]).all() and np.isfinite(lg[0, [0, 4, 5]]).all()
    lg2, _ = InferEngine(net, dedup="off").run(r)
    assert np.isfinite(lg2[0, :6]).all()


@pytest.mark.integration
def test_sim_pimc_evaluator_dedup():
    import sim_pimc as X
    net = small_net()
    o = strikes_frame(4)
    ev = X.make_evaluator(None, net, "cpu", policy_mode=MODE_RUN, value_mode=MODE_RUN, dedup="all")
    p = ev.policy(o)
    assert p[1:4].max() == 0 and abs(p.sum() - 1) < 1e-6
    p0 = X.make_evaluator(None, net, "cpu", policy_mode=MODE_RUN, value_mode=MODE_RUN, dedup="off").policy(o)
    assert (p0 > 0).all()
    # 不回灌的网络里每个候选的打分与别的候选无关：去重只是去掉重复的三格，代表与防御+的概率比不变（打击一类不再多拿 ln 4）
    assert abs(p[0] / p[4] - p0[0] / p0[4]) < 1e-5 and abs(p0[:4].sum() / p0[4] - 4 * p[0] / p[4]) < 1e-4


@pytest.mark.integration
def test_config_flags_and_checkpoint_metadata():
    from sts2rl.config import TrainConfig
    from sts2rl.features import dedup_from_config, resolve_dedup
    cfg = TrainConfig()
    assert cfg.action_dedup is False and cfg.action_dedup_scope == "all"
    d = cfg.to_dict()
    assert d["action_dedup"] is False and d["action_dedup_scope"] == "all"
    assert dedup_from_config(d) == "off" and dedup_from_config({}) == "off"
    c2 = TrainConfig.from_args(["--action-dedup", "true", "--action-dedup-scope", "ooc"])
    assert c2.action_dedup is True and dedup_from_config(c2.to_dict()) == "ooc"
    c3 = TrainConfig.from_args(["--action-dedup", "False"])
    assert c3.action_dedup is False
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--action-dedup", "true", "--action-dedup-scope", "bogus"])

    class A:
        action_dedup = None; action_dedup_scope = None
    assert resolve_dedup(A(), {"action_dedup": True, "action_dedup_scope": "combat"}) == "combat"
    A.action_dedup = False
    assert resolve_dedup(A(), {"action_dedup": True}) == "off"
    A.action_dedup = True; A.action_dedup_scope = "ooc"
    assert resolve_dedup(A(), {}) == "ooc"


@pytest.mark.integration
def test_evaluator_worker_policy():
    from sts2rl import evaluator
    evaluator._W.clear()
    assert evaluator._worker_policy() is None
    evaluator._W.update(merge=True)
    assert evaluator._worker_policy() == {"merge": True}
    evaluator._W.update(dedup="ooc")
    assert evaluator._worker_policy() == {"merge": True, "dedup": "ooc"}
    evaluator._W.clear()


# ================================================================ 6. 命令行

@pytest.mark.integration
def test_run_search_help_shows_flags():
    out = subprocess.run([sys.executable, "-I", str(ROOT / "tools/future/run_search.py"), "--help"], capture_output=True, text=True, timeout=300,
                         cwd=str(ROOT))
    assert out.returncode == 0, out.stderr[-2000:]
    for flag in ("--action-dedup", "--no-action-dedup", "--action-dedup-scope"):
        assert flag in out.stdout
    a = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.argv=['x','--seeds','s','--ckpt','c','--out','o','--sims','0'];"
                        f"sys.path[:0]=[{str(ROOT / 'tools/future')!r},{str(ROOT / 'tools')!r},{str(ROOT / 'python')!r}];"
                        "import run_search as R; a=R.parse(); print(a.action_dedup, a.action_dedup_scope, a.no_search)"],
                       capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert a.returncode == 0, a.stderr[-2000:]
    assert a.stdout.split()[-3:] == ["None", "None", "True"]


@pytest.mark.integration
def test_ability_test_and_evaluate_help():
    out = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'python')!r}); sys.argv=['x','--help'];"
                          "from sts2rl.evaluate import main; main()"], capture_output=True, text=True, timeout=300)
    assert "--action-dedup" in out.stdout and "--no-action-dedup" in out.stdout, out.stderr[-2000:]
    out = subprocess.run([sys.executable, "-I", str(ROOT / "tools/ability_test.py"), "--help"], capture_output=True, text=True, timeout=300, cwd=str(ROOT))
    assert out.returncode == 0 and "--action-dedup-scope" in out.stdout, out.stderr[-2000:]


# ---------------------------------------------------------------- 学习端跳过可信轨迹的 rep_actions（train.dedup_fix_actions）

def _dedup_trajs(specs):
    """specs：[(帧列表, 动作列表, dedup_mode 或 "MISSING"), …] → (trajs, 整批 Ragged, 拼接的动作)，同 collect_and_prep 的拼法。"""
    trajs = []
    for frames, acts, dm in specs:
        t = {"len": len(frames), "ragged": Ragged.from_obs(frames, np.full(len(frames), MODE_RUN)), "actions": np.array(acts, np.int64)}
        if dm != "MISSING":
            t["dedup_mode"] = dm
        trajs.append(t)
    return trajs, Ragged.concat([t["ragged"] for t in trajs]), np.concatenate([t["actions"] for t in trajs])


@pytest.mark.integration
@pytest.mark.parametrize("dd", ["all", "ooc", "combat"])
def test_dedup_fix_trusted_skips_rep_actions_bitwise(dd, monkeypatch):
    """全部轨迹标了 dedup_mode == dd 且动作都是代表（采集端同一设置的保证）：不调 rep_actions，结果与调 rep_actions 逐位相同。"""
    from sts2rl import train as T
    frames = [strikes_frame(4), select_frame(), strikes_frame(3, 5)]
    # 每帧的代表动作：按采集端的单帧去重（features.dedup_valid）取代表候选里的一个
    acts = []
    for o in frames:
        v = dedup_valid(o, dd, is_macro(o))
        reps = np.flatnonzero(v) if v is not None else np.arange(o.num_actions)
        acts.append(int(reps[-1]))
    trajs, data, actions = _dedup_trajs([(frames, acts, dd), (frames[::-1], acts[::-1], dd)])
    ref, n_ref = rep_actions(data, actions, dedup_rows(data, dd))
    assert n_ref == 0
    calls = []
    monkeypatch.setattr("sts2rl.prep.rep_actions", lambda *a, **k: calls.append(1) or rep_actions(*a, **k))
    got, n = T.dedup_fix_actions(trajs, data, actions, dd)
    assert calls == [] and n == 0
    assert got.dtype == ref.dtype == np.int64 and np.array_equal(got, ref)


@pytest.mark.integration
@pytest.mark.parametrize("bad", ["MISSING", None, "off", "ooc"])
def test_dedup_fix_untrusted_still_fixes(bad, monkeypatch):
    """没有标注（旧采集端）、标了 None（跨段不一致）或模式不同的轨迹：照旧跑 rep_actions，把重复候选换成代表。"""
    from sts2rl import train as T
    calls = []
    monkeypatch.setattr("sts2rl.prep.rep_actions", lambda *a, **k: calls.append(1) or rep_actions(*a, **k))
    trajs, data, actions = _dedup_trajs([([strikes_frame(4), select_frame()], [3, 5], bad)])
    got, n = T.dedup_fix_actions(trajs, data, actions, "all")
    assert calls == [1] and n == 2 and got.tolist() == [0, 4]


@pytest.mark.integration
def test_dedup_fix_mixed_only_untrusted_rows():
    """可信与不可信的轨迹混在一批：只在不可信轨迹的步上算，与整批 rep_actions 逐位相同（等价类逐步独立）；
    可信轨迹的步不检查（采集端违反约定时不改，n_fix 只数不可信的步）。"""
    from sts2rl import train as T
    f = [strikes_frame(4), select_frame(), strikes_frame(3, 5)]
    trajs, data, actions = _dedup_trajs([(f, [0, 4, 0], "all"), (f, [3, 5, 2], "MISSING"), (f[:2], [1, 0], "ooc"), (f, [4, 0, 3], "all")])
    ref, n_ref = rep_actions(data, actions, dedup_rows(data, "all"))
    got, n = T.dedup_fix_actions(trajs, data, actions, "all")
    assert np.array_equal(got, ref) and n == n_ref == 4
    # 可信轨迹违反约定（动作 3 是重复候选）：不改
    trajs, data, actions = _dedup_trajs([([strikes_frame(4)], [3], "all"), ([strikes_frame(4)], [3], "MISSING")])
    got, n = T.dedup_fix_actions(trajs, data, actions, "all")
    assert got.tolist() == [3, 0] and n == 1


@pytest.mark.integration
@pytest.mark.parametrize("dd", ["off", "all", "combat"])
def test_actor_steps_tag_dedup_mode(dd, monkeypatch):
    """采集端送出的每条轨迹（中途分段 send_segment、最后一段 _finish 都经 actor._steps）带 dedup_mode = 本进程的 dd；
    采集进程开头按配置设 _DEDUP_MODE。"""
    import inspect
    import queue as _q
    from sts2rl import actor as A
    assert A._DEDUP_MODE == ["off"]
    assert "_DEDUP_MODE[0] = dd" in inspect.getsource(A._actor_loop)
    monkeypatch.setattr(A, "_DEDUP_MODE", [dd])
    t = A.Trajectory(MODE_COMBAT, 3, {})
    for o in (strikes_frame(4), strikes_frame(3, 5)):
        t.obs.append(o); t.actions.append(0); t.logp.append(-0.5); t.logp_mu.append(-0.5); t.values.append(0.0); t.rewards.append(0.0)
        t.vers.append(3); t.nv.append(float("nan")); t.forced.append(False); t.anc.append(False); t.det.append(False); t.sig.append(0)
        t.phi.append(float("nan"))
    assert A._steps(t, 0.0)["dedup_mode"] == dd     # 最后一段（_finish）同样经 _steps
    q = _q.Queue()
    A.send_segment(t, 0.0, q, 0)
    kind, rank, item = q.get_nowait()
    assert item["segment"] and item["len"] == 2 and item["dedup_mode"] == dd
    assert "**_steps(t, 0.0, final, cfg.model)" in inspect.getsource(A._finish)
