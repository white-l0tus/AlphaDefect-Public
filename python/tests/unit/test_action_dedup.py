"""动作去重（Action Deduplication，TrainConfig.action_dedup）的测试。

  python -m pytest -q python/tests/unit/test_action_dedup.py

合成帧（不需要引擎）覆盖全部断言；另有可选的真实帧 / 真实检查点测试：
  STS2_DEDUP_FRAMES=a.pkl,b.pkl   pickle 的 list[Obs]（引擎真实帧，各种决策类型）
  STS2_DEDUP_CKPT=ckpt.pt         训练检查点（逐位一致、重复候选打分相同的核对用）
  STS2_BASELINE_FEATURES=features.py   改动之前的 features.py（与它逐位对照默认关的组批）
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.frames import (
    END,
    MODE_COMBAT,
    MODE_RUN,
    STRIKE,
    card,
    logits_of,
    make_obs,
    play,
    select_frame,
    small_net,
    strikes_frame,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from sts2env.protocol import CAND_FEATS, TOK_FEATS, ActionKind, TokenKind, Zone  # noqa: E402
from sts2rl.actor import explore_choice, explore_logmu, is_macro  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, dedup_mode, dedup_rows, dedup_valid  # noqa: E402
from sts2rl.greedy import equivalence_classes, equivalence_classes_ragged, merged_argmax, rep_actions  # noqa: E402
ENCH, AFFL, DISABLED = 201, 202, 203


# ================================================================ 2. 一个动作一个对数几率

@pytest.mark.unit
@pytest.mark.parametrize("net_kw", [{}, {"recycle": True, "obs_v29": True}, {"macro_attend": True}, {"future_head": True}])
def test_single_logit_and_zero_prob(net_kw):
    net = small_net(**net_kw)
    o = strikes_frame(4)
    lg, _, b = logits_of(net, [o], dedup="all")
    assert b.cand_slot.tolist() == [0, 4, 5] and len(b.cand_step) == 3          # 6 个候选 → 3 个代表
    assert b.width == 6 and b.has_cand.tolist() == [True]
    assert torch.isinf(lg[0, 1:4]).all() and (lg[0, 1:4] < 0).all()
    assert torch.isfinite(lg[0, [0, 4, 5]]).all()
    p = torch.softmax(lg, -1)[0]
    assert abs(float(p.sum()) - 1.0) < 1e-6 and float(p[1:4].abs().max()) == 0.0
    # 关时 6 个都有限，四张打击的对数几率相同（网络本来就分不出它们）
    l_off, _, _ = logits_of(net, [o])
    assert torch.isfinite(l_off[0, :6]).all()
    assert float((l_off[0, :4] - l_off[0, 0]).abs().max()) < 1e-5


@pytest.mark.unit
@pytest.mark.parametrize("net_kw", [{}, {"recycle": True, "obs_v29": True}])
def test_no_ln_k_bias(net_kw):
    """手牌记录固定（四张打击），只改引用打击的候选个数 k：去重时 打击 : 防御+ 的概率比与 k 无关；不去重时打击一类的合计概率按 k 倍涨。"""
    net = small_net(**net_kw)
    ratio_on, ratio_off = {}, {}
    for k in (1, 2, 4):
        o = strikes_frame(k, 4)
        for dd, store in (("all", ratio_on), ("off", ratio_off)):
            lg, _, _ = logits_of(net, [o], dedup=dd)
            p = torch.softmax(lg.double(), -1)[0]
            store[k] = float(p[:k].sum() / p[k])
    assert max(abs(ratio_on[k] / ratio_on[1] - 1) for k in (2, 4)) < 1e-5
    if not net_kw.get("recycle"):       # 回灌（rcy）把第一遍的概率喂回第二遍，比例不严格是 k；不回灌时严格按 k 倍
        for k in (2, 4):
            assert abs(ratio_off[k] / ratio_off[1] - k) < 1e-3 * k
    assert ratio_off[4] / ratio_off[1] > 2.0


@pytest.mark.unit
def test_has_cand_and_width_mixed_batch():
    net = small_net()
    obs = [strikes_frame(), select_frame(), strikes_frame(1, 1)]
    lg, _, b = logits_of(net, obs, modes=[MODE_COMBAT, MODE_RUN, MODE_COMBAT], dedup="all")
    assert b.has_cand.all() and b.width == 6
    for i, o in enumerate(obs):
        cls = np.asarray(equivalence_classes(o))
        fin = torch.isfinite(lg[i, :o.num_actions]).numpy()
        assert np.array_equal(fin, cls == np.arange(o.num_actions))
        assert torch.isinf(lg[i, o.num_actions:]).all()
        assert abs(float(torch.softmax(lg[i], -1).sum()) - 1) < 1e-6


# ================================================================ 3. 绝不误合并

def _two_strikes_differ(mod):
    """两张打击，第二张按 mod 改一处；返回 (帧, 两张是否被并成一类)。"""
    c1, c2 = card(STRIKE), card(STRIKE)
    cands = [play(0), play(1), END]
    c2, cands = mod(c2, cands)
    o = make_obs([c1, c2], cands, n_enemies=2)
    cls = equivalence_classes(o)
    r = Ragged.from_obs([o], np.array([MODE_COMBAT]))
    vec = equivalence_classes_ragged(r)
    assert list(vec) == cls
    return cls[1] == 0


def _feat(col, v):
    def m(c, cands):
        ti, tf = c["tok"]; tf = tf.copy(); tf[col] = v
        return {"tok": (ti, tf), "kids": c["kids"]}, cands
    return m


@pytest.mark.unit
def test_identical_cards_merge():
    assert _two_strikes_differ(lambda c, cands: (c, cands))


@pytest.mark.unit
@pytest.mark.parametrize("name,mod", [
    ("upgraded", _feat(3, 1.0)),
    ("cost", _feat(0, 0.0)),
    ("damage", _feat(5, 9.0)),
    ("playable", _feat(4, 0.0)),
    ("enchantment_amount", _feat(13, 2.0)),
    ("enchantment_id", lambda c, cands: (card(STRIKE, attach=ENCH), cands)),
    ("affliction", lambda c, cands: (card(STRIKE, kids=[(TokenKind.POWER, AFFL, {0: 1.0})]), cands)),
    ("enchantment_disabled", lambda c, cands: (card(STRIKE, attach=ENCH, kids=[(TokenKind.POWER, DISABLED, {3: 1.0})]), cands)),
    ("kid_amount", lambda c, cands: (card(STRIKE, kids=[(TokenKind.POWER, AFFL, {0: 2.0})]), cands)),
    ("cost_next_turn", _feat(10, 1.0)),
    ("cost_after_play", _feat(11, 1.0)),
    ("replay", _feat(12, 1.0)),
    ("copy_flag", _feat(14, 1.0)),
    ("zone", lambda c, cands: (card(STRIKE, zone=Zone.DRAW_TOP1), cands)),
    ("vocab_id", lambda c, cands: (card(STRIKE + 50), cands)),
    ("target_obj_B", lambda c, cands: (c, [play(0, b=("enemy", 0)), play(1, b=("enemy", 1)), END])),
    ("cand_feat", lambda c, cands: (c, [play(0), play(1, cf={3: 1.0}), END])),
    ("cand_key", lambda c, cands: (c, [play(0), play(1, key=STRIKE + 1), END])),
])
def test_strict_non_merging(name, mod):
    assert not _two_strikes_differ(mod), name


@pytest.mark.unit
@pytest.mark.parametrize("col", range(TOK_FEATS))
def test_every_token_feature_column_distinguishes(col):
    assert not _two_strikes_differ(_feat(col, 123.0))


@pytest.mark.unit
@pytest.mark.parametrize("col", range(CAND_FEATS))
def test_every_cand_feature_column_distinguishes(col):
    assert not _two_strikes_differ(lambda c, cands: (c, [play(0), play(1, cf={col: 0.5}), END]))


@pytest.mark.unit
def test_same_target_merges_but_attached_order_irrelevant():
    # 同一个目标：并成一类；附加记录按内容比较、与先后无关
    assert _two_strikes_differ(lambda c, cands: (c, [play(0, b=("enemy", 0)), play(1, b=("enemy", 0)), END]))
    k = [(TokenKind.POWER, AFFL, {0: 1.0}), (TokenKind.POWER, DISABLED, {3: 1.0})]
    c1, c2 = card(STRIKE, kids=k), card(STRIKE, kids=k[::-1])
    o = make_obs([c1, c2], [play(0), play(1), END])
    assert equivalence_classes(o)[1] == 0
    assert list(equivalence_classes_ragged(Ragged.from_obs([o], np.array([0])))) == equivalence_classes(o)


@pytest.mark.unit
def test_non_card_actions_not_merged():
    # 两个结束回合以外的非牌动作：键不同就不并；无对象的完全相同候选才并
    o = make_obs([card(STRIKE)], [(ActionKind.USE_POTION, None, ("enemy", 0), 11, None), (ActionKind.USE_POTION, None, ("enemy", 0), 12, None), END])
    assert equivalence_classes(o) == [0, 1, 2]


@pytest.mark.unit
def test_vectorized_matches_reference_random():
    """随机合成批：向量化的等价类与逐帧的定义逐个候选相同。"""
    rng = np.random.default_rng(7)
    obs = []
    for _ in range(300):
        n = int(rng.integers(1, 7))
        cards = []
        for _ in range(n):
            kids = [(TokenKind.POWER, int(rng.integers(200, 203)), {0: float(rng.integers(0, 2))}) for _ in range(int(rng.integers(0, 3)))]
            cards.append(card(int(rng.integers(101, 103)), attach=int(rng.integers(0, 2)) * ENCH, kids=kids, f3=float(rng.integers(0, 2))))
        cands = [play(int(rng.integers(n)), b=("enemy", int(rng.integers(2))) if rng.random() < 0.3 else None) for _ in range(int(rng.integers(1, 8)))] + [END]
        obs.append(make_obs(cards, cands, n_enemies=2))
    r = Ragged.from_obs(obs, np.zeros(len(obs), np.int64))
    vec = equivalence_classes_ragged(r)
    ref = np.concatenate([np.asarray(equivalence_classes(o)) + r.cand_off[i] for i, o in enumerate(obs)])
    assert np.array_equal(vec, ref)
    assert (vec != np.arange(len(vec))).sum() > 50      # 确实有不少重复


# ================================================================ 4. 范围

@pytest.mark.unit
def test_scope_filtering():
    combat = strikes_frame()            # 战斗中
    sel = select_frame()                # 战斗外选牌（局外）
    obs = [combat, sel, combat, sel]
    modes = np.array([MODE_RUN, MODE_RUN, MODE_COMBAT, MODE_COMBAT])     # 战斗课程（模式 0）里的帧都不算局外
    r = Ragged.from_obs(obs, modes)
    assert is_macro(sel) and not is_macro(combat)
    expect = {"off": [False] * 4, "all": [True] * 4, "ooc": [False, True, False, False], "combat": [True, False, True, True]}
    for mode, want in expect.items():
        b = collate_ragged(r, dedup=mode)
        got = []
        for i, o in enumerate(obs):
            n_kept = int((b.cand_step == i).sum())
            got.append(n_kept < o.num_actions)
        assert got == want, mode
        rows = dedup_rows(r, mode)
        assert (rows is None) == (mode == "off")
        if rows is not None:
            assert rows.tolist() == want
    # 单帧助手与组批一致
    for o, mac in ((combat, False), (sel, True)):
        for mode in ("off", "all", "ooc", "combat"):
            v = dedup_valid(o, mode, mac)
            on = mode == "all" or (mode == "ooc" and mac) or (mode == "combat" and not mac)
            assert (v is not None) == on, (mode, mac)
    assert dedup_mode(False, "ooc") == "off" and dedup_mode(True, None) == "all" and dedup_mode(True, "combat") == "combat"
    with pytest.raises(ValueError):
        dedup_mode(True, "bogus")


@pytest.mark.unit
def test_explore_mu_is_distribution_over_reps():
    """行为分布 μ：去重时只在代表候选上有质量、总和为 1；重复候选的 μ 为 0（对数取 1e-12 的下限）。古神式 rel 与 valid 同时给也成立。"""
    o = select_frame()
    valid = dedup_valid(o, "all", True)
    assert valid.tolist() == [True, False, False, True, True, False]
    rng = np.random.default_rng(0)
    pi = np.zeros(6); pi[valid] = rng.dirichlet(np.ones(valid.sum()))
    for spec in (("card_select", 0.3, None, None), ("card_select", 0.5, None, (2.0, 0.1)),
                 ("ancient", 0.4, np.array([True, True, False, True, False, True]), None),
                 ("ancient", 0.4, np.array([True, True, False, True, False, True]), (1.5, 0.2))):
        mu = np.array([np.exp(explore_logmu(pi, b, spec, valid=valid)) for b in range(6)])
        assert abs(mu[valid].sum() - 1) < 1e-9, spec
        assert (mu[~valid] <= 1e-11).all(), spec
        # 改选本身：抽很多次，从不选重复候选
        for _ in range(200):
            a = int(rng.choice(6, p=pi))
            ex = explore_choice(o, a, [], {}, rng, spec, pi, valid=valid)
            if ex is not None:
                assert valid[ex[1]]
    # valid 为 None 时与原来的公式完全相同
    pi_all = rng.dirichlet(np.ones(6))
    spec = ("card_select", 0.3, None, None)
    old = [(1 - 0.3) * pi_all[b] + 0.3 * (1 - pi_all[b]) / 5 for b in range(6)]
    assert np.allclose([np.exp(explore_logmu(pi_all, b, spec)) for b in range(6)], old, rtol=0, atol=1e-15)


@pytest.mark.unit
def test_rep_actions_and_chosen_rows():
    obs = [strikes_frame(4), select_frame()]
    r = Ragged.from_obs(obs, np.array([MODE_RUN, MODE_RUN]))
    a, n = rep_actions(r, np.array([3, 5]), dedup_rows(r, "all"))
    assert a.tolist() == [0, 4] and n == 2
    a, n = rep_actions(r, np.array([3, 5]), dedup_rows(r, "ooc"))     # 战斗帧不去重：3 不动
    assert a.tolist() == [3, 4] and n == 1
    from sts2rl.train import chosen_cand_rows
    b = collate_ragged(r, dedup="off").to("cpu")
    at = torch.tensor([3, 5])
    assert torch.equal(chosen_cand_rows(b["cand_step"], at, 2), chosen_cand_rows(b["cand_step"], at, 2, b["cand_slot"], b["width"]))


@pytest.mark.unit
def test_search_kl_targets_folded():
    from sts2rl.search_kl import fold_targets, kl_loss
    obs = [strikes_frame(4), select_frame()]
    r = Ragged.from_obs(obs, np.array([MODE_RUN, MODE_RUN]))
    tgt = np.zeros((2, 6), np.float32); tgt[0, :6] = [0.1, 0.2, 0.1, 0.1, 0.3, 0.2]; tgt[1] = [0.1, 0.1, 0.2, 0.2, 0.3, 0.1]
    f = fold_targets(r, tgt, "all")
    assert np.allclose(f[0], [0.5, 0, 0, 0, 0.3, 0.2]) and np.allclose(f[1], [0.4, 0, 0, 0.2, 0.4, 0])
    net = small_net()
    with torch.no_grad():
        lg, _ = net(collate_ragged(r, dedup="all").to("cpu"))
    l_bad, _ = kl_loss(lg, torch.from_numpy(tgt))
    l_ok, _ = kl_loss(lg, torch.from_numpy(f))
    assert not torch.isfinite(l_bad) and torch.isfinite(l_ok)


@pytest.mark.unit
def test_merged_argmax_noop_when_dedup_on():
    net = small_net()
    for o in (strikes_frame(4), select_frame()):
        lg, _, _ = logits_of(net, [o], [MODE_RUN], dedup="all")
        p = torch.softmax(lg, -1)[0].numpy()
        assert merged_argmax(o, p) == int(np.argmax(p[:o.num_actions]))
