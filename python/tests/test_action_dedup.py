"""动作去重（Action Deduplication，TrainConfig.action_dedup）的测试。

  python -m pytest -q python/tests/test_action_dedup.py

合成帧（不需要引擎）覆盖全部断言；另有可选的真实帧 / 真实检查点测试：
  STS2_DEDUP_FRAMES=a.pkl,b.pkl   pickle 的 list[Obs]（引擎真实帧，各种决策类型）
  STS2_DEDUP_CKPT=ckpt.pt         训练检查点（逐位一致、重复候选打分相同的核对用）
  STS2_BASELINE_FEATURES=features.py   改动之前的 features.py（与它逐位对照默认关的组批）
"""
from __future__ import annotations

import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV, ActionKind, DecisionKind, Obs, TokenKind, Zone  # noqa: E402
from sts2rl import features  # noqa: E402
from sts2rl.actor import explore_choice, explore_logmu, explore_spec, is_macro  # noqa: E402
from sts2rl.features import Ragged, collate_ragged, dedup_classes, dedup_mode, dedup_rows, dedup_valid  # noqa: E402
from sts2rl.greedy import equivalence_classes, equivalence_classes_ragged, merged_argmax, rep_actions  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402

MODE_COMBAT, MODE_RUN = 0, 1
STRIKE, DEFEND, BASH = 101, 102, 103
ENCH, AFFL, DISABLED = 201, 202, 203


# ---------------------------------------------------------------- 合成帧

def _tok(kind, vid, zone, owner=-1, attach=0, **feats):
    ti = np.array([kind, vid, zone, owner, attach], np.int32)
    tf = np.zeros(TOK_FEATS, np.float32)
    for k, v in feats.items():
        tf[int(k[1:])] = v
    return ti, tf


def card(vid=STRIKE, zone=Zone.HAND, attach=0, kids=(), **feats):
    """手牌（或别的区域的牌）：feats 用 f<列>=值；kids 为挂在牌上的附加记录 [(类型, ID, {列: 值}), ...]。"""
    base = {"f0": 1.0, "f4": 1.0, "f5": 6.0}
    base.update(feats)
    return {"tok": _tok(TokenKind.CARD, vid, zone, -1, attach, **base), "kids": list(kids)}


def make_obs(cards, cands, decision=DecisionKind.COMBAT, in_combat=True, n_enemies=1):
    """cands：[(动作类型, A, B, 键, {列: 值}), ...]；A 为 ("card", i) / ("enemy", i) / None，B 同。"""
    toks = [_tok(TokenKind.GLOBAL, 0, Zone.NONE, f0=0.0, f9=1.0),
            _tok(TokenKind.CREATURE, 7, Zone.ALLY, f0=70.0, f5=1.0)]
    enemy_idx = []
    for e in range(n_enemies):
        enemy_idx.append(len(toks)); toks.append(_tok(TokenKind.CREATURE, 300 + e % 2, Zone.ENEMY, f0=40.0, f3=1.0))
    card_idx = []
    for c in cards:
        card_idx.append(len(toks)); toks.append(c["tok"])
    for c, j in zip(cards, card_idx):
        for kind, vid, kf in c["kids"]:
            toks.append(_tok(kind, vid, Zone.NONE, j, 0, **{f"f{k}": v for k, v in kf.items()}))
    ti = np.stack([t[0] for t in toks]); tf = np.stack([t[1] for t in toks])

    def ref(x):
        if x is None:
            return -1
        return card_idx[x[1]] if x[0] == "card" else enemy_idx[x[1]]
    ci = np.zeros((len(cands), CAND_INTS), np.int32); cf = np.zeros((len(cands), CAND_FEATS), np.float32)
    for k, (act, a, b, key, cfe) in enumerate(cands):
        ci[k] = [act, ref(a), ref(b), key, 0]
        for col, v in (cfe or {}).items():
            cf[k, col] = v
    h = np.zeros(HEADER_INTS, np.int32)
    h[0] = 29; h[1] = int(decision); h[2] = len(ti); h[3] = len(ci); h[7] = 3; h[8] = 70; h[9] = 80; h[10] = 99; h[11] = int(in_combat)
    return Obs(h, ti, tf, np.zeros((len(ti), TOK_PRIV), np.float32), ci, cf)


def play(i, key=STRIKE, b=None, cf=None):
    return (ActionKind.PLAY_CARD, ("card", i), b, key, cf)


END = (ActionKind.END_TURN, None, None, 0, None)


def strikes_frame(k=4, n_tok_strikes=4):
    """手里 n_tok_strikes 张一样的打击、一张升级的防御；候选：打击 ×k（引用前 k 张）、防御+、结束回合。"""
    cards = [card(STRIKE) for _ in range(n_tok_strikes)] + [card(DEFEND, f3=1.0, f6=8.0, f5=0.0)]
    cands = [play(i) for i in range(k)] + [play(n_tok_strikes, DEFEND), END]
    return make_obs(cards, cands)


def select_frame():
    """战斗外选牌（局外决策）：牌组里三张一样的打击、一张防御、两张一样的猛击；候选是选这些牌。"""
    cards = [card(STRIKE, Zone.DECK)] * 3 + [card(DEFEND, Zone.DECK)] + [card(BASH, Zone.DECK)] * 2
    cands = [(ActionKind.SELECT_CARD, ("card", i), None, 0, None) for i in range(6)]
    return make_obs(cards, cands, decision=DecisionKind.CARD_SELECT, in_combat=False, n_enemies=0)


def small_net(**kw) -> PolicyValueNet:
    torch.manual_seed(0)
    cfg = ModelConfig(d=32, layers=1, heads=2, **kw)
    net = PolicyValueNet(cfg).eval()
    with torch.no_grad():       # 清零初始化的头（rcy_、cand_v29 等）也给随机值，覆盖到这些通路
        for p in net.parameters():
            if p.dim() >= 2 and float(p.abs().sum()) == 0:
                p.normal_(0, 0.05)
    return net


def logits_of(net, obs, modes=None, dedup="off"):
    modes = np.full(len(obs), MODE_COMBAT) if modes is None else np.asarray(modes)
    b = collate_ragged(Ragged.from_obs(obs, modes), attend=net.cfg.macro_attend, dedup=dedup)
    with torch.no_grad():
        lg, v = net(b.to("cpu"))
    return lg.float(), v.float(), b


# ---------------------------------------------------------------- 可选的真实帧与检查点

def _real_frames():
    out = []
    for p in filter(None, os.environ.get("STS2_DEDUP_FRAMES", "").split(",")):
        out.extend(pickle.load(open(p, "rb")))
    return out


REAL = _real_frames()
CKPT = os.environ.get("STS2_DEDUP_CKPT", "")
needs_real = pytest.mark.skipif(not REAL, reason="没给 STS2_DEDUP_FRAMES")
needs_ckpt = pytest.mark.skipif(not (REAL and CKPT and Path(CKPT).exists()), reason="没给 STS2_DEDUP_FRAMES / STS2_DEDUP_CKPT")


def _ckpt_net():
    b = torch.load(CKPT, map_location="cpu", weights_only=False)
    from sts2rl.model import load_state
    net = PolicyValueNet(ModelConfig(**b["config"]["model"])).eval()
    load_state(net, b["state"], b.get("content_names"))
    return net


def _modes_for(frames):
    return np.array([MODE_RUN] * len(frames))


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


def _load_module(name: str, path: str):
    """按文件载入改动前的模块（对照用）；先放进 sys.modules，dataclass 才找得到所在模块。"""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _baseline_features():
    p = os.environ.get("STS2_BASELINE_FEATURES", "")
    if not p or not Path(p).exists():
        return None
    return _load_module("baseline_features", p)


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


@pytest.mark.e2e
@needs_ckpt
def test_default_off_bitwise_real_ckpt_forward():
    net = _ckpt_net()
    obs = REAL[:300]
    r = Ragged.from_obs(obs, _modes_for(obs))
    b0 = collate_ragged(r, attend=net.cfg.macro_attend)
    b1 = collate_ragged(r, attend=net.cfg.macro_attend, dedup="off")
    with torch.no_grad():
        l0, v0 = net(b0.to("cpu")); l1, v1 = net(b1.to("cpu"))
    assert torch.equal(l0, l1) and torch.equal(v0, v1)
    base = _baseline_features()
    if base is not None:
        with torch.no_grad():
            lb, vb = net(base.collate_ragged(base.Ragged.from_obs(obs, _modes_for(obs)), attend=net.cfg.macro_attend).to("cpu"))
        assert torch.equal(lb, l0) and torch.equal(vb, v0)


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


@pytest.mark.integration
@needs_real
def test_vectorized_matches_reference_real_frames():
    r = Ragged.from_obs(REAL, _modes_for(REAL))
    vec = equivalence_classes_ragged(r)
    ref = np.concatenate([np.asarray(equivalence_classes(o)) + r.cand_off[i] for i, o in enumerate(REAL)])
    assert np.array_equal(vec, ref)


@pytest.mark.e2e
@needs_ckpt
def test_merged_pairs_score_identically_real_ckpt():
    """真实帧、真实网络（不去重）：被并成一类的候选打分相同（等价键没有漏掉网络看得见的东西）；去重后代表的对数几率不变或只因 softmax 归一变动。"""
    net = _ckpt_net()
    obs = REAL[:600]
    lg, _, _ = logits_of(net, obs, _modes_for(obs))
    worst = 0.0
    for i, o in enumerate(obs):
        cls = np.asarray(equivalence_classes(o))
        for c in np.flatnonzero(cls != np.arange(len(cls))):
            worst = max(worst, abs(float(lg[i, c] - lg[i, cls[c]])))
    assert worst < 1e-4, worst
    lg_on, _, _ = logits_of(net, obs, _modes_for(obs), dedup="all")
    for i, o in enumerate(obs):
        n = o.num_actions
        assert torch.isfinite(lg_on[i, :n]).sum() >= 1 and not torch.isnan(lg_on[i]).any()
        assert abs(float(torch.softmax(lg_on[i], -1).sum()) - 1) < 1e-5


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
    assert "**_steps(t, 0.0, final)" in inspect.getsource(A._finish)
