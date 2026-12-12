"""action_dedup 공용 테스트 도구."""
from __future__ import annotations

import importlib.util
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_PRIV, ActionKind, DecisionKind, Obs, TokenKind, Zone  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402

MODE_COMBAT, MODE_RUN = 0, 1
STRIKE, DEFEND, BASH = 101, 102, 103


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


def _modes_for(frames):
    return np.array([MODE_RUN] * len(frames))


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
