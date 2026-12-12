"""sts2eval_policy 공용 테스트 도구."""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_PRIV, ActionKind, DecisionKind, Obs, TokenKind, Zone  # noqa: E402
from sts2eval import (EpisodeKind)
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet, load_state, zero_new_vocab  # noqa: E402

FMT = 29            # format_for("IRONCLAD")
VOCAB = Catalog().vocab_size
STRIKE, DEFEND = 101, 102
KR, KC = EpisodeKind.RUN, EpisodeKind.COMBAT


# ---------------------------------------------------------------- 합성 프레임

def _tok(kind, vid, zone, owner=-1, **feats):
    tf = np.zeros(TOK_FEATS, np.float32)
    for k, v in feats.items():
        tf[int(k[1:])] = v
    return np.array([kind, vid, zone, owner, 0], np.int32), tf


def make_obs(extra_toks, cands, decision, in_combat, fmt=FMT):
    """extra_toks: [(종류, ID, 구역, {열: 값})]; cands: [(동작, A 기록 번호 또는 -1, 키)] — 기록 번호는 앞의 전역·아군 2개 뒤부터."""
    toks = [_tok(TokenKind.GLOBAL, 0, Zone.NONE, f9=1.0), _tok(TokenKind.CREATURE, 7, Zone.ALLY, f0=70.0, f5=1.0)]
    toks += [_tok(k, v, z, **{f"f{c}": x for c, x in (f or {}).items()}) for k, v, z, f in extra_toks]
    ti, tf = np.stack([t[0] for t in toks]), np.stack([t[1] for t in toks])
    ci = np.zeros((len(cands), CAND_INTS), np.int32)
    cf = np.zeros((len(cands), CAND_FEATS), np.float32)
    for j, (act, a, key) in enumerate(cands):
        ci[j] = [act, a + 2 if a >= 0 else -1, -1, key, 0]
        cf[j, 0] = 0.1 * j
    h = np.zeros(HEADER_INTS, np.int32)
    h[0] = fmt; h[1] = int(decision); h[2] = len(ti); h[3] = len(ci); h[7] = 3; h[8] = 70; h[9] = 80; h[10] = 99; h[11] = int(in_combat)
    return Obs(h, ti, tf, np.zeros((len(ti), TOK_PRIV), np.float32), ci, cf)


def combat_frame(n_strikes=3, fmt=FMT):
    toks = [(TokenKind.CREATURE, 300, Zone.ENEMY, {0: 40.0, 3: 1.0})]
    toks += [(TokenKind.CARD, STRIKE, Zone.HAND, {0: 1.0, 4: 1.0, 5: 6.0})] * n_strikes
    toks += [(TokenKind.CARD, DEFEND, Zone.HAND, {0: 1.0, 3: 1.0, 6: 8.0})]
    cands = [(ActionKind.PLAY_CARD, 1 + i, STRIKE) for i in range(n_strikes)] + [(ActionKind.PLAY_CARD, 1 + n_strikes, DEFEND), (ActionKind.END_TURN, -1, 0)]
    return make_obs(toks, cands, DecisionKind.COMBAT, True, fmt)


def select_frame():
    toks = [(TokenKind.CARD, STRIKE, Zone.DECK, {0: 1.0})] * 2 + [(TokenKind.CARD, DEFEND, Zone.DECK, {0: 1.0})]
    return make_obs(toks, [(ActionKind.SELECT_CARD, i, 0) for i in range(3)], DecisionKind.CARD_SELECT, False)


def map_frame(route_summary=True):
    toks = [(TokenKind.MAP_NODE, 0, Zone.NONE, {0: float(i), 1: 1.0}) for i in range(3)]
    if route_summary:
        toks += [(TokenKind.ROUTE_SUMMARY, 0, Zone.NONE, {0: 0.5 * i}) for i in range(2)]
    return make_obs(toks, [(ActionKind.MAP_MOVE, i, 0) for i in range(2)], DecisionKind.MAP, False)


def room_frame(decision):
    """런 전용 결정(상점·휴식·보물)의 최소 프레임."""
    return make_obs([(TokenKind.OPTION, 0, Zone.NONE, {0: 1.0})] * 2, [(ActionKind.LEAVE, -1, 0), (ActionKind.REST_OPTION, 0, 0)], decision, False)


def mixed():
    return [combat_frame(), select_frame(), map_frame(), combat_frame(2)], [KC, KR, KR, KR]


# ---------------------------------------------------------------- 합성 체크포인트

def small_net(**kw) -> PolicyValueNet:
    torch.manual_seed(0)
    net = PolicyValueNet(ModelConfig(d=32, layers=1, heads=2, **kw)).eval()
    with torch.no_grad():       # 0 초기화된 헤드도 무작위 값으로(경로 전부를 덮도록)
        for p in net.parameters():
            if p.dim() >= 2 and float(p.abs().sum()) == 0:
                p.normal_(0, 0.05)
    return net


def write_ckpt(path, net, *, kind="infer", vocab_n=VOCAB, version=1000, **cfg_kw):
    cfg = TrainConfig()
    cfg.character, cfg.route_summary, cfg.loop_cut, cfg.stall_turns, cfg.eval_stall_turns = "IRONCLAD", True, True, 8, 20
    cfg.max_steps_run, cfg.eval_time_cap = 20000, 1800.0
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    cd = cfg.to_dict()
    cd["model"] = dataclasses.asdict(net.cfg)
    st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    blob = {"version": version, "vocab_n": vocab_n, "obs_format": FMT, "state": st, "content_names": list(net.content_names),
            "catalog_version": "v0.114.0", "config": cd}
    fl = [k for k, v in st.items() if v.is_floating_point() and k != "hl_beta"]
    if kind == "full":
        blob["opt"] = {}
        blob["ema"] = {k: st[k].float() + 0.01 for k in fl}
        blob["sf_x"] = {k: (v * 0.9 if v.is_floating_point() else v.clone()) for k, v in st.items()}
    elif kind == "actor":
        blob["ema_state"] = {k: (v - 0.02 if v.is_floating_point() else v.clone()) for k, v in st.items()}
    torch.save(blob, path)
    return blob


@pytest.fixture
def ckpt(tmp_path):
    def make(name="c.pt", net_kw=None, **kw):
        p = tmp_path / name
        write_ckpt(p, small_net(**(net_kw or {})), **kw)
        return p
    return make


def _ability_test():
    if "ability_test_mod" in sys.modules:
        return sys.modules["ability_test_mod"]
    spec = importlib.util.spec_from_file_location("ability_test_mod", ROOT / "tools" / "ability_test.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["ability_test_mod"] = m
    spec.loader.exec_module(m)
    return m


def direct_net(blob, state):
    """직접 키 선택 기준: ModelConfig 복원 → load_state(content_names) → 어휘 0화(ability_test.load_net과 같은 순서)."""
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
    load_state(net, state, blob.get("content_names"))
    old_n = blob.get("vocab_n") or 1873
    if old_n < VOCAB:
        zero_new_vocab(net, old_n, VOCAB)
    return net


def assert_same_state(a: torch.nn.Module, b: torch.nn.Module):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert sa[k].dtype == sb[k].dtype and torch.equal(sa[k], sb[k]), k
