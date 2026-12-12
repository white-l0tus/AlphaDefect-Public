"""습관 개입의 합성 프레임, 드라이버, 집계 입력과 공용 도구 모듈."""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sts2env.protocol import CAND_INTS, HEADER_INTS, TOK_INTS, TOK_PRIV, Obs
from sts2env.protocol import DecisionKind as D
from sts2env.protocol import TokenKind as T
from sts2env.protocol import Zone as Z
from sts2eval import habits as H
from sts2eval.contract import EpisodeKind, Limits, ResetSpec
from sts2eval.driver_py import PyDriver
from sts2eval.envpool import Frame

ROOT = Path(__file__).resolve().parents[3]
spec_ = importlib.util.spec_from_file_location("habit_sweep", ROOT / "tools" / "habit_sweep.py")
HS = importlib.util.module_from_spec(spec_)
sys.modules["habit_sweep"] = HS
spec_.loader.exec_module(HS)


def tok(kind, name=None, zone=0, owner=-1, f=None):
    return {"kind": kind, "name": name, "zone": zone, "owner": owner, "f": f or {}}


def cand(kind, a=-1, b=-1, name=None, f=None):
    return {"kind": kind, "a": a, "b": b, "name": name, "f": f or {}}


def frame(decision, *, act=0, floor=5, hp=50, mhp=70, combat=None, won=0, left=1, room=1, turn=1, slots=3, deck=12, toks=(), cands=(),
          done=False, victory=False):
    """합성 Format-27 관측. 전역 기록이 기록 0번이다(`toks`는 1번부터). 후보가 없으면 num_actions는 0."""
    in_combat = decision == D.COMBAT if combat is None else combat
    g = tok(T.GLOBAL, None, f={9: turn, 11: slots, 12: deck, 14: room})
    allt = [g, *toks]
    h = np.zeros(HEADER_INTS, np.int32)
    h[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 24, 25]] = [27, int(decision), len(allt), len(cands), done, victory, act, floor, hp, mhp,
                                                    in_combat, won, left]
    ti = np.zeros((len(allt), TOK_INTS), np.int32)
    tf = np.zeros((len(allt), 30), np.float32)
    for i, t in enumerate(allt):
        ti[i] = [int(t["kind"]), H.vocab_id(t["name"]) if t["name"] else 0, int(t["zone"]), t["owner"], 0]
        for j, v in t["f"].items():
            tf[i, j] = v
    ci = np.zeros((len(cands), CAND_INTS), np.int32)
    cf = np.zeros((len(cands), 20), np.float32)
    for k, c in enumerate(cands):
        ci[k] = [int(c["kind"]), c["a"], c["b"], H.vocab_id(c["name"]) if c["name"] else 0, 0]
        for j, v in c["f"].items():
            cf[k, j] = v
    return Obs(h, ti, tf, np.zeros((len(allt), TOK_PRIV), np.float32), ci, cf)


def first_card(kind: str) -> str:
    """카탈로그에서 유형이 `kind`인 카드 어휘 이름 하나(결정적)."""
    for vid, t in sorted(H.card_types().items()):
        if t == kind and H._vocab()[0][vid].startswith("CARD."):
            return H._vocab()[0][vid]
    raise AssertionError(kind)


ATTACK, SKILL, POWER = first_card("Attack"), first_card("Skill"), first_card("Power")


def rest(hp=40, act=0, heal=0.2, smith=0.9, with_heal=True, with_smith=True, extra=()):
    toks, cands = [], []
    if with_heal:
        toks.append(tok(T.OPTION, "REST:HEAL", f={2: heal, 13: heal}))
        cands.append(cand(13, a=len(toks)))
    if with_smith:
        toks.append(tok(T.OPTION, "REST:SMITH", f={2: smith}))
        cands.append(cand(13, a=len(toks)))
    for n in extra:
        toks.append(tok(T.OPTION, n))
        cands.append(cand(13, a=len(toks)))
    return frame(D.REST_SITE, act=act, hp=hp, mhp=100, toks=toks, cands=cands)


def map_frame(hp=30, act=0, kinds=("MAPNODE:Elite", "MAPNODE:Monster", "MAPNODE:Unknown"), route=False, boss_row=16, row=4):
    toks = [tok(T.MAP_NODE, n, f={0: row, 3: 1}) for n in kinds] + [tok(T.MAP_NODE, "MAPNODE:Boss", f={0: boss_row})]
    cands = [cand(15, a=1 + i, b=-1) for i in range(len(kinds))]
    if route:
        for i in range(len(kinds)):
            toks.append(tok(T.ROUTE_SUMMARY, kinds[i], f={0: 5, 8: 2 + i, 18: 1 + i}))
            cands[i]["b"] = len(kinds) + 1 + 1 + i - 0       # 전역(0) + 노드 + 보스 노드 다음
        for i in range(len(kinds)):
            cands[i]["b"] = 1 + len(kinds) + 1 + i
    return frame(D.MAP, act=act, hp=hp, mhp=100, toks=toks, cands=cands)


END = lambda loss=5, left=45: cand(1, f={10: loss, 11: left})                                          # noqa: E731


CARD = lambda a=1, left=45, kill=0, blk=0, **f: cand(2, a=a, f={7: kill, 8: blk, 10: 5, 11: left, **f})  # noqa: E731


def card_reward(deck=30, skip=True, extra=()):
    toks = [tok(T.CARD, ATTACK, Z.OFFER)]
    cands = [cand(7, a=1), *extra]
    if skip:
        cands.append(cand(8, name="ALT:SKIP"))
    return frame(D.CARD_REWARD, deck=deck, toks=toks, cands=cands)


class MiniGame:
    """결정적인 가짜 엔진: 프레임은 (시드, 위치)로 정해지고 승패는 시드와 행동 열의 해시로 정해진다(개입이 결과를 바꾼다)."""
    backend = "fake"
    caps = frozenset({"run"})
    L = 7

    def __init__(self, n=4):
        self.n, self.cur, self.acts, self.out = n, {}, {}, []

    def __len__(self):
        return self.n

    @staticmethod
    def seed_val(seed: str) -> int:
        return int(seed[1:])

    def frame_at(self, seed: str, pos: int, acts) -> Obs:
        v = self.seed_val(seed)
        if pos == 0:
            return map_frame(hp=70, kinds=("MAPNODE:RestSite", "MAPNODE:Monster"), row=15, boss_row=16)
        if pos == 1:
            return rest(hp=30 + (v * 7) % 50)
        if pos == 2:
            return card_reward(deck=30 + v % 3)
        if pos in (3, 4):
            loss = 60 if (v + pos) % 2 else 10
            return frame(D.COMBAT, hp=50, mhp=80, turn=pos, toks=[tok(T.CARD, ATTACK, Z.HAND)],
                         cands=[END(loss=loss, left=50 - loss), CARD(left=3 + v % 4), CARD(left=7)])
        if pos == 5:
            return map_frame(hp=25 + v % 40, kinds=("MAPNODE:Elite", "MAPNODE:Monster", "MAPNODE:Unknown"), row=3)
        win = hash((seed, tuple(acts))) % 2 == 0
        return frame(D.GAME_OVER, floor=pos, hp=0 if not win else 10, done=True, victory=win, cands=[])

    def _emit(self, slot):
        seed, _ = self.cur[slot]
        o = self.frame_at(seed, len(self.acts[slot]), self.acts[slot]) if len(self.acts[slot]) < self.L - 1 else \
            self.frame_at(seed, 99, self.acts[slot])
        o.header[13] = self.seed_val(seed)          # 시드마다 프레임이 달라 러너의 로짓도 달라진다(HashRunner는 헤더를 해시한다)
        self.out.append(Frame(slot, o, EpisodeKind.RUN, None))

    def reset(self, slot, spec):
        self.cur[slot] = (spec.seed, 0)
        self.acts[slot] = []
        self._emit(slot)

    def step(self, slot, a):
        self.acts[slot].append(int(a))
        self._emit(slot)

    def poll(self, timeout=None):
        out, self.out = self.out, []
        return out

    def kill(self, slot, reason):
        raise AssertionError(reason)

    def last_request(self, slot):
        return {}

    def fingerprint(self):
        return {"backend": "fake"}

    def close(self):
        pass


class HashRunner:
    """관측 내용(해시)만으로 로짓을 정하는 가짜 러너. 같은 입력이면 같은 로짓이다(결정적)."""
    contract = SimpleNamespace(character="FOOL", fingerprint=lambda: "c0ffee", obs_format=27)
    provenance = {"path": "fake"}

    def act(self, frames, kinds, select=None, want=()):
        rows = []
        for o in frames:
            rng = random.Random(hash((o.header.tobytes(), o.cand_feats.tobytes(), o.cand_ints.tobytes())))
            rows.append([rng.uniform(-3, 3) for _ in range(o.num_actions)])
        w = max((len(r) for r in rows), default=1)
        lg = np.full((len(rows), w), -np.inf, np.float32)
        for i, r in enumerate(rows):
            lg[i, :len(r)] = r
        acts = lg.argmax(-1).astype(np.int64)
        return acts, SimpleNamespace(logits=lg, value=np.zeros(len(rows), np.float32), extras={})


LIM = Limits(run_steps=100, combat_steps=None, fight_steps=None, time_s=None)


SEEDS = [f"S{i:03d}" for i in range(48)]


def play(hooks, seeds=SEEDS, *, sink=None, arm="greedy"):
    pool = MiniGame(4)
    drv = PyDriver(pool, HashRunner(), LIM, arm=arm, hooks=hooks, sink=sink, keep_actions=True)
    recs = drv.run([ResetSpec(EpisodeKind.RUN, s) for s in seeds])
    return {r["key"]["seed"]: r for r in recs}


def sig(r):
    return (r["result"]["win"], r["result"]["floor"], r["result"]["steps"], r["trace"]["hash"], tuple(r["trace"]["actions"]))


def rec(seed, win, *, arm="greedy", hooks=None, actions=(0,), floor=40, stuck=False, ov=None):
    r = {"key": {"arm": arm, "seed": seed, "asc": 10, "character": "FOOL", "parent": None, "tag": None, "kind": "run"},
         "result": {"win": win, "floor": floor, "act": 2, "stuck": stuck, "err": None, "steps": len(actions), "secs": 0.1, "hp_delta": 0.0},
         "trace": {"hash": "h" + "".join(map(str, actions)), "n": len(actions), "actions": list(actions)}, "hooks": hooks or {}}
    if ov:
        r["overrides"] = ov
    return r


def first(step=10, act=0, floor=3, pol="REST:SMITH", forced="REST:HEAL", p=0.05, gap=2.0, ph="x", pre=True, strata=None):
    return {"step": step, "act": act, "floor": floor, "hp": 30, "max_hp": 70, "decision": "REST_SITE", "policy": pol, "forced": forced,
            "p_habit": p, "logit_gap": gap, "prefix_hash": ph, "pre_boss": pre, "strata": strata or {}}


def shadow_rec(seed, win, key_firsts, death_cls=None, **kw):
    arms = {k: {"trigger_steps": 1 if f else 0, "no_target": 0, "first": f} for k, f in key_firsts.items()}
    for k in H.ARM_DEFS:
        arms.setdefault(k, {"trigger_steps": 0, "no_target": 0, "first": None})
    death = None if win else {"act": 0, "floor": 5, "in_combat": True, "room": "Boss", "boss_won": 0, "boss_left": 1, "potions_left": 2,
                              "cls": death_cls or "act1"}
    return rec(seed, win, hooks={H.shadow().name: {"arms": arms, "death": death, "astar_mismatch": 0}}, **kw)


def arm_rec(seed, win, key, *, ov=1, ph="x", death_cls=None, first_=None, actions=(1,), loop=0, nt=0):
    hk = {"habit": H.arm_label(key), "trigger_steps": ov, "override_steps": ov, "no_target": nt, "loop_guard": loop,
          "first": first_ if first_ is not None else (first(ph=ph) if ov else None), "by_act": [ov, 0, 0], "astar_mismatch": 0,
          "death": None if win else {"act": 1, "floor": 20, "in_combat": True, "room": "Elite", "boss_won": 0, "boss_left": 1, "potions_left": 0,
                                     "cls": death_cls or "act2"}}
    return rec(seed, win, arm="greedy", hooks={"habit." + H.arm_label(key): hk}, actions=actions, ov={"habit." + H.arm_label(key): ov})


def make_sweep():
    """10시드, 암 heal_late_65: 영향 4시드(s0–s3): 둘 다 승 s0, 개입만 승 s1·s2, 기준선만 승 s3. 감사 2시드(s8, s9): s9는 잡음으로 궤적이 갈린다."""
    key = "heal_late_65"
    order = [f"s{i}" for i in range(10)]
    base_win = [True, False, False, True, True, True, False, False, True, False]
    base = {}
    for i, s in enumerate(order):
        f = first(step=10 + i, ph=f"p{i}", strata={"heal_gain": 0.2 if i < 2 else 0.35}) if i < 4 else None
        base[s] = shadow_rec(s, base_win[i], {key: f}, death_cls=("act1" if i % 2 else "act3_b1"), actions=(0,))
    arm = {"s0": arm_rec("s0", True, key, ph="p0"), "s1": arm_rec("s1", True, key, ph="p1"), "s2": arm_rec("s2", True, key, ph="p2"),
           "s3": arm_rec("s3", False, key, ph="p3", death_cls="act2"),
           "s8": arm_rec("s8", True, key, ov=0, first_=None, actions=(0,)), "s9": arm_rec("s9", False, key, ov=0, first_=None, actions=(5,))}
    return key, order, base, arm


def _blob(**cfg):
    return {"config": {"model": {}, "character": "FOOL", **cfg}, "obs_format": 27}
