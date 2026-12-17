"""결정론적 체인 Bellman 일관성 손실(L_det, 파일럿 M3): 전이 분류, 쌍 추출·전송·병합, DDP 수집, 손실, 꺼짐 비트 동일성."""
import copy
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV, ActionKind as A, DecisionKind as D, Obs
from sts2env.protocol import TokenKind as K, Zone as Z
from sts2rl import actor, aux_phases, ckpt_io, ddp, det_chain as DC, optim_setup, prep, prep_worker, traj_transport
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged
from sts2rl.model import ModelConfig, PolicyValueNet
from tests.support.architecture import A1, RUN9, SMALL, net_of, rich_combat_frame
from tests.support.batches import ListSource, make_cfg, make_items
from tests.support.tactical_calc import _restore_globals  # noqa: F401

pytestmark = pytest.mark.unit
CPU = torch.device("cpu")
BASE_COMMIT = "e73aabf"      # L_det 도입 직전 커밋: 꺼짐 경로의 비트 동일성 기준
N, S, C, X = DC.OOC_NOOP, DC.OOC_DET_SUBSTANTIVE, DC.COMBAT_DET_CHAIN, DC.STOCHASTIC


# ---------------------------------------------------------------- 합성 프레임
def frame(dec, *, act_kind=A.LEAVE, ic=False, stage=0, floor=5, hp=50, max_hp=70, gold=100, won=0, deck=(1, 2, 3), upgraded=(),
          relics=(500,), potions=(), offers=(), turn=1, hand=(101, 102), draw=(103, 104), discard=(), enemies=(300,), intents=(700,),
          extra_tokens=0):
    """분류기가 읽는 열만 채운 Obs. 후보 0 의 종류가 act_kind 이므로 행동 0 = 그 종류."""
    toks = []

    def tok(kind, i, zone, **f):
        feats = np.zeros(TOK_FEATS, np.float32)
        for k, v in f.items():
            feats[int(k[1:])] = v
        toks.append(((int(kind), int(i), int(zone), -1, 0), feats))

    for i in deck:
        tok(K.CARD, i, Z.DECK, f3=float(i in upgraded))
    for i in relics:
        tok(K.RELIC, i, Z.ALLY)
    for i in potions:
        tok(K.POTION, i, Z.ALLY)
    for i in offers:
        tok(K.CARD, i, Z.OFFER)
    if ic:
        tok(K.GLOBAL, 0, Z.NONE, f9=float(turn))
        for zone, ids in ((Z.HAND, hand), (Z.DRAW, draw), (Z.DISCARD, discard)):
            for i in ids:
                tok(K.CARD, i, zone)
        for i in enemies:
            tok(K.CREATURE, i, Z.ENEMY)
        for i in intents:
            tok(K.MOVE, i, Z.NONE)
    for i in range(extra_tokens):
        tok(K.MAP_NODE, i, Z.NONE)
    ti = np.array([t[0] for t in toks], np.int32).reshape(-1, TOK_INTS)
    tf = np.array([t[1] for t in toks], np.float32).reshape(-1, TOK_FEATS)
    ci = np.zeros((2, CAND_INTS), np.int32)
    ci[:, 0] = int(act_kind)
    h = np.zeros(HEADER_INTS, np.int32)
    h[0] = 29
    h[1], h[2], h[3] = int(dec), len(ti), 2
    h[6], h[7], h[8], h[9], h[10], h[11], h[12] = stage, floor, hp, max_hp, gold, int(ic), won
    return Obs(h, ti, tf, np.zeros((len(ti), TOK_PRIV), np.float32), ci, np.zeros((2, CAND_FEATS), np.float32))


def combat(**kw):
    return frame(D.COMBAT, ic=True, **{"act_kind": A.PLAY_CARD, **kw})


def classes(frames, scope="all"):
    return DC.classify_run(frames, [0] * len(frames), scope).tolist()


# ---------------------------------------------------------------- 전이 분류
@pytest.mark.parametrize("a, b", [
    (frame(D.REWARDS), frame(D.MAP)),
    (frame(D.SHOP, offers=(9, 10)), frame(D.MAP)),
    (frame(D.SHOP, offers=(9, 10)), frame(D.SHOP, offers=(10, 9))),
    (frame(D.REWARDS, offers=(9,)), frame(D.CARD_REWARD, offers=(9,))),
    (frame(D.EVENT), frame(D.MAP)),
    (frame(D.MAP, deck=(3, 1, 2)), frame(D.REST_SITE, deck=(1, 2, 3))),      # 기록 순서만 다른 같은 덱
])
def test_ooc_noop(a, b):
    assert classes([a, b]) == [N]


@pytest.mark.parametrize("a, b", [
    (frame(D.CARD_REWARD, act_kind=A.PICK_CARD_REWARD, offers=(9,)), frame(D.REWARDS, deck=(1, 2, 3, 9))),
    (frame(D.CARD_REWARD, act_kind=A.PICK_CARD_REWARD, offers=(9,)), frame(D.MAP, deck=(1, 2, 3, 9))),
    (frame(D.CARD_SELECT), frame(D.SHOP, deck=(1, 3))),
    (frame(D.CARD_SELECT), frame(D.REST_SITE, upgraded=(2,))),
    (frame(D.SHOP, act_kind=A.BUY, offers=(9, 10)), frame(D.SHOP, gold=30, deck=(1, 2, 3, 9), offers=(10,))),
    (frame(D.REST_SITE, act_kind=A.REST_OPTION), frame(D.MAP, hp=70)),
    (frame(D.REST_SITE, act_kind=A.REST_OPTION), frame(D.REST_SITE, hp=65)),
], ids=["pick-rewards", "pick-map", "remove", "upgrade", "shop-buy", "heal-map", "heal-rest"])
def test_ooc_det_substantive(a, b):
    assert classes([a, b]) == [S]


@pytest.mark.parametrize("a, b", [
    (frame(D.REWARDS), frame(D.CARD_REWARD, offers=(9,))),
    (frame(D.EVENT), frame(D.EVENT)),
    (frame(D.MINIGAME), frame(D.MINIGAME)),
    (frame(D.MAP), frame(D.MAP, floor=6)),
    (frame(D.MAP), frame(D.MAP, stage=1)),
    (frame(D.MAP), frame(D.GAME_OVER)),
    (frame(D.EVENT), frame(D.MAP, hp=40)),
    (frame(D.EVENT), frame(D.MAP, deck=(1, 2, 3, 9))),
    (frame(D.EVENT), frame(D.MAP, relics=(500, 501))),
    (frame(D.CARD_REWARD, act_kind=A.LEAVE), frame(D.MAP, deck=(1, 2, 3, 9))),
    (frame(D.CARD_REWARD, act_kind=A.PICK_CARD_REWARD), frame(D.MAP, deck=(1, 2, 9, 9))),
    (frame(D.CARD_SELECT), frame(D.SHOP, deck=(1, 3), potions=(8,))),
    (frame(D.SHOP, act_kind=A.BUY, offers=(9,)), frame(D.SHOP, gold=30, deck=(1, 2, 3, 77), offers=(9,))),
    (frame(D.SHOP, act_kind=A.BUY, offers=(9,)), frame(D.SHOP, gold=30, deck=(1, 2, 3, 9), offers=(9, 11))),
    (frame(D.REST_SITE, act_kind=A.REST_OPTION), frame(D.MAP, hp=40)),
    (frame(D.MAP), combat()),
    (combat(), frame(D.REWARDS)),
], ids=["reveal", "event-page", "minigame", "new-floor", "new-act", "game-over", "hp-loss", "event-card", "event-relic",
        "not-a-pick", "pick-and-transform", "remove-and-potion", "buy-unoffered", "buy-and-reveal", "rest-hp-loss", "combat-start", "combat-end"])
def test_stochastic(a, b):
    assert classes([a, b]) == [X]


@pytest.mark.parametrize("a, b", [
    (combat(), combat(hand=(102,), discard=(101,))),
    (combat(), combat(hand=(102,), discard=(101,), hp=44)),
    (combat(act_kind=A.USE_POTION, potions=(8,)), combat()),
], ids=["play", "play-self-damage", "potion"])
def test_combat_det(a, b):
    assert classes([a, b]) == [C]
    assert classes([a, b], "ooc") == [X]


@pytest.mark.parametrize("a, b", [
    (combat(act_kind=A.END_TURN), combat()),
    (combat(), combat(turn=2)),
    (combat(), combat(won=1)),
    (combat(), combat(draw=(104,))),
    (combat(), combat(hand=(101, 999))),
    (combat(), combat(discard=(999,))),
    (combat(), combat(enemies=(300, 301))),
    (combat(), combat(intents=(701,))),
    (combat(), combat(potions=(8,))),
    (combat(), combat(offers=(9,))),
], ids=["end-turn", "new-turn", "won", "draw", "new-in-hand", "generated", "enemy", "intent", "potion", "offer"])
def test_combat_stochastic(a, b):
    assert classes([a, b]) == [X]


def test_seen_offers_are_per_floor_and_include_combat_frames():
    reveal = frame(D.CARD_REWARD, offers=(9,))
    # 같은 층의 전투 중 선택 화면에서 이미 보인 제안은 새 공개가 아니다
    select = frame(D.CARD_SELECT, ic=True, offers=(9,))
    assert classes([select, combat(), frame(D.REWARDS), reveal])[-2:] == [X, N]
    # 앞 층에서 보인 것은 세지 않는다
    assert classes([frame(D.CARD_REWARD, floor=4, offers=(9,)), frame(D.REWARDS), reveal]) == [X, X]
    # 뒤에 나오는 프레임은 세지 않는다
    assert classes([frame(D.REWARDS), reveal, frame(D.CARD_REWARD, offers=(9,))]) == [X, N]


def _mixed_run():
    frames = [
        frame(D.REWARDS),                                                            # 0 ─ NOOP
        frame(D.MAP),                                                                # 1 ─ NOOP
        frame(D.REST_SITE, act_kind=A.REST_OPTION),                                  # 2 ─ heal
        frame(D.MAP, hp=70),                                                         # 3 ─ 방 이동
        combat(floor=6, hp=70),                                                      # 4 ─ 카드 사용
        combat(floor=6, hp=70, hand=(102,), discard=(101,)),                         # 5 ─ 카드 사용
        combat(floor=6, hp=70, hand=(), discard=(101, 102), act_kind=A.END_TURN),    # 6 ─ 턴 종료
        combat(floor=6, hp=60, turn=2),                                              # 7 ─ 전투 종료
        frame(D.REWARDS, floor=6, hp=60),                                            # 8 ─ 공개
        frame(D.CARD_REWARD, floor=6, hp=60, act_kind=A.PICK_CARD_REWARD, offers=(9,)),   # 9 ─ 픽
        frame(D.REWARDS, floor=6, hp=60, deck=(1, 2, 3, 9)),                         # 10 ─ NOOP
        frame(D.MAP, floor=6, hp=60, deck=(1, 2, 3, 9)),                             # 11
    ]
    return frames, [0] * len(frames)


@pytest.mark.parametrize("ragged", [False, True])
def test_chain_end_grouping_and_scope(ragged):
    frames, actions = _mixed_run()
    inp = Ragged.from_obs(frames, np.ones(len(frames), np.int64)) if ragged else frames
    assert DC.classify_run(inp, actions, "all").tolist() == [N, N, S, X, C, C, X, X, X, S, N]
    assert DC.classify_run(inp, actions, "ooc").tolist() == [N, N, S, X, X, X, X, X, X, S, N]
    src, end = DC.chain_pairs(inp, actions, "ooc")
    assert src.tolist() == [0, 1, 2, 9, 10] and end.tolist() == [3, 3, 3, 11, 11]
    src, end = DC.chain_pairs(inp, actions, "all")
    assert src.tolist() == [0, 1, 2, 4, 5, 9, 10] and end.tolist() == [3, 3, 3, 6, 6, 11, 11]


@pytest.mark.parametrize("scope", DC.SCOPES)
def test_sample_pairs_is_a_subset_of_all_pairs(scope):
    frames, actions = _mixed_run()
    src_all, end_all = DC.chain_pairs(frames, actions, scope)
    truth = dict(zip(src_all.tolist(), end_all.tolist()))
    hits = dict.fromkeys(truth, 0)
    for seed in range(600):
        src, end = DC.sample_pairs(frames, actions, 3, np.random.default_rng(seed), scope)
        assert len(src) == 3 and len(set(src.tolist())) == 3 and (src < end).all()
        assert [truth[s] for s in src.tolist()] == end.tolist()
        for s in src.tolist():
            hits[s] += 1
    expected = 600 * 3 / len(truth)
    assert all(0.8 * expected < n < 1.2 * expected for n in hits.values())      # 균등 비복원
    src, end = DC.sample_pairs(frames, actions, 100, np.random.default_rng(0), scope)
    np.testing.assert_array_equal(src, src_all)
    np.testing.assert_array_equal(end, end_all)


@pytest.mark.parametrize("n", [0, 1])
def test_runs_too_short_for_a_transition(n):
    frames = [frame(D.MAP)] * n
    assert DC.run_payload(frames, [0] * n, 8, "all", 0) is None


def test_invalid_scope():
    with pytest.raises(ValueError, match="scope"):
        DC.RunChains([frame(D.MAP)], [0], "combat")


def test_run_payload_encodes_shared_end_frames_once():
    frames, actions = _mixed_run()
    state = np.random.get_state()
    p = DC.run_payload(frames, actions, 8, "ooc", 7)
    for a, b in zip(state, np.random.get_state()):
        assert np.array_equal(a, b)         # 전역 난수를 소비하지 않는다
    # 쌍 5개가 쓰는 프레임은 0, 1, 2, 3, 9, 10, 11 (끝 프레임 3 은 세 쌍이, 11 은 두 쌍이 공유)
    used = [0, 1, 2, 3, 9, 10, 11]
    want = Ragged.from_obs([frames[i] for i in used], np.ones(7, np.int64))
    for k, v in vars(want).items():
        np.testing.assert_array_equal(getattr(p["rag"], k), v)
    assert [used[i] for i in p["src"]] == [0, 1, 2, 9, 10]
    assert [used[i] for i in p["end"]] == [3, 3, 3, 11, 11]


# ---------------------------------------------------------------- 설정
ON = dict(surv_det_coef=5.0)


def _hazard_cfg(split=True, **kw):
    return TrainConfig(model=ModelConfig(**SMALL, **RUN9, **A1, survival_mode="hazard", survival_split_ooc=split), survival_coef=0.1,
                       ppg_every=0, phi_coef=0.0, **kw)


def test_config_defaults_are_off_and_unserialized():
    cfg = TrainConfig()
    assert (cfg.surv_det_coef, cfg.surv_det_scope, cfg.surv_det_target, cfg.surv_det_pairs_per_run) == (0.0, "ooc", "z3", 8)
    assert not any(k.startswith("surv_det") for k in cfg.to_dict())
    on = _hazard_cfg(**ON).to_dict()
    assert {k: v for k, v in on.items() if k.startswith("surv_det")} == {
        "surv_det_coef": 5.0, "surv_det_scope": "ooc", "surv_det_target": "z3", "surv_det_pairs_per_run": 8}


@pytest.mark.parametrize("kw, message", [
    (dict(surv_det_coef=-1.0), "surv_det_coef"),
    (dict(surv_det_coef=float("nan")), "surv_det_coef"),
    (dict(surv_det_scope="combat"), "surv_det_scope"),
    (dict(surv_det_target="z5"), "surv_det_target"),
    (dict(surv_det_pairs_per_run=0), "surv_det_pairs_per_run"),
])
def test_config_validation(kw, message):
    with pytest.raises(ValueError, match=message):
        _hazard_cfg(**kw).check_surv_det()


@pytest.mark.parametrize("break_cfg", [
    lambda c: setattr(c, "survival_coef", 0.0),
    lambda c: setattr(c.model, "survival_head", False),
    lambda c: setattr(c.model, "survival_mode", "softmax"),
], ids=["no-survival-loss", "no-head", "softmax"])
def test_config_requires_hazard_survival_head(break_cfg):
    cfg = _hazard_cfg(**ON)
    cfg.model.survival_head = True
    cfg.check_surv_det()
    break_cfg(cfg)
    with pytest.raises(ValueError, match="hazard"):
        cfg.check_surv_det()


def test_config_json_and_cli(tmp_path):
    import json
    path = tmp_path / "c.json"
    path.write_text(json.dumps(dict(survival_coef=0.1, surv_det_coef=5.0, surv_det_scope="all", surv_det_target="z4",
                                    model=dict(survival_head=True, survival_mode="hazard"))))
    cfg = TrainConfig.from_json(path)
    assert (cfg.surv_det_coef, cfg.surv_det_scope, cfg.surv_det_target) == (5.0, "all", "z4")
    cfg = TrainConfig.from_args(["--config", str(path), "--surv-det-coef", "2", "--surv-det-pairs-per-run", "4"])
    assert (cfg.surv_det_coef, cfg.surv_det_pairs_per_run) == (2.0, 4)
    with pytest.raises(SystemExit):
        TrainConfig.from_args(["--config", str(path), "--surv-det-target", "z9"])


# ---------------------------------------------------------------- 수집 → 전송 → 병합
def _finished(cfg):
    frames, actions = _mixed_run()
    t = actor.Trajectory(actor.MODE_RUN, 0, {})
    t.gid = "0123456789abcdef"
    t.obs, t.actions = list(frames), list(actions)
    n = len(frames)
    t.logp = t.logp_mu = t.values = t.rewards = [0.0] * n
    t.rewards = [0.0] * n
    t.vers, t.phi, t.nv, t.temp = [0] * n, [float("nan")] * n, [float("nan")] * n, [1.0] * n
    t.forced = t.anc = t.det = [False] * n
    t.sig = [0] * n
    t.hp_start, t.max_hp, t.t0 = 50, 70, 0.0
    final = frame(D.GAME_OVER, floor=7, hp=0)
    final.header[4] = 1
    sent = []
    np.random.seed(123)
    actor._finish(cfg, t, final, SimpleNamespace(put=lambda item, timeout=None: sent.append(item)), 0)
    return sent[0][2], np.random.random()


def test_actor_payload_is_unchanged_when_off_and_only_gains_one_key_when_on():
    base = dict(survival_coef=0.1)
    off_cfg, on_cfg = TrainConfig(**base), TrainConfig(**base, **ON)
    for c in (off_cfg, on_cfg):
        c.model.survival_head, c.model.survival_mode = True, "hazard"
    off, rng_off = _finished(off_cfg)
    on, rng_on = _finished(on_cfg)
    assert "surv_det" not in off and set(on) == set(off) | {"surv_det"}
    assert rng_on == rng_off
    wall = {"t_send", "seconds"}
    strip = lambda d: {k: v for k, v in d.items() if k not in wall | {"surv_det"}}
    import pickle
    assert pickle.dumps(strip(on)) == pickle.dumps(strip(off))
    assert len(on["surv_det"]["src"]) == 5


def test_off_path_never_imports_or_calls_the_classifier(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("surv_det_coef=0에서 det_chain이 호출됐다")
    monkeypatch.setattr(DC, "run_payload", boom)
    cfg = TrainConfig(survival_coef=0.1)
    cfg.model.survival_head, cfg.model.survival_mode = True, "hazard"
    _finished(cfg)


def test_payload_survives_socket_transport():
    frames, actions = _mixed_run()
    p = DC.run_payload(frames, actions, 8, "ooc", 7)
    got = traj_transport.decode_frame(traj_transport.encode(("traj", 0, {"surv_det": p, "len": 3})))[2]["surv_det"]
    for k in ("src", "end"):
        np.testing.assert_array_equal(got[k], p[k])
    for k, v in vars(p["rag"]).items():
        np.testing.assert_array_equal(getattr(got["rag"], k), v)


def _rag(n, seed=0):
    return Ragged.from_obs([rich_combat_frame(seed + i) for i in range(n)], np.ones(n, np.int64))


def test_pack_hazard_offsets_pairs_per_run():
    d0 = {"rag": _rag(3), "src": np.array([0, 1]), "end": np.array([2, 2])}
    d2 = {"rag": _rag(2, 7), "src": np.array([0]), "end": np.array([1])}
    buf = prep.pack_hazard([(_rag(2), np.ones(4), 49, False, 3.0, d0), (_rag(1), np.zeros(4), 9, True, 2.0), (_rag(2), np.ones(4), 49, False, 1.0, d2)])
    assert len(buf["det_rag"]) == 5
    np.testing.assert_array_equal(buf["det_pairs"], [[0, 2], [1, 2], [3, 4]])
    np.testing.assert_array_equal(buf["det_run"], [0, 0, 2])
    assert not any(k.startswith("det_") for k in prep.pack_hazard([(_rag(2), np.ones(4), 49, False, 3.0)]))


@pytest.mark.parametrize("coef", [0.0, 5.0])
def test_collect_and_prep_and_shared_memory(coef):
    items = make_items(n_groups=12, n_combat=10)
    runs = [x for _, _, x in items if x["mode"] == prep.MODE_RUN]
    payload = DC.run_payload(*_mixed_run(), 8, "ooc", 7)
    for x in runs[:4]:
        x.update(segment=False, stuck=False, surv_ragged=x["ragged"])
    runs[0].update(win=True, floor=51, surv_det=copy.deepcopy(payload))
    runs[1].update(win=False, floor=20, final_act=1)                     # 쌍이 없는 런
    runs[2].update(win=False, floor=50, final_act=2, surv_det=copy.deepcopy(payload))
    runs[3].update(win=True, floor=99)
    cfg = make_cfg(batch_steps=150, survival_coef=.1, long_keep_steps=0, macro_cross_segment=False, surv_det_coef=coef)
    cfg.model.survival_head, cfg.model.survival_mode = True, "hazard"
    batch = prep.collect_and_prep(prep.PrepState(), ListSource(items), 10, cfg)
    assert len(batch.new_surv["sizes"]) == 4
    assert all("surv_det" not in t for t in batch.trajs)
    if not coef:
        assert set(batch.new_surv) == {"rag", "sizes", "targets", "ends", "weights"}
        return
    assert set(batch.new_surv) == {"rag", "sizes", "targets", "ends", "weights", "det_rag", "det_pairs", "det_run"}
    np.testing.assert_array_equal(batch.new_surv["det_run"], [0] * 5 + [2] * 5)
    meta, owner = prep_worker.pack_batch(batch, f"sts2_surv_det_test_{os.getpid()}", min_bytes=1)
    try:
        restored = prep_worker.unpack_batch(meta, keep_manifest=True)
        try:
            shared = ddp.read_fields(ddp.share_batch(restored))["new_surv"]
            for key in ("det_pairs", "det_run"):
                np.testing.assert_array_equal(shared[key], batch.new_surv[key])
            np.testing.assert_array_equal(shared["det_rag"].header, batch.new_surv["det_rag"].header)
            np.testing.assert_array_equal(shared["det_rag"].tok_ints, batch.new_surv["det_rag"].tok_ints)
        finally:
            restored.release()
    finally:
        owner.close()


# ---------------------------------------------------------------- 손실
def _case(n_runs=40, frames_per_run=6, pairs_per_run=4, split=True, target="z3", coef=5.0, seed=0):
    """동결 특징을 buf 에 직접 넣은 hazard_update 입력. 런 앞쪽 프레임의 쌍은 (i → 런의 마지막 프레임)."""
    cfg = _hazard_cfg(split=split, surv_det_coef=coef, surv_det_target=target)
    net = net_of(randomize=False, **A1, survival_mode="hazard", survival_split_ooc=split).train()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head in [net.surv_head] + ([net.surv_head_m] if split else []):
            for p in head.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
    opt = optim_setup.build_opt_surv(net, optim_setup.plan_ownership(net, cfg))
    frames = []
    for r in range(n_runs):
        f = rich_combat_frame(r)
        if r % 2:                                  # 홀수 런은 비전투(surv_head_m), 짝수 런은 전투(surv_head)
            f.header[1], f.header[11] = int(D.MAP), 0
        f.header[7] = 3
        frames += [f] * frames_per_run
    rag = Ragged.from_obs(frames, np.ones(len(frames), np.int64))
    won = np.arange(n_runs) % 3 == 0
    buf = prep.pack_hazard([(_rag(frames_per_run), np.full(4, float(w)), 49 if w else 12, not w) for w in won])
    buf["rag"] = rag
    buf["features"] = torch.randn(len(frames), net.cfg.d, generator=gen)
    buf["det_rag"] = rag
    buf["det_features"] = torch.randn(len(frames), net.cfg.d, generator=gen)
    run = np.repeat(np.arange(n_runs), pairs_per_run)
    src = run * frames_per_run + np.tile(np.arange(pairs_per_run), n_runs)
    buf["det_pairs"] = np.stack([src, run * frames_per_run + frames_per_run - 1], 1)
    buf["det_run"] = run
    return net, opt, buf, cfg


def _bernoulli_kl(z, target):
    """L_det B+ : 확률 공간 Bernoulli KL(σ(target) ‖ σ(z)) 의 평균(독립 참조 구현)."""
    p_e = torch.sigmoid(target).clamp(1e-6, 1.0 - 1e-6)
    ent_e = -(p_e * p_e.log() + (1.0 - p_e) * (1.0 - p_e).log())
    return (F.binary_cross_entropy_with_logits(z, p_e, reduction="none") - ent_e).clamp_min(0.0).mean()


def _surv_state(net):
    return {n: p.detach().clone() for n, p in net.named_parameters() if n.startswith(("surv_head.", "surv_head_m."))}


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("target", ["z3", "z4"])
def test_loss_matches_pilot_m3_training_loop(split, target):
    """experiments/det_bellman/train_eval.py 의 M3 루프를 그대로 적어 여러 스텝·여러 호출 뒤 파라미터를 대조한다."""
    net, opt, buf, cfg = _case(n_runs=70, split=split, target=target)        # 32런 묶음 3개
    ref = copy.deepcopy(net)
    heads = lambda m: [m.surv_head] + ([m.surv_head_m] if split else [])
    ref_params = [p for h in heads(ref) for p in h.parameters()]
    ref_opt = torch.optim.AdamW(ref_params, lr=3e-4, weight_decay=1e-4)
    ema = copy.deepcopy(ref).requires_grad_(False)
    ema_params = [p for h in heads(ema) for p in h.parameters()]
    macro = torch.as_tensor(np.asarray(buf["rag"].header[:, 11] == 0))
    mac = macro if split else None
    fpr = 6
    y = torch.as_tensor(buf["targets"].repeat(buf["sizes"], 0))
    ends = torch.as_tensor(np.repeat(buf["ends"], buf["sizes"], 0))
    floors = torch.full((len(y),), 3, dtype=torch.long)
    cols = [3] if target == "z3" else [0, 1, 2, 3]
    pairs = torch.as_tensor(buf["det_pairs"])
    det_sum = det_n = 0
    for _ in range(2):
        det_sum = det_n = 0
        for r0 in range(0, 70, 32):
            sl = slice(r0 * fpr, min(r0 + 32, 70) * fpr)
            p = pairs[torch.as_tensor((buf["det_run"] >= r0) & (buf["det_run"] < r0 + 32))]
            z = ref.surv_logits(buf["features"][sl], None if mac is None else mac[sl])
            loss = F.binary_cross_entropy_with_logits(z[:, :4], y[sl]) + aux_phases.hazard_loss(z, floors[sl], ends[sl, 0], ends[sl, 1])
            zs = ref.surv_logits(buf["det_features"][p[:, 0]], None if mac is None else mac[p[:, 0]])[:, cols]
            with torch.no_grad():
                ze = ema.surv_logits(buf["det_features"][p[:, 1]], None if mac is None else mac[p[:, 1]])[:, cols]
            l_det = _bernoulli_kl(zs, ze)
            det_sum += float(l_det.detach()) * len(p)
            det_n += len(p)
            loss = loss + 5.0 * l_det
            ref_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref_params, cfg.max_grad_norm)
            ref_opt.step()
            with torch.no_grad():
                for pe, q in zip(ema_params, ref_params):
                    pe.lerp_(q, 0.05)
        stats = aux_phases.hazard_update(net, opt, buf, cfg, CPU)
        assert stats["surv_det_pairs"] == det_n == 70 * 4
        assert stats["loss_surv_det"] == pytest.approx(det_sum / det_n, rel=1e-4)
    torch.testing.assert_close(_surv_state(net), _surv_state(ref), atol=2e-6, rtol=1e-5)
    live = [v for ema_head in opt._surv_det_ema for v in ema_head.values()]
    torch.testing.assert_close(live, [p.detach() for p in ema_params], atol=2e-6, rtol=1e-5)


def test_anchor_is_stop_gradient_ema_of_the_end_frame():
    net, opt, buf, cfg = _case(n_runs=2, split=False)
    det = aux_phases._DetConsistency(net, opt, buf, cfg, CPU, 2048)
    det.features = buf["det_features"].clone().requires_grad_(True)
    loss, n = det.loss(0, 32)
    assert n == 8
    loss.backward()
    src, end = torch.as_tensor(buf["det_pairs"]).T
    assert det.features.grad[src].abs().sum() > 0
    assert det.features.grad[end.unique()].abs().sum() == 0      # 끝 프레임 쪽으로는 기울기가 없다
    # 목표는 온라인 헤드가 아니라 EMA 가 정한다
    with torch.no_grad():
        for p in net.surv_head.parameters():
            p.add_(0.1)
        z = net.surv_head(buf["det_features"][src])[:, 3:4]
        ze = torch.func.functional_call(net.surv_head, opt._surv_det_ema[0], (buf["det_features"][end],))[:, 3:4]
        assert not torch.allclose(ze, net.surv_head(buf["det_features"][end])[:, 3:4])
        torch.testing.assert_close(det.loss(0, 32)[0], _bernoulli_kl(z, ze))


def test_on_learning_reduces_det_loss_and_gap():
    def gap(net, buf):
        src, end = torch.as_tensor(buf["det_pairs"]).T
        macro = torch.as_tensor(buf["det_rag"].header[:, 11] == 0)
        with torch.no_grad():
            z = net.surv_logits(buf["det_features"], macro)[:, 3]
        return {m: float((z[src] - z[end]).abs()[macro[src] == m].mean()) for m in (False, True)}

    results = {}
    for coef in (0.0, 5.0):
        net, opt, buf, cfg = _case(coef=coef)
        for group in opt.param_groups:
            group["lr"] = 3e-3                                    # 80 스텝 안에 수렴 방향이 보이게 한다
        before_gap, history = gap(net, buf), []
        for _ in range(40):
            history.append(aux_phases.hazard_update(net, opt, buf, cfg, CPU))
        results[coef] = before_gap, gap(net, buf), history
    before, after, history = results[5.0]
    assert history[-1]["loss_surv_det"] < 0.5 * history[0]["loss_surv_det"]
    for macro in (False, True):                                   # surv_head 와 surv_head_m 둘 다
        assert after[macro] < 0.7 * before[macro]
        assert after[macro] < results[0.0][1][macro]              # MC 만 학습했을 때보다 작다
    for key in ("loss_surv_ms", "loss_surv_floor"):               # MC hazard 손실도 계속 학습된다
        assert np.isfinite(history[-1][key]) and history[-1][key] < history[0][key]
    assert not any(k.startswith(("surv_det", "loss_surv_det")) for k in results[0.0][2][-1])


def test_split_routes_pairs_to_the_right_head():
    net, opt, buf, cfg = _case(n_runs=8)
    keep = buf["det_run"] % 2 == 1                                # 비전투 쌍만 남긴다
    buf["det_pairs"], buf["det_run"] = buf["det_pairs"][keep], buf["det_run"][keep]
    det = aux_phases._DetConsistency(net, opt, buf, cfg, CPU, 2048)
    det.loss(0, 32)[0].backward()
    assert net.surv_head_m[-1].weight.grad.abs().sum() > 0
    assert net.surv_head[-1].weight.grad.abs().sum() == 0
    assert all(p.grad is None for n, p in net.named_parameters() if not n.startswith(("surv_head.", "surv_head_m.")))


@pytest.mark.parametrize("target, touched", [("z3", [3]), ("z4", [0, 1, 2, 3])])
def test_target_columns(target, touched):
    net, opt, buf, cfg = _case(n_runs=8, target=target)
    det = aux_phases._DetConsistency(net, opt, buf, cfg, CPU, 2048)
    with torch.no_grad():                                         # EMA 를 어긋나게 해 모든 열에 잔차를 만든다
        for ema in opt._surv_det_ema:
            ema["2.bias"].add_(0.3)
    det.loss(0, 32)[0].backward()
    for head in (net.surv_head, net.surv_head_m):
        rows = head[-1].weight.grad.abs().sum(1).nonzero().flatten().tolist()
        assert rows == touched


# ---------------------------------------------------------------- 경계
def test_on_with_zero_pairs_matches_off_bitwise():
    net, opt, buf, cfg = _case(coef=5.0)
    for k in ("det_rag", "det_features", "det_pairs", "det_run"):
        del buf[k]
    off_net, off_opt = copy.deepcopy((net, opt))
    stats = aux_phases.hazard_update(net, opt, buf, cfg, CPU)
    ref = aux_phases.hazard_update(off_net, off_opt, buf, _hazard_cfg(), CPU)
    assert stats.pop("surv_det_pairs") == 0 and stats == ref
    a, b = _surv_state(net), _surv_state(off_net)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_chunk_without_pairs_between_chunks_with_pairs():
    net, opt, buf, cfg = _case(n_runs=70)
    keep = (buf["det_run"] < 32) | (buf["det_run"] >= 64)         # 가운데 32런 묶음에는 쌍이 없다
    buf["det_pairs"], buf["det_run"] = buf["det_pairs"][keep], buf["det_run"][keep]
    stats = aux_phases.hazard_update(net, opt, buf, cfg, CPU)
    assert stats["surv_det_pairs"] == 38 * 4 and np.isfinite(stats["loss_surv_det"])
    assert all(s["step"] == 3 for s in opt.state.values())


def test_skipped_step_moves_neither_heads_nor_ema():
    net, opt, buf, cfg = _case(n_runs=4)
    aux_phases.hazard_update(net, opt, buf, cfg, CPU)
    ema, heads = copy.deepcopy(opt._surv_det_ema), _surv_state(net)
    buf["det_features"] = torch.full_like(buf["det_features"], float("nan"))
    assert aux_phases.hazard_update(net, opt, buf, cfg, CPU) == {}
    assert all(torch.equal(a[k], b[k]) for a, b in zip(ema, opt._surv_det_ema) for k in a)
    after = _surv_state(net)
    assert all(torch.equal(heads[k], after[k]) for k in heads)


def test_features_are_encoded_locally_when_not_gathered():
    net, opt, buf, cfg = _case(n_runs=3)
    del buf["det_features"]
    stats = aux_phases.hazard_update(net, opt, buf, cfg, CPU)
    assert stats["surv_det_pairs"] == 12 and np.isfinite(stats["loss_surv_det"])


def _mock_gather(monkeypatch, net, buf, cfg, world_size):
    """all_gather_into_tensor 를 흉내 낸다: 먼저 랭크별 조각을 호출 순서대로 모으고, 그다음 랭크 0 에 이어 붙인 결과를 준다."""
    calls = {r: [] for r in range(world_size)}
    state = {}

    def record(out, local):
        calls[state["rank"]].append(local.clone())
        out.zero_()

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", record)
    for rank in range(1, world_size):
        state["rank"] = rank
        assert aux_phases.distributed_hazard_features(net, buf, cfg, CPU, rank, world_size) is None
    state["rank"] = 0
    aux_phases.distributed_hazard_features(net, buf, cfg, CPU, 0, world_size)
    n_calls = [len(c) for c in calls.values()]
    replay = iter(range(n_calls[0]))

    def gathered(out, local):
        i = next(replay)
        assert torch.equal(local, calls[0][i])
        out.copy_(torch.cat([calls[r][i] for r in range(world_size)]))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gathered)
    return aux_phases.distributed_hazard_features(net, buf, cfg, CPU, 0, world_size), n_calls


@pytest.mark.parametrize("world_size, det_frames", [(1, 5), (3, 7), (3, 2), (4, 1)], ids=["single", "three", "one-rank-empty", "three-ranks-empty"])
def test_distributed_gather(monkeypatch, world_size, det_frames):
    net = net_of(randomize=False, **A1, survival_mode="hazard", survival_split_ooc=True).eval()
    cfg = _hazard_cfg(**ON)
    buf = {"rag": _rag(9), "det_rag": _rag(det_frames, 20)}
    out, n_calls = _mock_gather(monkeypatch, net, buf, cfg, world_size)
    assert n_calls == [2] * world_size                            # 몫이 없는 랭크도 같은 횟수로 참여한다
    assert set(out) == {"features", "det_features"}
    for key, rag in (("features", buf["rag"]), ("det_features", buf["det_rag"])):
        want = aux_phases._hazard_features(net, rag, cfg, CPU, 2048, np.arange(len(rag)))
        assert out[key].shape == (len(rag), net.cfg.d) and torch.isfinite(out[key]).all()
        torch.testing.assert_close(out[key], want, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("case", ["coef-off", "no-pairs"])
def test_distributed_gather_without_pairs_is_one_collective(monkeypatch, case):
    net = net_of(randomize=False, **A1, survival_mode="hazard", survival_split_ooc=True).eval()
    buf = {"rag": _rag(9)}
    cfg = _hazard_cfg()
    if case == "coef-off":
        buf["det_rag"] = _rag(4, 20)
    else:
        cfg = _hazard_cfg(**ON)
    out, n_calls = _mock_gather(monkeypatch, net, buf, cfg, 3)
    assert n_calls == [1] * 3
    assert isinstance(out, torch.Tensor) and out.shape == (9, net.cfg.d)


# ---------------------------------------------------------------- 꺼짐 비트 동일성(도입 직전 커밋과 대조)
def _previous(monkeypatch, name):
    root = Path(__file__).resolve().parents[3]
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:python/sts2rl/{name}.py"], cwd=root, capture_output=True)
    if src.returncode:
        pytest.skip(f"{BASE_COMMIT} 이력이 없는 체크아웃")
    mod = types.ModuleType(f"sts2rl._{name}_{BASE_COMMIT}")
    mod.__package__ = "sts2rl"
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(src.stdout, mod.__name__ + ".py", "exec"), mod.__dict__)
    return mod


def test_off_pack_hazard_is_bit_identical_to_base(monkeypatch):
    old = _previous(monkeypatch, "prep")
    items = [(_rag(3), np.ones(4), 49, False, 3.0), (_rag(2, 5), None, 9, True, 2.0), (_rag(1, 9), np.zeros(4), 30, True)]
    a, b = prep.pack_hazard(items), old.pack_hazard(items)
    assert list(a) == list(b)
    for k in a:
        va, vb = (vars(a[k]), vars(b[k])) if k == "rag" else ({k: a[k]}, {k: b[k]})
        assert list(va) == list(vb)
        for f in va:
            assert va[f].dtype == vb[f].dtype and va[f].shape == vb[f].shape and va[f].tobytes() == vb[f].tobytes()


@pytest.mark.parametrize("encode", [False, True], ids=["cached-features", "encoded-features"])
def test_off_hazard_update_is_bit_identical_to_base(monkeypatch, encode):
    old = _previous(monkeypatch, "aux_phases")
    net, opt, buf, cfg = _case(n_runs=70, coef=0.0)
    for k in ("det_rag", "det_features", "det_pairs", "det_run"):
        del buf[k]
    if encode:
        del buf["features"]
    ref_net, ref_opt = copy.deepcopy((net, opt))
    for _ in range(3):
        rng = torch.get_rng_state(), np.random.get_state()[1].copy()
        stats = aux_phases.hazard_update(net, opt, buf, cfg, CPU)
        assert torch.equal(rng[0], torch.get_rng_state()) and np.array_equal(rng[1], np.random.get_state()[1])
        assert stats == old.hazard_update(ref_net, ref_opt, buf, cfg, CPU)
        for (name, p), (_, q) in zip(net.named_parameters(), ref_net.named_parameters()):
            assert torch.equal(p, q), name
            assert (p.grad is None) == (q.grad is None), name
            assert p.grad is None or torch.equal(p.grad, q.grad), name
    sa, sb = opt.state_dict(), ref_opt.state_dict()
    assert sa["param_groups"] == sb["param_groups"] and sa["state"].keys() == sb["state"].keys()
    assert all(torch.equal(v, sb["state"][i][k]) for i, s in sa["state"].items() for k, v in s.items())
    assert not hasattr(opt, "_surv_det_ema")


# ---------------------------------------------------------------- 체크포인트
def test_existing_checkpoint_hot_restarts_with_det_on(tmp_path):
    def build(cfg):
        net = PolicyValueNet(cfg.model)
        plan = optim_setup.plan_ownership(net, cfg, rank=0)
        opt, _ = optim_setup.build_adam(net, cfg, plan, CPU)
        return net, plan, opt, optim_setup.build_opt_surv(net, plan)

    cfg_off = _hazard_cfg()
    cfg_off.model.survival_head = True
    net0, _, opt0, surv0 = build(cfg_off)
    g = torch.randn(4, cfg_off.model.d)
    (net0.surv_head(g).sum() + net0.surv_head_m(g).sum()).backward()
    surv0.step()
    path = tmp_path / "v450_full.pt"
    ckpt_io.save_checkpoint(path, net0, opt0, cfg_off, 450, 0.1, 1000, extra=dict(opt_surv=surv0.state_dict()))

    cfg_on = _hazard_cfg(**ON, surv_det_scope="all")
    cfg_on.model.survival_head = True
    net1, plan1, opt1, surv1 = build(cfg_on)
    assert net1.state_dict().keys() == net0.state_dict().keys()
    assert sum(p.numel() for p in net1.parameters()) == sum(p.numel() for p in net0.parameters())
    rs = ckpt_io.load_resume(net1, opt1, plan1.param_groups(net1), cfg_on, path, CPU, 0)
    ckpt_io.restore_surv(net1, surv1, rs.blob)
    for k, v in net0.state_dict().items():
        assert torch.equal(net1.state_dict()[k], v), k
    for i, s in surv0.state_dict()["state"].items():
        for k, v in s.items():
            assert torch.equal(surv1.state_dict()["state"][i][k], v)

    _, _, buf, _ = _case(n_runs=4)
    d = cfg_on.model.d
    buf["features"] = torch.randn(len(buf["rag"]), d)
    buf["det_features"] = torch.randn(len(buf["det_rag"]), d)
    stats = aux_phases.hazard_update(net1, surv1, buf, cfg_on, CPU)
    assert stats["surv_det_pairs"] == 16
    # EMA 는 옵티마이저 state_dict 에도 모델 state_dict 에도 들어가지 않는다: 저장 형식이 그대로라 꺼진 설정으로 되돌릴 수도 있다
    assert set(surv1.state_dict()) == set(surv0.state_dict())
    path2 = tmp_path / "v451_full.pt"
    ckpt_io.save_checkpoint(path2, net1, opt1, cfg_on, 451, 0.1, 2000, extra=dict(opt_surv=surv1.state_dict()))
    blob0, blob2 = (torch.load(p, map_location="cpu", weights_only=False) for p in (path, path2))
    assert blob0.keys() == blob2.keys() and blob0["state"].keys() == blob2["state"].keys()
    assert blob2["config"]["surv_det_coef"] == 5.0 and "surv_det_coef" not in blob0["config"]
    net2, plan2, opt2, surv2 = build(cfg_off)
    rs = ckpt_io.load_resume(net2, opt2, plan2.param_groups(net2), cfg_off, path2, CPU, 0)
    ckpt_io.restore_surv(net2, surv2, rs.blob)


# ---------------------------------------------------------------- 속도
def _synthetic_run(steps=1000):
    """약 30층 1,000 스텝. 층마다 [지도, 전투 7턴 × 4결정, 보상, 카드 보상(공개), 픽 뒤 보상, 보상(변화 없음)], 프레임당 기록 약 60개.
    결정 종류의 비율은 실제 런(비전투 결정 약 20%)보다 비전투 결정론 전이가 적은 쪽이라, 8쌍을 찾기까지 보는 전이가 더 많다."""
    frames, floor = [], 0
    deck = list(range(1, 26))
    while len(frames) < steps:
        floor += 1
        kw = dict(floor=floor, extra_tokens=40)
        frames.append(frame(D.MAP, deck=tuple(deck), **kw))
        for turn in range(1, 8):
            for i in range(3):
                frames.append(combat(deck=tuple(deck), turn=turn, hand=tuple(range(101, 105 - i)), **kw))
            frames.append(combat(deck=tuple(deck), turn=turn, hand=(101,), act_kind=A.END_TURN, **kw))
        frames.append(frame(D.REWARDS, deck=tuple(deck), **kw))
        frames.append(frame(D.CARD_REWARD, act_kind=A.PICK_CARD_REWARD, deck=tuple(deck), offers=(900 + floor,), **kw))
        deck.append(900 + floor)
        frames += [frame(D.REWARDS, deck=tuple(deck), **kw) for _ in range(2)]
    frames = frames[:steps]
    return frames, [0] * steps


@pytest.mark.perf
@pytest.mark.skipif("PYTEST_XDIST_WORKER" in os.environ, reason="병렬 워커끼리 코어를 나눠 쓰면 1 ms 한도를 잴 수 없다: 직렬로 돌린다")
def test_overhead_on_a_1000_step_run(capsys):
    frames, actions = _synthetic_run()
    assert len(DC.chain_pairs(frames, actions, "ooc")[0]) >= 8
    base = [(_rag(24), np.ones(4), 49, False, 40.0)]
    payload = DC.run_payload(frames, actions, 8, "ooc", 0)
    with_det = [base[0] + (payload,)]

    def best(fn, reps=60):      # 최솟값: 다른 테스트 워커의 간섭을 뺀 코드 자체의 비용
        out = float("inf")
        for i in range(reps):
            t0 = time.perf_counter()
            fn()
            out = min(out, time.perf_counter() - t0)
        return out * 1e3

    chain = best(lambda: DC.run_payload(frames, actions, 8, "ooc", 0))
    pack = max(0.0, best(lambda: prep.pack_hazard(with_det), 400) - best(lambda: prep.pack_hazard(base), 400))
    with capsys.disabled():
        print(f"\n  L_det 1,000-step run: det_chain {chain:.3f} ms + pack_hazard {pack:.3f} ms = {chain + pack:.3f} ms")
    assert chain + pack < 1.0
