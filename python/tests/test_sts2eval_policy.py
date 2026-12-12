"""sts2eval 절편 1A(계약·단일 로더·PolicyRunner·정밀도)와 레거시 가드 2건(W1-7)의 Fast Gate.

  PYTHONPATH=python pytest -q python/tests/test_sts2eval_policy.py

설계서: research_notes/fable_eval_bridge_refactor_design_20261207.md §4.2·§4.3·§6.1·§6.4.
- G1-a 로더 동치: load_policy의 state_dict를 ability_test.load_net·직접 키 선택과 비트 비교(합성 체크포인트 4종 + 선택적 실제 체크포인트)
- G1-b 전방 동치(CPU): PolicyRunner(fp32_strict)와 기준 경로(명시 옵션 collate_ragged + net(batch))의 최대 절대 오차 0.0
- G1-e 부정 대조: 사유 없는 계약 변경, 경로 요약 없는 지도 프레임, 중복 제거 불일치, 모드 없는 런 프레임, bf16 격자 값, 없는 가중치 변형
  (일곱 번째 "없는 dotnet"은 절편 1B의 sts2env/runtime.py 소관이라 그 테스트(G1-f)에서 다룬다)
- W1-7: collate_ragged 진입부의 런 전용 결정 검사, PolicyValueNet.forward·_encode_checked의 action_dedup 대조
선택적 실제 체크포인트: STS2_EVAL_REAL_INFER(추론용 .pt), STS2_EVAL_REAL_FULL(전체 latest.pt). 없으면 알려진 백업 경로를 쓰고, 그것도 없으면 건너뛴다.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from sts2env.protocol import CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_PRIV, ActionKind, DecisionKind, Obs, TokenKind, Zone  # noqa: E402
from sts2eval import (CAPS_CSHARP, CAPS_RUST_ENVD, GREEDY, MERGED, CapabilityError, ContractError, EpisodeKind, EvalContract,  # noqa: E402
                      FrameError, Limits, LoadError, PolicyRunner, Precision, PrecisionError, ResetSpec, Sample,
                      assert_not_bf16_grid, load_policy)
from sts2rl import features  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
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


# ================================================================ G1-a 로더 동치

@pytest.mark.integration
@pytest.mark.parametrize("vocab_n", [VOCAB, VOCAB - 40])
def test_g1a_infer_file_matches_ability_test(ckpt, vocab_n):
    p = ckpt(vocab_n=vocab_n)
    lp = load_policy(p)
    ref, _ = _ability_test().load_net(str(p))
    assert_same_state(lp.net, ref)
    assert lp.provenance["file_kind"] == "infer" and lp.provenance["weights"] == "state"
    assert lp.provenance["vocab_unk_rows"] >= 0 and len(lp.provenance["sha256"]) == 64
    assert lp.net.action_dedup == lp.contract.dedup == "off" and not lp.net.training


@pytest.mark.integration
@pytest.mark.parametrize("w", ["ema", "sf_x", "state"])
def test_g1a_full_checkpoint_variants_match_direct_selection(tmp_path, w):
    p = tmp_path / "latest.pt"
    blob = write_ckpt(p, small_net(value_hl=True), kind="full", vocab_n=VOCAB - 10)
    lp = load_policy(p, weights=w)
    # 직접 선택: ema는 train.build_teacher처럼 state 위에 덮어쓴다
    sel = {"ema": {**blob["state"], **blob["ema"]}, "sf_x": blob["sf_x"], "state": blob["state"]}[w]
    assert_same_state(lp.net, direct_net(blob, sel))
    assert lp.provenance["weights"] == w and lp.provenance["file_kind"] == "full"


@pytest.mark.integration
def test_g1a_variants_are_distinct_and_digests_differ(tmp_path):
    p = tmp_path / "latest.pt"
    write_ckpt(p, small_net(), kind="full")
    digs = {w: load_policy(p, weights=w).provenance["tensor_digest"] for w in ("ema", "sf_x", "state")}
    assert len(set(digs.values())) == 3


@pytest.mark.integration
@pytest.mark.parametrize("w", ["ema_state", "state"])
def test_g1a_actor_file(tmp_path, w):
    p = tmp_path / "weights.pt"
    blob = write_ckpt(p, small_net(), kind="actor")
    assert_same_state(load_policy(p, weights=w).net, direct_net(blob, blob[w]))


def _real(env, default):
    p = os.environ.get(env) or default
    return Path(p) if p and Path(p).exists() else None


REAL_INFER = _real("STS2_EVAL_REAL_INFER", str(Path.home() / "sts2/experiments/fool114/backup_run3/keep/v36500_ema.pt"))
REAL_FULL = _real("STS2_EVAL_REAL_FULL", str(Path.home() / "sts2/experiments/fool114/backup_run3/latest.pt"))


@pytest.mark.e2e
@pytest.mark.skipif(REAL_INFER is None, reason="실제 추론용 체크포인트 없음(STS2_EVAL_REAL_INFER)")
def test_g1a_real_infer_file():
    ref, _ = _ability_test().load_net(str(REAL_INFER))
    assert_same_state(load_policy(REAL_INFER).net, ref)


@pytest.mark.e2e
@pytest.mark.skipif(REAL_FULL is None, reason="실제 전체 체크포인트 없음(STS2_EVAL_REAL_FULL)")
def test_g1a_real_full_checkpoint_variants():
    blob = torch.load(REAL_FULL, map_location="cpu", weights_only=False)
    for w, sel in (("ema", {**blob["state"], **blob["ema"]}), ("sf_x", blob["sf_x"]), ("state", blob["state"])):
        assert_same_state(load_policy(REAL_FULL, weights=w).net, direct_net(blob, sel))


# ================================================================ G1-b 전방 동치(CPU 비트 동일)

NET_CASES = [
    ({}, {}),
    ({"public_value_head": True}, {}),
    ({"macro_attend": True}, {}),
    ({"value_hl": True, "combat_aux": True}, {"action_dedup": True, "action_dedup_scope": "all"}),
    ({"public_value_head": True, "value_hl": True, "public_value_hl": True, "survival_head": True}, {"action_dedup": True, "action_dedup_scope": "ooc"}),
    ({"xmem_attn": True, "xmem_layers": (0,)}, {}),
]


@pytest.mark.integration
@pytest.mark.parametrize("net_kw,cfg_kw", NET_CASES)
def test_g1b_forward_bitwise_vs_reference(ckpt, net_kw, cfg_kw):
    runner = PolicyRunner.from_checkpoint(ckpt(net_kw=net_kw, **cfg_kw))
    c = runner.contract
    frames, kinds = mixed()
    want = tuple(sorted(c.heads))
    out = runner.forward(frames, kinds, want=want)
    b = collate_ragged(Ragged.from_obs(frames, np.array([int(k) for k in kinds])), attend=c.attend, dedup=c.dedup, xmem=c.xmem)
    with torch.no_grad():
        lg, v = runner.net(b.to("cpu"))
        _, v_priv, _, extra = runner.net.forward_all(b.to("cpu"), private_value=True)
    assert out.logits.dtype == np.float32 and out.value.dtype == np.float32
    assert np.array_equal(out.logits, lg.float().numpy()) and np.array_equal(out.value, v.float().numpy())
    assert np.array_equal(out.extras["v"], v_priv.numpy())
    for k in ("v_pub", "v_pub_hl", "surv", "aux"):
        if k in want:
            assert np.array_equal(out.extras[k], extra[k].float().numpy()), k


@pytest.mark.integration
def test_g1b_globals_do_not_matter(ckpt, monkeypatch):
    """조립 옵션은 항상 계약에서 온 명시 인자다(I-2): features 전역값을 틀리게 바꿔도 결과가 같다."""
    runner = PolicyRunner.from_checkpoint(ckpt(net_kw={"macro_attend": True}, action_dedup=True))
    frames, kinds = mixed()
    o1 = runner.forward(frames, kinds)
    monkeypatch.setattr(features, "ATTEND", False)
    monkeypatch.setattr(features, "DEDUP", "off")
    monkeypatch.setattr(features, "XMEM", True)
    o2 = runner.forward(frames, kinds)
    assert np.array_equal(o1.logits, o2.logits) and np.array_equal(o1.value, o2.value)


@pytest.mark.unit
def test_act_select_modes(ckpt):
    runner = PolicyRunner.from_checkpoint(ckpt())
    frames, kinds = mixed()
    a, po = runner.act(frames, kinds)
    assert np.array_equal(a, po.logits.argmax(-1))
    am, _ = runner.act(frames, kinds, MERGED)
    assert am.shape == a.shape and all(0 <= x < f.num_actions for x, f in zip(am, frames))
    s1, _ = runner.act(frames, kinds, Sample(1.0, np.random.default_rng(3)))
    s2, _ = runner.act(frames, kinds, Sample(1.0, np.random.default_rng(3)))
    assert np.array_equal(s1, s2) and all(0 <= x < f.num_actions for x, f in zip(s1, frames))
    _, pp = runner.act(frames, kinds, GREEDY, want=("probs", "g"))
    assert np.allclose(pp.extras["probs"].sum(-1), 1.0, atol=1e-5) and pp.extras["g"].shape[0] == len(frames)


@pytest.mark.integration
def test_bf16_trunk_scalar_heads_off_grid(ckpt):
    """bf16_trunk: 트렁크는 bf16, 스칼라 헤드는 fp32 재계산 → 격자 가드 통과, fp32_strict와 가깝다(CPU autocast)."""
    p = ckpt(net_kw={"public_value_head": True, "survival_head": True})
    strict = PolicyRunner.from_checkpoint(p)
    bf = PolicyRunner.from_checkpoint(p, precision=Precision.BF16_TRUNK)
    frames = [combat_frame(1 + i % 4) for i in range(40)] + [select_frame()] * 8
    kinds = [KC] * 40 + [KR] * 8
    o_s, o_b = strict.forward(frames, kinds, want=("surv",)), bf.forward(frames, kinds, want=("v_pub", "surv"))
    assert bf._grid_next > 1                                    # 격자 검사를 실제로 했다
    assert np.isfinite(o_b.value).all() and np.abs(o_b.value - o_s.value).max() < 0.1
    assert np.array_equal(o_b.value, o_b.extras["v_pub"])


@pytest.mark.integration
def test_bf16_trunk_rejected_for_private_value_head(ckpt):
    with pytest.raises(PrecisionError):
        PolicyRunner.from_checkpoint(ckpt(), precision=Precision.BF16_TRUNK)
    bf = PolicyRunner.from_checkpoint(ckpt("p.pt", net_kw={"public_value_head": True}), precision="bf16_trunk")
    with pytest.raises(PrecisionError):
        bf.forward(*mixed(), want=("v",))


# ================================================================ 계약

@pytest.mark.unit
def test_contract_derivation_and_reset_matches_evaluator(tmp_path):
    p = tmp_path / "c.pt"
    blob = write_ckpt(p, small_net(), version=1000, manual_gold_start=500, manual_gold_span=2000)
    c = EvalContract.from_checkpoint(blob)
    assert (c.character, c.obs_format, c.route_summary, c.loop_cut, c.stall_turns, c.auto_gold) == ("IRONCLAD", FMT, True, True, 20, True)
    assert c.limits == Limits(run_steps=20000, combat_steps=TrainConfig().max_steps_combat, fight_steps=None, time_s=1800.0) and c.value_head == "v" and c.dedup == "off"
    # evaluator.py의 평가 reset 요청과 같은 딕셔너리
    tc = TrainConfig(); tc.route_summary, tc.loop_cut, tc.stall_turns, tc.eval_stall_turns = True, True, 8, 20
    lc = tc.cut_flags(evaluating=True)
    ev_run = {"mode": "run", "character": "IRONCLAD", "ascension": 10, "seed": "S1", "snapshots": True, "tag": 3, "route_summary": True, **lc}
    assert c.reset_request(ResetSpec(KR, seed="S1", tag=3), CAPS_CSHARP) == ev_run
    spec = {"encounter": "X"}
    assert c.reset_request(ResetSpec(KC, combat_spec=spec), CAPS_CSHARP) == {"mode": "combat", "spec": spec, **lc}
    # 전환 뒤 체크포인트: auto_gold=False, Rust는 거부
    blob2 = write_ckpt(tmp_path / "d.pt", small_net(), version=3000, manual_gold_start=500, manual_gold_span=2000)
    c2 = EvalContract.from_checkpoint(blob2)
    assert c2.reset_request(ResetSpec(KR, seed="S1"), CAPS_CSHARP)["auto_gold"] is False
    with pytest.raises(CapabilityError):
        c2.reset_request(ResetSpec(KR, seed="S1"), CAPS_RUST_ENVD)
    with pytest.raises(CapabilityError):        # Rust 어댑터는 풀만
        c.reset_request(ResetSpec(KR, seed="S1"), CAPS_RUST_ENVD)
    with pytest.raises(CapabilityError):
        c.reset_request(ResetSpec(KC, combat_spec=spec, branch=1), CAPS_RUST_ENVD)


@pytest.mark.unit
def test_contract_override_requires_reason_and_is_recorded(tmp_path):
    c = EvalContract.from_checkpoint(write_ckpt(tmp_path / "c.pt", small_net()))
    c2 = c.with_override(reason="부정 대조: 경로 요약 절제", route_summary=False)
    assert c2.route_summary is False and c2.overrides[0][0] == "route_summary" and c2.fingerprint() != c.fingerprint()
    assert c.fingerprint() == EvalContract.from_checkpoint(torch.load(tmp_path / "c.pt", weights_only=False)).fingerprint()
    c3 = c.with_override(reason="과거 결과와 비교", limits=Limits.ability_test_compat())
    assert c3.limits.run_steps == 6000 and c3.limits.time_s == 600.0
    with pytest.raises(ContractError):
        c.with_override(reason="x", bogus=1)
    with pytest.raises(ContractError):
        c.with_override(reason="x", value_head="v_pub")         # 이 체크포인트에 없는 헤드


@pytest.mark.unit
def test_contract_missing_fields_raise():
    with pytest.raises(ContractError):
        EvalContract.from_checkpoint({"obs_format": 27, "state": {}})
    blob = {"config": {"model": dataclasses.asdict(ModelConfig(d=32, layers=1, heads=2))}, "state": {}}
    with pytest.raises(ContractError):
        EvalContract.from_checkpoint(blob)


@pytest.mark.unit
def test_reset_spec_validation():
    with pytest.raises(TypeError):
        ResetSpec(1, seed="S")                                 # 정수 리터럴 금지
    with pytest.raises(ContractError):
        ResetSpec(KR)
    with pytest.raises(ContractError):
        ResetSpec(KC, seed="S")


# ================================================================ G1-e 부정 대조

@pytest.mark.unit
def test_g1e_1_contract_change_without_reason(tmp_path):
    c = EvalContract.from_checkpoint(write_ckpt(tmp_path / "c.pt", small_net()))
    with pytest.raises(TypeError):
        c.with_override(route_summary=False)                    # reason은 필수 키워드
    with pytest.raises(ContractError):
        c.with_override(reason="  ", route_summary=False)
    with pytest.raises(ContractError):
        dataclasses.replace(c, route_summary=False)            # 사유 없는 우회
    with pytest.raises(ContractError):
        dataclasses.replace(c, dedup="all", overrides=(("dedup", "all", ""),))
    with pytest.raises(ContractError):
        EvalContract(**{k: getattr(c, k) for k in ("character", "game_version", "obs_format", "route_summary", "loop_cut", "stall_turns",
                                                   "auto_gold", "dedup", "attend", "xmem", "value_head", "heads", "vocab_n", "limits")})


@pytest.mark.unit
def test_g1e_2_map_frame_without_route_summary(ckpt):
    runner = PolicyRunner.from_checkpoint(ckpt())
    runner.forward([map_frame(True)], [KR])
    with pytest.raises(FrameError):
        runner.forward([combat_frame(), map_frame(False)], [KC, KR])
    with pytest.raises(FrameError):                             # 관측 형식 불일치
        runner.forward([combat_frame(fmt=27)], [KC])


@pytest.mark.integration
def test_g1e_3_dedup_mismatch(ckpt):
    for net_kw in ({}, {"public_value_head": True}):
        lp = load_policy(ckpt(f"d{len(net_kw)}.pt", net_kw=net_kw, action_dedup=True))
        assert lp.net.action_dedup == "all"
        r = Ragged.from_obs([combat_frame()], np.array([0]))
        with torch.no_grad():
            lp.net(collate_ragged(r, dedup="all").to("cpu"))
            with pytest.raises(RuntimeError, match="action_dedup"):
                lp.net(collate_ragged(r).to("cpu"))             # dedup 생략 → 전역 기본 "off"
            with pytest.raises(RuntimeError, match="action_dedup"):
                lp.net.forward_infer(collate_ragged(r, dedup="off").to("cpu"))


@pytest.mark.unit
def test_g1e_4_run_frame_without_mode(ckpt):
    with pytest.raises(ValueError, match="런 전용"):
        collate_ragged(Ragged.from_obs([combat_frame(), map_frame()]))      # 모드 생략 → 전부 0
    runner = PolicyRunner.from_checkpoint(ckpt())
    with pytest.raises(TypeError):
        runner.forward([map_frame()], [1])                      # 정수 리터럴 금지
    with pytest.raises(ValueError):
        runner.forward([map_frame(), combat_frame()], [KR])     # 길이 불일치
    with pytest.raises(ValueError, match="런 전용"):
        runner.forward([map_frame()], [KC])                     # 과제 종류 혼동


@pytest.mark.unit
def test_g1e_5_bf16_grid_values(ckpt):
    x = torch.randn(256) * 0.3
    assert assert_not_bf16_grid(x, "fp32")
    with pytest.raises(PrecisionError):
        assert_not_bf16_grid(x.bfloat16().float(), "bf16")
    assert not assert_not_bf16_grid(x[:8].bfloat16().float(), "small")     # 표본 부족이면 검사하지 않음
    runner = PolicyRunner.from_checkpoint(ckpt(net_kw={"public_value_head": True}))
    runner.net.value_pub.register_forward_hook(lambda m, i, o: o.bfloat16().float())     # 헤드를 bf16에서 계산한 것처럼
    small = [combat_frame()] * 4
    runner.forward(small, [KC] * 4)                             # 표본 부족: 다음 배치로 미룸
    with pytest.raises(PrecisionError):
        runner.forward([combat_frame(1 + i % 4) for i in range(40)], [KC] * 40)


@pytest.mark.integration
def test_g1e_6_missing_weight_variant(tmp_path, ckpt):
    p = tmp_path / "latest.pt"
    blob = write_ckpt(p, small_net(), kind="full")
    with pytest.raises(LoadError):
        load_policy(p)                                          # 전체 체크포인트에서 auto 거부
    del blob["sf_x"]
    torch.save(blob, p)
    with pytest.raises(LoadError):
        load_policy(p, weights="sf_x")                          # 없는 변형: 폴백 없음
    with pytest.raises(LoadError):
        load_policy(ckpt(), weights="ema")                      # 추론용 파일에 ema 없음
    a = tmp_path / "weights.pt"
    write_ckpt(a, small_net(), kind="actor")
    with pytest.raises(LoadError):
        load_policy(a)                                          # 액터 파일도 변형 명시
    q = tmp_path / "compact.pt"
    torch.save({"format": "infer_only_v1"}, q)
    with pytest.raises(LoadError):
        load_policy(q)


# ================================================================ W1-7 레거시 가드

@pytest.mark.unit
@pytest.mark.parametrize("decision", [DecisionKind.SHOP, DecisionKind.REST_SITE, DecisionKind.TREASURE])
def test_w17_collate_run_only_decisions(decision):
    o = room_frame(decision)
    with pytest.raises(ValueError, match="런 전용"):
        collate_ragged(Ragged.from_obs([combat_frame(), o], np.array([0, 0])))
    collate_ragged(Ragged.from_obs([combat_frame(), o], np.array([0, 1])))
    # 전투 과제의 전투·보상류 결정, 런의 지도 결정은 통과
    collate_ragged(Ragged.from_obs([combat_frame(), select_frame()], np.array([0, 0])))
    collate_ragged(Ragged.from_obs([map_frame()], np.array([1])))


def _baseline_features():
    """수정 전(HEAD) features.py를 sts2rl 하위 모듈로 적재(상대 임포트 .greedy가 풀리도록)."""
    name = "sts2rl._w17_baseline_features"
    if name in sys.modules:
        return sys.modules[name]
    try:
        src = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:python/sts2rl/features.py"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    if b"def check_run_only" in src:        # 이미 커밋된 뒤: 가드 앞 커밋과 비교
        try:
            src = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "-S", "def check_run_only", "--", "python/sts2rl/features.py"],
                                 capture_output=True, check=True, text=True).stdout.strip()
            src = subprocess.run(["git", "-C", str(ROOT), "show", f"{src}~1:python/sts2rl/features.py"], capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__package__ = "sts2rl"
    sys.modules[name] = m
    exec(compile(src, "baseline_features.py", "exec"), m.__dict__)
    return m


@pytest.mark.integration
@pytest.mark.parametrize("attend,dedup,xmem", [(False, "off", False), (True, "off", False), (False, "all", True), (True, "ooc", False)])
def test_w17_collate_bitwise_unchanged(attend, dedup, xmem):
    base = _baseline_features()
    if base is None:
        pytest.skip("git으로 수정 전 features.py를 얻을 수 없다")
    frames = [combat_frame(), select_frame(), map_frame(), combat_frame(2), room_frame(DecisionKind.SHOP)] * 3
    modes = np.array([0, 1, 1, 1, 1] * 3)
    bn = collate_ragged(Ragged.from_obs(frames, modes), attend=attend, dedup=dedup, xmem=xmem)
    bb = base.collate_ragged(base.Ragged.from_obs(frames, modes), attend=attend, dedup=dedup, xmem=xmem)
    for k, v in bb.__dict__.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, getattr(bn, k)) and v.dtype == getattr(bn, k).dtype, k
        elif k == "groups":
            assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(v, bn.groups))
        else:
            assert v == getattr(bn, k), k


@pytest.mark.integration
def test_w17_model_guard_scope():
    net = small_net()
    r = Ragged.from_obs([combat_frame()], np.array([0]))
    with torch.no_grad():
        for dd in ("off", "all"):           # 속성이 없는 망(학습·수집)은 검사하지 않는다
            net(collate_ragged(r, dedup=dd).to("cpu"))
        net.action_dedup = "all"
        net.forward_all(collate_ragged(r, dedup="off").to("cpu"))      # 컴파일 경로는 건드리지 않음
        with pytest.raises(RuntimeError):
            net(collate_ragged(r, dedup="off").to("cpu"))


@pytest.mark.integration
def test_w17_infer_load_net_and_engine_override(ckpt):
    from sts2rl.infer import InferEngine, load_net
    net = load_net(str(ckpt(action_dedup=True, action_dedup_scope="ooc")))
    assert net.action_dedup == "ooc"
    r = Ragged.from_obs([combat_frame(), select_frame()], np.array([1, 1]))
    InferEngine(net).run(r)
    InferEngine(net, dedup="off").run(r)            # 명시 재정의(--no-action-dedup)는 그대로 동작
    assert net.action_dedup == "ooc"                # 재정의 뒤 원래 값으로 복원
    bare = small_net()
    InferEngine(bare, dedup="all").run(r)
    assert not hasattr(bare, "action_dedup")
    with pytest.raises(RuntimeError):               # 엔진 밖에서 조립한 배치의 불일치는 잡는다
        InferEngine(net).run_batch(collate_ragged(r, dedup="off"))
