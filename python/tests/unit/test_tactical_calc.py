"""Rust 결정적 전술 계산기 트랙 B(ModelConfig.tactical_calc, sts2rl/tactical_calc.py, 설계서 `design_rust_calc_tactical_20261210.md`) + Gate 0-d 센서스 도구.

- 끈 설정: collate_ragged 결과가 비트 단위로 같고 블록은 None, 와이어·계약 지문·reset 요청이 예전과 같다
- 모델: 13,312 파라미터, 0 초기화, 0단계 항등(domain_calc 켬·끔 둘 다, forward_all·forward_actor·forward_infer), 기울기, 난수 보존
- 재개 5곳: switch_groups_of · TC_GROUP(dc 뒤) · MUON_DENY_PREFIX · load_resume_weights · _NEW_HEADS (합성 + 실물 v8000_full.pt 실제 재개 경로)
- CUDAGraphActorRunner CPU 패리티(0 아닌 tc 가중치), 와이어 u32 = 0/1, ADINFER2, 계약 지문 불변(기준 커밋 f342b24 에서 계산한 골든 값)
- tools/tactical_census.py: 합성 프레임·런 기록
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from tests.support.tactical_calc import (  # noqa: F401
    ROOT,
    _blob,
    _census,
    _frames27,
    _g,
    _restore_globals,
    attach_tc,
    make_body,
    make_net,
)


from sts2env import protocol as P  # noqa: E402
from sts2env.env import EngineError  # noqa: E402
from sts2env.protocol import TAC_CAND, TAC_GLOB, ActionKind  # noqa: E402
from sts2eval.contract import CAPS_RUST_ENVD, EpisodeKind, EvalContract, ResetSpec  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import optim_setup as O  # noqa: E402
from sts2rl import tactical_calc as TC  # noqa: E402
from sts2rl.ckpt_io import load_resume_weights  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from sts2rl.model import PolicyValueNet  # noqa: E402
from tests.support.domain import _obs  # noqa: E402
from tests.support.checkpoints import combat_frame  # noqa: E402
# 기준 커밋 f342b24(domain_calc·tc 둘 다 없는 코드)에서 같은 입력으로 계산한 계약 지문(골든): tactical_calc 가 꺼져 있으면 지문이 비트 단위로 같아야 한다
GOLDEN_FP = {"dc0": "c9cf1eb8c23f0ba5", "dc1": "bc753435a1cd991a", "v8000": "19ec843e41feee06"}


@pytest.mark.unit
def test_off_instances_have_unchanged_dict():
    """꺼진 설정: Obs·Ragged 인스턴스의 __dict__ 에 tac 키가 없다(리팩터 게이트가 vars() 로 해시하는 값이 예전과 같다). 켜면 키가 생긴다."""
    obs, modes = _obs()
    assert not ({"tac_glob", "tac_cand"} & set(vars(obs[0]))) and not ({"tac_glob", "tac_cand"} & set(vars(Ragged.from_obs(obs, modes))))
    assert obs[0].tac_glob is None and Ragged.from_obs(obs, modes).tac_cand is None
    on = attach_tc(obs)
    assert {"tac_glob", "tac_cand"} <= set(vars(on[0])) and {"tac_glob", "tac_cand"} <= set(vars(Ragged.from_obs(on, modes)))
    assert dataclasses.replace(on[0], tac_glob=None, tac_cand=None).tac_glob is None


@pytest.mark.unit
def test_ragged_ops_carry_blocks():
    obs, modes = _obs()
    obs = attach_tc(obs, seed=5)
    r = Ragged.from_obs(obs, modes)
    idx = np.array([4, 0, 2])
    s = r.select(idx)
    assert np.array_equal(s.tac_glob, r.tac_glob[idx])
    assert np.array_equal(s.tac_cand, np.concatenate([obs[i].tac_cand for i in idx]))
    both = Ragged.concat([r.select(np.arange(3)), r.select(np.arange(3, len(obs)))])
    assert np.array_equal(both.tac_glob, r.tac_glob) and np.array_equal(both.tac_cand, r.tac_cand)
    with pytest.raises(ValueError):
        Ragged.concat([r, Ragged.from_obs(_obs()[0], modes)])
    assert np.array_equal(r.drop_kind(int(P.TokenKind.FUTURE_CONTENT)).tac_glob, r.tac_glob)
    # 局外 주의 확장(attend=True)이 보스 기록을 보충해도 블록은 그대로 배치된다
    b = collate_ragged(r, attend=True, tactical_calc=True, dedup="off")
    has_glob = np.array([(o.tok_ints[:, 0] == int(P.TokenKind.GLOBAL)).any() for o in obs])      # 전역 기록이 없는 프레임은 glob_tc 행도 없다
    assert np.array_equal(b.cand_tc, r.tac_cand) and np.array_equal(b.glob_tc, r.tac_glob[has_glob])
    # 국면 뷰(deck_view)는 영 블록
    v = FEAT.deck_view(obs[1])
    assert v.tac_glob is not None and not v.tac_glob.any() and v.tac_cand.shape == (0, TAC_CAND)
    Ragged.from_obs([obs[0], v], np.array([1, 1]))


@pytest.mark.unit
def test_dedup_violations_checker():
    from tests.support.frames import strikes_frame
    f = attach_tc([strikes_frame(4, 4)], seed=1)[0]
    r0 = Ragged.from_obs([f], np.ones(1))
    cls = FEAT.dedup_classes(r0, "all")
    assert list(cls[:4]) == [0, 0, 0, 0]                                 # 같은 일격 네 장은 한 묶음
    c = f.tac_cand.copy()
    c[1:4] = c[0]                                                        # 대표 행과 같은 블록이면 위반 0
    assert TC.dedup_violations(Ragged.from_obs([dataclasses.replace(f, tac_cand=c)], np.ones(1))) == 0
    c[2, 4] += 0.5                                                       # 같은 묶음인데 블록이 다르면 정보가 조용히 사라진다
    assert TC.dedup_violations(Ragged.from_obs([dataclasses.replace(f, tac_cand=c)], np.ones(1))) == 1


@pytest.mark.unit
def test_block_masking_and_drop():
    g = np.arange(2 * TAC_GLOB, dtype=np.float32).reshape(2, TAC_GLOB) + 1
    c = np.arange(3 * TAC_CAND, dtype=np.float32).reshape(3, TAC_CAND) + 1
    kind = np.array([ActionKind.PLAY_CARD, ActionKind.USE_POTION, ActionKind.END_TURN])
    gz, cz = TC.zero_blocks(g, c, kind, ("survive",))
    assert not gz[:, 2:11].any() and (gz[:, 11:] == g[:, 11:]).all() and (gz[:, :2] == g[:, :2]).all()
    assert not cz[:, 5:10].any() and (cz[:, 10:] == c[:, 10:]).all() and (g == np.arange(2 * TAC_GLOB).reshape(2, -1) + 1).all()
    gz, cz = TC.zero_blocks(g, c, kind, ("potion_rows",))
    assert not cz[1].any() and (cz[0] == c[0]).all() and (cz[2] == c[2]).all() and (gz == g).all()
    gz, cz = TC.zero_blocks(g, c, kind, ("dominion_emb",))
    assert not gz[:, 23].any() and (gz[:, :23] == g[:, :23]).all()
    gz, cz = TC.zero_blocks(g, c, kind, ("all",))
    assert not gz.any() and not cz.any()
    gz, cz = TC.zero_blocks(g, c, kind, ("dominion_corr", "kill"))
    assert not gz[:, [3, 21, 22, 11, 12, 13, 14, 15]].any() and not cz[:, [3, 4, 6, 10, 11, 12, 13]].any()
    with pytest.raises(ValueError, match="알 수 없는"):
        TC.check_blocks(["nope"])
    # collate 의 tc_zero 는 같은 결과(배치 안)
    obs, modes = _obs()
    r = Ragged.from_obs(attach_tc(obs), modes)
    b0 = collate_ragged(r, tactical_calc=True)
    bz = collate_ragged(r, tactical_calc=True, tc_zero=("all",))
    assert not bz.glob_tc.any() and not bz.cand_tc.any() and b0.glob_tc.any()
    # 프레임 드롭
    off = np.array([0, 3, 5])
    gd, cd = TC.drop_frames(np.ones((2, TAC_GLOB), np.float32), np.ones((5, TAC_CAND), np.float32), np.array([0, 3, 5]), 0.999999, np.random.default_rng(0))
    assert not gd.any() and not cd.any()
    gd, cd = TC.drop_frames(np.ones((2, TAC_GLOB), np.float32), np.ones((5, TAC_CAND), np.float32), np.array([0, 3, 5]), 0.0, np.random.default_rng(0))
    assert gd.all() and cd.all()
    with pytest.raises(ValueError):
        TC.drop_frames(g, c, off, 1.0, np.random.default_rng(0))


@pytest.mark.unit
def test_dominion_index_clamps_and_padding_contributes_zero():
    m = TC.TacticalCalcProj(8)
    with torch.no_grad():
        m.dom.weight.copy_(torch.arange(13 * 8, dtype=torch.float32).reshape(13, 8))
        m.dom.weight[0].zero_()
    g = torch.zeros(4, 24)
    g[:, 23] = torch.tensor([0.0, 3.0, 12.4, 99.0])                   # 0, 3, 반올림 12, 범위 밖은 12 로 자른다
    out = m.glob_add({"glob_tc": g}, torch.float32)
    assert not out[0].any() and torch.equal(out[1], m.dom.weight[3]) and torch.equal(out[2], m.dom.weight[12]) and torch.equal(out[3], m.dom.weight[12])


# ================================================================ 3. 옵티마이저·재개 5곳

@pytest.mark.unit
def test_five_hooks_unit():
    base = {"public_value_head": True, "value_hl": True, "public_value_hl": True, "domain_calc": True}
    assert O.switch_groups_of(base)[-1] == "dc"
    assert O.switch_groups_of({**base, "tactical_calc": 1})[-2:] == ["dc", "tc"]           # 1. dc 뒤 맨 끝
    assert O.switch_groups_of({**base, "domain_calc": False, "tactical_calc": 1})[-2:] == ["pub_hl", "tc"]
    assert O.switch_groups_of({**base, "tactical_calc": 0}) == O.switch_groups_of(base)
    assert O.TC_GROUP[0] == "tc" and "tc" not in {n for n, _ in O.SWITCH_GROUPS}
    assert "tc." in O.muon_deny()[0]                                                       # 3. Muon 제외
    from sts2rl.model_state import _NEW_HEADS
    assert _NEW_HEADS["tc."] is None                                                      # 5. 새 헤드
    net = make_net(0, dc=True, tc=1)
    cfg = dataclasses.replace(TrainConfig(), model=net.cfg, optimizer="muon")
    plan = O.plan_ownership(net, cfg, 0)                                                   # 2. 소유권 표
    assert plan.group_names()[-3:] == ("pub_hl", "dc", "tc") and plan.switch_layout[-3:] == ("pub_hl", "dc", "tc")
    assert set(dict(plan.layout)["tc"]) == {"tc.glob.weight", "tc.cand.weight", "tc.dom.weight"}
    assert set(dict(plan.layout)["dc"]) == {"dc.glob.weight", "dc.cand.weight"}
    assert not any(n.startswith("tc.") for n, _ in plan.muon_items)
    assert all(plan.stepper[n] == O.MAIN for n in ("tc.glob.weight", "tc.cand.weight", "tc.dom.weight"))
    # 꼬리 밖에 두면 재개 정렬이 SystemExit
    sd = {"state": {}, "param_groups": [{"params": [0]}, {"params": [1]}, {"params": [2]}]}
    with pytest.raises(SystemExit):
        O.align_opt_groups(sd, ["pub_hl", "dc"], ["pub_hl", "tc", "dc"], [1, 1, 1, 1])        # 음성 대조: tc 를 dc 앞에
    with pytest.raises(SystemExit):
        O.align_opt_groups(sd, ["pub_hl", "dc"], ["tc", "pub_hl", "dc"], [1, 1, 1, 1])
    O.align_opt_groups(sd, ["pub_hl", "dc"], ["pub_hl", "dc", "tc"], [1, 1, 1, 1])
    # 4. load_resume_weights: 허용 누락(tc.*) / 반대(망에 없고 검사점에 있으면 버림) / 그 밖의 누락은 RuntimeError
    off = make_net(0, dc=True, tc=0)
    blob = {"state": off.state_dict(), "config": {"model": dataclasses.asdict(off.cfg)}}
    on = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval()
    load_resume_weights(on, blob)
    drop = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=0)).eval()
    load_resume_weights(drop, {"state": on.state_dict(), "config": {"model": dataclasses.asdict(on.cfg)}})      # tc. 층을 버린다
    broken = {k: v for k, v in blob["state"].items() if k != "act_emb.weight"}          # tc.* 가 아닌 다른 키가 빠지면 여전히 거부
    with pytest.raises(RuntimeError, match="체크포인트 불일치"):
        load_resume_weights(PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval(), {**blob, "state": broken})
    # 수정 4 없이 적재하면(strict=False 그대로) 누락 집합이 허용 집합과 달라 RuntimeError 가 난다는 것을 재현한다
    missing, unexpected = PolicyValueNet(dataclasses.replace(off.cfg, tactical_calc=1)).eval().load_state_dict(blob["state"], strict=False)
    assert set(missing) == {"tc.glob.weight", "tc.cand.weight", "tc.dom.weight"} and not unexpected and set(missing) != set()


@pytest.mark.unit
def test_contract_fingerprint_invariant_when_off():
    """tactical_calc=0 이면 기존 지문이 기준 커밋 f342b24 에서 계산한 값과 비트 단위로 같다(골든)."""
    for dc in (False, True):
        c = EvalContract.from_checkpoint(_blob(dc))
        assert c.fingerprint() == GOLDEN_FP[f"dc{int(dc)}"]
        assert "tactical_calc" not in c.as_dict() and "tc_zero" not in c.as_dict()
        assert c.collate_kwargs() == {"attend": c.attend, "dedup": c.dedup, "xmem": c.xmem, "domain_calc": dc}
        req = EvalContract.from_checkpoint(_blob(dc, 0, "FOOL")).reset_request(ResetSpec(EpisodeKind.RUN, "SEED000001", game_mode="dread"), CAPS_RUST_ENVD)
        assert "tactical_calc" not in req
    # 키가 없던 옛 config(tactical_calc 필드가 생기기 전)도 같다
    blob = _blob(True)
    del blob["config"]["model"]["tactical_calc"]
    assert EvalContract.from_checkpoint(blob).fingerprint() == GOLDEN_FP["dc1"]


@pytest.mark.unit
def test_wire_decode_batch_off_and_on():
    from sts2env.rust_collector import decode_batch
    frames = attach_tc(_frames27(), seed=9)
    ids = [5, 2, 7]
    plain = make_body(frames, ids)
    # u32 = 0(끔): 예전과 같은 본문이 그대로 해석되고 블록은 없다
    for i, o in decode_batch(plain, set(ids)):
        k = ids.index(i)
        assert o.tac_glob is None and o.tac_cand is None
        np.testing.assert_array_equal(o.tok_ints, frames[k].tok_ints)
        np.testing.assert_array_equal(o.cand_ints, frames[k].cand_ints)
    # u32 = 1(켬): 합성 glob_tc + cand_tc 구획
    g = np.stack([f.tac_glob for f in frames])
    c = np.concatenate([f.tac_cand for f in frames])
    body = make_body(frames, ids, section=(g, c))
    got = dict(decode_batch(body, set(ids), tactical_calc=True))
    for k, i in enumerate(ids):
        np.testing.assert_array_equal(got[i].tac_glob, frames[k].tac_glob)
        np.testing.assert_array_equal(got[i].tac_cand, frames[k].tac_cand)
        assert got[i].tac_glob.dtype == np.float32 and got[i].tac_cand.shape == (len(frames[k].cand_ints), TAC_CAND)
    # 와이어 스위치 불일치·변형은 즉시 명시적 오류
    with pytest.raises(EngineError, match="invalid Rust format 27"):
        decode_batch(body, set(ids), tactical_calc=False)              # 끈 쪽에 구획이 오면 예전과 같은 오류
    with pytest.raises(EngineError, match="extension sections"):
        decode_batch(plain, set(ids), tactical_calc=True)              # 켠 쪽에 구획이 없다(옛 바이너리)
    with pytest.raises(EngineError, match="extension sections"):
        decode_batch(make_body(frames, ids, section=(g, c), n_ext=2), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="tag"):
        decode_batch(make_body(frames, ids, section=(g, c), tag=b"TAC2"), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="width"):
        decode_batch(make_body(frames, ids, section=(g, c), widths=(TAC_GLOB, 15)), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="byte count"):
        decode_batch(make_body(frames, ids, section=(g, c), nbytes=12), set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="truncated|payload|invalid"):
        decode_batch(body[:-4], set(ids), tactical_calc=True)
    with pytest.raises(EngineError, match="invalid Rust format 27"):
        decode_batch(body + b"\0", set(ids), tactical_calc=True)
    bad = g.copy(); bad[1, 3] = np.nan
    with pytest.raises(EngineError, match="payload"):
        decode_batch(make_body(frames, ids, section=(bad, c)), set(ids), tactical_calc=True)


@pytest.mark.unit
def test_single_frame_extra_tac_parse():
    g = np.arange(TAC_GLOB, dtype=np.float32)
    c = np.ones((2, TAC_CAND), np.float32)
    pg, pc = P.parse_tac({"ver": 1, "g": g.tolist(), "c": c.tolist()}, 2)
    assert np.array_equal(pg, g) and np.array_equal(pc, c)
    assert P.parse_tac({"ver": 1, "g": g.tolist(), "c": []}, 0)[1].shape == (0, TAC_CAND)
    for bad in ({"ver": 2, "g": g.tolist(), "c": c.tolist()}, {"ver": 1, "g": g[:5].tolist(), "c": c.tolist()}, {"ver": 1, "g": g.tolist(), "c": c[:1].tolist()}):
        with pytest.raises(ValueError):
            P.parse_tac(bad, 2)


@pytest.mark.unit
def test_frame_guard_checks_blocks():
    from sts2eval.envpool import FrameGuard, FrameGuardError
    from sts2eval.contract import EpisodeKind
    c1 = EvalContract.from_checkpoint(_blob(False, 1))
    fg = FrameGuard(c1)
    o = attach_tc([combat_frame(3, fmt=27)])[0]
    fg.check(o, int(EpisodeKind.RUN))
    with pytest.raises(FrameGuardError, match="전술 확장 블록"):
        fg.check(dataclasses.replace(o, tac_glob=None, tac_cand=None), int(EpisodeKind.RUN))
    FrameGuard(EvalContract.from_checkpoint(_blob(False, 0))).check(dataclasses.replace(o, tac_glob=None, tac_cand=None), int(EpisodeKind.RUN))


# ================================================================ 7. 설정·교사·기타 배선

@pytest.mark.unit
def test_train_config_flags_and_teacher():
    base = ["--env-backend", "rust", "--eval-runs", "0"]
    cfg = TrainConfig.from_args(base + ["--model-tactical-calc", "1", "--tac-drop-p", "0.05"])
    assert cfg.model.tactical_calc == 1 and cfg.tac_drop_p == 0.05
    assert TrainConfig.from_args([]).model.tactical_calc == 0 and TrainConfig.from_args([]).tac_drop_p == 0.0
    for argv in (["--model-tactical-calc", "1", "--eval-runs", "0"],                       # C# 백엔드에는 블록이 없다
                 ["--env-backend", "rust", "--model-tactical-calc", "1"],                  # 학습 중 평가기는 C# 엔진: 블록이 없다
                 base + ["--tac-drop-p", "0.05"],                                           # 블록 없는 망에는 드롭이 무의미
                 base + ["--model-tactical-calc", "2"],
                 base + ["--model-tactical-calc", "1", "--tac-drop-p", "1.0"]):
        with pytest.raises(SystemExit):
            TrainConfig.from_args(argv)
    from sts2rl.ckpt_io import build_teacher
    net = make_net(0, tc=0)
    FEAT.TACTICAL_CALC = True
    build_teacher({"config": {"model": dataclasses.asdict(net.cfg)}, "state": net.state_dict()}, dataclasses.replace(net.cfg, tactical_calc=1), "cpu")
    assert FEAT.TACTICAL_CALC is True                                                      # 교사 생성이 학생의 조립 전역값을 바꾸지 않는다
    with pytest.raises(SystemExit):
        build_teacher({"config": {"model": {**dataclasses.asdict(net.cfg), "tactical_calc": 1}}, "state": {}}, net.cfg, "cpu")


def _turn(c, t, hp=50, mhp=80, ss=False, v=0.5, **g):
    return {"c": c, "t": t, "hp": hp, "mhp": mhp, "g": _g(**g), "ss": ss, "v": v, "n": 3}


def _run(win=False, died=True, turns=(), last=0, **kw):
    return {"win": win, "stuck": False, "floor": 10, "act": 1, "died_in_combat": died, "last_combat": last, "turns": list(turns), "by_dom": {}, "frames": 3, **kw}


@pytest.mark.unit
def test_census_classify_runs():
    T = _census()
    # 놓친 생존 계획(카드 계획이 있었는데 사망): eot_lethal=0, 한 스텝 생존 없음 → 다중 카드
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.4, g8=0.0), _turn(0, 1, g2=1.6, g8=0.0, ss=False)]))
    assert f["miss_survival_plan"] and f["miss_survival_multi"] and not f["miss_potion_save"] and not f["miss_kill_all"]
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.6, g8=0.0, ss=True)]))
    assert f["miss_survival_plan"] and not f["miss_survival_multi"]
    # 포션으로만 살 수 있었음
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.6, g8=1.0, g10=1.0)]))
    assert f["miss_potion_save"] and not f["miss_survival_plan"]
    # 어쩔 수 없는 사망: 계획 없음, 포션도 소용없음
    f = T.classify_run(_run(turns=[_turn(0, 0, g2=1.6, g8=1.0, g10=0.0)]))
    assert not any(v for k, v in f.items() if k != "died_in_combat")
    # 놓친 전체 처치: 앞선 턴에서 kill_all=1 이었는데 전투가 끝나지 않고 사망. 다른 전투의 턴은 세지 않는다
    f = T.classify_run(_run(last=1, turns=[_turn(0, 0, g11=1.0, g8=1.0), _turn(1, 0, g11=1.0, g8=1.0), _turn(1, 1, g8=1.0)]))
    assert f["miss_kill_all"] and not f["miss_survival_plan"]
    f = T.classify_run(_run(last=1, turns=[_turn(0, 0, g11=1.0, g8=1.0), _turn(1, 0, g8=1.0)]))
    assert not f["miss_kill_all"]
    f = T.classify_run(_run(last=0, turns=[_turn(0, 0, g11=0.0, g12=1.0, g8=1.0)]))
    assert f["miss_potion_kill"] and not f["miss_kill_all"]
    # Dread 교정 치명: 교정 손실 ≥ HP, 교정을 뺀 손실 < HP(2열 − 3열 × 최대 HP / HP)
    f = T.classify_run(_run(turns=[_turn(0, 0, hp=40, mhp=80, g2=1.2, g3=0.2, g8=1.0, g21=0.2)]))     # 1.2 − 0.2 × 2 = 0.8
    assert f["dread_corrected_lethal"]
    f = T.classify_run(_run(turns=[_turn(0, 0, hp=40, mhp=80, g2=1.2, g3=0.0, g8=1.0)]))
    assert not f["dread_corrected_lethal"]
    # 승리·전투 밖 사망은 모두 False
    assert not any(T.classify_run(_run(win=True, died=False, turns=[_turn(0, 0, g8=0.0)])).values())


@pytest.mark.unit
def test_census_verdict_no_go_and_go():
    T = _census()
    rng = np.random.default_rng(0)
    # 드문 놓침: 1000런 중 2런(0.2% < 0.5%), 잔차에 블록 정보 없음 → NO-GO
    runs = []
    for i in range(1000):
        died = i % 3 == 0
        turns = [_turn(0, t, g2=float(rng.uniform(0, 1)), g8=1.0, v=float(rng.uniform(0.3, 0.7))) for t in range(3)]
        runs.append(_run(win=not died, died=died, turns=turns))
    runs[0]["turns"][-1]["g"][8] = 0.0
    runs[3]["turns"][-1]["g"][11] = 1.0
    s = T.analyze(runs)
    assert s["runs"] == 1000 and s["missed"]["survival_or_kill_union"]["n"] == 2 and abs(s["gate"]["missed_union_rate"] - 0.002) < 1e-12
    assert s["gate"]["verdict"] == "NO-GO" and s["info_gain"]["delta_r2"] is not None and s["info_gain"]["delta_r2"] < T.THRESH_R2
    # 흔한 놓침: 런의 2% → GO
    for i in range(0, 60, 3):
        runs[i]["turns"][-1]["g"][8] = 0.0
    s2 = T.analyze(runs)
    assert s2["missed"]["survival_or_kill_union"]["rate"] >= 0.01 and s2["gate"]["verdict"].startswith("GO")
    assert "NO-GO" not in T.render(s2) and "NO-GO" in T.render(s)


@pytest.mark.unit
def test_census_info_gain_detects_explained_residual():
    T = _census()
    rng = np.random.default_rng(1)
    runs = []
    for i in range(400):
        x = float(rng.uniform(0, 1))
        win = rng.random() < 0.3 + 0.5 * x                  # 승패가 블록 열 하나(g4)에 의존, V_pub 은 그것을 모른다
        runs.append(_run(win=bool(win), died=not win, turns=[_turn(0, 0, g4=x, g8=1.0, v=0.5)]))
    ig = T.info_gain(runs)
    assert ig["delta_r2"] > 0.05 and ig["n_turns"] == 400
    flat = [_run(win=bool(rng.random() < 0.5), turns=[_turn(0, 0, g4=float(rng.uniform()), g8=1.0, v=0.5)]) for _ in range(400)]
    assert T.info_gain(flat)["delta_r2"] < 0.02
    assert T.info_gain(runs[:10])["delta_r2"] is None                   # 표본이 작으면 건너뛴다


@pytest.mark.unit
def test_census_seeds_deterministic_and_outside_pools():
    T = _census()
    a, b = T.census_seeds(50), T.census_seeds(50)
    assert a == b and len(set(a)) == 50 and all(len(s) == 10 for s in a)
    assert T.census_seeds(10, start=50) != a[:10] and not (set(a) & T.pool_seeds())
    assert T.census_seeds(5, exclude={a[0]})[0] != a[0]
