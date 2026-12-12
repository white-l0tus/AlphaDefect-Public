"""제안 6 습관 개입 스위프(`design_proposal6_habit_sweep_20261209.md` 5.5절 체크리스트).

- 합성 Format-27 프레임: 습관 10종 17개 암의 술어 진리표·목표·대체 경로·순환 방지(T-F1·F4–F7), 추적 상태, 사망 분류
- 가짜 게임(PyDriver 위): 그림자 통과 동일성·무발동 동일성·`t == a*` 무개입·결정성·그림자-암 정합(T-I1–I5)
- 통계: `bh_fdr`·`holm`·`mcnemar_z`·단측 McNemar, 집계·처분·보고서 린트(T-S1–S4)
- 지문: 습관을 쓰지 않는 명세·계약의 지문 불변(T-I6), 훅 이름 분리와 재개 거부(T-I7), 가드레일(T-G1·G2)
- 실프레임·종단(엔진 필요, 없으면 건너뜀): 방 종류 상수·보스 직전 추적·3막 보스 좌표·격분 기록(T-F2·F3·F8·F9), 건너뛰기 재진입(T-F10),
  그림자 통과 = 훅 없는 실행(T-E1), 오케스트레이터 종단 실행

엔진 테스트는 `STS2_HEADLESS_DLL`·`STS2_BIN_DIR`로 본 체크아웃의 빌드를 가리키고, 공포 모드 체크포인트는 `STS2_TEST_DREAD_CKPT`(기본
`~/v5000_export/ckpt/dread_v6000_ema.pt`), 표준 모드는 `STS2_TEST_CKPT`(기본 `weights/files_v5/fool_ema_v24181.pt`)로 지정한다.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from sts2env.protocol import DecisionKind as D
from sts2env.protocol import TokenKind as T
from sts2eval import habits as H
from sts2eval.contract import EpisodeKind, EvalContract, ResetSpec
from sts2eval.driver_py import PyDriver
from sts2eval.report import lint_markdown
from sts2eval.sink import read_runs
from sts2eval.spec import parse_spec
from tests.support.habits import (
    HS,
    ROOT,
    _blob,
    sig,
)


@pytest.mark.e2e
def test_dread_cap_on_rust_envd():
    from sts2eval.contract import CAPS_CSHARP, CAPS_RUST_ENVD, Cap
    assert Cap.DREAD in CAPS_RUST_ENVD and CAPS_CSHARP - CAPS_RUST_ENVD == {Cap.ANY_CHARACTER, Cap.OBS_FORMAT, Cap.AUTO_GOLD_OFF, Cap.REPLAY,
                                                                              Cap.BRANCH, Cap.FIRST}
    c = EvalContract.from_checkpoint(_blob())
    req = c.reset_request(ResetSpec(EpisodeKind.RUN, "S", game_mode="dread"), CAPS_RUST_ENVD)
    assert req["game_mode"] == "dread" and req["character"] == "FOOL" and "replay" not in req
    sp = parse_spec({"name": "x", "backend": "rust-envd", "seeds": ["A"], "weights": "state", "game_mode": "dread"})
    assert sp.backend == "rust-envd" and sp.game_mode == "dread"


# ================================================================ 실프레임·종단(엔진 필요) ====

def _find_dread_ckpt() -> Path | None:
    for p in (os.environ.get("STS2_TEST_DREAD_CKPT"), Path.home() / "v5000_export/ckpt/dread_v6000_ema.pt"):
        if p and Path(p).is_file():
            return Path(p)
    return None


def _find_std_ckpt() -> Path | None:
    for p in (os.environ.get("STS2_TEST_CKPT"), ROOT / "weights/files_v5/fool_ema_v24181.pt", Path.home() / "sts2/AlphaDefect-Public/weights/files_v5/fool_ema_v24181.pt"):
        if p and Path(p).is_file():
            return Path(p)
    return None


def _engines() -> dict[str, bool]:
    from sts2env.runtime import RuntimeNotFound, find_dotnet, find_headless_dll, find_rust_envd
    out = {}
    for name, fs in (("csharp", (find_dotnet, find_headless_dll)), ("rust-envd", (find_rust_envd,))):
        try:
            for f in fs:
                f()
            out[name] = True
        except RuntimeNotFound:
            out[name] = False
    return out


ENG = _engines()
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:                                                                                       # pragma: no cover
    HAVE_TORCH = False


class Probe(H.Hook):
    """실프레임에서 상수·좌표를 모은다(읽기 전용). 방 종류 상수는 `지도 이동의 노드 종류 → 다음 프레임의 방 종류`로 확인한다."""
    name = "probe"

    def __init__(self):
        self.rooms = Counter()                  # (지도 노드 종류, 전투 프레임 방 종류) 등
        self.boss_coords = Counter()            # 3막 보스 전투 (h24, h25)
        self.enrage = []                        # (act, room, 층수, 적 생존)
        self.f11_bad = 0
        self.f11_n = 0
        self.pre = []                           # 보스 직전 지도 이동 이력
        self.rest_pre = []                      # (pre_boss, ROUTE_SUMMARY 행 수 목록)
        self.dread_dominion = set()

    def on_run_start(self, run):
        run.state[self.name] = {"track": H.Track(), "last_node": None, "moves": [], "after_move": None}

    def on_step(self, run, obs, out, a):
        st = run.state[self.name]
        tr = st["track"]
        h = obs.header
        g = H.glob(obs)
        if st["after_move"] is not None and obs.decision in (D.COMBAT, D.REST_SITE):
            self.rooms[(st["after_move"], int(g[H.G_ROOM]), obs.decision.name)] += 1
            st["after_move"] = None
        if obs.in_combat and int(h[H.H_ACT]) == 2 and int(g[H.G_ROOM]) == H.ROOM_BOSS:
            self.boss_coords[(int(h[H.H_WON]), int(h[H.H_LEFT]))] += 1
        if obs.in_combat:
            for j in H.alive_enemies(obs):
                e = H.enemy_power(obs, j, "POWER.ENRAGE_POWER")
                if e > 0:
                    self.enrage.append((int(h[H.H_ACT]), int(g[H.G_ROOM]), e))
            for k in H.cands_of_kind(obs, H.K_END):
                self.f11_n += 1
                self.f11_bad += abs((float(h[H.H_HP]) - float(obs.cand_feats[k, H.C_LOSS])) - float(obs.cand_feats[k, H.C_LEFT])) > 1e-3
        if obs.decision == D.REST_SITE:
            rs = [int(obs.tok_feats[j, 0]) for j in np.flatnonzero(obs.tok_ints[:, 0] == int(T.ROUTE_SUMMARY))]
            self.rest_pre.append((bool(tr.pre_boss), rs, int(h[H.H_ACT]), H.room_type(obs)))
        if obs.decision == D.MAP and H.cand_kind(obs, a) == H.K_MAP:
            node = int(obs.cand_ints[a, 1])
            st["after_move"] = H.tok_name(obs, node)
            boss = H.map_boss_row(obs)
            row = int(obs.tok_feats[node, 0])
            st["moves"].append((H.tok_name(obs, node), row, boss, int(h[H.H_ACT])))
        tr.update(obs, a)
        if obs.decision == D.MAP and H.cand_kind(obs, a) == H.K_MAP:
            st["moves"][-1] += (tr.pre_boss,)

    def on_run_end(self, run, final, result):
        self.pre.append(run.state[self.name]["moves"])
        return {}


def _run_real(backend, mode, ckpt, seeds, hooks, *, weights="state", envs=4):
    from sts2eval import PolicyRunner, load_policy, open_pool
    lp = load_policy(ckpt, weights=weights)
    runner = PolicyRunner(lp.net, lp.contract, provenance=lp.provenance)
    pool = open_pool(backend, envs, lp.contract)
    try:
        drv = PyDriver(pool, runner, lp.contract.limits, arm="greedy", hooks=hooks, keep_actions=True)
        return {r["key"]["seed"]: r for r in drv.run([ResetSpec(EpisodeKind.RUN, s, game_mode=mode) for s in seeds])}
    finally:
        pool.close()


REAL = [("rust-envd", "dread"), ("csharp", "dread"), ("rust-envd", "standard"), ("csharp", "standard")]
DREAD_SEEDS = ["DR0", "DR1", "DR2", "DR3", "DR4", "DR5", "DR6", "DR7"]
STD_SEEDS = ["W1INT0", "W1INT1", "W1INT2", "W1INT3"]


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend,mode", REAL)
def test_real_frames_constants_and_coordinates(backend, mode):
    """T-F2(방 종류 상수), T-F3(보스 직전 추적), T-F8(3막 보스 좌표), T-F9(격분 기록), f11 = 체력 − f10."""
    ck = _find_dread_ckpt() if mode == "dread" else _find_std_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")
    seeds = DREAD_SEEDS if mode == "dread" else STD_SEEDS
    pr = Probe()
    recs = _run_real(backend, mode, ck, seeds, [pr])
    assert len(recs) == len(seeds) and all(r["result"]["err"] is None for r in recs.values())
    # T-F2: 지도에서 고른 노드 종류 → 그 뒤 처음 나온 전투·휴식 프레임의 방 종류 상수
    want = {"MAPNODE:Monster": 1, "MAPNODE:Elite": 2, "MAPNODE:Boss": 3, "MAPNODE:RestSite": 7}
    seen = {n: {room for (nn, room, dec) in pr.rooms if nn == n} for n in want}
    for n, c in want.items():
        if seen[n]:
            assert seen[n] == {c}, (n, seen[n], dict(pr.rooms))
    assert H.ROOM_MONSTER == 1 and H.ROOM_ELITE == 2 and H.ROOM_BOSS == 3 and H.ROOM_REST == 7
    assert seen["MAPNODE:Monster"] and seen["MAPNODE:RestSite"] and seen["MAPNODE:Boss"], dict(pr.rooms)
    # 휴식 프레임의 방 종류는 항상 7
    assert {r[3] for r in pr.rest_pre} <= {7}
    # f11 = 체력 − f10(턴 종료 후보)
    assert pr.f11_n > 100 and pr.f11_bad == 0
    # T-F3: 보스 직전 지도 이동 다음의 이동은 보스 노드이고, 그렇지 않은 이동 다음은 보스가 아니다(보스 행은 지도 프레임의 MAPNODE:Boss 기록)
    n_pre = 0
    for moves in pr.pre:
        for cur, nxt in zip(moves, moves[1:] + [None]):
            name, row, boss, act, pre = cur
            assert boss is not None and pre == (row + 1 == boss)
            if nxt is not None and nxt[3] == act:
                assert (nxt[0] == "MAPNODE:Boss") == pre or row + 1 != boss, (cur, nxt)
                if pre:
                    assert nxt[0] == "MAPNODE:Boss"
            n_pre += pre
    assert n_pre > 0
    # 보스 직전 추적 상태가 참인 휴식 프레임이 있으면 ROUTE_SUMMARY(있다면)의 보스까지 남은 행이 0이다
    for pre, rs, act, room in pr.rest_pre:
        if pre and rs:
            assert max(rs) <= 1, (rs,)
    # T-F8: 3막 보스 좌표는 1보스 (0, 2), 2보스 (1, 1)
    assert set(pr.boss_coords) <= {(0, 2), (1, 1)}
    # T-F9: 격분(적 소유)이 3막 보스에서 보인다(실험체). 보스 좌표를 본 런이 있을 때만 요구한다
    if pr.boss_coords:
        assert (0, 2) in pr.boss_coords
    assert all(room == 3 and act == 2 for act, room, _ in pr.enrage)
    print(f"\n[{backend}/{mode}] rooms={dict(pr.rooms)} boss={dict(pr.boss_coords)} enrage_frames={len(pr.enrage)} pre_boss_moves={n_pre} "
          f"win={sum(r['result']['win'] for r in recs.values())}/{len(recs)}")
    if mode == "dread":
        assert pr.enrage, "공포 모드 시드에서 격분 기록이 한 번도 보이지 않았다"


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend", ["rust-envd", "csharp"])
def test_e1_shadow_equals_no_hook_on_real_engine(backend, monkeypatch):
    """T-E1: 실제 엔진·실제 체크포인트에서 그림자 통과의 승패·층·행동 열이 훅 없는 실행과 같다."""
    monkeypatch.setenv("STS2EVAL_LOCKSTEP", "1")      # 훅의 계산 시간이 배치 모양(로짓의 마지막 비트)을 바꾸지 않게
    ck = _find_dread_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")
    seeds = DREAD_SEEDS[:6]
    plain = _run_real(backend, "dread", ck, seeds, [])
    shadow = _run_real(backend, "dread", ck, seeds, [H.shadow()])
    for s in seeds:
        assert sig(plain[s]) == sig(shadow[s]), s
        assert "overrides" not in shadow[s]
        assert shadow[s]["hooks"][H.shadow().name]["astar_mismatch"] == 0
    # 행동을 실제로 바꾸는 개입 암은 그림자 기록의 첫 가상 개입에서 정확히 갈린다. 다만 배치 구성이 달라지면(그림자 통과는 시드 전체, 암 실행은 영향 시드만)
    # 로짓의 마지막 비트가 달라져 근접 동점 행동이 첫 개입 전에 뒤집힐 수 있다(설계서 4.1절 수치 잡음, 도구의 prefix_mismatch). 그 쌍은 잡음으로 세고 상한을 둔다
    name = H.shadow().name
    pairs = noisy = 0
    for key in H.ARM_DEFS:
        aff = [s for s in seeds if shadow[s]["hooks"][name]["arms"][key]["first"] is not None]
        if not aff:
            continue
        arm = _run_real(backend, "dread", ck, aff, [H.ARMS[key]()])
        for s in aff:
            f = shadow[s]["hooks"][name]["arms"][key]["first"]
            hk = arm[s]["hooks"]["habit." + H.arm_label(key)]
            pairs += 1
            if arm[s]["trace"]["actions"][:f["step"]] != plain[s]["trace"]["actions"][:f["step"]]:
                noisy += 1                                          # 첫 개입 전 궤적이 갈렸다: 잡음(도구가 prefix_mismatch로 센다)
                assert hk["first"] is None or hk["first"]["prefix_hash"] != f["prefix_hash"] or hk["first"]["step"] != f["step"]
                continue
            assert {k: v for k, v in hk["first"].items() if k not in ("logit_gap", "p_habit")} == \
                   {k: v for k, v in f.items() if k not in ("logit_gap", "p_habit")}
            assert hk["first"]["logit_gap"] == pytest.approx(f["logit_gap"], abs=1e-3) and hk["first"]["p_habit"] == pytest.approx(f["p_habit"], abs=1e-4)
            assert arm[s]["trace"]["actions"][f["step"]] != plain[s]["trace"]["actions"][f["step"]]
    assert pairs >= 5 and noisy <= max(1, pairs // 5), (noisy, pairs)


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend", ["rust-envd", "csharp"])
def test_f10_skip_then_reward_screen_reentry(backend):
    """T-F10: 카드 보상을 건너뛴 뒤 보상 화면에서 같은 카드 보상을 다시 열 수 있는가(H7 순환 방지 설계의 근거)."""
    ck = _find_dread_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")

    class SkipOnce(H.Hook):
        name = "skip_once"

        def __init__(self):
            self.log = []

        def on_run_start(self, run):
            run.state[self.name] = {"state": 0}

        def choose(self, run, obs, out):
            st = run.state[self.name]
            if obs.decision == D.CARD_REWARD and st["state"] == 0:
                ks = [k for k in H.cands_of_kind(obs, H.K_ALT) if H.cand_label(obs, k) == "ALT:SKIP"]
                if ks:
                    st["state"] = 1
                    self.log.append(("skip", obs.num_actions))
                    return ks[0]
            return None

        def on_step(self, run, obs, out, a):
            st = run.state[self.name]
            if st["state"] == 1 and obs.decision != D.CARD_REWARD and not self.log[-1][0] == "after":
                pass
            if st["state"] == 2 and len(self.log) < 6:
                self.log.append((obs.decision.name, [H.cand_kind(obs, k) for k in range(obs.num_actions)],
                                 [H.cand_label(obs, k) for k in range(obs.num_actions)]))
            if st["state"] == 1 and self.log and self.log[-1][0] == "skip":
                st["state"] = 2

    sk = SkipOnce()
    _run_real(backend, "dread", ck, DREAD_SEEDS[:1], [sk])
    assert sk.log and sk.log[0][0] == "skip", sk.log
    after = sk.log[1:]
    assert after, "건너뛴 뒤 프레임이 없다"
    # 건너뛴 직후 프레임은 보상 화면이다
    assert after[0][0] == "REWARDS", after[0]
    reopen = any(H.K_PICK in r[1] or "CARD" in "".join(r[2]) and 10 in r[1] for r in after[:1])
    print(f"\n[{backend}] skip 뒤 첫 프레임: {after[0]}, 재진입 후보 있음 = {reopen}")


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.skipif(not HAVE_TORCH, reason="torch 없음")
@pytest.mark.parametrize("backend", ["rust-envd", "csharp"])
def test_sweep_tool_end_to_end(tmp_path, backend):
    """오케스트레이터 종단: 그림자 통과 → 영향 시드 재실행 → 보고서. 그림자 통과의 기준선은 훅 없는 `sts2eval run`과 시드별로 같다."""
    ck = _find_dread_ckpt()
    if ck is None or not ENG[backend]:
        pytest.skip("체크포인트 또는 엔진 없음")
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"seeds": DREAD_SEEDS}), encoding="utf-8")
    out = tmp_path / "sweep"
    # LOCKSTEP: 하위 프로세스 실행끼리 궤적을 해시로 대조한다. OTHER_CORES: 이 테스트의 자원 계획이 호스트의 순간 부하에 좌우되지 않게
    env = {"AGENT_JOBS": str(tmp_path / "AGENT_JOBS.md"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1",
           "STS2EVAL_LOCKSTEP": "1", "OTHER_CORES": "0"}
    from sts2eval.pod import ResourcePlan
    if ResourcePlan.probe(other_cores=0).cpu_budget() < 2:
        pytest.skip("자원 계획에 필요한 코어(여유 4 + 워커 2)가 없는 호스트")
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        arms = "heal_late_90,smith_early_75,deck_cap_25,survive_eot,lethal_now,enrage_discipline_strict"
        code = HS.main(["--ckpt", str(ck), "--out", str(out), "--seeds-file", str(pool), "--count", str(len(DREAD_SEEDS)), "--game-mode", "dread",
                        "--backend", backend, "--workers", "1", "--envs", "4", "--arms", arms, "--no-canary", "--stage", "A"])
        assert code == 0
        sm = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert sm["n"] == 8 and set(sm["arms"]) == set(arms.split(",")) and sm["baseline"]["astar_mismatch_runs"] == 0
        assert lint_markdown((out / "report.md").read_text(encoding="utf-8")) == []
        # 그림자 통과 = 훅 없는 실행
        from sts2eval.__main__ import main as sts2eval_main  # noqa: F401
        spec = HS.make_spec(HS.load_base(None, "dread"), name="nohook", seeds=DREAD_SEEDS, hooks=[], game_mode="dread",
                            overrides={"backend": backend, "workers": 1, "envs": 4})
        sp = tmp_path / "nohook.toml"
        sp.write_text(HS.to_toml(spec), encoding="utf-8")
        assert HS.sts2eval_run(sp, str(ck), tmp_path / "nohook", workers=1, no_canary=True) == 0
        base = HS.by_seed(read_runs(out / "shadow")[0])
        plain = HS.by_seed(read_runs(tmp_path / "nohook")[0])
        for s in DREAD_SEEDS:
            assert (base[s]["result"]["win"], base[s]["result"]["floor"], base[s]["trace"]["hash"]) == \
                   (plain[s]["result"]["win"], plain[s]["result"]["floor"], plain[s]["trace"]["hash"]), s
        # 영향 시드 재실행: 암 디렉터리의 기록 시드 = 영향 시드 + 감사 표본, 그림자 접두와 일치
        for key, s in sm["arms"].items():
            aff = HS.affected_seeds(base, key, DREAD_SEEDS)
            assert s["override_runs"] == len(aff) and s["missing"] == 0
            # 암 실행은 개입한 런이 배치 내용을 바꾸므로(락스텝이어도) 근접 동점 행동이 첫 개입 전에 갈릴 수 있다: T-E1 과 같은 상한
            assert s["prefix_mismatch"] <= max(1, len(aff) // 5), (key, s["prefix_mismatch"], len(aff))
            if aff:
                got = HS.by_seed(read_runs(out / "arms" / key)[0])
                assert set(aff) <= set(got) and len(got) <= len(DREAD_SEEDS)
            else:
                assert (out / "arms" / key / "NO_AFFECTED").exists()
        assert (out / "report.md").read_text(encoding="utf-8").startswith("# 습관 개입 스위프 보고서")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
