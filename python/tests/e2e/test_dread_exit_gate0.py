"""tools/dread_exit_gate0.py: CRN 통계·판정, 시드 분리, 평가 시드 거부, 실엔진 공포 모드 snapshot + CRN 롤아웃."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.support.dread_exit_gate0 import _surv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

import dread_exit_gate0 as g0  # noqa: E402
from sts2env import runtime  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind  # noqa: E402

ENVD = os.environ.get("STS2_RUST_BIN") or "/home/bluearan/wt/hardcase_rust/release/fool-envd"
DREAD_CKPT = os.environ.get("STS2_DREAD_CKPT") or "/home/bluearan/v5000_export/ckpt/dread_v6000_ema.pt"


# ---------------------------------------------------------------- 실엔진

@pytest.mark.e2e
@pytest.mark.experimental
def test_fool_envd_snapshot_probe():
    """현재 fool-envd에는 snapshot/restore가 없다. 생기면 사유가 None이 되고 --engine auto가 그것을 쓴다."""
    if not os.access(ENVD, os.X_OK):
        pytest.skip("fool-envd 없음")
    reason = g0.snapshot_support([ENVD, "frames"])
    if reason is None:
        assert g0.resolve_engine("rust", ENVD)["kind"] == "rust"
    else:
        with pytest.raises(SystemExit, match="snapshot"):
            g0.resolve_engine("rust", ENVD)


def _engine():
    try:
        return g0.resolve_engine("auto", ENVD if os.access(ENVD, os.X_OK) else "")
    except (runtime.RuntimeNotFound, SystemExit) as e:
        pytest.skip(f"snapshot 가능한 엔진 없음: {str(e).splitlines()[0]}")


def _scripted(obs):
    """체크포인트 없는 결정적 정책: 카드를 낼 수 있으면 첫 카드, 값은 체력 비율."""
    out = []
    for o in obs:
        logits = np.zeros(o.num_actions, np.float32)
        kinds = o.cand_ints[:o.num_actions, 0]
        logits[kinds == ActionKind.PLAY_CARD] = 0.5
        logits[kinds == ActionKind.DISCARD_POTION] = -5.0
        logits[0] += 0.25
        out.append((logits, o.hp / max(1, o.max_hp)))
    return out


def _cfg(**kw):
    return {"reset": {"op": "reset", "mode": "run", "character": "FOOL", "ascension": 10, "snapshots": True,
                      "route_summary": True, "game_mode": "dread", "loop_cut": True, "stall_turns": 8},
            "rooms": frozenset({"Monster"}), "k_top": 3, "m": (2, 2, 3), "max_p_greedy": 0.99,
            "thresholds": {"gain_all_min": 0.04, "gain_s2_min": 0.03, "t_all_min": 2.2}, "score_head": "surv_win",
            "terminal": (0.0, 1.0),
            "max_combat_steps": 400, "max_run_steps": 40, **kw}


def _play(engine, game_of, tmp_path):
    events = []
    emit = lambda kind, payload: events.append((kind, payload))
    games = iter([game_of(emit)])
    with open(tmp_path / "engine.log", "ab") as log:
        g0.drive(lambda: g0.Engine(engine["cmd"], engine["env"], log), _scripted, lambda: next(games, None), 1, emit)
    return events


@pytest.mark.e2e
@pytest.mark.experimental
def test_engine_dread_crn_rollout_end_to_end(tmp_path):
    """공포 모드 첫 전투: 같은 reseed는 같은 롤아웃, 다른 reseed는 다른 뽑기, 감사 뒤의 본 런은 감사 없는 런과 같다."""
    engine = _engine()
    cfg = _cfg()
    seed = "EXITG00000000"
    seen: dict = {}

    def probe(emit):
        o = yield "env", {**cfg["reset"], "seed": seed}
        while not (o.in_combat and o.decision == DecisionKind.COMBAT):
            logits, _ = yield "net", o
            o = yield "env", {"op": "step", "action": int(np.argmax(logits))}
        root = o
        seen["combat"] = root
        yield "env", {"op": "snapshot", "slot": g0.SLOT}
        cands, p = g0.pick_candidates(root, _scripted([root])[0][0], 3)
        assert len(cands) >= 2 and 0 < p < 1
        seen["a"], seen["b"] = [], []
        for _ in range(2):
            seen["a"].append((yield from g0.rollout(root, cands[0], 11, cfg)))
        for s in range(100, 106):
            seen["b"].append((yield from g0.rollout(root, cands[0], s, cfg)))

        def line(reseed):      # 턴을 넘긴 직후의 프레임(뽑은 손패가 reseed를 따른다)
            end = int(np.flatnonzero(root.cand_ints[:, 0] == ActionKind.END_TURN)[0])
            o = yield "env", {"op": "restore", "slot": g0.SLOT, "reseed": reseed, "first": end, "keep_top": True,
                              "rewards": False}
            return o.tok_ints.tobytes() + o.tok_feats.tobytes()

        seen["hands"] = []
        for s in (11, 11, 12, 13, 14):
            seen["hands"].append((yield from line(s)))
        back = yield "env", {"op": "restore", "slot": g0.SLOT}
        for k in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"):
            np.testing.assert_array_equal(getattr(back, k), getattr(root, k), err_msg=k)

    _play(engine, probe, tmp_path)
    assert seen["a"][0] == seen["a"][1] and seen["a"][0][2] > 1 and 0.0 <= seen["a"][0][0] <= 1.0
    assert len({(s, n) for s, _, n in seen["b"]}) > 1                  # reseed가 실제로 결과를 바꾼다
    assert seen["hands"][0] == seen["hands"][1] and len(set(seen["hands"])) > 1

    plain = _play(engine, lambda emit: g0.audit_game(seed, cfg, lambda: False, emit), tmp_path)
    left = [2]

    def take():
        left[0] -= 1
        return left[0] >= 0

    audited = _play(engine, lambda emit: g0.audit_game(seed, cfg, take, emit), tmp_path)
    roots = [p for k, p in audited if k == "root"]
    assert len(roots) == 2 and all(r["rollouts"] >= 6 for r in roots)
    assert [p for k, p in audited if k == "run"] == [p for k, p in plain if k == "run"]
    assert not any(k == "engine_error" for k, _ in audited + plain)


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_with_dread_checkpoint(tmp_path):
    """실제 공포 체크포인트로 CLI 전체(spawn 워커, 기록, 요약). 문턱을 낮춰 1단계를 넘은 국면은 모두 방출한다."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    assert g0.main(["--ckpt", DREAD_CKPT, "--protocol", "1", "--out", str(out), "--rooms", "Monster", "--workers", "1", "--envs-per-worker", "2",
                    "--max-roots", "4", "--m1", "2", "--m2", "2", "--m-holdout", "2", "--max-p-greedy", "0.999",
                    "--gain-all-min=-1", "--gain-s2-min=-1", "--t-all-min=-1000000000",
                    *(["--rust-bin", ENVD] if os.access(ENVD, os.X_OK) else [])]) == 0
    s = json.loads((out / "gate0_summary.json").read_text())
    assert s["roots_evaluated"] == 4 and s["engine_errors"] == 0 and s["verdict"] == "NO-GO"
    assert s["config"]["game_mode"] == "dread" and math.isfinite(s["root_level_z"])
    assert (s["score_head"], s["death_score"], s["victory_score"]) == ("surv_win", 0.0, 1.0)      # auto + 생존 헤드
    records = [json.loads(x) for x in (out / "records.jsonl").read_text().splitlines()]
    assert len(records) == s["n_records"]
    for r in records:
        assert not set(r["seeds_stage1"]) & set(r["seeds_stage2"] + r["seeds_holdout"])
        assert not set(r["seeds_stage2"]) & set(r["seeds_holdout"])
        assert r["a_best"] != r["a0"] and r["reset"]["game_mode"] == "dread"
        scores = [x for k in ("scores_stage1", "scores_stage2", "scores_holdout") for v in r[k].values() for x in v]
        assert all(0.0 <= x <= 1.0 for x in [*scores, r["root_value"]])

from sts2rl import exit_teacher as et  # noqa: E402


# ---- 11. 실엔진(Rust 단일 게임 바이너리 또는 C#)

def _adapter_cmd(kind):
    try:
        return g0.resolve_engine2(kind, os.environ.get("STS2_RUST_ADAPTER", ""))
    except (runtime.RuntimeNotFound, SystemExit) as e:
        pytest.skip(f"{kind} 엔진 없음/snapshot 불가: {str(e).splitlines()[0]}")


def _scripted2(obs):
    out = []
    for logits, hp_ratio in _scripted(obs):
        r = min(0.9, max(0.1, hp_ratio))
        out.append((logits, _surv(math.log(r / (1 - r)))))
    return out


def _cfg2e(**kw):
    return {**_cfg(), "scorer": g0.Scorer(et.PwinCalibrator.identity()), "calibrator_sha": "t", "rooms": frozenset({"Monster"}), "danger_p": 0.0,
            "danger_p_monster": 0.0, "m_truth": 4, "sample_scale_a12": 2.0, "joint_double_boss": True, "holdout_scope": "stage2_loose", **kw}


class StubCtl:
    def __init__(self, max_roots=2):
        self.roots, self.max_roots, self.records = 0, max_roots, []

    def audits_open(self):
        return self.roots < self.max_roots

    def add_root(self):
        self.roots += 1

    def add_record(self, group):
        self.records.append(group)


def _play2(engine, game_of, tmp_path, log_reqs=None):
    events = []
    emit = lambda kind, payload: events.append((kind, payload))      # noqa: E731
    games = iter([game_of(emit)])

    class Spy(g0.Engine):
        def send(self, req):
            if log_reqs is not None:
                log_reqs.append(req)
            super().send(req)

    with open(tmp_path / "engine.log", "ab") as log:
        g0.drive(lambda: Spy(engine["cmd"], engine["env"], log), _scripted2, lambda: next(games, None), 1, emit)
    return events


@pytest.mark.e2e
@pytest.mark.experimental
@pytest.mark.parametrize("kind", ["csharp", "rust"])
def test_engine_v2_rollouts_use_rewards_true_and_audit_matches_plain_run(tmp_path, kind):
    """v2 롤아웃은 restore에 rewards: true, keep_top: true를 보내고, 같은 reseed는 같은 롤아웃이며, 감사 뒤의 본 런은 감사 없는 런과 같다."""
    engine = _adapter_cmd(kind)
    assert engine["kind"] == kind
    cfg, seed = _cfg2e(), "EXITG0V200000000"
    seen: dict = {}

    def probe(emit):
        o = yield "env", {**cfg["reset"], "seed": seed}
        while not (o.in_combat and o.decision == DecisionKind.COMBAT):
            logits, _ = yield "net", o
            o = yield "env", {"op": "step", "action": int(np.argmax(logits))}
        yield "env", {"op": "snapshot", "slot": g0.SLOT}
        from sts2rl.greedy import equivalence_classes
        cands = et.reserve_candidates(o.cand_ints[:o.num_actions, 0], _scripted([o])[0][0], equivalence_classes(o), 4)
        assert len(cands["cands"]) >= 2
        seen["a"], seen["b"] = [], []
        for _ in range(2):
            seen["a"].append((yield from g0.rollout2(o, cands["cands"][0], 11, cfg)))
        for sd in range(100, 106):
            seen["b"].append((yield from g0.rollout2(o, cands["cands"][0], sd, cfg)))
        back = yield "env", {"op": "restore", "slot": g0.SLOT}
        np.testing.assert_array_equal(back.header, o.header)

    reqs: list = []
    _play2(engine, probe, tmp_path, reqs)
    assert seen["a"][0] == seen["a"][1] and seen["a"][0].steps > 1 and 0.0 <= seen["a"][0].score <= 1.0
    assert len({(r.score, r.steps) for r in seen["b"]}) > 1                                             # reseed가 실제로 결과를 바꾼다
    restores = [r for r in reqs if r["op"] == "restore" and "reseed" in r]
    assert restores and all(r["rewards"] is True and r["keep_top"] is True for r in restores)           # 보상 비누수
    assert not any(r.get("rewards") is False for r in reqs)

    plain = _play2(engine, lambda emit: g0.audit_game2(seed, cfg, StubCtl(0), emit), tmp_path)
    ctl = StubCtl(2)
    audited = _play2(engine, lambda emit: g0.audit_game2(seed, cfg, ctl, emit), tmp_path)
    roots = [p for k, p in audited if k == "root"]
    assert len(roots) == 2 and ctl.roots == 2 and all(r["rollouts"] >= 4 * 2 for r in roots)
    assert all(r["stratum"] == "A1M" and r["triggers"] for r in roots) and all(r["protocol"] == 2 for r in roots)
    assert [p for k, p in audited if k == "run"] == [p for k, p in plain if k == "run"]                  # 본 런은 순수 그리디 궤적
    assert not any(k == "engine_error" for k, _ in audited + plain)
    fights = [p for k, p in audited if k == "fight"]
    assert fights and all({"stratum", "p_die_here", "door_pcal", "filter_pass", "sampled", "audited"} <= set(p) for p in fights)
    assert not any(p["audited"] for k, p in plain if k == "fight")                                      # 감사 창구가 닫힌 런은 감사하지 않는다


@pytest.mark.e2e
@pytest.mark.experimental
@pytest.mark.parametrize("kind", ["csharp", "rust"])
def test_engine_v2_probe_and_calib_game(tmp_path, kind):
    engine = _adapter_cmd(kind)
    assert g0.probe_engine(engine["cmd"], engine["env"]) is None
    cfg = _cfg2e(max_run_steps=60)
    events = _play2(engine, lambda emit: g0.calib_game("EXITCAL0000000", cfg, emit), tmp_path)
    ((_, p),) = [e for e in events if e[0] == "calib"]
    assert p["run"] == "EXITCAL0000000" and isinstance(p["win_rows"], list) and isinstance(p["complete"], bool)
    for b, z in p["win_rows"]:
        assert b in et.BUCKETS and math.isfinite(z)
    for z, y in p["die_rows"]:
        assert y in (0, 1) and math.isfinite(z)


# ---- CLI

def _write_calibration(out, ckpt):
    from sts2eval.policy import _file_sha256
    sha = _file_sha256(Path(ckpt))
    cal = et.PwinCalibrator.identity(sha)
    out.mkdir(parents=True, exist_ok=True)
    cal.save(out / "calibrator.json")
    (out / "calibration_report.json").write_text(json.dumps({"gate": {"passed": True}, "buckets": {}}))
    return out / "calibrator.json"


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_v2_calibration_gate_blocks_audit(tmp_path):
    """보정 사전 패스를 아주 작게 돌리면 표본이 모자라 게이트가 막고, 감사는 시작하지 않는다(INVALID)."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    assert g0.main(["--ckpt", DREAD_CKPT, "--out", str(out), "--engine", "csharp", "--workers", "1", "--envs-per-worker", "2", "--calib-runs", "2",
                    "--max-combat-steps", "50"]) == 3
    s = json.loads((out / "gate0_summary.json").read_text())
    assert s["verdict"] == "INVALID" and "게이트" in s["reason"] and not s["calibration"]["gate"]["passed"]
    assert (out / "calibration_report.json").exists() and (out / "calibrator.json").exists()
    assert not (out / "records.jsonl").exists()
    cal = et.PwinCalibrator.load(out / "calibrator.json")
    assert cal.ckpt_sha256 and cal.sha() == s["calibration"]["calibrator_sha"]


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_v2_wrong_checkpoint_calibrator_rejected(tmp_path):
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    cal = et.PwinCalibrator.identity("0" * 64)
    cal.save(tmp_path / "calibrator.json")
    with pytest.raises(SystemExit, match="다른 체크포인트"):
        g0.main(["--ckpt", DREAD_CKPT, "--out", str(tmp_path / "o"), "--engine", "csharp", "--calibrator", str(tmp_path / "calibrator.json")])


@pytest.mark.e2e
@pytest.mark.experimental
def test_cli_v2_audit_smoke_with_abort(tmp_path):
    """항등 보정기로 감사까지: 안전 차단기(--abort-roots 2)가 작동하면 truncated, 판정 INVALID이고 시작한 런은 모두 완주한다."""
    if not os.path.isfile(DREAD_CKPT):
        pytest.skip("공포 체크포인트 없음(STS2_DREAD_CKPT)")
    _engine()
    out = tmp_path / "out"
    cal_path = _write_calibration(tmp_path / "cal", DREAD_CKPT)
    assert g0.main(["--ckpt", DREAD_CKPT, "--out", str(out), "--engine", "csharp", "--workers", "1", "--envs-per-worker", "2", "--calibrator", str(cal_path),
                    "--rooms", "Monster", "--danger-p-monster", "0", "--sample-scale-a12", "2", "--min-runs", "2", "--max-runs", "2",
                    "--abort-roots", "2", "--truth-n", "2", "--max-combat-steps", "60", "--n-boot", "200"]) == 0
    s = json.loads((out / "gate0_summary.json").read_text())
    assert s["protocol"] == 2 and s["truncated"] is True and s["verdict"] == "INVALID"
    assert s["runs_started"] == s["runs_completed"] == 2 and s["counts"]["roots"] >= 2 and s["counts"]["engine_errors"] == 0
    assert any("truncated" in r for r in s["validity"]["reasons"])
    assert s["config"]["calibrator_sha"] == et.PwinCalibrator.load(cal_path).sha() and set(s["config"]["strata"]) == set(et.ALL_STRATA)
    assert (out / "records.jsonl").exists() and (out / "stage2_records.jsonl").exists()
    json.dumps(s, allow_nan=False)
