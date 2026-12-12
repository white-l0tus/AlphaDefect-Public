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
from pathlib import Path

import pytest

from sts2eval import habits as H
from sts2eval.contract import EvalContract
from sts2eval.driver_py import run_identity
from sts2eval.report import lint_markdown
from sts2eval.sink import ResumeMismatch, ShardSink
from sts2eval.spec import load_spec, parse_spec
from tests.support.habits import (
    HS,
    LIM,
    ROOT,
    SEEDS,
    HashRunner,
    MiniGame,
    _blob,
    arm_rec,
    first,
    make_sweep,
    play,
    shadow_rec,
    sig,
)

# ================================================================ 가짜 게임(PyDriver 위) ====


@pytest.mark.integration
def test_i1_shadow_identical_to_no_hook():
    plain = play([])
    shadow = play([H.shadow()])
    assert set(plain) == set(shadow) == set(SEEDS)
    assert all(sig(plain[s]) == sig(shadow[s]) for s in SEEDS)
    assert all("overrides" not in r for r in shadow.values())                                          # 개입 0
    name = H.shadow().name
    assert all(shadow[s]["hooks"][name]["astar_mismatch"] == 0 for s in SEEDS)
    # 17개 암 전부가 기록되고, 발동한 시드가 실제로 있다(가짜 게임이 술어를 건드린다)
    assert all(set(shadow[s]["hooks"][name]["arms"]) == set(H.ARM_DEFS) for s in SEEDS)
    fired = {k: sum(shadow[s]["hooks"][name]["arms"][k]["first"] is not None for s in SEEDS) for k in H.ARM_DEFS}
    for k in ("heal_late_90", "smith_early_75", "deck_cap_30", "survive_eot", "no_elite_a1_lowhp_70"):
        assert 0 < fired[k] < len(SEEDS), (k, fired)


@pytest.mark.integration
def test_i2_nonfiring_hook_identical_and_no_overrides_key():
    plain = play([])
    quiet = play([H.ARMS["enrage_discipline_strict"]()])
    assert all(sig(plain[s]) == sig(quiet[s]) for s in SEEDS) and all("overrides" not in r for r in quiet.values())
    quiet2 = play([H.ARMS["lethal_now"]()])
    assert all(sig(plain[s]) == sig(quiet2[s]) for s in SEEDS) and all("overrides" not in r for r in quiet2.values())


@pytest.mark.integration
@pytest.mark.parametrize("key", ["heal_late_90", "survive_eot", "deck_cap_30", "smith_early_75", "no_elite_a1_lowhp_70"])
def test_i4_i5_arm_matches_shadow_and_is_deterministic(key):
    plain = play([])
    shadow = play([H.shadow()])
    sname = H.shadow().name
    aff = HS.affected_seeds(shadow, key, SEEDS)
    assert 0 < len(aff) < len(SEEDS)
    arm1 = play([H.ARMS[key]()], aff)
    arm2 = play([H.ARMS[key]()], aff)
    hname = "habit." + H.arm_label(key)
    strip = lambda r: {**r, "result": {k: v for k, v in r["result"].items() if k != "secs"}}                # noqa: E731
    assert all(json.dumps(strip(arm1[s]), sort_keys=True) == json.dumps(strip(arm2[s]), sort_keys=True) for s in aff)       # T-I4
    for s in aff:                                                                                          # T-I5
        hk = arm1[s]["hooks"][hname]
        want = shadow[s]["hooks"][sname]["arms"][key]["first"]
        assert hk["first"] == want, (s, hk["first"], want)
        assert hk["override_steps"] >= 1 and arm1[s]["overrides"][hname] == hk["override_steps"]
        step = want["step"]
        assert arm1[s]["trace"]["actions"][:step] == plain[s]["trace"]["actions"][:step]              # 첫 개입 전까지 궤적 동일
        assert arm1[s]["trace"]["actions"][step] != plain[s]["trace"]["actions"][step]                 # 그 스텝의 행동이 갈린다
        assert hk["first"]["prefix_hash"] == HS_prefix(plain[s], step)
    # 영향 없는 시드는 같은 궤적(그림자 통과 기준 가상 개입이 없다)
    rest_ = [s for s in SEEDS if s not in set(aff)]
    arm_rest = play([H.ARMS[key]()], rest_)
    assert all(sig(arm_rest[s]) == sig(plain[s]) for s in rest_) and all("overrides" not in arm_rest[s] for s in rest_)


def HS_prefix(rec, step):
    from sts2eval.sink import trace_hash
    return trace_hash(rec["trace"]["actions"][:step])


@pytest.mark.integration
def test_i7_fingerprint_separation_and_resume_mismatch(tmp_path):
    a, b = H.ARMS["heal_late_65"](), H.ARMS["heal_late_80"]()
    assert a.name != b.name and a.name == "habit.heal_late@0.65"
    runner, pool = HashRunner(), MiniGame(1)
    ia, ib = run_identity(runner, pool, LIM, [a], "greedy"), run_identity(runner, pool, LIM, [b], "greedy")
    assert ia != ib and ia["hooks"] == {"habit.heal_late@0.65": 1}
    with ShardSink(tmp_path / "o", ia):
        pass
    with pytest.raises(ResumeMismatch):
        ShardSink(tmp_path / "o", ib)
    assert run_identity(runner, pool, LIM, [H.shadow()], "greedy")["hooks"] == {H.shadow().name: 1}


@pytest.mark.integration
def test_s4_report_lints_and_summary(tmp_path):
    key, order, base, arm = make_sweep()
    sm = HS.analyze_sweep(base, {key: arm}, order, stage="A", game_mode="dread", keys=[key, "survive_eot"], ref_rate=0.9)
    assert sm["baseline"]["wins"] == 5 and sm["baseline"]["gate"]["pass"] is False and set(sm["arms"]) == {key, "survive_eot"}
    text = HS.render_report(sm, {"ckpt": "x.pt", "seed_range": "[0, 10)"})
    assert lint_markdown(text) == [], lint_markdown(text)
    assert "## heal_late_65" in text and "단계 A" in text and "기준선 정합성 관문" in text and "불합격" in text
    assert "~" not in text and "$" not in text
    json.dumps(sm, default=str)
    sm_b = HS.analyze_sweep(base, {key: arm}, order, stage="B", game_mode="standard", keys=[key], directions={key: 1})
    tb = HS.render_report(sm_b, {"ckpt": "x.pt", "seed_range": "[3000, 10000)"})
    assert lint_markdown(tb) == [] and "단계 B" in tb and "Holm" in tb


@pytest.mark.integration
def test_toml_and_spec_generation(tmp_path):
    base = HS.load_base(None, "dread")
    seeds = [f"S{i}" for i in range(5)]
    spec = HS.make_spec(base, name="habit_x", seeds=seeds, hooks=["sts2eval.habits:heal_late_65"], game_mode="dread",
                        overrides={"backend": "csharp", "workers": 3, "device": None}, tripwire={"margin": 1.0})
    p = tmp_path / "s.toml"
    p.write_text(HS.to_toml(spec), encoding="utf-8")
    sp = load_spec(p)
    assert sp.name == "habit_x" and sp.backend == "csharp" and sp.workers == 3 and sp.seeds == tuple(seeds) and sp.game_mode == "dread"
    assert sp.hooks == ("sts2eval.habits:heal_late_65",) and sp.keep_actions and sp.tripwire == {"margin": 1.0} and sp.arms == ("greedy",)
    std = HS.load_base(None, "standard")
    assert load_spec(_write(tmp_path, HS.make_spec(std, name="n", seeds=seeds, hooks=[], game_mode="standard", overrides={}))).game_mode == "standard"
    pool = [f"Q{i}" for i in range(20)]
    assert HS.slice_seeds(pool, 3, 4) == pool[3:7]
    with pytest.raises(SystemExit):
        HS.slice_seeds(pool, 18, 5)


def _write(tmp_path, spec):
    p = tmp_path / f"{spec['name']}.toml"
    p.write_text(HS.to_toml(spec), encoding="utf-8")
    return p


@pytest.mark.integration
def test_cli_dry_run_writes_specs_and_rejects_bad_stage_b(tmp_path, capsys):
    ck = tmp_path / "c.pt"
    ck.write_bytes(b"x")
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"seeds": [f"S{i}" for i in range(30)]}), encoding="utf-8")
    out = tmp_path / "o"
    assert HS.main(["--ckpt", str(ck), "--out", str(out), "--seeds-file", str(pool), "--start", "2", "--count", "10", "--dry-run",
                    "--arms", "heal_late_65,deck_cap_30", "--game-mode", "dread", "--backend", "csharp"]) == 0
    sp = load_spec(out / "specs" / "shadow.toml")
    assert sp.seeds == tuple(f"S{i}" for i in range(2, 12)) and sp.hooks == ("sts2eval.habits:shadow",) and sp.backend == "csharp"
    plan = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert plan["arms"] == ["heal_late_65", "deck_cap_30"] and plan["n"] == 10
    with pytest.raises(SystemExit):
        HS.main(["--ckpt", str(ck), "--out", str(tmp_path / "b"), "--stage", "B", "--seeds-file", str(pool), "--dry-run"])    # --confirm 없음
    with pytest.raises(SystemExit):
        HS.main(["--ckpt", str(ck), "--out", str(tmp_path / "c"), "--seeds-file", str(pool), "--count", "99", "--dry-run"])
    with pytest.raises(SystemExit):
        HS.main(["--ckpt", str(ck), "--out", str(tmp_path / "d"), "--seeds-file", str(pool), "--count", "5", "--arms", "nope", "--dry-run"])


def _write_shard(d: Path, recs: list[dict]) -> None:
    (d / "runs").mkdir(parents=True, exist_ok=True)
    (d / "runs" / "w000.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs), encoding="utf-8")


def _fabricate(out: Path, n: int, *, b_big: int, c_big: int, stage_seeds: list[str], key="heal_late_65"):
    """디스크에 그림자·암 샤드를 만든다: 영향 시드 `b_big + c_big + 20`판(개입만 승 b_big, 기준선만 승 c_big, 나머지 둘 다 승)."""
    aff = stage_seeds[:b_big + c_big + 20]
    shadow, arms = [], []
    for i, s in enumerate(stage_seeds):
        in_aff = i < len(aff)
        base_win = (i >= b_big) if in_aff else (i % 3 == 0)           # 앞 b_big: 기준선 패 → 개입 승, 그다음 c_big: 기준선 승 → 개입 패
        shadow.append(shadow_rec(s, base_win, {key: first(step=5 + i % 7, ph=f"h{i}") if in_aff else None}, death_cls="act2", actions=(0,)))
        if in_aff:
            arm_win = (i < b_big) or (i >= b_big + c_big)
            arms.append(arm_rec(s, arm_win, key, ph=f"h{i}"))
    _write_shard(out / "shadow", shadow)
    _write_shard(out / "arms" / key, arms)
    return aff


@pytest.mark.integration
def test_offline_stage_a_then_b_pipeline(tmp_path):
    pool = [f"P{i:04d}" for i in range(400)]
    pf = tmp_path / "pool.json"
    pf.write_text(json.dumps({"seeds": pool}), encoding="utf-8")
    ck = tmp_path / "c.pt"
    ck.write_bytes(b"x")
    a_dir, b_dir = tmp_path / "A", tmp_path / "B"
    _fabricate(a_dir, 100, b_big=60, c_big=15, stage_seeds=pool[:100])
    argv = ["--ckpt", str(ck), "--out", str(a_dir), "--seeds-file", str(pf), "--start", "0", "--count", "100", "--stage", "A",
            "--game-mode", "dread", "--arms", "heal_late_65,survive_eot", "--phase", "report"]
    assert HS.main(argv) == 0
    sa = json.loads((a_dir / "summary.json").read_text(encoding="utf-8"))
    a = sa["arms"]["heal_late_65"]
    assert sa["stage"] == "A" and sa["n"] == 100 and a["override_runs"] == 95 and a["table"]["b"] == 60 and a["table"]["c"] == 15
    assert a["promoted"] and a["direction"] == 1 and a["delta_wr"] == pytest.approx(0.45) and a["q_bh"] < 0.10
    assert not sa["arms"]["survive_eot"]["promoted"] and sa["arms"]["survive_eot"]["override_runs"] == 0
    assert sa["seeds"] == pool[:100] and lint_markdown((a_dir / "report.md").read_text(encoding="utf-8")) == []
    assert (a_dir / "arms" / "heal_late_65").is_dir()
    # 단계 B: 겹치지 않는 구간, 단계 A에서 통과한 암만
    _fabricate(b_dir, 100, b_big=50, c_big=10, stage_seeds=pool[100:200])
    argvb = ["--ckpt", str(ck), "--out", str(b_dir), "--seeds-file", str(pf), "--start", "100", "--count", "100", "--stage", "B",
             "--confirm", str(a_dir), "--game-mode", "dread", "--phase", "report"]
    assert HS.main(argvb) == 0
    sb = json.loads((b_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(sb["arms"]) == ["heal_late_65"] and sb["stage"] == "B"
    b = sb["arms"]["heal_late_65"]
    assert b["direction"] == 1 and b["p_holm"] <= 0.05 and b["confirmed"] and b["disposition"]["provisional"] is False
    assert b["disposition"]["disposition"] == "rust_feature" and lint_markdown((b_dir / "report.md").read_text(encoding="utf-8")) == []
    # 겹치는 구간·다른 모드·단계 A가 아닌 요약은 거부
    with pytest.raises(SystemExit):
        HS.main([*argvb[:argvb.index("--start") + 1], "50", *argvb[argvb.index("--start") + 2:]])
    with pytest.raises(SystemExit):
        HS.promoted_from(a_dir, "standard", pool[100:200])
    with pytest.raises(SystemExit):
        HS.promoted_from(b_dir, "dread", pool[200:300])


@pytest.mark.integration
def test_promoted_from_reads_directions(tmp_path):
    sa = {"stage": "A", "game_mode": "dread", "seeds": ["a", "b"],
          "arms": {"heal_late_65": {"promoted": True, "direction": 1}, "survive_eot": {"promoted": False, "direction": -1},
                   "deck_cap_25": {"promoted": True, "direction": -1}}}
    (tmp_path / "summary.json").write_text(json.dumps(sa), encoding="utf-8")
    assert HS.promoted_from(tmp_path, "dread", ["c", "d"]) == {"heal_late_65": 1, "deck_cap_25": -1}
    with pytest.raises(SystemExit):
        HS.promoted_from(tmp_path, "dread", ["b", "c"])


# ================================================================ 지문 불변·가드레일 ====

# 기준 커밋 61ad98f(습관·Cap.DREAD 변경 전)에서 같은 코드로 잰 값
BASE_FP = {"val1000_csharp": "c5661a3cf6a7cbfd", "val1000_dread_csharp": "f52cc4aae3ff5a3d", "contract": "574472cbe37d88aa"}


@pytest.mark.integration
def test_i6_fingerprints_unchanged():
    specs = ROOT / "python" / "sts2eval" / "specs"
    assert load_spec(specs / "val1000_csharp.toml").fingerprint() == BASE_FP["val1000_csharp"]
    assert load_spec(specs / "val1000_dread_csharp.toml").fingerprint() == BASE_FP["val1000_dread_csharp"]
    c = EvalContract.from_checkpoint(_blob())
    assert c.fingerprint() == BASE_FP["contract"]
    assert "domain_calc" not in c.as_dict() and "dread" not in json.dumps(c.as_dict())
    # 습관 훅을 지정하면 명세 지문은 hooks 필드만 달라진다(계약 지문은 훅과 무관)
    raw = {"name": "x", "backend": "rust-envd", "seeds": ["A", "B"], "weights": "state"}
    s0, s1 = parse_spec(raw), parse_spec({**raw, "hooks": ["sts2eval.habits:heal_late_65"]})
    d0, d1 = s0.as_dict(), s1.as_dict()
    assert {k for k in d0 if d0[k] != d1[k]} == {"hooks"} and s0.fingerprint() != s1.fingerprint()
    assert "game_mode" not in d0                                                                          # 표준 모드 명세에는 game_mode 키가 없다
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:                                                                                       # pragma: no cover
    HAVE_TORCH = False
