#!/usr/bin/env python3
"""제안 6 습관 개입 스위프 오케스트레이터(`design_proposal6_habit_sweep_20261209.md` 4절·5절).

`python -m sts2eval run`을 바깥에서 여러 번 불러 평가 전용 정책 맹점을 잰다. `sts2eval` 코어는 고치지 않는다.

  1단계(shadow): 기준선 1회 실행 + `HabitShadowHook`(17개 암의 술어를 평가만 한다, 행동 불변). 암별 첫 가상 개입을 기록한다.
  2단계(arms): 암마다 그림자 통과에서 가상 개입이 있었던 시드(영향 시드) + 감사 표본만 개입 훅으로 다시 돌린다.
  3단계(report): ΔWR, LATE, McNemar 정확 p·z, BH-FDR(단계 A) 또는 Holm(단계 B), 막별 사망 이동, p_habit 중앙값, 처분 분류,
               대표 분기 시드를 `summary.json`과 `report.md`(한국어, 표기 린트 통과)로 쓴다.

  python tools/habit_sweep.py --ckpt keep/v7800_dc_ema.pt --out runs/habit/dread_A --game-mode dread --stage A \\
      [--seeds-file seeds/sts2bench_v1_10k.json --start 0 --count 3000] [--arms heal_late_65,deck_cap_30] \\
      [--device cpu] [--workers 6] [--envs 4] [--no-canary] [--phase shadow|arms|report|all]
  python tools/habit_sweep.py --ckpt ... --out runs/habit/dread_B --game-mode dread --stage B --confirm runs/habit/dread_A

단계 B 확증은 겹치지 않는 시드 구간(기본 3000:10000)에서 단계 A 통과 암만, 단계 A 방향의 단측 McNemar 정확 검정 + Holm으로 판정한다.
개입 런 기록은 학습 입력으로 쓰지 않는다(가드레일 2). 이 도구는 `sts2rl` 밖에 있다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from sts2eval import habits as H  # noqa: E402
from sts2eval.report import lint_markdown  # noqa: E402
from sts2eval.sink import fingerprint, read_runs  # noqa: E402
from sts2eval.stats import (Z95, bh_fdr, holm, mcnemar_exact, mcnemar_one_sided, mcnemar_z, summarize,  # noqa: E402
                            wilson)

TOOL_VERSION = 1
SHADOW_NAME = "habit_shadow@" + H.shadow_digest()
SEEDS_DEFAULT = REPO / "seeds" / "sts2bench_v1_10k.json"
STAGE_DEFAULT = {"A": (0, 3000), "B": (3000, 7000)}
FDR_Q = 0.10                       # 단계 A 통과
EXPLORE = {"m": 100, "late": 0.05, "p": 0.05}      # 추가 승격(탐색적 후보)
HOLM_ALPHA = 0.05
MIN_DELTA = {"dread": 0.010, "standard": 0.005}    # 단계 B 확정의 최소 |ΔWR|
SMALL_F, LATE_ALT = 0.05, 0.05                     # 영향 런 비율이 작은 암의 대체 기준(LATE)
NULL_F, NULL_BAND = 0.05, 0.010                    # 무효: 영향 비율 5% 이상인데 95% 구간이 ±1.0%p 안
MIN_M = 100                                        # 미결: 영향 런이 100판 미만
P_HABIT_SPLIT = 0.10
NOISE_LIMIT = 0.005                                # 잡음·접두 불일치율 0.5% 초과면 CPU fp32_strict 재실행 권고
AUDIT_FRAC, AUDIT_MIN = 0.02, 50
# 처분 분류(1.4절)용: 술어의 입력이 현재 관측에 전부 직접 있는가(True), 파생량(보스 페이싱·경로 안전도·덱 곡선·카탈로그 조회)에 의존하는가(False)
OBS_ONLY = {"smith_early": True, "no_elite_a1_lowhp": True, "deck_cap": True, "lethal_potion_save": True, "lethal_now": True,
            "survive_eot": True, "heal_late": False, "potion_reserve_b2": False, "potion_dump_final": False, "enrage_discipline": False}
HABIT_KO = {
    "heal_late": "보스 직전 휴식에서 체력 비율이 문턱 미만이면 회복을 강제",
    "smith_early": "1–2막 고체력에서 회복 대신 강화를 강제",
    "no_elite_a1_lowhp": "1막 저체력에서 엘리트 노드 대신 다른 노드를 강제",
    "potion_reserve_b2": "3막 1보스에서 포션이 적을 때 포션 사용 대신 카드·턴 종료를 강제",
    "potion_dump_final": "최종 보스 초반에 포션 사용을 강제",
    "lethal_potion_save": "방어를 다 써도 못 사는 턴에 포션 사용을 강제",
    "deck_cap": "덱이 일정 장수 이상이면 카드 보상 건너뛰기를 강제",
    "enrage_discipline": "격분 적 상대로 방어·처치가 아닌 스킬 대신 다른 행동을 강제",
    "lethal_now": "마지막 적을 처치할 수 있으면 처치를 강제",
    "survive_eot": "턴 종료로 죽는 상황에서 생존 행동을 강제",
}
DISP = {"guard": "추론 전용 가드 후보", "rust_feature": "제안 3-b Rust 피처", "hard_case": "Dread hard_case 타깃",
        "refuted": "반증된 습관", "null": "무효(동등)", "pending": "미결", "neutral": "중립(근거 부족)"}


# ---------------------------------------------------------------- 시드·명세 생성

def load_seed_pool(path: str | os.PathLike) -> list[str]:
    pool = json.loads(Path(path).read_text(encoding="utf-8"))
    pool = pool.get("seeds") if isinstance(pool, dict) else pool
    if not isinstance(pool, list) or not all(isinstance(s, str) for s in pool):
        raise SystemExit(f"시드 풀이 문자열 배열이 아니다: {path}")
    return pool


def slice_seeds(pool: list[str], start: int, count: int) -> list[str]:
    if start < 0 or count < 1 or start + count > len(pool):
        raise SystemExit(f"시드 구간 [{start}, {start + count})를 읽을 수 없다(시드 {len(pool)}개)")
    return pool[start:start + count]


def _toml_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    raise TypeError(f"TOML로 쓸 수 없는 값 {v!r}")


def to_toml(d: dict) -> str:
    """최소 TOML 쓰기: 최상위 스칼라·배열 다음에 표(`[이름]`, 값은 스칼라·배열·한 단계 인라인 표만)."""
    lines, tables = [], []
    for k, v in d.items():
        if isinstance(v, dict):
            tables.append((k, v))
        else:
            lines.append(f"{k} = {_toml_val(v)}")
    for name, t in tables:
        lines += ["", f"[{name}]"] + [f"{k} = {_toml_val(v)}" for k, v in t.items()]
    return "\n".join(lines) + "\n"


def load_base(path: str | os.PathLike | None, game_mode: str) -> dict:
    import tomllib
    p = Path(path) if path else REPO / "python" / "sts2eval" / "specs" / f"habit_base_{game_mode}.toml"
    return tomllib.loads(p.read_text(encoding="utf-8"))


def make_spec(base: dict, *, name: str, seeds: list[str], hooks: list[str], game_mode: str, overrides: dict, tripwire: dict | None = None) -> dict:
    spec = {k: v for k, v in base.items() if k not in ("name", "seeds", "hooks", "keep_actions", "game_mode", "tripwire")}
    spec.update({k: v for k, v in overrides.items() if v is not None})
    spec.update({"name": name, "seeds": list(seeds), "hooks": list(hooks), "keep_actions": True, "arms": ["greedy"]})
    spec["game_mode"] = game_mode
    if tripwire:
        spec["tripwire"] = tripwire
    return spec


def audit_sample(unaffected: list[str], n_total: int) -> list[str]:
    """영향 없는 시드의 결정적 2% 표본(최소 `AUDIT_MIN`, 가능한 만큼). 시드 해시 순서로 고른다."""
    k = min(len(unaffected), max(AUDIT_MIN, math.ceil(AUDIT_FRAC * n_total)))
    return sorted(unaffected, key=lambda s: fingerprint(["habit_audit", s]))[:k]


# ---------------------------------------------------------------- sts2eval 호출

def ensure_job_board(out: Path) -> None:
    """비루트 환경(예: sts2-builder)은 `/root/AGENT_JOBS.md`를 쓸 수 없어 `sts2eval run`이 PermissionError로 죽는다. 이때만 스위프 출력 아래 파일로 돌린다."""
    jobs = os.environ.get("AGENT_JOBS", "/root/AGENT_JOBS.md")
    if not os.access(jobs if os.path.exists(jobs) else os.path.dirname(jobs) or ".", os.W_OK):
        os.environ["AGENT_JOBS"] = str(Path(out).resolve() / "AGENT_JOBS.md")


def sts2eval_run(spec_path: Path, ckpt: str, out: Path, *, workers: int | None, no_canary: bool) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "python") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "sts2eval", "run", str(spec_path), "--ckpt", ckpt, "--out", str(out)]
    if workers:
        cmd += ["--workers", str(workers)]
    if no_canary:
        cmd.append("--no-canary")
    return subprocess.run(cmd, env=env, check=False).returncode


# ---------------------------------------------------------------- 집계(순수 함수)

def by_seed(recs: list[dict]) -> dict[str, dict]:
    return {r["key"]["seed"]: r for r in recs if r["key"].get("parent") is None and r["key"].get("kind") == "run"}


def shadow_hook(rec: dict) -> dict:
    return rec["hooks"][SHADOW_NAME]


def arm_hook(rec: dict, key: str) -> dict | None:
    return rec["hooks"].get("habit." + H.arm_label(key))


def affected_seeds(base: dict[str, dict], key: str, order: list[str]) -> list[str]:
    """그림자 통과에서 암 `key`의 가상 개입이 한 번이라도 있었던 시드(시드 목록 순서)."""
    return [s for s in order if s in base and shadow_hook(base[s])["arms"][key]["first"] is not None]


def _med(xs):
    return float(statistics.median(xs)) if xs else None


def _bin(v) -> str:
    if isinstance(v, bool) or isinstance(v, int):
        return str(v)
    return f"{math.floor(v * 10) / 10:.1f}+"        # 실수 층화는 0.1 폭


def analyze_arm(key: str, base: dict[str, dict], arm: dict[str, dict], order: list[str]) -> dict:
    """암 하나의 통계(4.2절·4.5절 필드). `base`는 시드 → 그림자 통과 기록, `arm`은 시드 → 개입 암 기록(영향 시드 + 감사 표본)."""
    N = len(order)
    aff = affected_seeds(base, key, order)
    m = len(aff)
    label = H.arm_label(key)
    t = Counter()
    firsts, gain, harm, strata = [], [], [], {}
    d_base, d_arm = Counter(), Counter()
    ov_steps, missing = [], 0
    stuck_base = stuck_arm = prefix_bad = unrealized = loop_runs = no_target_runs = 0
    mismatch = 0
    for s in aff:
        sh = shadow_hook(base[s])["arms"][key]
        firsts.append(sh["first"])
        br = base[s]
        ar = arm.get(s)
        if ar is None:
            missing += 1
            continue
        hk = arm_hook(ar, key) or {}
        bw, aw = bool(br["result"]["win"]), bool(ar["result"]["win"])
        t[(bw, aw)] += 1
        stuck_base += bool(br["result"].get("stuck"))
        stuck_arm += bool(ar["result"].get("stuck"))
        ov_steps.append(hk.get("override_steps", 0))
        loop_runs += bool(hk.get("loop_guard"))
        no_target_runs += bool(hk.get("no_target"))
        mismatch += int(hk.get("astar_mismatch", 0) > 0)
        if not hk.get("override_steps"):
            unrealized += 1
        elif (hk.get("first") or {}).get("prefix_hash") != sh["first"]["prefix_hash"]:
            prefix_bad += 1
        bd, ad = shadow_hook(br).get("death"), hk.get("death")
        if bd:
            d_base[bd["cls"]] += 1
        if ad:
            d_arm[ad["cls"]] += 1
        info = {"seed": s, "step": sh["first"]["step"], "act": sh["first"]["act"], "floor": sh["first"]["floor"],
                "policy": sh["first"]["policy"], "forced": sh["first"]["forced"]}
        if aw and not bw:
            gain.append(info)
        elif bw and not aw:
            harm.append(info)
        for sk, sv in {**sh["first"]["strata"], "pre_boss": sh["first"]["pre_boss"]}.items():
            c = strata.setdefault(sk, {}).setdefault(_bin(sv), [0, 0, 0])
            c[0] += 1
            c[1] += bool(aw and not bw)
            c[2] += bool(bw and not aw)
    b, c_, both, neither = t[(False, True)], t[(True, False)], t[(True, True)], t[(False, False)]
    n_eff = b + c_
    delta = (b - c_) / N if N else 0.0
    se = math.sqrt(max(0.0, n_eff / N - delta * delta) / N) if N else 0.0
    late = (b - c_) / m if m else None
    late_ci = None
    if m and n_eff:
        lo, hi = wilson(b, n_eff)
        late_ci = [(2 * lo - 1) * n_eff / m, (2 * hi - 1) * n_eff / m]
    audit = [s for s in arm if s not in set(aff)]
    noisy = sum(1 for s in audit if not (arm_hook(arm[s], key) or {}).get("override_steps")
                and arm[s]["trace"]["hash"] != base[s]["trace"]["hash"]) if audit else 0
    noise_rate = noisy / len(audit) if audit else None
    pm_rate = prefix_bad / m if m else 0.0
    trig_runs = sum(shadow_hook(base[s])["arms"][key]["trigger_steps"] > 0 for s in order if s in base)
    p_first = [f["p_habit"] for f in firsts if f]
    gap_first = [f["logit_gap"] for f in firsts if f]
    gain.sort(key=lambda x: (x["step"], x["seed"]))
    harm.sort(key=lambda x: (x["step"], x["seed"]))
    return {
        "arm": key, "habit": H.ARM_DEFS[key][0].habit_id, "label": label, "n": N, "trigger_runs": trig_runs,
        "override_runs": m, "override_frac": m / N if N else 0.0,
        "override_steps_mean": float(statistics.mean(ov_steps)) if ov_steps else None,
        "p_habit_median": _med(p_first), "logit_gap_median": _med(gap_first),
        "wins_base": both + c_, "wins_arm": both + b, "table": {"both": both, "b": b, "c": c_, "neither": neither},
        "delta_wr": delta, "delta_ci95": [delta - Z95 * se, delta + Z95 * se], "late": late, "late_ci95": late_ci,
        "mcnemar_z": mcnemar_z(b, c_), "p_raw": mcnemar_exact(b, c_), "missing": missing,
        "death_shift": {k: d_arm[k] - d_base[k] for k in H.DEATH_CLASSES},
        "death_base": {k: d_base[k] for k in H.DEATH_CLASSES}, "death_arm": {k: d_arm[k] for k in H.DEATH_CLASSES},
        "act_shift": {"A1": d_arm["act1"] - d_base["act1"], "A2": d_arm["act2"] - d_base["act2"],
                      "A3": sum(d_arm[k] - d_base[k] for k in H.DEATH_CLASSES if k.startswith("act3"))},
        "stuck_base": stuck_base, "stuck_arm": stuck_arm, "noise_rate": noise_rate, "audit_n": len(audit),
        "prefix_mismatch": prefix_bad, "prefix_mismatch_rate": pm_rate, "unrealized_runs": unrealized,
        "astar_mismatch_runs": mismatch, "loop_guard_runs": loop_runs, "no_target_runs": no_target_runs,
        "rerun_strict": bool((noise_rate or 0.0) > NOISE_LIMIT or pm_rate > NOISE_LIMIT),
        "seeds_gain": gain[:10], "seeds_harm": harm[:10], "strata": strata,
    }


def promote_a(stats: list[dict]) -> None:
    """단계 A: BH-FDR q를 달고 통과(q ≤ 0.10) 또는 탐색적 후보로 승격한다. 방향(direction)은 ΔWR의 부호."""
    qs = bh_fdr([s["p_raw"] for s in stats])
    for s, q in zip(stats, qs):
        s["q_bh"] = q
        s["direction"] = 1 if s["delta_wr"] > 0 else -1 if s["delta_wr"] < 0 else 0
        expl = (s["override_runs"] >= EXPLORE["m"] and s["late"] is not None and abs(s["late"]) >= EXPLORE["late"]
                and s["p_raw"] <= EXPLORE["p"])
        s["promoted"] = bool(s["direction"] != 0 and (q <= FDR_Q or expl))
        s["exploratory"] = bool(s["promoted"] and q > FDR_Q)


def confirm_b(stats: list[dict], directions: dict[str, int], game_mode: str) -> None:
    """단계 B: 단계 A 방향의 단측 정확 p를 Holm으로 보정하고 확정 기준(|ΔWR| 하한 또는 소형 암의 LATE 하한)을 적용한다."""
    sel = [s for s in stats if s["arm"] in directions]
    adj = holm([mcnemar_one_sided(s["table"]["b"], s["table"]["c"], directions[s["arm"]]) for s in sel])
    for s, p1, a in zip(sel, (mcnemar_one_sided(x["table"]["b"], x["table"]["c"], directions[x["arm"]]) for x in sel), adj):
        d = directions[s["arm"]]
        s["direction"], s["p_one_sided"], s["p_holm"] = d, p1, a
        big = d * s["delta_wr"] >= MIN_DELTA[game_mode]
        small = s["override_frac"] < SMALL_F and s["late"] is not None and d * s["late"] >= LATE_ALT
        s["confirmed"] = bool(a <= HOLM_ALPHA and (big or small))
    for s in stats:
        s.setdefault("confirmed", False)


def classify(s: dict, *, stage: str) -> dict:
    """처분(1.4절 표의 순서): 가드·피처·hard_case(양의 효과: 단계 B는 확증, 단계 A는 잠정) → 반증 → 무효 → 미결 → 중립. 단계 A는 `provisional`."""
    prov = stage == "A"
    m = s["override_runs"]
    out = lambda k, why: {"disposition": k, "label": DISP[k], "why": why, "provisional": prov}      # noqa: E731
    positive = s["confirmed"] if stage == "B" else (s["promoted"] and s["direction"] > 0)
    if positive and s["delta_wr"] > 0:
        if s["habit"] in H.SAFETY_HABITS:
            return out("guard", "엄격 지배·안전 규칙이 양의 효과: 추론 전용 가드 후보(별도 A/B 후 dominance.rs 이식, 발동 상태는 hard_case 타깃으로도 등록)")
        pm = s["p_habit_median"]
        if pm is not None and pm < P_HABIT_SPLIT and not OBS_ONLY[s["habit"]]:
            return out("rust_feature", f"p_habit 중앙값 {pm:.3f}가 0.10 미만이고 술어가 관측에 없는 파생량에 의존: 정보 결손")
        return out("hard_case", "p_habit 중앙값이 0.10 이상이거나 술어 입력이 관측에 전부 있음: 희소성·신용 할당, hard_fork 스냅샷 층위 지정")
    sig_neg = (s["q_bh"] <= FDR_Q) if stage == "A" else (s.get("p_holm", 1.0) <= HOLM_ALPHA)
    if s["delta_wr"] < 0 and sig_neg:
        return out("refuted", "개입이 승률을 떨어뜨렸다: 정책의 이탈이 옳다는 증거, 해당 방향 투자 종결")
    lo, hi = s["delta_ci95"]
    if s["override_frac"] >= NULL_F and -NULL_BAND <= lo and hi <= NULL_BAND:
        return out("null", "영향 비율이 5% 이상인데 95% 구간이 ±1.0%p 안: 동등")
    if m < MIN_M:
        return out("pending", f"영향 런 {m}판으로 {MIN_M}판 미만: 판정 보류(표본을 늘리거나 규칙을 넓힌다)")
    return out("neutral", "양의 효과가 확증되지 않았다")


def baseline_summary(base: dict[str, dict], order: list[str], ref_rate: float | None) -> dict:
    recs = [base[s] for s in order if s in base]
    sm = summarize(recs)
    deaths = Counter(shadow_hook(r)["death"]["cls"] for r in recs if shadow_hook(r)["death"])
    pots = [shadow_hook(r)["death"]["potions_left"] for r in recs if shadow_hook(r)["death"] and shadow_hook(r)["death"]["potions_left"] is not None]
    out = {**sm, "missing": len(order) - len(recs), "deaths": {k: deaths[k] for k in H.DEATH_CLASSES},
           "potions_left_at_death_mean": float(statistics.mean(pots)) if pots else None,
           "astar_mismatch_runs": sum(shadow_hook(r)["astar_mismatch"] > 0 for r in recs)}
    if ref_rate is not None and sm["n"]:
        se = math.sqrt(sm["rate"] * (1 - sm["rate"]) / sm["n"])
        tol = max(0.010, Z95 * se)
        out["gate"] = {"ref_rate": ref_rate, "tolerance": tol, "diff": sm["rate"] - ref_rate, "pass": abs(sm["rate"] - ref_rate) <= tol}
    return out


def analyze_sweep(base: dict[str, dict], arms: dict[str, dict[str, dict]], order: list[str], *, stage: str, game_mode: str,
                  keys: list[str] | None = None, directions: dict[str, int] | None = None, ref_rate: float | None = None) -> dict:
    """`keys`가 암 집합이다(기본 17개). BH-FDR은 이 집합 안에서 건다(부분 집합이면 그 집합이 다중 비교의 기준)."""
    keys = list(H.ARM_DEFS) if keys is None else list(keys)
    stats = [analyze_arm(k, base, arms.get(k, {}), order) for k in keys]
    if stage == "A":
        promote_a(stats)
        for s in stats:
            s.setdefault("confirmed", False)
    else:
        for s in stats:
            s.update(q_bh=None, promoted=False, exploratory=False)
        confirm_b(stats, directions or {}, game_mode)
    for s in stats:
        s["disposition"] = classify(s, stage=stage)
    return {"stage": stage, "game_mode": game_mode, "n": len(order), "baseline": baseline_summary(base, order, ref_rate),
            "arms": {s["arm"]: s for s in stats}, "shadow": SHADOW_NAME, "tool_version": TOOL_VERSION}


# ---------------------------------------------------------------- 보고서

def _pp(x: float | None, signed: bool = True) -> str:
    return "–" if x is None else f"{x * 100:+.2f}%p" if signed else f"{x * 100:.2f}%"


def _p(x: float | None) -> str:
    return "–" if x is None else f"{x:.3g}"


def render_report(sm: dict, meta: dict) -> str:
    b, stage = sm["baseline"], sm["stage"]
    L = [f"# 습관 개입 스위프 보고서(단계 {stage}, {'공포 모드' if sm['game_mode'] == 'dread' else '표준 모드'})", "",
         f"- 체크포인트: `{meta.get('ckpt', '?')}`", f"- 시드 구간: `{meta.get('seed_range', '?')}`, n = {sm['n']:,}",
         f"- 기준선(그림자 통과): 승 {b['wins']:,}판, 승률 {b['rate'] * 100:.2f}%(95% {b['ci95'][0] * 100:.2f}–{b['ci95'][1] * 100:.2f}%), "
         f"정체 {b['stuck']}, 누락 {b['missing']}",
         "- 기준선 사망(1막 / 2막 / 3막 보스 전 / 3막 1보스 / 3막 2보스): " + " / ".join(str(b["deaths"][k]) for k in H.DEATH_CLASSES)]
    if b.get("potions_left_at_death_mean") is not None:
        L.append(f"- 사망 시 미사용 포션 평균: {b['potions_left_at_death_mean']:.2f}개")
    if "gate" in b:
        g = b["gate"]
        L.append(f"- 기준선 정합성 관문: 참조 {g['ref_rate'] * 100:.2f}%, 차이 {g['diff'] * 100:+.2f}%p, 허용 ±{g['tolerance'] * 100:.2f}%p → "
                 f"{'통과' if g['pass'] else '불합격(스위프를 멈추고 평가 계약을 점검한다)'}")
    L += ["- 기준선 로짓 argmax와 드라이버 행동이 다른 런: " + str(b["astar_mismatch_runs"]) + "판(0이어야 한다)", ""]
    if stage == "A":
        L += [f"단계 A는 선별이다. 통과 기준은 BH-FDR q ≤ {FDR_Q:.2f}이고 방향은 묻지 않는다. 처분은 단계 B 확증 뒤에만 확정한다(여기의 처분은 잠정).", ""]
    else:
        L += [f"단계 B는 확증이다. 단계 A 방향의 단측 McNemar 정확 검정을 Holm 보정(유의수준 {HOLM_ALPHA})하고, 확정은 "
              f"|ΔWR| ≥ {MIN_DELTA[sm['game_mode']] * 100:.1f}%p 또는 소형 암의 LATE ≥ {LATE_ALT * 100:.0f}%p이다.", ""]
    cols = ["암", "영향 런 m", "비율", "b", "c", "ΔWR", "LATE", "z", "p", "q 또는 Holm", "처분"]
    L += ["## 요약표", "", "| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] + ["---:"] * 9 + ["---"]) + " |"]
    for k, s in sm["arms"].items():
        adj = s["q_bh"] if stage == "A" else s.get("p_holm")
        L.append(f"| `{k}` | {s['override_runs']} | {_pp(s['override_frac'], False)} | {s['table']['b']} | {s['table']['c']} | {_pp(s['delta_wr'])} | "
                 f"{_pp(s['late'])} | {s['mcnemar_z']:.2f} | {_p(s['p_raw'])} | {_p(adj)} | {s['disposition']['label']} |")
    L.append("")
    for k, s in sm["arms"].items():
        d = s["disposition"]
        L += [f"## {k}", "", f"- 규칙: {HABIT_KO[s['habit']]}(`{s['label']}`)",
              f"- 술어 참 런 {s['trigger_runs']}판, 영향 런 {s['override_runs']}판({_pp(s['override_frac'], False)}), 영향 런당 평균 개입 스텝 "
              f"{'–' if s['override_steps_mean'] is None else format(s['override_steps_mean'], '.2f')}",
              f"- 영향 런 승수: 기준선 {s['wins_base']}, 개입 {s['wins_arm']}. 2×2: 둘 다 승 {s['table']['both']}, 개입만 승 {s['table']['b']}, "
              f"기준선만 승 {s['table']['c']}, 둘 다 패 {s['table']['neither']}",
              f"- ΔWR {_pp(s['delta_wr'])}(95% {_pp(s['delta_ci95'][0])} … {_pp(s['delta_ci95'][1])}), LATE {_pp(s['late'])}"
              + ("" if s["late_ci95"] is None else f"(95% {_pp(s['late_ci95'][0])} … {_pp(s['late_ci95'][1])})"),
              f"- McNemar z {s['mcnemar_z']:.2f}, 정확 p {_p(s['p_raw'])}"
              + (f", BH q {_p(s['q_bh'])}" if stage == "A" else f", 단측 p {_p(s.get('p_one_sided'))}, Holm p {_p(s.get('p_holm'))}")
              + ("" if stage == "A" else f", 확정 {'예' if s['confirmed'] else '아니오'}"),
              f"- p_habit 중앙값 {'–' if s['p_habit_median'] is None else format(s['p_habit_median'], '.3f')}, 로짓 격차 중앙값 "
              f"{'–' if s['logit_gap_median'] is None else format(s['logit_gap_median'], '.2f')}",
              "- 영향 런 사망 이동(개입 − 기준선, 1막 / 2막 / 3막 보스 전 / 3막 1보스 / 3막 2보스): "
              + " / ".join(f"{s['death_shift'][c]:+d}" for c in H.DEATH_CLASSES)
              + f". 막별: 1막 {s['act_shift']['A1']:+d}, 2막 {s['act_shift']['A2']:+d}, 3막 {s['act_shift']['A3']:+d}",
              f"- 정체: 기준선 {s['stuck_base']}, 개입 {s['stuck_arm']}. 순환 방지 발동 {s['loop_guard_runs']}판, 목표 부재 {s['no_target_runs']}판, "
              f"누락 {s['missing']}판",
              f"- 잡음: 감사 표본 {s['audit_n']}판 중 불일치율 {'–' if s['noise_rate'] is None else format(s['noise_rate'] * 100, '.2f') + '%'}, "
              f"접두 해시 불일치 {s['prefix_mismatch']}판({s['prefix_mismatch_rate'] * 100:.2f}%), 개입이 실현되지 않은 영향 런 {s['unrealized_runs']}판"
              + (". 잡음이 0.5%를 넘어 CPU fp32_strict 재실행이 필요하다" if s["rerun_strict"] else ""),
              f"- 처분: {d['label']}{'(잠정)' if d['provisional'] else ''}. {d['why']}", ""]
        if s["strata"]:
            L += ["층화(영향 런 수, 개입만 승, 기준선만 승):", ""]
            for sk, bins in s["strata"].items():
                L.append(f"- {sk}: " + ", ".join(f"{bk} → {v[0]}, {v[1]}, {v[2]}" for bk, v in sorted(bins.items())))
            L.append("")
        for title, rows in (("개입만 승 대표 시드", s["seeds_gain"]), ("기준선만 승 대표 시드", s["seeds_harm"])):
            if rows:
                L += [f"{title}(첫 개입 스텝 순):", ""]
                L += [f"- `{r['seed']}`: 스텝 {r['step']}, {r['act'] + 1}막 {r['floor']}층, 정책 `{r['policy']}`, 강제 `{r['forced']}`" for r in rows]
                L.append("")
    return "\n".join(L).rstrip("\n") + "\n"


# ---------------------------------------------------------------- 단계 실행

def read_dir(d: Path) -> list[dict]:
    return read_runs(d)[0] if (d / "runs").is_dir() else []


def phase_shadow(a, order: list[str], base_spec: dict, out: Path) -> int:
    spec = make_spec(base_spec, name=f"habit_shadow_{a.game_mode}", seeds=order, hooks=["sts2eval.habits:shadow"], game_mode=a.game_mode,
                     overrides=a.overrides)
    p = out / "specs" / "shadow.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_toml(spec), encoding="utf-8")
    if a.dry_run:
        return 0
    return sts2eval_run(p, a.ckpt, out / "shadow", workers=a.workers, no_canary=a.no_canary)


def phase_arms(a, order: list[str], base_spec: dict, out: Path, keys: list[str]) -> int:
    base = by_seed(read_dir(out / "shadow"))
    if len(base) < len(order) and not a.dry_run:
        print(f"그림자 통과가 끝나지 않았다({len(base)}/{len(order)}): --phase shadow를 먼저 끝낸다", file=sys.stderr)
        return 1
    for key in keys:
        aff = affected_seeds(base, key, order)
        adir = out / "arms" / key
        adir.mkdir(parents=True, exist_ok=True)
        if not aff:
            (adir / "NO_AFFECTED").write_text("그림자 통과에서 가상 개입이 한 번도 없었다\n", encoding="utf-8")
            print(f"{key}: 영향 시드 0 → 건너뜀")
            continue
        chosen = set(aff) | set(audit_sample([s for s in order if s not in set(aff)], len(order)))
        seeds = [s for s in order if s in chosen]
        spec = make_spec(base_spec, name=f"habit_{key}", seeds=seeds, hooks=[f"sts2eval.habits:{key}"], game_mode=a.game_mode,
                         overrides=a.overrides, tripwire={"margin": 1.0})       # 영향 시드만 돌아 승률이 전체와 다르다: 인계철선 무력화
        p = out / "specs" / f"{key}.toml"
        p.write_text(to_toml(spec), encoding="utf-8")
        print(f"{key}: 영향 {len(aff)}판 + 감사 {len(seeds) - len(aff)}판")
        if a.dry_run:
            continue
        code = sts2eval_run(p, a.ckpt, adir, workers=a.workers, no_canary=True)       # 카나리아는 그림자 통과에서 1회만
        if code != 0:
            print(f"{key}: sts2eval run 종료 코드 {code}", file=sys.stderr)
            return code
    return 0


def phase_report(a, order: list[str], out: Path, keys: list[str]) -> int:
    base = by_seed(read_dir(out / "shadow"))
    if not base:
        print("그림자 통과 기록이 없다", file=sys.stderr)
        return 1
    arms = {k: by_seed(read_dir(out / "arms" / k)) for k in keys if (out / "arms" / k).is_dir()}
    directions = None
    if a.stage == "B":
        directions = {k: v for k, v in promoted_from(Path(a.confirm), a.game_mode, order).items() if k in keys}
    sm = analyze_sweep(base, arms, order, stage=a.stage, game_mode=a.game_mode, keys=keys, directions=directions, ref_rate=a.ref_rate)
    sm["seed_range"] = {"start": a.start, "count": a.count, "first": order[0], "last": order[-1]}
    sm["seed_ids"] = fingerprint(order)
    sm["seeds"] = order                        # 단계 B가 겹침을 검사한다
    meta = {"ckpt": a.ckpt, "seed_range": f"[{a.start}, {a.start + a.count})"}
    text = render_report(sm, meta)
    issues = lint_markdown(text)
    if issues:
        raise SystemExit(f"보고서 표기 린트 위반 {len(issues)}건: {issues[:3]}")
    (out / "summary.json").write_text(json.dumps(sm, ensure_ascii=False, indent=1, sort_keys=True, default=str), encoding="utf-8")
    (out / "report.md").write_text(text, encoding="utf-8")
    print(f"보고서: {out / 'report.md'} (승률 {sm['baseline']['rate'] * 100:.2f}%, 통과 암 "
          f"{[k for k, s in sm['arms'].items() if s.get('promoted') or s.get('confirmed')]})")
    gate = sm["baseline"].get("gate")
    return 0 if gate is None or gate["pass"] else 6


def promoted_from(stage_a: Path, game_mode: str, order_b: list[str]) -> dict[str, int]:
    """단계 A 요약에서 통과 암과 방향을 읽는다. 모드가 다르거나 시드가 겹치면 거부한다(승자의 저주 방지)."""
    p = stage_a / "summary.json"
    if not p.is_file():
        raise SystemExit(f"단계 A 요약이 없다: {p}")
    sa = json.loads(p.read_text(encoding="utf-8"))
    if sa["stage"] != "A" or sa["game_mode"] != game_mode:
        raise SystemExit(f"단계 A 요약이 아니거나 모드가 다르다(단계 {sa['stage']}, 모드 {sa['game_mode']})")
    if set(sa.get("seeds", [])) & set(order_b):
        raise SystemExit("단계 B 시드가 단계 A와 겹친다(승자의 저주 방지: 겹치지 않는 구간을 쓴다)")
    return {k: int(s["direction"]) for k, s in sa["arms"].items() if s.get("promoted")}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=("A", "B"), default="A")
    ap.add_argument("--game-mode", choices=("standard", "dread"), default="dread")
    ap.add_argument("--seeds-file", default=str(SEEDS_DEFAULT))
    ap.add_argument("--start", type=int)
    ap.add_argument("--count", type=int)
    ap.add_argument("--arms", help="쉼표로 구분한 암 이름(기본: 17개 전부)")
    ap.add_argument("--phase", choices=("shadow", "arms", "report", "all"), default="all")
    ap.add_argument("--confirm", help="단계 B: 단계 A 출력 디렉터리")
    ap.add_argument("--backend", choices=("csharp", "rust-envd"))
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--envs", type=int)
    ap.add_argument("--weights")
    ap.add_argument("--base-spec", help="기준 명세 TOML(기본: specs/habit_base_<모드>.toml)")
    ap.add_argument("--ref-rate", type=float, help="기준선 정합성 관문의 참조 승률(예: 0.4309)")
    ap.add_argument("--no-canary", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="명세만 쓰고 sts2eval을 부르지 않는다")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    d_start, d_count = STAGE_DEFAULT[a.stage]
    a.start = d_start if a.start is None else a.start
    a.count = d_count if a.count is None else a.count
    keys = list(H.ARM_DEFS) if not a.arms or a.arms == "all" else a.arms.split(",")
    bad = [k for k in keys if k not in H.ARM_DEFS]
    if bad:
        raise SystemExit(f"모르는 암 {bad}: {sorted(H.ARM_DEFS)}")
    if a.stage == "B" and not a.confirm:
        raise SystemExit("단계 B에는 --confirm <단계 A 출력 디렉터리>가 필요하다(방향과 통과 암을 거기서 읽는다)")
    order = slice_seeds(load_seed_pool(a.seeds_file), a.start, a.count)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.dry_run and a.phase != "report":
        ensure_job_board(out)
    a.overrides = {"backend": a.backend, "device": a.device, "workers": a.workers, "envs": a.envs, "weights": a.weights}
    base_spec = load_base(a.base_spec, a.game_mode)
    if a.stage == "B":      # 단계 A 통과 암만 개입 암을 돌린다(--arms가 있으면 그 교집합)
        promoted = promoted_from(Path(a.confirm), a.game_mode, order)
        keys = [k for k in keys if k in promoted] if a.arms else list(promoted)
    plan = {"stage": a.stage, "game_mode": a.game_mode, "seeds": f"[{a.start}, {a.start + a.count})", "n": len(order), "arms": keys,
            "shadow": SHADOW_NAME, "tool_version": TOOL_VERSION}
    (out / "sweep.json").write_text(json.dumps({**plan, "ckpt": a.ckpt, "seed_ids": fingerprint(order)}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=False))
    code = 0
    if a.phase in ("shadow", "all"):
        code = phase_shadow(a, order, base_spec, out)
    if code == 0 and a.phase in ("arms", "all"):
        code = phase_arms(a, order, base_spec, out, keys)
    if code == 0 and a.phase in ("report", "all") and not a.dry_run:
        code = phase_report(a, order, out, keys)
    return code


if __name__ == "__main__":
    sys.exit(main())
