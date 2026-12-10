#!/usr/bin/env python3
"""Gate 0-d 기회 센서스(`design_rust_calc_tactical_20261210.md` 6.3절): 학습 전에 전술 블록의 이득 상한을 재는 읽기 전용 진단 도구.

얼린 체크포인트(예: `v8000_ema.pt`)를 Rust 백엔드로 그대로 돌리되 reset 에 `tactical_calc: true` 만 더해 Rust 가 전술 확장 블록을 내게 하고, 망은 그 블록을
읽지 않는다(체크포인트의 `tactical_calc` 는 0 이다: 행동은 평소 그리디와 같다). 런마다 턴 단위 요약만 남기고, 네 가지 "놓친 기회"를 센다.

  놓친 생존 계획   사망한 전투의 마지막 턴 첫 프레임에서 eot_lethal = 0(카드 계획으로 생존 가능)이었다.
                  - 한 장·한 스텝으로 닫히는 생존(지금 턴을 끝내거나 후보 하나 뒤 바로 끝내도 생존)이 없으면 "다중 카드 생존"으로 따로 센다.
  놓친 포션 생존   마지막 턴에 eot_lethal = 1 인데 survive_pot_enable = 1(포션 한 병이면 생존)이었다.
  놓친 전체 처치   사망한 전투의 어느 턴 첫 프레임에서 kill_all = 1 이었다(그 전투는 끝나지 않고 사망으로 끝났다).
                  (참고: 포션이 있어야만 되는 전체 처치 kill_all_pot_enable 도 따로 센다. 게이트 합산에는 설계서대로 넣지 않는다.)
  Dread 교정 치명  마지막 턴에서 교정 손실(glob 2열)은 HP 이상인데 교정을 뺀 손실(2열 − 3열 × 최대 HP / HP)은 HP 미만: 형식 27 열이 낙관적이던 사망.

게이트(설계서 6.3절): (놓친 생존 ∪ 놓친 전체 처치)가 런의 0.5% 미만이고 `리턴 − V_pub` 잔차를 glob_tc 로 릿지 회귀한 교차검증 설명 분산 증가(ΔR²)가
0.5% 미만이면 NO-GO(Gate 1 로 가지 않는다). 임계값은 설계서가 정한 값이다. 교정 활성(권능별 프레임 비율)도 같이 보고한다.

  # 수집(포드·sts2builder 의 Rust 백엔드, 벤치마크 시드 밖의 결정적 시드)
  python tools/tactical_census.py run --ckpt v8000_ema.pt --out runs/census/dread_v8000 --runs 2500 --game-mode dread --envs 16 --procs 2
  # 분석(런 기록 → 지표·판정)
  python tools/tactical_census.py analyze runs/census/dread_v8000/census.jsonl --json runs/census/dread_v8000/summary.json

읽기 전용: 학습 가중치·옵티마이저·체크포인트를 쓰지 않는다. 학습 입력으로도 쓰지 않는다. 이 도구는 `sts2rl` 안의 어떤 것도 고치지 않는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

TOOL_VERSION = 1
THRESH_MISS = 0.005         # 설계서 6.3절: 놓친 생존 + 놓친 처치(런 비율)
THRESH_R2 = 0.005           # 설계서 6.3절: 설명 분산 증가
END_TURN = 1                # ActionKind.END_TURN

# glob_tc 열(설계서 4.4절)
G_VALID, G_EXACT, G_LOSS_NOW, G_D_LOSS_NOW, G_BLOCK_MAX = 0, 1, 2, 3, 4
G_EOT_LETHAL, G_SURV_POT, G_KILL_ALL, G_KILL_POT, G_DOM_EOT, G_EXPLOSIVE, G_DOM_ID = 8, 10, 11, 12, 21, 22, 23
# cand_tc 열(설계서 4.5절)
C_VALID, C_D_KILLS, C_LOSS_AFTER, C_D_LOSS_AFTER = 0, 3, 5, 6


# ================================================================ 수집: 턴 단위 요약을 만드는 훅

def _hook_base():
    from sts2eval.hooks import Hook
    return Hook


def make_hook():
    """`PyDriver` 훅. 풀이 낸 전술 블록(Obs.tac_glob·tac_cand)을 턴 단위로 요약한다(행동은 건드리지 않는다)."""
    Hook = _hook_base()

    class CensusHook(Hook):
        name = "tac_census"
        version = TOOL_VERSION
        wants = ("v_pub",)

        def on_run_start(self, run):
            run.state[self.name] = {"turns": [], "cur": None, "combat": -1, "in_combat": False, "by_dom": {}, "frames": 0, "blocks": 0}

        def on_step(self, run, obs, out, action):
            st = run.state[self.name]
            if not obs.in_combat:
                st["in_combat"], st["cur"] = False, None
                return
            if not st["in_combat"]:                 # 새 전투
                st["combat"] += 1
                st["in_combat"], st["cur"] = True, None
            g, c = obs.tac_glob, obs.tac_cand
            if g is None or c is None:
                raise RuntimeError("전술 확장 블록이 없는 프레임: 풀이 reset 의 tactical_calc 를 보내지 않았거나 fool-envd 가 블록을 내지 않는다")
            if g[G_VALID] < 0.5:                    # 적 턴의 선택·전투 중 카드 선택 등: 블록 없음
                return
            st["frames"] += 1
            valid = c[:, C_VALID] > 0.5 if len(c) else np.zeros(0, bool)
            corr = bool(g[G_D_LOSS_NOW] != 0.0 or (valid.any() and (np.any(c[valid, C_D_KILLS] != 0.0) or np.any(c[valid, C_D_LOSS_AFTER] != 0.0))))
            dom = int(round(float(g[G_DOM_ID])))
            e = st["by_dom"].setdefault(dom, [0, 0])
            e[0] += 1
            e[1] += int(corr)
            if st["cur"] is None:                   # 턴의 첫 프레임: 카드를 내기 전 상태
                single = bool(g[G_LOSS_NOW] < 1.0 or (valid.any() and np.any(c[valid, C_LOSS_AFTER] < 1.0)))
                v = out.extras.get("v_pub") if out is not None and getattr(out, "extras", None) else None
                st["cur"] = {"c": st["combat"], "t": sum(1 for t in st["turns"] if t["c"] == st["combat"]), "hp": int(obs.hp), "mhp": int(obs.max_hp),
                             "g": [round(float(x), 5) for x in g], "ss": single, "v": None if v is None else float(v), "n": 0}
                st["turns"].append(st["cur"])
            st["cur"]["n"] += 1
            if 0 <= int(action) < len(obs.cand_ints) and int(obs.cand_ints[int(action), 0]) == END_TURN:
                st["cur"] = None

        def on_run_end(self, run, final, result):
            st = run.state[self.name]
            dead = (not result["win"]) and (not result["stuck"]) and result.get("err") is None
            return {"win": bool(result["win"]), "stuck": bool(result["stuck"]), "floor": int(result["floor"]), "act": int(result["act"]),
                    "died_in_combat": bool(dead and st["in_combat"]), "last_combat": st["combat"], "turns": st["turns"],
                    "by_dom": {str(k): v for k, v in st["by_dom"].items()}, "frames": st["frames"]}

    return CensusHook()


# ================================================================ 분석 코어(순수 함수; 합성 기록으로 테스트한다)

def classify_run(rec: dict) -> dict:
    """런 기록 하나 → 놓친 기회 플래그. 사망 전투가 없으면(승리·정체·전투 밖 사망) 모두 False."""
    flags = dict(died_in_combat=False, miss_survival_plan=False, miss_survival_multi=False, miss_potion_save=False,
                 miss_kill_all=False, miss_potion_kill=False, dread_corrected_lethal=False)
    if not rec.get("died_in_combat"):
        return flags
    flags["died_in_combat"] = True
    turns = [t for t in rec["turns"] if t["c"] == rec["last_combat"] and t["g"][G_VALID] > 0.5]
    if not turns:
        return flags
    last = turns[-1]
    g, hp, mhp = last["g"], max(1, int(last["hp"])), max(1, int(last["mhp"]))
    if g[G_EOT_LETHAL] < 0.5:
        flags["miss_survival_plan"] = True
        flags["miss_survival_multi"] = not last["ss"]
    elif g[G_SURV_POT] >= 0.5:
        flags["miss_potion_save"] = True
    uncorrected = g[G_LOSS_NOW] - g[G_D_LOSS_NOW] * mhp / hp
    flags["dread_corrected_lethal"] = bool(g[G_LOSS_NOW] >= 1.0 and uncorrected < 1.0 - 1e-6)
    for t in turns:     # 사망한 전투라 어느 턴도 전투를 끝내지 못했다
        if t["g"][G_KILL_ALL] >= 0.5:
            flags["miss_kill_all"] = True
        elif t["g"][G_KILL_POT] >= 0.5:
            flags["miss_potion_kill"] = True
    return flags


def _ridge_cv_gain(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float, folds: int, seed: int) -> float:
    """런 단위 K-겹 교차검증에서 릿지 회귀(절편 포함)의 SSE 가 평균만 쓰는 기준선보다 얼마나 줄었나(1 − SSE_모델/SSE_기준선). 음수 가능."""
    uniq = np.unique(groups)
    if len(uniq) < folds or len(y) < 4 * folds:
        return float("nan")
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % folds))
    fid = np.array([fold_of[g] for g in groups])
    sse_m = sse_b = 0.0
    for k in range(folds):
        tr, te = fid != k, fid == k
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        A = (X[tr] - mu) / sd
        ym = y[tr].mean()
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred = ((X[te] - mu) / sd) @ w + ym
        sse_m += float(((y[te] - pred) ** 2).sum())
        sse_b += float(((y[te] - ym) ** 2).sum())
    return 1.0 - sse_m / sse_b if sse_b > 0 else float("nan")


def info_gain(runs: list[dict], *, alpha: float = 10.0, folds: int = 5, seed: int = 0) -> dict:
    """전투 턴 첫 프레임에서 잔차(승패 − V_pub)를 glob_tc(0–22열 + 권능 원핫)에 릿지 회귀한 교차검증 설명 분산 증가. V_pub 가 없으면 건너뛴다.
    주의: V_pub 는 성형 리턴의 예측이라 승패와 척도가 다르다. 절편이 평균 편향을 흡수하므로 ΔR² 는 "블록이 잔차의 분산을 얼마나 설명하나"를 잰다."""
    rows, y, grp = [], [], []
    for gi, rec in enumerate(runs):
        if rec.get("stuck"):
            continue
        for t in rec["turns"]:
            if t["g"][G_VALID] > 0.5 and t.get("v") is not None and math.isfinite(t["v"]):
                dom = int(round(t["g"][G_DOM_ID]))
                oh = [0.0] * 13
                oh[max(0, min(12, dom))] = 1.0
                rows.append(t["g"][:G_DOM_ID] + oh)
                y.append((1.0 if rec["win"] else 0.0) - t["v"])
                grp.append(gi)
    if len(rows) < 100:
        return {"delta_r2": None, "n_turns": len(rows), "note": "V_pub 가 있는 전투 턴이 100개 미만이라 회귀를 건너뛴다"}
    X, y, grp = np.asarray(rows, np.float64), np.asarray(y, np.float64), np.asarray(grp)
    return {"delta_r2": _ridge_cv_gain(X, y, grp, alpha, folds, seed), "n_turns": int(len(y)), "alpha": alpha, "folds": folds,
            "target": "win − V_pub (절편 포함, 런 단위 교차검증)"}


def analyze(runs: list[dict], *, alpha: float = 10.0, folds: int = 5, seed: int = 0) -> dict:
    """런 기록(`on_run_end` 반환값) 목록 → 지표와 판정."""
    from sts2eval.stats import wilson
    n = len(runs)
    flags = [classify_run(r) for r in runs]
    count = lambda key: sum(f[key] for f in flags)       # noqa: E731
    surv = [f["miss_survival_plan"] or f["miss_potion_save"] for f in flags]
    kill = [f["miss_kill_all"] for f in flags]
    union = [a or b for a, b in zip(surv, kill)]
    rate = lambda k: {"n": int(k), "rate": k / n if n else 0.0, "ci95": [round(x, 5) for x in wilson(int(k), n)]}      # noqa: E731
    by_dom: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in runs:
        for dom, (nf, nc) in r.get("by_dom", {}).items():
            by_dom[int(dom)][0] += nf
            by_dom[int(dom)][1] += nc
    tot_f, tot_c = sum(v[0] for v in by_dom.values()), sum(v[1] for v in by_dom.values())
    gain = info_gain(runs, alpha=alpha, folds=folds, seed=seed)
    miss_rate = sum(union) / n if n else 0.0
    dr2 = gain.get("delta_r2")
    no_go = n > 0 and miss_rate < THRESH_MISS and (dr2 is None or not math.isfinite(dr2) or dr2 < THRESH_R2)
    return {
        "tool_version": TOOL_VERSION, "runs": n, "wins": sum(bool(r["win"]) for r in runs), "stuck": sum(bool(r.get("stuck")) for r in runs),
        "died_in_combat": rate(count("died_in_combat")),
        "missed": {
            "survival_plan": rate(count("miss_survival_plan")),
            "survival_plan_multi_card": rate(count("miss_survival_multi")),
            "potion_save": rate(count("miss_potion_save")),
            "survival_or_potion": rate(sum(surv)),
            "kill_all": rate(count("miss_kill_all")),
            "potion_kill_enable_info": rate(count("miss_potion_kill")),
            "survival_or_kill_union": rate(sum(union)),
            "survival_plus_kill_sum": (sum(surv) + sum(kill)) / n if n else 0.0,
            "dread_corrected_lethal": rate(count("dread_corrected_lethal")),
        },
        "correction_active": {"frames": int(tot_f), "rate": tot_c / tot_f if tot_f else 0.0,
                              "by_dominion": {str(k): {"frames": v[0], "rate": v[1] / v[0] if v[0] else 0.0} for k, v in sorted(by_dom.items())}},
        "info_gain": gain,
        "gate": {"thresholds": {"missed_union": THRESH_MISS, "delta_r2": THRESH_R2}, "missed_union_rate": miss_rate, "delta_r2": dr2,
                 "verdict": "NO-GO" if no_go else "GO(센서스 통과: Gate 1 후보)",
                 "note": "NO-GO 는 학습 없이 닫는다. 임계값 0.5% 는 설계서가 정한 값이다. 표본이 작으면 신뢰 구간을 함께 본다."},
    }


def render(summary: dict) -> str:
    """한국어 요약(표 셀에 파이프 문자를 쓰지 않는다)."""
    m, g, c = summary["missed"], summary["gate"], summary["correction_active"]
    pct = lambda d: f"{100 * d['rate']:.2f}% ({d['n']}/{summary['runs']}, 95% 구간 {100 * d['ci95'][0]:.2f}–{100 * d['ci95'][1]:.2f}%)"      # noqa: E731
    lines = [f"# Gate 0-d 기회 센서스 (런 {summary['runs']}, 승리 {summary['wins']}, 전투 중 사망 {summary['died_in_combat']['n']})", "",
             "| 지표 | 값 |", "| :--- | :--- |",
             f"| 놓친 생존 계획 | {pct(m['survival_plan'])} |", f"| 그중 다중 카드 생존 | {pct(m['survival_plan_multi_card'])} |",
             f"| 놓친 포션 생존 | {pct(m['potion_save'])} |", f"| 놓친 전체 처치 | {pct(m['kill_all'])} |",
             f"| 포션이 있어야만 되는 전체 처치(참고) | {pct(m['potion_kill_enable_info'])} |",
             f"| Dread 교정 치명 | {pct(m['dread_corrected_lethal'])} |",
             f"| 놓친 생존 ∪ 놓친 전체 처치(게이트) | {pct(m['survival_or_kill_union'])} |",
             f"| 교정 활성 프레임 비율 | {100 * c['rate']:.2f}% ({c['frames']} 프레임) |"]
    for dom, v in c["by_dominion"].items():
        lines.append(f"| 권능 {dom} 교정 활성 | {100 * v['rate']:.2f}% ({v['frames']} 프레임) |")
    ig = summary["info_gain"]
    r2 = ig.get("delta_r2")
    lines.append(f"| 설명 분산 증가 ΔR² | {'없음' if r2 is None else format(100 * r2, '.2f') + '%'} (턴 {ig['n_turns']}) |")
    lines += ["", f"판정: {g['verdict']} (게이트 임계 {100 * THRESH_MISS:.1f}% / {100 * THRESH_R2:.1f}%)"]
    return "\n".join(lines)


# ================================================================ 명령줄

def census_seeds(n: int, start: int = 0, exclude: set[str] | None = None) -> list[str]:
    """결정적 센서스 시드 n개: sha256("tac_census_v1:<i>") → 10자(풀과 같은 알파벳). 저장소의 시드 풀(seeds/*.json)과 겹치면 건너뛴다."""
    alphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    out, i = [], start
    banned = exclude if exclude is not None else pool_seeds()
    while len(out) < n:
        d = int.from_bytes(hashlib.sha256(f"tac_census_v1:{i}".encode()).digest()[:8], "big")
        s = "".join(alphabet[(d // len(alphabet) ** k) % len(alphabet)] for k in range(10))
        i += 1
        if s not in banned:
            out.append(s)
    return out


def pool_seeds() -> set[str]:
    banned: set[str] = set()
    for p in (REPO / "seeds").glob("*"):
        try:
            if p.suffix == ".json":
                doc = json.loads(p.read_text())
                doc = doc.get("seeds", doc.get("eval", [])) if isinstance(doc, dict) else doc
                banned |= {str(s) for s in doc}
            elif p.suffix == ".txt":
                banned |= {ln.strip() for ln in p.read_text().splitlines() if ln.strip()}
        except (OSError, ValueError):
            continue
    return banned


def cmd_run(a) -> int:
    from sts2eval.contract import EpisodeKind, ResetSpec
    from sts2eval.driver_py import PyDriver
    from sts2eval.envpool import open_pool
    from sts2eval.policy import PolicyRunner
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runner = PolicyRunner.from_checkpoint(a.ckpt, weights=a.weights, device=a.device)
    if runner.contract.tactical_calc:
        raise SystemExit("이 체크포인트는 이미 tactical_calc 를 읽는다: 센서스는 블록을 읽지 않는 얼린 체크포인트용이다")
    # 풀만 블록을 받는다(Rust 가 계산하고 망은 읽지 않는다). 정책 계약은 체크포인트에서 유도한 그대로다
    pool_contract = runner.contract.with_override(reason="Gate 0-d 센서스: Rust 가 전술 블록을 내게 하되 얼린 망은 읽지 않는다", tactical_calc=1)
    seeds = census_seeds(a.runs, a.start)
    (out / "seeds.json").write_text(json.dumps({"seeds": seeds, "rule": "sha256(tac_census_v1:i)", "start": a.start}))
    pool = open_pool("rust-envd", a.envs, pool_contract, log_dir=out / "logs", procs=a.procs, binary=a.binary)
    try:
        driver = PyDriver(pool, runner, runner.contract.limits, arm="census", hooks=[make_hook()])
        tasks = [ResetSpec(EpisodeKind.RUN, s, game_mode=a.game_mode, tag=s) for s in seeds]
        recs = driver.run(tasks)
    finally:
        pool.close()
    with (out / "census.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            h = r["hooks"].get("tac_census")
            if h is not None:
                f.write(json.dumps({"seed": r["key"]["seed"], **h}, separators=(",", ":")) + "\n")
    print(f"런 {len(recs)}개 → {out / 'census.jsonl'}")
    return cmd_analyze(argparse.Namespace(path=str(out / "census.jsonl"), json=str(out / "summary.json"), alpha=10.0, folds=5, seed=0))


def cmd_analyze(a) -> int:
    runs = [json.loads(ln) for ln in Path(a.path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary = analyze(runs, alpha=a.alpha, folds=a.folds, seed=a.seed)
    if a.json:
        Path(a.json).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(render(summary))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Rust 백엔드로 얼린 체크포인트를 돌려 턴 요약을 모은다(포드·sts2builder 에서)")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--runs", type=int, default=2500)
    r.add_argument("--start", type=int, default=0, help="시드 순번 시작(겹치지 않는 구간으로 나눠 돌릴 때)")
    r.add_argument("--game-mode", choices=("standard", "dread"), default="dread")
    r.add_argument("--weights", default="auto")
    r.add_argument("--device", default="cpu")
    r.add_argument("--envs", type=int, default=16)
    r.add_argument("--procs", type=int, default=1)
    r.add_argument("--binary")
    r.set_defaults(fn=cmd_run)
    n = sub.add_parser("analyze", help="런 기록(jsonl)에서 지표·판정을 계산한다")
    n.add_argument("path")
    n.add_argument("--json")
    n.add_argument("--alpha", type=float, default=10.0)
    n.add_argument("--folds", type=int, default=5)
    n.add_argument("--seed", type=int, default=0)
    n.set_defaults(fn=cmd_analyze)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
