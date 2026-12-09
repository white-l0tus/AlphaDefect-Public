#!/usr/bin/env python3
"""Proposal 4 Gate 0 v2: 공포(Dread) 모드 오프라인 CRN ExIt 라벨의 품질·수율 감사(설계 research_notes/design_exit_gate0_v2_20261209.md).

프로토콜 2(기본):
  런 단위 표본   시드 EXITG0V2{k:07d}를 순서대로 시작하고, 한 번 시작한 런은 끝까지 완주한다. 정지는 런 경계에서만:
                 새 런을 시작하지 않는 조건 = (시작 ≥ --max-runs) 또는 (완료 ≥ --min-runs 이고 판정 묶음 A1/A2/A3의 방출 레코드가 정원 이상).
                 --abort-roots는 안전 차단기(작동하면 truncated, 판정 INVALID)일 뿐 정지 기준이 아니다.
  7층위 표집     A1E/A1B(0.5) A2E/A2B(0.75) A3E/A3B1/A3B2(1.0), blake2b(seed, floor)로 결정. 정예는 전 막, 보스는 항상, 일반은 --rooms Monster일 때만.
                 A3B1은 joint_double_boss: 2보스 종료(런 승패 0/1)까지 그리디로 롤아웃한다.
  보정 점수      막별 Platt p_cal(surv_win)이 롤아웃 점수다. 감사 전 사전 패스(감사 없는 그리디 완주 런 --calib-runs개, 접두사 EXITCAL)로 맞추고
                 보류 20% ECE ≤ 0.05·Brier 개선 게이트를 통과해야 감사를 시작한다(calibrator.json, calibration_report.json).
                 surv(최종 클리어 + 사망 층)는 BucketNet이 CUDA Graph 안에서 함께 낸다(--cuda-graph).
  전투·결정 필터 전투 위험 필터(p_die_here ≥ 0.04 또는 hp ≤ 50%, 보스 항상) + 트리거 T1–T5(턴당 3, 전투당 60/25) + 후보 예약 [greedy, top-2, END_TURN, best_potion].
  단계           1단계 m1a → 가지치기 → m1b, 2단계 m2, 경계 확장 m3(1회), 보류 m_holdout(stage2_loose 범위), 층위별 문턱. restore는 rewards: true, keep_top: true.
  종단 진실 감사 A1·A2 방출 레코드 중 60건을 [a0, a_best] × 32 새 시드로 런 종료까지 롤아웃(truth.jsonl).
  판정           런 군집 CR1 표준오차(z_cl), 군집 부트스트랩, Clopper–Pearson, 수율 Y(records/GPU시간 × --gpu-share),
                 INVALID / NO-GO / GO_OFFLINE_KL / GO_THROTTLED_ONLINE / GO_ONLINE.
엔진: Rust는 단일 게임 파이프 `fool-alphadefect-adapter frames`(fool-envd는 배치 전용이라 reset이 configure required로 실패). --engine auto는 Rust를
시험해 보고(첫 전투까지 진행해 snapshot / restore reseed를 실제로 호출) 안 되면 C# Sts2Headless로 폴백하며 그 사유를 요약에 남긴다.
결과: <out>/records.jsonl(방출 라벨), stage2_records.jsonl(보류 재측정 전체), truth.jsonl, calibrator.json, calibration_report.json,
      gate0_summary.json(판정), engine.log.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 python tools/dread_exit_gate0.py --ckpt dread_ema.pt --out runs/gate0v2 \
      --device cuda:0 --precision bf16 --cuda-graph --workers 8 --envs-per-worker 8

프로토콜 1(--protocol 1, v1 재현용): 국면 수 정지, 절대 문턱, surv_win 원값. 아래는 v1 설명이다.

체크포인트의 탐욕 정책으로 런을 돌리다가 대상 전투(1막 정예·보스, 2–3막 보스)의 비자명한 결정에서 국면을 저장하고,
같은 reseed 정수(CRN)를 후보끼리 나눠 쓰는 전투 끝까지의 롤아웃으로 탐욕 수 a0보다 나은 수 a_best를 찾는다.
  1단계  후보 k_top개 × m1 시드. 최선의 비탐욕 후보의 짝지은 평균 이득이 0.03 이상일 때만 2단계
  2단계  a_best와 a0 × m2 시드(1단계와 겹치지 않음)
  방출   gain_all(1·2단계), gain_s2, t_all, dv_pub 네 조건을 모두 통과
  검증   방출한 국면에서 곧바로 m_holdout 시드(앞의 두 단계와 겹치지 않음)로 다시 잰다
롤아웃 점수는 --score-head가 정한다(auto: 생존 헤드가 있는 체크포인트면 surv_win, 아니면 v_pub).
  surv_win  전투 뒤 첫 프레임의 P(최종 클리어 | 공개 국면) = sigmoid(surv[:, 3]). 죽음·막힘 0, 런 승리 1.
  v_pub     전투 뒤 첫 프레임의 V_pub. 죽음·막힘 -1, 런 승리 victory_reward + act3_boss2_reward(체크포인트 config).
  hp_ratio  v_pub인데 공개 가치 헤드가 없을 때. 0.5 + 0.5·hp/max_hp, 죽음·막힘 0, 런 승리 1.
v1 엔진: 국면 snapshot / restore(reseed, keep_top, first)가 필요하다. 현재 fool-envd에는 없고 C# Sts2Headless에만 있다.
v1 결과: <out>/records.jsonl(방출한 라벨), <out>/gate0_summary.json(판정 GO / NO-GO), <out>/engine.log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from sts2env.env import EngineError, _Process, dotnet_path  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind, parse  # noqa: E402
from sts2rl import exit_stats, exit_teacher, hard_case  # noqa: E402
from sts2rl.exit_stats import T_CAP, paired_stats  # noqa: E402,F401  (T_CAP: 테스트·호환용 재노출)

CHARACTER = "FOOL"
SLOT = 0
GAIN_S1_MIN = 0.03              # 2단계로 넘어갈 1단계 이득
GO_MIN_RECORDS, GO_MIN_Z, GO_MAX_REGRESSION, GO_MIN_GAIN = 50, 3.0, 0.05, 0.03
MAX_CONSECUTIVE_ERRORS = 5
SURV_WIN_INDEX = 3              # surv 로짓의 마일스톤 [1막, 2막, 3막 보스1, 최종 클리어] 중 최종 클리어


# ---------------------------------------------------------------- 통계·시드

def gate0_verdict(holdout_gains) -> dict:
    """방출한 국면별 holdout 평균 이득들의 판정. root_level_z는 국면을 표본 하나로 센 z."""
    g = np.asarray(holdout_gains, np.float64)
    n = len(g)
    mean = float(g.mean()) if n else 0.0
    z = paired_stats(g, np.zeros(n))["t"] if n else 0.0
    reg = float((g < 0).mean()) if n else 0.0
    go = n >= GO_MIN_RECORDS and z >= GO_MIN_Z and reg <= GO_MAX_REGRESSION and mean >= GO_MIN_GAIN
    return {"n_records": n, "mean_holdout_gain": mean, "root_level_z": z, "regression_rate": reg, "verdict": "GO" if go else "NO-GO"}


def crn_seeds(run_seed: str, step: int, m1: int, m2: int, m_holdout: int) -> tuple[list[int], list[int], list[int]]:
    """(1단계, 2단계, holdout)의 reseed 정수. 모두 서로 다른 0이 아닌 uint32이고 (런 시드, 걸음)으로 정해진다."""
    key = int.from_bytes(hashlib.blake2b(f"{run_seed}|{step}".encode(), digest_size=16).digest(), "little")
    rng = np.random.default_rng(key)
    total, seen = m1 + m2 + m_holdout, {}
    while len(seen) < total:
        seen[int(rng.integers(1, 1 << 32))] = None
    s = list(seen)
    return s[:m1], s[m1:m1 + m2], s[m1 + m2:]


def check_prefix(prefix: str, start: int) -> None:
    if start < 0:
        raise ValueError("--start-seed ≥ 0")
    hard_case.check_not_eval_seed(prefix or "-")
    run_seed(prefix, start)


def run_seed(prefix: str, k: int) -> str:
    """k번째 런 시드. 평가 시드면 예외."""
    seed = f"{prefix}{k:07d}"
    hard_case.check_not_eval_seed(seed)
    return seed


# ---------------------------------------------------------------- 후보

def candidate_key(o, c: int, kids: dict) -> tuple:
    """관측에서 구별할 수 없는 후보끼리 같은 키(sts2rl.greedy.equivalence_classes의 키)."""
    from sts2rl.greedy import _content
    ci = o.cand_ints[c]
    a = int(ci[1])
    return (int(ci[0]), int(ci[3]), int(ci[4]), o.cand_feats[c].tobytes(), _content(o, a, kids) if a >= 0 else None, int(ci[2]))


def _kids(o) -> dict:
    kids: dict[int, list[int]] = {}
    for k in np.flatnonzero(o.tok_ints[:, 3] >= 0):
        kids.setdefault(int(o.tok_ints[k, 3]), []).append(int(k))
    return kids


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, np.float64)
    e = np.exp(x - x[np.isfinite(x)].max())
    return e / e.sum()


def pick_candidates(o, logits, k_top: int) -> tuple[list[int], float]:
    """(후보들, p_greedy). 첫 후보는 탐욕 수 a0(argmax), 나머지는 다른 등가 부류의 대표를 합친 확률 순으로. p_greedy는 a0 부류의 확률."""
    from sts2rl.greedy import equivalence_classes
    n = o.num_actions
    pr = softmax(np.asarray(logits)[:n])
    cls = equivalence_classes(o)
    mass: dict[int, float] = {}
    for c, k in enumerate(cls):
        mass[k] = mass.get(k, 0.0) + float(pr[c])
    a0 = int(np.argmax(np.asarray(logits)[:n]))
    others = sorted((k for k in mass if k != cls[a0] and mass[k] > 0), key=lambda k: (-mass[k], k))
    return [a0, *others][:k_top], mass[cls[a0]]


def remap_action(root, action: int, after) -> int:
    """reseed로 후보 순서가 바뀔 수 있는 결정(뽑을 더미에서 고르기 등)에서 root의 action과 같은 내용의 후보 번호."""
    want = candidate_key(root, action, _kids(root))
    kids = _kids(after)
    for c in ([action] if action < after.num_actions else []) + list(range(after.num_actions)):
        if candidate_key(after, c, kids) == want:
            return c
    raise EngineError("reseed 뒤에 같은 후보를 찾지 못했다")


def is_target_room(room: str | None, act: int, rooms: frozenset) -> bool:
    """act는 0부터. 정예는 1막만 대상이다."""
    return room in rooms and (room != "Elite" or act == 0)


# ---------------------------------------------------------------- 게임(제너레이터)
# 게임은 ("env", 요청) 또는 ("net", 관측)을 내놓고 응답(관측·JSON, 또는 (logits, value))을 받는다. drive()가 여러 게임을 묶어 돌린다.

def combat_over(o, root) -> bool:
    return bool(o.done or o.stuck or o.num_actions == 0 or not o.in_combat or o.combats_won > root.combats_won)


def resolve_score_head(requested: str, survival_head: bool, has_pub: bool) -> str:
    """--score-head → 실제로 쓰는 점수("surv_win" | "v_pub" | "hp_ratio")."""
    head = ("surv_win" if survival_head else "v_pub") if requested == "auto" else requested
    if head == "surv_win" and not survival_head:
        raise SystemExit("--score-head surv_win: 이 체크포인트에는 생존 헤드(model.survival_head)가 없다")
    return "hp_ratio" if head == "v_pub" and not has_pub else head


def terminal_scores(score_head: str, train_cfg: dict) -> tuple[float, float]:
    """(죽음·막힘 점수, 런 승리 점수). v_pub의 승리는 학습의 승리 보상 합이다."""
    if score_head != "v_pub":
        return 0.0, 1.0
    return -1.0, float(train_cfg.get("victory_reward", 1.0)) + float(train_cfg.get("act3_boss2_reward", 0.0))


def surv_win_prob(surv) -> np.ndarray:
    """surv 로짓 [N, 4 + SURV_BINS] → P(최종 클리어) float32 [N]."""
    x = np.asarray(surv, np.float64)[:, SURV_WIN_INDEX]
    return np.exp(-np.logaddexp(0.0, -x)).astype(np.float32)


def terminal_score(o, score_head: str, terminal: tuple[float, float]):
    """전투가 끝난 프레임의 점수. None이면 이 프레임의 망 값(surv_win 또는 V_pub)을 써야 한다."""
    death, victory = terminal
    if o.stuck or (o.done and not o.victory):
        return death
    if o.done:
        return victory
    if o.num_actions == 0:
        return death
    return 0.5 + 0.5 * o.hp / max(1, o.max_hp) if score_head == "hp_ratio" else None


def rollout(root, action: int, reseed: int, cfg: dict):
    """저장한 국면에서 reseed → action → 전투 끝까지 탐욕. 반환 (점수, 첫 수 직후의 망 값 또는 None, 걸음 수)."""
    req = {"op": "restore", "slot": SLOT, "reseed": reseed, "keep_top": True, "rewards": False}
    if root.decision == DecisionKind.COMBAT:      # 손패·물약·대상은 뽑을 더미를 다시 섞어도 순서가 같다
        o = yield "env", {**req, "first": action}
    else:
        o = yield "env", req
        o = yield "env", {"op": "step", "action": remap_action(root, action, o)}
    head, terminal = cfg["score_head"], cfg["terminal"]
    has_value, steps, after = head != "hp_ratio", 1, None
    while True:
        over = combat_over(o, root)
        if over:
            score = terminal_score(o, head, terminal)
            if score is None:
                _, score = yield "net", o
            return float(score), (float(score) if steps == 1 and has_value else after), steps
        if steps >= cfg["max_combat_steps"]:
            return terminal[0], after, steps          # 걸음 상한은 막힘으로 센다
        logits, value = yield "net", o
        if steps == 1 and has_value:
            after = float(value)
        o = yield "env", {"op": "step", "action": int(np.argmax(logits[:o.num_actions]))}
        steps += 1


def _stage(root, actions: list[int], seeds: list[int], cfg: dict):
    """같은 시드를 모든 행동이 나눠 쓴다(CRN). 반환 ({행동: 점수들}, {행동: 직후 망 값들}, 롤아웃 수)."""
    scores, after = {a: [] for a in actions}, {a: [] for a in actions}
    for s in seeds:
        for a in actions:
            score, v, _ = yield from rollout(root, a, s, cfg)
            scores[a].append(score)
            after[a].append(v)
    return scores, after, len(seeds) * len(actions)


def audit_root(root, cands: list[int], seeds: tuple, cfg: dict):
    """저장해 둔 국면(SLOT) 하나를 감사한다. 반환 (결과 dict, 방출 여부)."""
    s1, s2, hold = seeds
    a0 = cands[0]
    sc1, av1, n = yield from _stage(root, cands, s1, cfg)
    stage1 = {a: paired_stats(sc1[a], sc1[a0]) for a in cands[1:]}
    best = max(cands[1:], key=lambda a: stage1[a]["mean"])       # 동률이면 정책 확률이 높은 쪽
    res = {"a0": a0, "a_best": best, "candidates": cands, "gain_s1": stage1[best]["mean"], "rollouts": n, "stage2": False,
           "seeds_stage1": s1, "scores_stage1": {str(a): sc1[a] for a in cands}}
    if res["gain_s1"] < GAIN_S1_MIN:
        return res, False
    sc2, av2, n = yield from _stage(root, [a0, best], s2, cfg)
    all_best, all_a0 = sc1[best] + sc2[best], sc1[a0] + sc2[a0]
    st_all, st_s2 = paired_stats(all_best, all_a0), paired_stats(sc2[best], sc2[a0])
    dv = [x - y for x, y in zip(av1[best] + av2[best], av1[a0] + av2[a0]) if x is not None and y is not None]
    res.update(stage2=True, rollouts=res["rollouts"] + n, seeds_stage2=s2,
               scores_stage2={str(a): sc2[a] for a in (a0, best)}, gain_s2=st_s2["mean"], gain_all=st_all["mean"],
               t_all=st_all["t"], dv_pub=float(np.mean(dv)) if dv else None)
    th = cfg["thresholds"]
    passed = (res["gain_all"] >= th["gain_all_min"] and res["gain_s2"] >= th["gain_s2_min"] and res["t_all"] >= th["t_all_min"]
              and (cfg["score_head"] == "hp_ratio" or (res["dv_pub"] is not None and res["dv_pub"] > 0.0)))
    if not passed:
        return res, False
    sch, _, n = yield from _stage(root, [a0, best], hold, cfg)
    res.update(rollouts=res["rollouts"] + n, seeds_holdout=hold, scores_holdout={str(a): sch[a] for a in (a0, best)},
               holdout=paired_stats(sch[best], sch[a0]))
    return res, True


def frame_json(o) -> dict:
    return {k: np.asarray(getattr(o, k)).tolist() for k in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")}


def describe_action(o, a: int, vocab) -> str:
    ci = o.cand_ints[a]
    kind, vid = ActionKind(int(ci[0])).name, int(ci[3])
    if vid <= 0 and ci[1] >= 0:      # 카드·물약은 대상 A 기록의 어휘 번호
        vid = int(o.tok_ints[ci[1], 1])
    name = f"{kind} {vocab[vid]}" if vocab is not None and 0 < vid < len(vocab) else kind
    return f"{name} → tok{int(ci[2])}" if ci[2] >= 0 else name


def audit_game(seed: str, cfg: dict, take_root, emit):
    """런 하나. take_root() → 이 국면을 감사해도 되면 True, None이면 목표를 채워 그만둔다. emit(kind, payload)."""
    o = yield "env", {**cfg["reset"], "seed": seed}
    room = encounter = None
    actions: list[int] = []
    while not (o.done or o.stuck or o.num_actions == 0 or len(actions) >= cfg["max_run_steps"]):
        if o.extra and "combat" in o.extra:
            room, encounter = o.extra["combat"]["room"], o.extra["combat"]["encounter"]
        elif not o.in_combat:
            room = encounter = None
        logits, value = yield "net", o
        logits = np.asarray(logits)[:o.num_actions]
        a0 = int(np.argmax(logits))
        if o.in_combat and o.num_actions >= 2 and is_target_room(room, o.act, cfg["rooms"]):
            cands, p_greedy = pick_candidates(o, logits, cfg["k_top"])
            if len(cands) >= 2 and p_greedy < cfg["max_p_greedy"]:
                take = take_root()
                if take is None:
                    break
                if take:
                    yield "env", {"op": "snapshot", "slot": SLOT}
                    step = len(actions)
                    res, ok = yield from audit_root(o, cands, crn_seeds(seed, step, *cfg["m"]), cfg)
                    emit("root", {"stage2": res["stage2"], "emitted": ok, "rollouts": res["rollouts"]})
                    if ok:
                        pr = softmax(logits)
                        emit("record", {"seed": seed, "step": step, "act": o.act, "floor": o.floor, "room": room,
                                        "encounter": encounter, "hp": o.hp, "max_hp": o.max_hp, "decision": o.decision.name,
                                        "num_actions": o.num_actions, "p_greedy": p_greedy,
                                        "probs": [float(x) for x in pr], "root_value": float(value),
                                        "a0_desc": describe_action(o, res["a0"], cfg.get("vocab")),
                                        "a_best_desc": describe_action(o, res["a_best"], cfg.get("vocab")),
                                        **res, "actions": list(actions), "reset": {**cfg["reset"], "seed": seed},
                                        "obs": frame_json(o)})
                    # 저장한 국면(원래 난수)으로 돌아가 본 런을 잇는다
                    o = yield "env", {"op": "restore", "slot": SLOT, "first": a0}
                    actions.append(a0)
                    continue
        o = yield "env", {"op": "step", "action": a0}
        actions.append(a0)
    emit("run", {"seed": seed, "floor": o.floor, "act": o.act, "win": bool(o.done and o.victory), "stuck": bool(o.stuck)})


# ---------------------------------------------------------------- 엔진·구동

class Engine(_Process):
    """한 게임짜리 파이프 프로토콜(C# serve와 같은 틀)."""

    def __init__(self, cmd: list, env: dict | None, log):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, bufsize=0)

    def reply(self, req: dict):
        body = self.recv()
        return json.loads(body) if req["op"] in ("snapshot", "drop") else parse(body)


def drive(make_engine, policy, next_game, n_envs: int, emit) -> None:
    """엔진 n_envs개로 게임들을 돌린다. next_game() → 제너레이터 또는 None(끝). policy(obs 목록) → [(logits, value)]."""
    engines: list = [None] * n_envs
    games: dict[int, object] = {}
    waiting: dict[int, tuple] = {}
    failures = 0

    def advance(i: int, value) -> None:
        try:
            waiting[i] = games[i].send(value)
        except StopIteration:
            waiting.pop(i, None)
            start(i)
        except EngineError as e:
            fail(i, e)

    def start(i: int) -> None:
        game = next_game()
        if game is None:
            games.pop(i, None)
            return
        games[i] = game
        if engines[i] is None:
            engines[i] = make_engine()
        advance(i, None)

    def fail(i: int, e: Exception) -> None:
        nonlocal failures
        failures += 1
        emit("engine_error", str(e).splitlines()[0][:300] if str(e) else type(e).__name__)
        if failures >= MAX_CONSECUTIVE_ERRORS:
            raise EngineError(f"엔진 오류가 {failures}번 연달아 났다: {e}")
        waiting.pop(i, None)
        if engines[i] is not None:
            engines[i].close()
            engines[i] = None
        start(i)

    try:
        for i in range(n_envs):
            start(i)
        while waiting:
            sent = []
            for i, (kind, req) in list(waiting.items()):
                if kind != "env":
                    continue
                try:
                    engines[i].send(req)
                    sent.append((i, req))
                except OSError as e:
                    fail(i, e)
            for i, req in sent:
                try:
                    got = engines[i].reply(req)
                except (EngineError, OSError) as e:
                    fail(i, e)
                    continue
                failures = 0
                advance(i, got)
            ask = [(i, o) for i, (kind, o) in waiting.items() if kind == "net"]
            if ask:
                for (i, _), out in zip(ask, policy([o for _, o in ask])):
                    advance(i, out)
    finally:
        for e in engines:
            if e is not None:
                e.close()


def snapshot_support(cmd: list, env: dict | None = None, timeout: float = 60.0) -> str | None:
    """이 엔진이 공포 모드 국면 snapshot / restore(reseed, first)를 하면 None, 아니면 사유."""
    reqs = [{"op": "reset", "mode": "run", "character": CHARACTER, "ascension": hard_case.ASCENSION, "seed": "PROBE",
             "game_mode": "dread"},
            {"op": "snapshot", "slot": SLOT},
            {"op": "restore", "slot": SLOT, "reseed": 1, "first": 0, "keep_top": True, "rewards": False},
            {"op": "close"}]
    try:
        out = subprocess.run(cmd, input="".join(json.dumps(r) + "\n" for r in reqs).encode(), capture_output=True,
                             timeout=timeout, env=env).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return f"실행 실패({type(e).__name__})"
    for req in reqs[:-1]:
        if len(out) < 4:
            return f"{req['op']}: 응답 없음"
        n = int.from_bytes(out[:4], "little")
        body, out = out[4:4 + n], out[4 + n:]
        if body.startswith(b"\xff\xff\xff\xff"):
            return f"{req['op']}: {body[4:].decode(errors='replace')[:200]}"
    return None


def resolve_engine(engine: str, rust_bin: str = "") -> dict:
    """쓸 엔진 {"kind", "cmd", "env", "fallback_reason", "fingerprint"}. 못 쓰면 SystemExit."""
    from sts2env import runtime
    reason = None
    if engine in ("auto", "rust"):
        try:
            envd = runtime.find_rust_envd(rust_bin or None)
            reason = snapshot_support([str(envd), "frames"])
        except runtime.RuntimeNotFound as e:
            envd, reason = None, str(e).splitlines()[0]
        if reason is None:
            return {"kind": "rust", "cmd": [str(envd), "frames"], "env": None, "fallback_reason": None,
                    "fingerprint": runtime.rust_fingerprint(envd)}
        if engine == "rust":
            raise SystemExit(f"{envd}: 국면 snapshot/restore를 쓸 수 없다({reason}). --engine csharp을 쓸 것")
    dotnet, dll = dotnet_path(), runtime.find_headless_dll()
    cmd, env = [str(dotnet), str(dll), "serve"], runtime.dotnet_env(dotnet)
    if why := snapshot_support(cmd, env):
        raise SystemExit(f"C# 엔진({dll})을 쓸 수 없다: {why}")
    return {"kind": "csharp", "cmd": cmd, "env": env, "fallback_reason": reason, "fingerprint": runtime.csharp_fingerprint(dll)}


# ================================================================ 프로토콜 2 (Gate 0 v2)
# 설계: research_notes/design_exit_gate0_v2_20261209.md. 순수 함수(층위·트리거·보정·판정)는 sts2rl/exit_teacher.py·exit_stats.py에 있다.
# 점수 척도는 p_cal(막별 Platt 보정 surv_win) 또는 종단 0/1(A3B1 joint·A3B2·진실 감사)이다. 롤아웃은 rewards: true로 보상 누수를 막는다.

PROTOCOL = 2
V2_PREFIX, CAL_PREFIX = "EXITG0V2", "EXITCAL"
RUST_GATES = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "P1", "P2")      # 6.3: Rust 엔진이면 통과 기록이 있어야 한다
HEADER_BOSSES_BEATEN = 24                                                     # 헤더 24: 본 막에서 이미 이긴 보스 수


def bosses_beaten(o) -> int:
    return int(np.asarray(o.header)[HEADER_BOSSES_BEATEN])


class Scorer:
    """보정기 + 관측 → p_cal. 정책 출력의 surv 로짓 행 [4 + SURV_BINS]을 받는다."""

    def __init__(self, calibrator: exit_teacher.PwinCalibrator):
        self.cal = calibrator

    def bucket(self, o) -> str:
        return exit_teacher.bucket_of(o.act, bosses_beaten(o))

    def p_cal(self, o, surv_row) -> float:
        return float(self.cal.p_win(self.bucket(o), exit_teacher.win_logit(surv_row)))

    def die_raw(self, o, surv_row) -> float:
        return exit_teacher.die_prob_raw(surv_row, o.floor)

    def p_die(self, o, surv_row) -> float:
        return float(self.cal.p_die(self.die_raw(o, surv_row)))


def terminal_score_v2(o):
    """런이 끝났거나 막힌 프레임의 점수. 죽음·막힘 0, 런 승리 1, 아직 아니면 None."""
    if o.stuck or (o.done and not o.victory) or (not o.done and o.num_actions == 0):
        return 0.0
    return 1.0 if o.done else None


def rollout_over(o, root, mode: str) -> bool:
    """mode: combat = 전투 1개 종료, joint = 런 종료까지(A3B1 2보스), run = 런 종료까지(종단 진실 감사)."""
    if mode == "combat":
        return combat_over(o, root)
    return bool(o.done or o.stuck or o.num_actions == 0)


def step_cap(mode: str, cfg: dict) -> int:
    return {"combat": cfg["max_combat_steps"], "joint": 2 * cfg["max_combat_steps"] + 64, "run": cfg["max_run_steps"]}[mode]


class Roll(NamedTuple):
    score: float
    after: float | None       # 첫 수 직후 프레임의 p_cal(없으면 None)
    steps: int
    b1: float | None          # joint에서 1보스 종료 프레임의 p_cal(score_b1_frame)
    capped: bool              # 걸음 상한에 걸렸다(막힘으로 센다)


def rollout2(root, action: int, reseed: int, cfg: dict, mode: str = "combat"):
    """저장한 국면에서 reseed → action → 종료까지 탐욕. rewards: true 고정. 점수 프레임이 아닌 단일 후보 프레임은 망을 부르지 않는다."""
    req = {"op": "restore", "slot": SLOT, "reseed": reseed, "keep_top": True, "rewards": True}
    if root.decision == DecisionKind.COMBAT:      # 손패·물약·대상은 뽑을 더미를 다시 섞어도 순서가 같다
        o = yield "env", {**req, "first": action}
    else:
        o = yield "env", req
        o = yield "env", {"op": "step", "action": remap_action(root, action, o)}
    scorer, cap = cfg["scorer"], step_cap(mode, cfg)
    after = b1 = None
    steps = 1
    while True:
        if rollout_over(o, root, mode):
            score = terminal_score_v2(o)
            if score is None:
                _, surv = yield "net", o
                score = scorer.p_cal(o, surv)
            return Roll(float(score), float(score) if steps == 1 else after, steps, b1, False)
        if steps >= cap:
            return Roll(0.0, after, steps, b1, True)
        b1_frame = mode == "joint" and b1 is None and not o.in_combat and o.combats_won > root.combats_won
        if o.num_actions == 1 and steps != 1 and not b1_frame:
            act = 0
        else:
            logits, surv = yield "net", o
            if steps == 1:
                after = scorer.p_cal(o, surv)
            if b1_frame:
                b1 = scorer.p_cal(o, surv)
            act = int(np.argmax(np.asarray(logits)[:o.num_actions]))
        o = yield "env", {"op": "step", "action": act}
        steps += 1


def stage_rollouts(root, actions: list[int], seeds: list[int], cfg: dict, mode: str):
    """같은 시드를 모든 행동이 나눠 쓴다(CRN). 반환 ({행동: 점수들}, {행동: 직후 p_cal들}, {행동: b1들}, 롤아웃 수, 걸음 상한 도달 수)."""
    sc, av, b1 = ({a: [] for a in actions} for _ in range(3))
    capped = 0
    for s in seeds:
        for a in actions:
            r = yield from rollout2(root, a, s, cfg, mode)
            sc[a].append(r.score)
            av[a].append(r.after)
            b1[a].append(r.b1)
            capped += r.capped
    return sc, av, b1, len(seeds) * len(actions), capped


def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else 0.0


def audit_root2(root, cands: list[int], seeds: dict, cfg: dict, scfg: exit_teacher.StratumCfg, mode: str):
    """저장해 둔 국면(SLOT) 하나를 층위 문턱으로 감사한다. 반환 (결과 dict, 방출 여부).

    1단계: m1a 시드 × 후보 전부 → 짝 이득 −0.05 미만 후보 가지치기 → m1b 시드 × 생존 후보 → 최선 비탐욕 a_best
    2단계: gain_s1 ≥ 층위 문턱이면 [a0, a_best] × m2 → gain_all · gain_s2 · t_all · dv_cal > 0
    3단계: 통과 못 했지만 gain_all ≥ 문턱이고 1.0 ≤ t_all < t 문턱이면 [a0, a_best] × m3를 더해 전체로 다시 판정(1회)
    보류: 방출 국면(그리고 holdout_scope가 stage2_loose면 gain_all ≥ 0.010인 2단계 진입 국면)을 m_holdout 시드로 다시 잰다
    """
    a0, others = cands[0], cands[1:]
    s_m1 = seeds["m1"]
    s1a, s1b = s_m1[:scfg.m1a], s_m1[scfg.m1a:]
    sc1, av1, b1_1, n, capped = yield from stage_rollouts(root, cands, s1a, cfg, mode)
    gains_a = {a: _mean(np.asarray(sc1[a]) - np.asarray(sc1[a0])) for a in others}
    alive = exit_teacher.prune_candidates(gains_a)
    res = {"a0": a0, "candidates": cands, "pruned": [a for a in others if a not in alive], "stage2": False, "stage3": False,
           "emitted_ok": False, "rollouts": n, "capped": capped, "seeds_stage1": s_m1, "gain_s1": None, "a_best": None}
    if not alive:
        res["scores_stage1"] = {str(a): sc1[a] for a in cands}
        return res, False
    if s1b:
        sc_b, av_b, b1_b, k, c = yield from stage_rollouts(root, [a0, *alive], s1b, cfg, mode)
        for a in sc_b:
            sc1[a] += sc_b[a]
            av1[a] += av_b[a]
            b1_1[a] += b1_b[a]
        n, capped = n + k, capped + c
    stage1 = {a: paired_stats(sc1[a], sc1[a0]) for a in alive}
    best = max(alive, key=lambda a: stage1[a]["mean"])       # 동률이면 정책 확률이 높은 쪽
    res.update(a_best=best, gain_s1=stage1[best]["mean"], rollouts=n, capped=capped, scores_stage1={str(a): sc1[a] for a in cands})
    if res["gain_s1"] < scfg.gain_s1:
        return res, False
    sc2, av2, b1_2, k, c = yield from stage_rollouts(root, [a0, best], seeds["m2"], cfg, mode)
    n, capped = n + k, capped + c
    parts = [(sc1, av1, b1_1, False)]          # (점수, 직후 값, b1, 선별에 안 쓴 시드인가)
    parts.append((sc2, av2, b1_2, True))
    res.update(stage2=True, seeds_stage2=seeds["m2"], scores_stage2={str(a): sc2[a] for a in (a0, best)})

    def judge() -> dict:
        all_b = [x for p in parts for x in p[0][best]]
        all_a = [x for p in parts for x in p[0][a0]]
        fresh_b = [x for p in parts if p[3] for x in p[0][best]]
        fresh_a = [x for p in parts if p[3] for x in p[0][a0]]
        dv = [x - y for p in parts for x, y in zip(p[1][best], p[1][a0]) if x is not None and y is not None]
        st_all, st_s2 = paired_stats(all_b, all_a), paired_stats(fresh_b, fresh_a)
        return {"gain_all": st_all["mean"], "t_all": st_all["t"], "gain_s2": st_s2["mean"], "dv_cal": _mean(dv) if dv else None,
                "p0": _mean(all_a), "p_best": _mean(all_b)}

    res.update(judge())
    passed = exit_teacher.stage_pass(scfg, gain_all=res["gain_all"], gain_s2=res["gain_s2"], t_all=res["t_all"], dv_cal=res["dv_cal"])
    if not passed and scfg.m3 and exit_teacher.needs_stage3(scfg, gain_all=res["gain_all"], t_all=res["t_all"]):
        sc3, av3, b1_3, k, c = yield from stage_rollouts(root, [a0, best], seeds["m3"], cfg, mode)
        n, capped = n + k, capped + c
        parts.append((sc3, av3, b1_3, True))
        res.update(stage3=True, seeds_stage3=seeds["m3"], scores_stage3={str(a): sc3[a] for a in (a0, best)}, **judge())
        passed = exit_teacher.stage_pass(scfg, gain_all=res["gain_all"], gain_s2=res["gain_s2"], t_all=res["t_all"], dv_cal=res["dv_cal"])
    res.update(rollouts=n, capped=capped)
    if mode == "joint":
        res["score_b1_frame"] = {str(a): [x for p in parts for x in p[2][a]] for a in (a0, best)}
    loose = cfg.get("holdout_scope") == "stage2_loose" and res["gain_all"] >= exit_teacher.GAIN_ALL_LOOSE
    res["emitted_ok"] = bool(passed)
    if passed or loose:
        sch, _, b1_h, k, c = yield from stage_rollouts(root, [a0, best], seeds["holdout"], cfg, mode)
        res.update(rollouts=n + k, capped=capped + c, seeds_holdout=seeds["holdout"], scores_holdout={str(a): sch[a] for a in (a0, best)},
                   holdout=paired_stats(sch[best], sch[a0]))
    return res, bool(passed)


def stratum_mode(stratum: str, cfg: dict) -> str:
    return "joint" if exit_teacher.STRATUM_CFG[stratum].joint and cfg.get("joint_double_boss", True) else "combat"


def score_scale(stratum: str, mode: str) -> str:
    return "terminal" if mode == "joint" or stratum == "A3B2" else "p_cal"


def scaled_cfg(stratum: str, cfg: dict) -> exit_teacher.StratumCfg:
    """--sample-scale-a12(S4 처리량 미달 시 A1·A2 표집 확률 축소)와 --danger-p를 반영한 층위 설정."""
    base = exit_teacher.STRATUM_CFG[stratum]
    scale = cfg.get("sample_scale_a12", 1.0) if stratum[:2] in ("A1", "A2") else 1.0
    return replace(base, sample_prob=min(1.0, base.sample_prob * scale)) if scale != 1.0 else base


def audit_game2(seed: str, cfg: dict, ctl, emit):
    """런 하나(끝까지 완주). 대상 전투의 결정 트리거마다 국면을 감사하고 원래 난수로 돌아가 본 런을 잇는다. emit(kind, payload)."""
    scorer = cfg["scorer"]
    o = yield "env", {**cfg["reset"], "seed": seed}
    room = encounter = stratum = tracker = None
    fight_on, a3_bosses, actions = False, 0, []
    while not (o.done or o.stuck or o.num_actions == 0 or len(actions) >= cfg["max_run_steps"]):
        new_combat = bool(o.extra and "combat" in o.extra)
        if new_combat:
            room, encounter = o.extra["combat"]["room"], o.extra["combat"]["encounter"]
            stratum = exit_teacher.stratum_of(room, o.act, a3_bosses) if room in cfg["rooms"] else None
            if room == "Boss" and o.act == 2:
                a3_bosses += 1
            fight_on, tracker = False, None
        elif not o.in_combat:
            room = encounter = stratum = tracker = None
            fight_on = False
        logits, surv = yield "net", o
        logits = np.asarray(logits)[:o.num_actions]
        a0 = int(np.argmax(logits))
        scfg = scaled_cfg(stratum, cfg) if stratum else None
        if new_combat and stratum:
            p_die, door = scorer.p_die(o, surv), scorer.p_cal(o, surv)
            passes = exit_teacher.should_trigger_fight(stratum, p_die_here=p_die, hp=o.hp, max_hp=o.max_hp, door_pcal=door,
                                                       danger_p=cfg["danger_p"], danger_p_monster=cfg.get("danger_p_monster", exit_teacher.DANGER_P_MONSTER))
            sampled = exit_teacher.combat_sampled(seed, o.floor, scfg.sample_prob)
            fight_on = passes and sampled and ctl.audits_open()
            tracker = exit_teacher.FightTracker(stratum) if fight_on else None
            fight = {"stratum": stratum, "p_die_here": p_die, "door_pcal": door, "floor": o.floor, "encounter": encounter, "act": o.act}
            emit("fight", {**fight, "group": exit_teacher.group_of(stratum), "filter_pass": passes, "sampled": sampled, "audited": fight_on})
        if fight_on and o.in_combat:
            n = o.num_actions
            kinds = o.cand_ints[:n, 0]
            from sts2rl.greedy import equivalence_classes
            res_r = exit_teacher.reserve_candidates(kinds, logits, equivalence_classes(o), scfg.k, o.decision)
            trig = tracker.triggers(o.decision, kinds, a0, res_r["p_greedy"])
            if trig and n >= 2 and res_r["n_classes"] >= 2 and len(res_r["cands"]) >= 2 and tracker.admit() and ctl.audits_open():
                tracker.consume()
                yield "env", {"op": "snapshot", "slot": SLOT}
                step = len(actions)
                mode = stratum_mode(stratum, cfg)
                seeds = exit_teacher.crn_seeds5(seed, step, scfg.m1, scfg.m2, scfg.m3, scfg.m_holdout, cfg["m_truth"])
                res, ok = yield from audit_root2(o, res_r["cands"], seeds, cfg, scfg, mode)
                ctl.add_root()
                group = exit_teacher.group_of(stratum)
                base = {"protocol": PROTOCOL, "run_id": seed, "combat_id": f"{seed}:{o.floor}", "stratum": stratum, "group": group,
                        "turn_idx": tracker.turn_idx, "triggers": trig, "step": step}
                emit("root", {**base, "stage2": res["stage2"], "stage3": res["stage3"], "emitted": ok, "rollouts": res["rollouts"],
                              "capped": res["capped"], "pruned_all": res["a_best"] is None})
                if "holdout" in res:
                    emit("stage2rec", {**base, **{k: res.get(k) for k in ("gain_s1", "gain_all", "gain_s2", "t_all", "dv_cal", "stage3")},
                                       "holdout_mean": res["holdout"]["mean"], "holdout_t": res["holdout"]["t"], "emitted": ok})
                if ok:
                    ctl.add_record(group)
                    odds_a, odds_b = exit_teacher.odds(res["p0"]), exit_teacher.odds(res["p_best"])
                    pr = softmax(logits)
                    emit("record", {**base, "act": o.act, "floor": o.floor, "room": room, "encounter": encounter, "hp": o.hp, "max_hp": o.max_hp,
                                    "decision": o.decision.name, "num_actions": n, "p_greedy": res_r["p_greedy"], "probs": [float(x) for x in pr],
                                    "cand_roles": res_r["roles"], "score_scale": score_scale(stratum, mode), "joint": mode == "joint",
                                    "calibrator_sha": cfg["calibrator_sha"], "door_pcal": fight["door_pcal"], "p_die_here": fight["p_die_here"],
                                    "root_pcal": scorer.p_cal(o, surv), "odds_ratio": odds_b / odds_a,
                                    "a0_desc": describe_action(o, res["a0"], cfg.get("vocab")),
                                    "a_best_desc": describe_action(o, res["a_best"], cfg.get("vocab")),
                                    **{k: v for k, v in res.items() if k != "emitted_ok"},
                                    "actions": list(actions), "reset": {**cfg["reset"], "seed": seed}, "obs": frame_json(o)})
                tracker.after_action(kinds[a0])
                o = yield "env", {"op": "restore", "slot": SLOT, "first": a0}       # 저장한 국면(원래 난수)으로 돌아가 본 런을 잇는다
                actions.append(a0)
                continue
            tracker.after_action(kinds[a0])
        o = yield "env", {"op": "step", "action": a0}
        actions.append(a0)
    emit("run", {"seed": seed, "floor": o.floor, "act": o.act, "win": bool(o.done and o.victory), "stuck": bool(o.stuck),
                 "truncated": bool(not (o.done or o.stuck or o.num_actions == 0)), "steps": len(actions)})


def calib_game(seed: str, cfg: dict, emit):
    """보정 사전 패스: 감사 없는 그리디 완주 런. 전투 뒤 첫 프레임의 (버킷, 클리어 로짓)과 전투 첫 프레임의 (사망 로짓)을 모으고 런 끝에 라벨을 붙인다."""
    o = yield "env", {**cfg["reset"], "seed": seed}
    win_rows: list[list] = []
    die_rows: list[list] = []
    pending = None            # 진행 중인 전투의 logit(raw 사망 확률)
    prev_combat, steps = False, 0
    while not (o.done or o.stuck or o.num_actions == 0 or steps >= cfg["max_run_steps"]):
        logits, surv = yield "net", o
        if o.in_combat and o.extra and "combat" in o.extra:
            pending = float(exit_teacher.logit(exit_teacher.die_prob_raw(surv, o.floor)))
        if prev_combat and not o.in_combat:
            win_rows.append([exit_teacher.bucket_of(o.act, bosses_beaten(o)), exit_teacher.win_logit(surv)])
            if pending is not None:
                die_rows.append([pending, 0])
                pending = None
        prev_combat = o.in_combat
        o = yield "env", {"op": "step", "action": int(np.argmax(np.asarray(logits)[:o.num_actions]))}
        steps += 1
    complete = bool(o.done or o.stuck or o.num_actions == 0)
    died = bool(o.done and not o.victory)
    if pending is not None and (died or o.victory):      # 마지막 전투: 죽었으면 1, 이겨서 런이 끝났으면 0(막힘·절단은 버린다)
        die_rows.append([pending, 1 if died else 0])
    emit("calib", {"run": seed, "complete": complete, "victory": bool(o.done and o.victory), "win_rows": win_rows, "die_rows": die_rows})


def truth_game(task: dict, cfg: dict, emit):
    """종단 진실 감사(3.5): 저장 국면을 reset + actions로 되감아 [a0, a_best] × m_truth 새 시드로 런 종료까지 그리디. 점수 승리 1 / 그 외 0."""
    o = yield "env", {**task["reset"]}
    for a in task["actions"]:
        o = yield "env", {"op": "step", "action": a}
    if np.asarray(o.header).tolist() != task["header"]:
        emit("truth", {"run": task["run_id"], "combat_id": task["combat_id"], "mismatch": True})
        return
    yield "env", {"op": "snapshot", "slot": SLOT}
    sc = {task["a0"]: [], task["a_best"]: []}
    capped = 0
    for s in task["seeds"]:
        for a in sc:
            r = yield from rollout2(o, a, s, cfg, "run")
            sc[a].append(r.score)
            capped += r.capped
    st = paired_stats(sc[task["a_best"]], sc[task["a0"]])
    emit("truth", {"run": task["run_id"], "combat_id": task["combat_id"], "stratum": task["stratum"], "mismatch": False,
                   "truth_gain": st["mean"], "truth_t": st["t"], "holdout_gain": task["holdout_gain"], "capped": capped,
                   "scores": {str(a): v for a, v in sc.items()}})


# ---------------------------------------------------------------- 런 경계 정지(2.1)

class RunControl:
    """런 단위 표본의 정지 규칙. 새 런을 시작할지만 제어하고 진행 중인 런과 그 안의 감사는 끊지 않는다.

    새 런을 시작하지 않는 조건: (a) started ≥ max_runs, (b) completed ≥ min_runs 이고 모든 판정 묶음의 방출 레코드가 정원 이상.
    안전 차단기: 감사한 국면이 abort_roots에 닿으면 truncated를 켜고 이후 국면은 감사하지 않는다(런은 계속 완주한다). 판정은 INVALID.
    shared: {"lock", "started", "completed", "roots", "truncated", "rec_A1", "rec_A2", "rec_A3"}(`.value`를 가진 카운터).
    """

    def __init__(self, shared: dict, *, min_runs: int, max_runs: int, quotas: dict, abort_roots: int):
        self.s, self.min_runs, self.max_runs, self.quotas, self.abort_roots = shared, min_runs, max_runs, quotas, abort_roots

    def start_run(self) -> int | None:
        s = self.s
        with s["lock"]:
            if s["started"].value >= self.max_runs:
                return None
            if s["completed"].value >= self.min_runs and all(s[f"rec_{g}"].value >= q for g, q in self.quotas.items()):
                return None
            k = s["started"].value
            s["started"].value += 1
            return k

    def finish_run(self) -> None:
        with self.s["lock"]:
            self.s["completed"].value += 1

    def add_root(self) -> None:
        with self.s["lock"]:
            self.s["roots"].value += 1
            if self.s["roots"].value >= self.abort_roots:
                self.s["truncated"].value = 1

    def add_record(self, group: str) -> None:
        with self.s["lock"]:
            self.s[f"rec_{group}"].value += 1

    def audits_open(self) -> bool:
        return not self.s["truncated"].value


# ---------------------------------------------------------------- 정책(surv 포함)

def make_policy2(opts: dict):
    """(logits, surv 로짓 행 [4 + SURV_BINS]) 정책. --cuda-graph면 BucketNet이 surv를 함께 낸다(CUDA Graph 전체)."""
    import torch
    from sts2eval.contract import EpisodeKind
    from sts2eval.policy import PolicyRunner
    torch.set_num_threads(opts["threads"])
    runner = PolicyRunner.from_checkpoint(opts["ckpt"], weights=opts["weights"], device=opts["device"], precision=opts["precision"])
    if not (opts["cuda_graph"] and opts["device"].startswith("cuda")):
        def policy(obs):
            po = runner.forward(obs, [EpisodeKind.RUN] * len(obs), want=("surv",))
            return list(zip(po.logits, np.asarray(po.extras["surv"], np.float32)))
        return policy
    from sts2eval.policy_batch import BucketNet
    from sts2rl.features import Ragged, collate_ragged
    bnet = BucketNet(runner, surv=True)
    col_kw = runner.contract.collate_kwargs()

    def policy(obs):
        batch = collate_ragged(Ragged.from_obs(obs, np.full(len(obs), int(EpisodeKind.RUN))), **col_kw)
        with runner._ctx(), torch.autocast(bnet.device.type, dtype=torch.bfloat16, enabled=bnet.bf16):
            out = bnet(batch.to("cpu"))
        return list(zip(out[0].float().cpu().numpy(), out[5].float().cpu().numpy()))
    return policy


def _worker2(wid: int, opts: dict, shared: dict, results) -> None:
    """phase: calib(보정 사전 패스) | audit(본 감사) | truth(종단 진실 감사)."""
    try:
        from sts2rl.catalog import Catalog
        policy = make_policy2(opts)
        cfg = {**opts["cfg"], "vocab": Catalog().vocab}
        cal = exit_teacher.PwinCalibrator.from_dict(opts["calibrator"]) if opts.get("calibrator") else exit_teacher.PwinCalibrator.identity()
        cfg["scorer"], cfg["calibrator_sha"] = Scorer(cal), opts.get("calibrator_sha", "")
        phase = opts["phase"]
        emit = lambda kind, payload: results.put((kind, payload))      # noqa: E731
        if phase == "audit":
            ctl = RunControl(shared, **opts["control"])
            put = emit

            def emit(kind, payload):                                    # noqa: F811
                if kind == "run":
                    ctl.finish_run()
                put(kind, payload)

            def next_game():
                k = ctl.start_run()
                return None if k is None else audit_game2(run_seed(opts["seed_prefix"], opts["start_seed"] + k), cfg, ctl, emit)
        elif phase == "calib":
            def next_game():
                with shared["lock"]:
                    k = shared["started"].value
                    if k >= opts["calib_runs"]:
                        return None
                    shared["started"].value += 1
                return calib_game(run_seed(opts["seed_prefix"], opts["start_seed"] + k), cfg, emit)
        else:
            tasks = iter(opts["tasks"][wid::opts["n_workers"]])

            def next_game():
                t = next(tasks, None)
                return None if t is None else truth_game(t, cfg, emit)
        with open(opts["engine_log"], "ab") as log:
            drive(lambda: Engine(opts["engine"]["cmd"], opts["engine"]["env"], log), policy, next_game, opts["envs"], emit)
        results.put(("done", wid))
    except BaseException:
        results.put(("fatal", f"worker {wid}:\n{traceback.format_exc()}"))


def run_phase(ctx, n_workers: int, opts: dict, shared: dict, on_event, every: float = 30.0, label: str = "") -> None:
    """워커 n_workers개를 띄워 결과 큐를 on_event(kind, payload)로 소비한다. 모두 끝나면 반환."""
    results = ctx.Queue()
    procs = [ctx.Process(target=_worker2, args=(w, {**opts, "n_workers": n_workers}, shared, results), daemon=True) for w in range(n_workers)]
    done, last = 0, time.time()
    try:
        for p in procs:
            p.start()
        while done < len(procs):
            try:
                kind, payload = results.get(timeout=1.0)
            except queue.Empty:
                dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(f"워커가 비정상 종료: exit {dead}")
                kind = None
            if kind == "done":
                done += 1
            elif kind == "fatal":
                raise RuntimeError(payload)
            elif kind is not None:
                on_event(kind, payload)
            if time.time() - last >= every:
                last = time.time()
                on_event("tick", label)
    finally:
        for p in (p for p in procs if p.pid is not None):
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------- 요약·유효성·판정

def new_counts() -> dict:
    return {"runs": 0, "wins": 0, "stuck": 0, "truncated_runs": 0, "engine_errors": 0, "fights": 0, "fights_filter_pass": 0,
            "fights_sampled": 0, "fights_audited": 0, "roots": 0, "stage2": 0, "stage3": 0, "emitted": 0, "rollouts": 0, "capped": 0,
            "by_stratum": {}, "by_trigger": {}}


def tally(counts: dict, kind: str, p: dict) -> None:
    """결과 이벤트를 누적한다(run / fight / root / engine_error)."""
    if kind == "run":
        counts["runs"] += 1
        counts["wins"] += p["win"]
        counts["stuck"] += p["stuck"]
        counts["truncated_runs"] += p["truncated"]
    elif kind == "engine_error":
        counts["engine_errors"] += 1
    elif kind == "fight":
        counts["fights"] += 1
        counts["fights_filter_pass"] += p["filter_pass"]
        counts["fights_sampled"] += p["filter_pass"] and p["sampled"]
        counts["fights_audited"] += p["audited"]
        s = counts["by_stratum"].setdefault(p["stratum"], {"fights": 0, "filter_pass": 0, "audited": 0, "roots": 0, "stage2": 0, "emitted": 0})
        s["fights"] += 1
        s["filter_pass"] += p["filter_pass"]
        s["audited"] += p["audited"]
    elif kind == "root":
        counts["roots"] += 1
        counts["stage2"] += p["stage2"]
        counts["stage3"] += p["stage3"]
        counts["emitted"] += p["emitted"]
        counts["rollouts"] += p["rollouts"]
        counts["capped"] += p["capped"]
        s = counts["by_stratum"].setdefault(p["stratum"], {"fights": 0, "filter_pass": 0, "audited": 0, "roots": 0, "stage2": 0, "emitted": 0})
        s["roots"] += 1
        s["stage2"] += p["stage2"]
        s["emitted"] += p["emitted"]
        for t in p["triggers"]:
            b = counts["by_trigger"].setdefault(t, {"roots": 0, "stage2": 0, "emitted": 0})
            b["roots"] += 1
            b["stage2"] += p["stage2"]
            b["emitted"] += p["emitted"]


def validity(counts: dict, *, truncated: bool, calib_ok: bool, engine_kind: str, rust_gates: dict | None, started: int, completed: int) -> dict:
    """6.3 유효성 기준. 하나라도 어기면 INVALID."""
    reasons = []
    if truncated:
        reasons.append("truncated(안전 차단기 작동)")
    if started != completed or counts["truncated_runs"]:
        reasons.append(f"시작 런 {started} ≠ 완료 런 {completed}(절단 {counts['truncated_runs']})")
    if counts["engine_errors"] > 0.005 * max(1, counts["roots"]):
        reasons.append(f"엔진 오류율 {counts['engine_errors']}/{counts['roots']} > 0.5%")
    if counts["capped"] > 0.01 * max(1, counts["rollouts"]):
        reasons.append(f"걸음 상한 도달 {counts['capped']}/{counts['rollouts']} > 1%")
    if not calib_ok:
        reasons.append("보정기 검증 게이트 미통과")
    if engine_kind == "rust":
        missing = [g for g in RUST_GATES if not (rust_gates or {}).get(g)]
        if missing:
            reasons.append(f"Rust 게이트 통과 기록 없음: {','.join(missing)}")
    return {"ok": not reasons, "reasons": reasons}


def summarize(records: list[dict], counts: dict, *, truth: list[dict], elapsed_s: float, n_gpus: int, gpu_share: float, validity_: dict,
              n_boot: int = 10000) -> dict:
    """품질 Q1–Q7, 수율 Y, 판정 트리. records는 방출 레코드(보류 재측정 포함)."""
    recs = [{"run": r["run_id"], "combat": r["combat_id"], "group": r["group"], "gain": r["holdout"]["mean"], "gain_all": r["gain_all"],
             "t": r["holdout"]["t"]} for r in records]
    quality = exit_stats.record_quality(recs, n_boot=n_boot)
    ok_truth = [t for t in truth if not t.get("mismatch")]
    tv = exit_stats.truth_verdict([t["truth_gain"] for t in ok_truth], [t["holdout_gain"] for t in ok_truth], [t["run"] for t in ok_truth])
    y_raw = exit_stats.yield_per_gpu_hour(len(records), elapsed_s, n_gpus)
    y = y_raw * gpu_share
    out = exit_stats.verdict(quality, validity_, y, tv)
    by_group = {g: [r for r in records if r["group"] == g] for g in exit_teacher.GROUPS}
    return {"n_records": len(records), "quality": quality, "truth": tv, "yield_raw_per_gpu_hour": y_raw, "gpu_share": gpu_share, "Y": y,
            "reuse": exit_stats.reuse_stats(y) if y > 0 else None, "validity": validity_, "decision": out, "verdict": out["verdict"],
            "records_by_group": {g: len(v) for g, v in by_group.items()},
            "rollouts_per_record": counts["rollouts"] / max(1, len(records)), "emit_rate": len(records) / max(1, counts["roots"]),
            "filter_pass_rate": counts["fights_filter_pass"] / max(1, counts["fights"]), "counts": counts}


def probe_engine(cmd: list, env: dict | None = None, max_steps: int = 400) -> str | None:
    """이 엔진이 snapshot / restore(reseed, keep_top, rewards, first)를 하면 None, 아니면 사유. 첫 전투 결정까지 진행해 전투 재시드를 직접 시험한다."""
    eng = None
    try:
        eng = Engine(cmd, env, subprocess.DEVNULL)

        def call(req):
            eng.send(req)
            return eng.reply(req)

        o = call({"op": "reset", "mode": "run", "character": CHARACTER, "ascension": hard_case.ASCENSION, "seed": "PROBE", "game_mode": "dread"})
        for _ in range(max_steps):
            if (o.in_combat and o.decision == DecisionKind.COMBAT and o.num_actions >= 2) or o.done or not o.num_actions:
                break
            o = call({"op": "step", "action": 0})
        fight = o.in_combat and o.decision == DecisionKind.COMBAT and o.num_actions >= 2
        call({"op": "snapshot", "slot": SLOT})
        call({"op": "restore", "slot": SLOT})
        if not fight:
            return "probe: 전투 결정에 도달하지 못해 reseed를 시험할 수 없다"
        call({"op": "restore", "slot": SLOT, "reseed": 1, "keep_top": True, "rewards": True, "first": 0})
        call({"op": "restore", "slot": SLOT, "reseed": 2, "keep_top": True, "rewards": True})
        return None
    except (EngineError, OSError, ValueError) as e:
        return (str(e).splitlines() or [type(e).__name__])[0][:200]
    finally:
        if eng is not None:
            eng.close()


def resolve_engine2(engine: str, rust_bin: str = "") -> dict:
    """프로토콜 2의 엔진. Rust는 단일 게임 파이프 `fool-alphadefect-adapter frames`(fool-envd는 배치 전용이라 reset이 configure required로 실패한다)."""
    from sts2env import runtime
    reason = None
    if engine in ("auto", "rust"):
        try:
            adapter = runtime.find_rust_adapter(rust_bin or None)
            cmd = runtime.rust_single_cmd(adapter)
            reason = probe_engine(cmd)
        except runtime.RuntimeNotFound as e:
            adapter, cmd, reason = None, None, str(e).splitlines()[0]
        if reason is None:
            return {"kind": "rust", "cmd": cmd, "env": None, "fallback_reason": None, "fingerprint": runtime.rust_fingerprint(adapter)}
        if engine == "rust":
            raise SystemExit(f"{adapter}: 국면 snapshot/restore를 쓸 수 없다({reason}). --engine csharp을 쓸 것")
    dotnet, dll = dotnet_path(), runtime.find_headless_dll()
    cmd, env = [str(dotnet), str(dll), "serve"], runtime.dotnet_env(dotnet)
    if why := probe_engine(cmd, env):
        raise SystemExit(f"C# 엔진({dll})을 쓸 수 없다: {why}")
    return {"kind": "csharp", "cmd": cmd, "env": env, "fallback_reason": reason, "fingerprint": runtime.csharp_fingerprint(dll)}


# ---------------------------------------------------------------- 워커

def make_policy(opts: dict):
    import torch
    from sts2eval.contract import EpisodeKind
    from sts2eval.policy import PolicyRunner
    from sts2rl.features import Ragged, collate_ragged
    torch.set_num_threads(opts["threads"])
    runner = PolicyRunner.from_checkpoint(opts["ckpt"], weights=opts["weights"], device=opts["device"], precision=opts["precision"])
    if opts["score_head"] == "surv_win":      # BucketNet은 surv를 내지 않으므로 --cuda-graph여도 일반 배치 전방
        def policy(obs):
            po = runner.forward(obs, [EpisodeKind.RUN] * len(obs), want=("surv",))
            return list(zip(po.logits, surv_win_prob(po.extras["surv"])))
        return policy
    if not (opts["cuda_graph"] and opts["device"].startswith("cuda")):
        def policy(obs):
            po = runner.forward(obs, [EpisodeKind.RUN] * len(obs))
            return list(zip(po.logits, po.value))
        return policy
    from sts2eval.policy_batch import BucketNet
    bnet = BucketNet(runner)
    col_kw = runner.contract.collate_kwargs()

    def policy(obs):
        batch = collate_ragged(Ragged.from_obs(obs, np.full(len(obs), int(EpisodeKind.RUN))), **col_kw)
        with runner._ctx(), torch.autocast(bnet.device.type, dtype=torch.bfloat16, enabled=bnet.bf16):
            logits, value = bnet(batch.to("cpu"))[:2]
        return list(zip(logits.float().cpu().numpy(), value.float().cpu().numpy()))
    return policy


def _worker(wid: int, opts: dict, shared: dict, results) -> None:
    try:
        from sts2rl.catalog import Catalog
        policy = make_policy(opts)
        cfg = {**opts["cfg"], "vocab": Catalog().vocab}
        lock = shared["lock"]

        def enough() -> bool:
            return shared["records"].value >= opts["target_records"] or shared["roots"].value >= opts["max_roots"]

        def take_root():
            with lock:
                if enough():
                    return None
                shared["roots"].value += 1
                return True

        def next_game():
            with lock:
                if enough() or shared["runs"].value >= opts["max_runs"]:
                    return None
                k = shared["runs"].value
                shared["runs"].value += 1
            return audit_game(run_seed(opts["seed_prefix"], opts["start_seed"] + k), cfg, take_root, emit)

        def emit(kind, payload):
            if kind == "record":
                with lock:
                    shared["records"].value += 1
            results.put((kind, payload))

        with open(opts["engine_log"], "ab") as log:
            drive(lambda: Engine(opts["engine"]["cmd"], opts["engine"]["env"], log), policy, next_game, opts["envs"], emit)
        results.put(("done", wid))
    except BaseException:
        results.put(("fatal", f"worker {wid}:\n{traceback.format_exc()}"))


# ---------------------------------------------------------------- CLI

V1_ONLY = {"target_records": 200, "max_roots": 4000, "k_top": 4, "m1": 6, "m2": 10, "m_holdout": 32, "gain_all_min": 0.04,
           "gain_s2_min": 0.03, "t_all_min": 2.2, "max_p_greedy": 0.95}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--protocol", type=int, choices=(1, 2), default=2, help="2(기본): v2 층위·보정·런 경계 정지. 1: v1 재현")
    p.add_argument("--rust-bin", default="", help="프로토콜 2: fool-alphadefect-adapter(단일 게임 `frames` 파이프). 프로토콜 1: fool-envd")
    p.add_argument("--engine", choices=("auto", "rust", "csharp"), default="auto")
    p.add_argument("--out", required=True, help="결과 디렉터리(records.jsonl이 이미 있으면 거부)")
    p.add_argument("--weights", default="auto", help="auto | sf_x | ema | ema_state | state")
    p.add_argument("--score-head", choices=("auto", "surv_win", "v_pub"), default="auto",
                   help="프로토콜 1의 롤아웃 점수. auto: 생존 헤드가 있으면 surv_win, 없으면 v_pub. 프로토콜 2는 항상 보정 surv_win")
    p.add_argument("--game-mode", choices=("dread", "standard"), default="dread")
    p.add_argument("--device", default="cpu", help="cpu | cuda:0")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="fp32", help="bf16은 트렁크만(공개 가치 헤드 체크포인트)")
    p.add_argument("--cuda-graph", action="store_true", help="프로토콜 2: BucketNet CUDA Graph가 surv까지 낸다. 프로토콜 1의 surv_win에서는 무시")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--envs-per-worker", type=int, default=4, help="워커당 엔진 프로세스(추론 배치 크기). C#은 하나에 약 200 MB")
    p.add_argument("--threads", type=int, default=1, help="워커당 torch 스레드")
    p.add_argument("--seed-prefix", default=None, help="기본: 프로토콜 2 EXITG0V2, 프로토콜 1 EXITG0")
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--rooms", default="Boss,Elite", help="대상 방(Boss, Elite, Monster). 프로토콜 1: Elite는 1막만. 프로토콜 2: 전 막 정예(위험 필터)")
    p.add_argument("--max-runs", type=int, default=None, help="프로토콜 2: 시작할 런 상한(기본 1200). 프로토콜 1: 대상 국면이 안 나올 때의 상한(기본 100000)")
    p.add_argument("--max-combat-steps", type=int, default=0, help="롤아웃 한 번의 걸음 상한(0: 체크포인트 계약)")
    g1 = p.add_argument_group("프로토콜 1 전용(프로토콜 2에서 주면 오류)")
    g1.add_argument("--target-records", type=int, default=None)
    g1.add_argument("--max-roots", type=int, default=None)
    g1.add_argument("--k-top", type=int, default=None)
    g1.add_argument("--m1", type=int, default=None)
    g1.add_argument("--m2", type=int, default=None)
    g1.add_argument("--m-holdout", type=int, default=None)
    g1.add_argument("--gain-all-min", type=float, default=None)
    g1.add_argument("--gain-s2-min", type=float, default=None)
    g1.add_argument("--t-all-min", type=float, default=None)
    g1.add_argument("--max-p-greedy", type=float, default=None)
    g2 = p.add_argument_group("프로토콜 2")
    g2.add_argument("--min-runs", type=int, default=400, help="완료 런이 이 수 이상이고 모든 정원이 차면 새 런을 시작하지 않는다")
    g2.add_argument("--quota-a1", type=int, default=exit_teacher.GROUP_QUOTA["A1"])
    g2.add_argument("--quota-a2", type=int, default=exit_teacher.GROUP_QUOTA["A2"])
    g2.add_argument("--quota-a3", type=int, default=exit_teacher.GROUP_QUOTA["A3"])
    g2.add_argument("--abort-roots", type=int, default=2_000_000, help="안전 차단기: 감사 국면이 이 수에 닿으면 truncated(판정 INVALID)")
    g2.add_argument("--joint-double-boss", choices=("on", "off"), default="on", help="A3B1 롤아웃을 2보스 종료(런 승패)까지")
    g2.add_argument("--holdout-scope", choices=("stage2_loose", "emitted"), default="stage2_loose",
                    help="stage2_loose: 2단계 진입 국면 중 gain_all ≥ 0.010도 보류 재측정(stage2_records.jsonl)")
    g2.add_argument("--calibrator", default="", help="calibrator.json(체크포인트 해시가 맞아야 한다). 없으면 --calib-runs만큼 사전 패스를 돈다")
    g2.add_argument("--calib-runs", type=int, default=1000)
    g2.add_argument("--calib-prefix", default=CAL_PREFIX)
    g2.add_argument("--truth-n", type=int, default=60, help="종단 진실 감사 레코드 수(A1·A2 방출분에서 무작위, 0이면 건너뜀)")
    g2.add_argument("--m-truth", type=int, default=exit_teacher.M_TRUTH)
    g2.add_argument("--danger-p", type=float, default=exit_teacher.DANGER_P_ELITE, help="정예 전투 위험 필터 문턱 p_die_here")
    g2.add_argument("--danger-p-monster", type=float, default=exit_teacher.DANGER_P_MONSTER, help="일반 전투(--rooms Monster) 위험 필터 문턱")
    g2.add_argument("--sample-scale-a12", type=float, default=1.0, help="S4 처리량 미달 시 A1·A2 전투 표집 확률 배율(A3은 불변)")
    g2.add_argument("--n-gpus", type=int, default=1)
    g2.add_argument("--gpu-share", type=float, default=0.4, help="학습 중 교사가 쓸 수 있는 GPU 비율(수율 Y 환산, 설계 예상 0.3–0.5)")
    g2.add_argument("--rust-gates", default="", help="Rust 엔진이면 R1–R8·P1–P2 통과 기록 JSON({\"R1\": true, ...}). 없으면 INVALID")
    g2.add_argument("--n-boot", type=int, default=10000)
    a = p.parse_args(argv)
    if min(a.workers, a.envs_per_worker, a.threads) < 1:
        p.error("개수 인자는 1 이상")
    a.rooms = frozenset(x.strip().capitalize() for x in a.rooms.split(",") if x.strip())
    if not a.rooms or a.rooms - {"Boss", "Elite", "Monster"}:
        p.error("--rooms는 Boss, Elite, Monster 중에서")
    given = [k for k in V1_ONLY if getattr(a, k) is not None]
    if a.protocol == 2:
        if given:
            p.error("프로토콜 2에서 쓸 수 없는 인자(프로토콜 1 전용): " + ", ".join("--" + k.replace("_", "-") for k in given)
                    + " — 국면 수 정지는 --min-runs/--max-runs/--quota-*, 안전 차단기는 --abort-roots")
        a.seed_prefix = a.seed_prefix or V2_PREFIX
        a.max_runs = 1200 if a.max_runs is None else a.max_runs
        if min(a.min_runs, a.max_runs, a.calib_runs, a.abort_roots, a.m_truth) < 1 or a.truth_n < 0 or a.min_runs > a.max_runs:
            p.error("--min-runs ≤ --max-runs, 개수 인자는 1 이상")
        if not 0 < a.gpu_share <= 1 or a.sample_scale_a12 <= 0:
            p.error("--gpu-share ∈ (0, 1], --sample-scale-a12 > 0")
        return a
    for k, v in V1_ONLY.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    a.seed_prefix = a.seed_prefix or "EXITG0"
    a.max_runs = 100000 if a.max_runs is None else a.max_runs
    if min(a.m1, a.m2, a.m_holdout, a.target_records, a.max_roots, a.max_runs) < 1:
        p.error("개수 인자는 1 이상")
    if a.k_top < 2:
        p.error("--k-top ≥ 2")
    return a


def main_v1(a) -> int:
    """프로토콜 1(v1 재현용): 국면 수 정지, 절대 문턱, surv_win 원값."""
    out = Path(a.out)
    records_path = out / "records.jsonl"
    if records_path.exists() and records_path.stat().st_size:
        raise SystemExit(f"{records_path}가 이미 있다: 다른 --out을 쓸 것")

    import multiprocessing as mp

    import torch
    from hard_case_scout import pick_weights
    from sts2eval.contract import EvalContract
    from sts2eval.policy import _file_sha256
    from sts2rl.config import TrainConfig

    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    contract = EvalContract.from_checkpoint(blob)
    if contract.character != CHARACTER:
        raise SystemExit(f"체크포인트 캐릭터 {contract.character} ≠ {CHARACTER}")
    train_cfg = blob["config"]
    cut = TrainConfig(loop_cut=bool(train_cfg.get("loop_cut", False)), stall_turns=train_cfg.get("stall_turns", 0)).cut_flags()
    weights = pick_weights(blob, a.weights)
    del blob
    score_head = resolve_score_head(a.score_head, bool(train_cfg["model"].get("survival_head", False)),
                                    contract.value_head == "v_pub")
    terminal = terminal_scores(score_head, train_cfg)
    if score_head == "hp_ratio":
        print("경고: 공개 가치 헤드가 없어 체력 비율로 점수를 매긴다", flush=True)
    if score_head == "surv_win" and a.cuda_graph:
        print("참고: surv_win은 CUDA Graph(BucketNet)가 surv를 내지 않아 일반 배치 전방을 쓴다", flush=True)
    engine = resolve_engine(a.engine, a.rust_bin)
    if engine["fallback_reason"]:
        print(f"경고: fool-envd를 쓸 수 없어 C# 엔진을 쓴다({engine['fallback_reason']})", flush=True)

    thresholds = {"gain_all_min": a.gain_all_min, "gain_s2_min": a.gain_s2_min, "t_all_min": a.t_all_min}
    reset = {"op": "reset", "mode": "run", "character": CHARACTER, "ascension": hard_case.ASCENSION, "snapshots": True,
             "route_summary": contract.route_summary, **cut, **TrainConfig(game_mode=a.game_mode).mode_flags(),
             **({} if contract.auto_gold else {"auto_gold": False})}
    cfg = {"reset": reset, "rooms": a.rooms, "k_top": a.k_top, "m": (a.m1, a.m2, a.m_holdout), "max_p_greedy": a.max_p_greedy,
           "thresholds": thresholds, "score_head": score_head, "terminal": terminal,
           "max_combat_steps": a.max_combat_steps or contract.limits.combat_steps or 5000, "max_run_steps": contract.limits.run_steps}
    out.mkdir(parents=True, exist_ok=True)
    opts = {"ckpt": a.ckpt, "weights": weights, "device": a.device, "threads": a.threads, "cuda_graph": a.cuda_graph, "score_head": score_head,
            "precision": "bf16_trunk" if a.precision == "bf16" else "fp32_strict", "envs": a.envs_per_worker, "engine": engine,
            "engine_log": str(out / "engine.log"), "cfg": cfg, "seed_prefix": a.seed_prefix, "start_seed": a.start_seed,
            "target_records": a.target_records, "max_roots": a.max_roots, "max_runs": a.max_runs}
    meta = {"ckpt": os.path.abspath(a.ckpt), "ckpt_sha256": _file_sha256(Path(a.ckpt)),
            "weights": "state" if weights == "auto" else weights, "precision": a.precision, "game_mode": a.game_mode,
            "engine": engine["kind"], "engine_fingerprint": engine["fingerprint"], "engine_fallback_reason": engine["fallback_reason"],
            "public_value_head": contract.value_head == "v_pub", "cut_flags": cut, "seed_prefix": a.seed_prefix, "start_seed": a.start_seed,
            "rooms": sorted(a.rooms), "k_top": a.k_top, "m1": a.m1, "m2": a.m2, "m_holdout": a.m_holdout,
            "gain_s1_min": GAIN_S1_MIN, "max_p_greedy": a.max_p_greedy, **thresholds}
    print(f"gate0: {engine['kind']} 엔진, 점수 {score_head}(죽음 {terminal[0]:g} / 승리 {terminal[1]:g}), 워커 {a.workers} × 슬롯 {a.envs_per_worker}, {a.device}, 목표 {a.target_records}건 / "
          f"국면 {a.max_roots}", flush=True)

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(a.threads))
    ctx = mp.get_context("spawn")
    shared = {"lock": ctx.Lock(), **{k: ctx.Value("q", 0, lock=False) for k in ("runs", "roots", "records")}}
    results = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(w, opts, shared, results), daemon=True) for w in range(a.workers)]
    count = dict.fromkeys(("runs", "wins", "stuck", "engine_errors", "roots_evaluated", "stage2", "rollouts"), 0)
    gains: list[float] = []
    t0 = last = time.time()
    done = 0

    def line() -> str:
        return (f"runs {count['runs']}  roots {count['roots_evaluated']}  stage2 {count['stage2']}  records {len(gains)}  "
                f"rollouts {count['rollouts']}  errors {count['engine_errors']}  {time.time() - t0:.0f}s")

    with open(records_path, "w", encoding="utf-8") as f:
        try:
            for p in procs:
                p.start()
            while done < len(procs):
                try:
                    kind, payload = results.get(timeout=1.0)
                except queue.Empty:
                    kind = None
                    dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                    if dead:
                        raise RuntimeError(f"워커가 비정상 종료: exit {dead}")
                if kind == "record":
                    f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
                    f.flush()
                    gains.append(payload["holdout"]["mean"])
                elif kind == "root":
                    count["roots_evaluated"] += 1
                    count["stage2"] += payload["stage2"]
                    count["rollouts"] += payload["rollouts"]
                elif kind == "run":
                    count["runs"] += 1
                    count["wins"] += payload["win"]
                    count["stuck"] += payload["stuck"]
                elif kind == "engine_error":
                    count["engine_errors"] += 1
                    print(f"엔진 오류: {payload}", flush=True)
                elif kind == "done":
                    done += 1
                elif kind == "fatal":
                    raise RuntimeError(payload)
                if time.time() - last >= 30:
                    last = time.time()
                    print(line(), flush=True)
        finally:
            for p in (p for p in procs if p.pid is not None):
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
    summary = {**gate0_verdict(gains), **count, "emit_rate": len(gains) / max(1, count["roots_evaluated"]),
               "elapsed_s": time.time() - t0, "score_head": score_head, "death_score": terminal[0], "victory_score": terminal[1],
               "config": meta}
    tmp = out / ".gate0_summary.json.tmp"
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out / "gate0_summary.json")
    print(line(), flush=True)
    print(json.dumps({k: summary[k] for k in ("n_records", "roots_evaluated", "emit_rate", "mean_holdout_gain", "root_level_z",
                                              "regression_rate", "verdict")}), flush=True)
    return 0


def _load_blob(a):
    import torch
    from hard_case_scout import pick_weights
    from sts2eval.contract import EvalContract
    from sts2rl.config import TrainConfig
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    contract = EvalContract.from_checkpoint(blob)
    if contract.character != CHARACTER:
        raise SystemExit(f"체크포인트 캐릭터 {contract.character} ≠ {CHARACTER}")
    train_cfg = blob["config"]
    cut = TrainConfig(loop_cut=bool(train_cfg.get("loop_cut", False)), stall_turns=train_cfg.get("stall_turns", 0)).cut_flags()
    weights = pick_weights(blob, a.weights)
    return contract, train_cfg, cut, weights


def _jsonl(f, payload) -> None:
    f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    f.flush()


def _write_json(path: Path, payload) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def make_shared(ctx) -> dict:
    return {"lock": ctx.Lock(), **{k: ctx.Value("q", 0, lock=False) for k in
                                   ("started", "completed", "roots", "truncated", "rec_A1", "rec_A2", "rec_A3")}}


def truth_tasks(records: list[dict], n: int, m_truth: int, seed: int = 0) -> list[dict]:
    """A1·A2 방출 레코드에서 무작위 n건(부족하면 전부). 시드는 감사 때와 같은 crn_seeds5의 truth 구간이다."""
    pool = [r for r in records if r["group"] in ("A1", "A2")]
    if len(pool) > n:
        pool = [pool[i] for i in sorted(np.random.default_rng(seed).choice(len(pool), n, replace=False))]
    tasks = []
    for r in pool:
        scfg = exit_teacher.STRATUM_CFG[r["stratum"]]
        seeds = exit_teacher.crn_seeds5(r["run_id"], r["step"], scfg.m1, scfg.m2, scfg.m3, scfg.m_holdout, m_truth)["truth"]
        tasks.append({"reset": r["reset"], "actions": r["actions"], "header": r["obs"]["header"], "a0": r["a0"], "a_best": r["a_best"],
                      "seeds": seeds, "run_id": r["run_id"], "combat_id": r["combat_id"], "stratum": r["stratum"],
                      "holdout_gain": r["holdout"]["mean"]})
    return tasks


def main_v2(a) -> int:
    out = Path(a.out)
    records_path = out / "records.jsonl"
    if records_path.exists() and records_path.stat().st_size:
        raise SystemExit(f"{records_path}가 이미 있다: 다른 --out을 쓸 것")
    try:
        hard_case.check_not_eval_seed(a.calib_prefix)
        run_seed(a.calib_prefix, 0)
    except hard_case.HardCaseError as e:
        raise SystemExit(str(e))
    import multiprocessing as mp

    from sts2eval.policy import _file_sha256
    from sts2rl.config import TrainConfig

    contract, train_cfg, cut, weights = _load_blob(a)
    if not train_cfg["model"].get("survival_head", False):
        raise SystemExit("프로토콜 2는 생존 헤드(model.survival_head)가 있는 체크포인트만 쓴다. v1 재현은 --protocol 1")
    ckpt_sha = _file_sha256(Path(a.ckpt))
    rust_gates = json.loads(Path(a.rust_gates).read_text()) if a.rust_gates else None
    engine = resolve_engine2(a.engine, a.rust_bin)
    if engine["fallback_reason"]:
        print(f"경고: Rust 단일 게임 엔진을 쓸 수 없어 C# 엔진을 쓴다({engine['fallback_reason']})", flush=True)
    reset = {"op": "reset", "mode": "run", "character": CHARACTER, "ascension": hard_case.ASCENSION, "snapshots": True,
             "route_summary": contract.route_summary, **cut, **TrainConfig(game_mode=a.game_mode).mode_flags(),
             **({} if contract.auto_gold else {"auto_gold": False})}
    cfg = {"reset": reset, "rooms": a.rooms, "joint_double_boss": a.joint_double_boss == "on", "holdout_scope": a.holdout_scope,
           "danger_p": a.danger_p, "danger_p_monster": a.danger_p_monster, "m_truth": a.m_truth,
           "sample_scale_a12": a.sample_scale_a12, "max_combat_steps": a.max_combat_steps or contract.limits.combat_steps or 5000, "max_run_steps": contract.limits.run_steps}
    out.mkdir(parents=True, exist_ok=True)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, str(a.threads))
    base = {"ckpt": a.ckpt, "weights": weights, "device": a.device, "threads": a.threads, "cuda_graph": a.cuda_graph,
            "precision": "bf16_trunk" if a.precision == "bf16" else "fp32_strict", "envs": a.envs_per_worker, "engine": engine,
            "engine_log": str(out / "engine.log"), "cfg": cfg}
    ctx = mp.get_context("spawn")
    t_start = time.time()
    print(f"gate0 v2: {engine['kind']} 엔진, 워커 {a.workers} × 슬롯 {a.envs_per_worker}, {a.device}, 런 {a.min_runs}–{a.max_runs}", flush=True)

    # ---- 보정 사전 패스 (3.2)
    cal_path = out / "calibrator.json"
    if a.calibrator:
        try:
            cal = exit_teacher.PwinCalibrator.load(a.calibrator, ckpt_sha)
        except exit_teacher.CalibratorError as e:
            raise SystemExit(str(e))
        report = json.loads((Path(a.calibrator).with_name("calibration_report.json")).read_text()) \
            if Path(a.calibrator).with_name("calibration_report.json").exists() else {"gate": {"passed": False}}
        cal.save(cal_path)
    else:
        win = {b: {"run": [], "z": [], "y": []} for b in exit_teacher.BUCKETS}
        die = {"run": [], "z": [], "y": []}
        n_cal = {"runs": 0, "incomplete": 0}

        def on_cal(kind, p):
            if kind == "calib":
                n_cal["runs"] += 1
                if not p["complete"]:
                    n_cal["incomplete"] += 1
                    return
                for b, z in p["win_rows"]:
                    win[b]["run"].append(p["run"]), win[b]["z"].append(z), win[b]["y"].append(int(p["victory"]))
                for z, y in p["die_rows"]:
                    die["run"].append(p["run"]), die["z"].append(z), die["y"].append(y)
            elif kind == "tick":
                print(f"calibration {n_cal['runs']}/{a.calib_runs}  {time.time() - t_start:.0f}s", flush=True)

        shared = make_shared(ctx)
        run_phase(ctx, a.workers, {**base, "phase": "calib", "seed_prefix": a.calib_prefix, "start_seed": 0, "calib_runs": a.calib_runs},
                  shared, on_cal, label="calib")
        cal = exit_teacher.PwinCalibrator.fit({b: (win[b]["z"], win[b]["y"]) for b in exit_teacher.BUCKETS}, (die["z"], die["y"]), ckpt_sha)
        report = {**exit_teacher.calibration_report(win, die, cal), "calib_runs": n_cal["runs"], "incomplete_runs": n_cal["incomplete"],
                  "calibrator_sha": cal.sha(), "ckpt_sha256": ckpt_sha}
        cal.save(cal_path)
        _write_json(out / "calibration_report.json", report)
    calib_ok = bool(report["gate"].get("passed"))
    print("보정 결과: " + ", ".join(f"{b} raw {r['raw_mean']:.3f}→cal {r['cal_mean']:.3f} (실측 {r['greedy_win_rate']:.3f})"
                               for b, r in report.get("buckets", {}).items()) + f"  게이트 {'통과' if calib_ok else '미통과'}", flush=True)
    t_cal = time.time() - t_start
    if not calib_ok:
        summary = {"verdict": "INVALID", "reason": "보정기 검증 게이트 미통과: 감사를 시작하지 않았다", "calibration": report}
        _write_json(out / "gate0_summary.json", summary)
        print(json.dumps({"verdict": "INVALID", "reason": summary["reason"]}), flush=True)
        return 3

    # ---- 본 감사 (2절)
    quotas = {"A1": a.quota_a1, "A2": a.quota_a2, "A3": a.quota_a3}
    opts = {**base, "phase": "audit", "seed_prefix": a.seed_prefix, "start_seed": a.start_seed, "calibrator": cal.to_dict(),
            "calibrator_sha": cal.sha(), "control": {"min_runs": a.min_runs, "max_runs": a.max_runs, "quotas": quotas, "abort_roots": a.abort_roots}}
    shared = make_shared(ctx)
    counts = new_counts()
    records: list[dict] = []
    t0 = time.time()

    with open(records_path, "w", encoding="utf-8") as f, open(out / "stage2_records.jsonl", "w", encoding="utf-8") as f2:
        def on_audit(kind, p):
            if kind == "record":
                records.append(p)
                _jsonl(f, p)
            elif kind == "stage2rec":
                _jsonl(f2, p)
            elif kind == "tick":
                print(f"runs {shared['started'].value}/{counts['runs']}  roots {counts['roots']}  stage2 {counts['stage2']}  records {len(records)} "
                      f"(A1 {shared['rec_A1'].value} A2 {shared['rec_A2'].value} A3 {shared['rec_A3'].value})  rollouts {counts['rollouts']}  "
                      f"errors {counts['engine_errors']}  {time.time() - t0:.0f}s", flush=True)
            else:
                tally(counts, kind, p)
                if kind == "engine_error":
                    print(f"엔진 오류: {p}", flush=True)

        run_phase(ctx, a.workers, opts, shared, on_audit, label="audit")
    t_audit = time.time() - t0

    # ---- 종단 진실 감사 (3.5)
    truth: list[dict] = []
    if a.truth_n:
        tasks = truth_tasks(records, a.truth_n, a.m_truth)
        if tasks:
            print(f"종단 진실 감사: {len(tasks)}건 × 2 × {a.m_truth}", flush=True)

            def on_truth(kind, p):
                if kind == "truth":
                    truth.append(p)
                elif kind == "engine_error":
                    counts["engine_errors"] += 1

            run_phase(ctx, min(a.workers, len(tasks)), {**base, "phase": "truth", "seed_prefix": a.seed_prefix, "start_seed": 0, "tasks": tasks,
                                                       "calibrator": cal.to_dict(), "calibrator_sha": cal.sha()},
                      make_shared(ctx), on_truth, label="truth")
            with open(out / "truth.jsonl", "w", encoding="utf-8") as ft:
                for t in truth:
                    _jsonl(ft, t)

    val = validity(counts, truncated=bool(shared["truncated"].value), calib_ok=calib_ok, engine_kind=engine["kind"], rust_gates=rust_gates,
                   started=shared["started"].value, completed=shared["completed"].value)
    summ = summarize(records, counts, truth=truth, elapsed_s=t_audit, n_gpus=a.n_gpus, gpu_share=a.gpu_share, validity_=val, n_boot=a.n_boot)
    meta = {"ckpt": os.path.abspath(a.ckpt), "ckpt_sha256": ckpt_sha, "calibrator_sha": cal.sha(), "weights": "state" if weights == "auto" else weights,
            "precision": a.precision, "game_mode": a.game_mode, "engine": engine["kind"], "engine_fingerprint": engine["fingerprint"],
            "engine_fallback_reason": engine["fallback_reason"], "seed_prefix": a.seed_prefix, "start_seed": a.start_seed,
            "rooms": sorted(a.rooms), "min_runs": a.min_runs, "max_runs": a.max_runs, "quotas": quotas, "abort_roots": a.abort_roots,
            "joint_double_boss": a.joint_double_boss, "holdout_scope": a.holdout_scope, "danger_p": a.danger_p, "danger_p_monster": a.danger_p_monster,
            "m_truth": a.m_truth, "sample_scale_a12": a.sample_scale_a12, "strata": {k: exit_teacher.cfg_dict(k) for k in exit_teacher.ALL_STRATA}}
    summary = {"protocol": PROTOCOL, **summ, "runs_started": shared["started"].value, "runs_completed": shared["completed"].value,
               "truncated": bool(shared["truncated"].value), "elapsed_s": time.time() - t_start, "elapsed_calibration_s": t_cal,
               "elapsed_audit_s": t_audit, "calibration": report, "config": meta}
    _write_json(out / "gate0_summary.json", summary)
    q = summ["quality"]
    print(json.dumps({"verdict": summ["verdict"], "reason": summ["decision"]["reason"], "n_records": summ["n_records"], "runs": q["runs"],
                      "mean_holdout_gain": q["mean"], "z_cl": q["z_cl"], "Y": summ["Y"], "failed": summ["decision"]["failed"]}, ensure_ascii=False),
          flush=True)
    return 0


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        check_prefix(a.seed_prefix, a.start_seed)       # 평가 시드면 체크포인트를 읽기 전에 멈춘다
    except (ValueError, hard_case.HardCaseError) as e:
        raise SystemExit(str(e))
    return main_v2(a) if a.protocol == 2 else main_v1(a)


if __name__ == "__main__":
    sys.exit(main())
