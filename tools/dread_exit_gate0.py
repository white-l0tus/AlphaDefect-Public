#!/usr/bin/env python3
"""Proposal 4 Gate 0: 공포(Dread) 모드 오프라인 CRN ExIt 라벨의 품질 감사.

체크포인트의 탐욕 정책으로 런을 돌리다가 대상 전투(1막 정예·보스, 2–3막 보스)의 비자명한 결정에서 국면을 저장하고,
같은 reseed 정수(CRN)를 후보끼리 나눠 쓰는 전투 끝까지의 롤아웃으로 탐욕 수 a0보다 나은 수 a_best를 찾는다.
  1단계  후보 k_top개 × m1 시드. 최선의 비탐욕 후보의 짝지은 평균 이득이 0.03 이상일 때만 2단계
  2단계  a_best와 a0 × m2 시드(1단계와 겹치지 않음)
  방출   gain_all(1·2단계), gain_s2, t_all, dv_pub 네 조건을 모두 통과
  검증   방출한 국면에서 곧바로 m_holdout 시드(앞의 두 단계와 겹치지 않음)로 다시 잰다
롤아웃 점수는 --score-head가 정한다(auto: 생존 헤드가 있는 체크포인트면 surv_win, 아니면 v_pub).
  surv_win  전투 뒤 첫 프레임의 P(최종 클리어 | 공개 국면) = sigmoid(surv[:, 3]). 죽음·막힘 0, 런 승리 1.
            이득·문턱·dv_pub는 승률 차이다(0.04 = +4%p).
  v_pub     전투 뒤 첫 프레임의 V_pub(학습 보상의 남은 합). 죽음·막힘 -1, 런 승리 victory_reward + act3_boss2_reward(체크포인트 config).
            이득·문턱은 보상 척도다. 학습의 런 모드 패배에는 종료 보상이 없어(남은 합 0) -1은 어떤 생존 국면보다도 아래에 두려는 벌점이다.
  hp_ratio  v_pub인데 공개 가치 헤드가 없을 때. 0.5 + 0.5·hp/max_hp, 죽음·막힘 0, 런 승리 1.
dv_pub는 첫 수를 둔 직후 국면의 위 값(surv_win 또는 V_pub) 차(a_best − a0, 1·2단계 시드의 평균). hp_ratio면 이 조건은 건너뛴다.
records의 root_value도 같은 값이다.

엔진: 국면 snapshot / restore(reseed, keep_top, first)가 필요하다. 현재 fool-envd에는 없고 C# Sts2Headless에만 있다.
--engine auto(기본)는 fool-envd를 시험해 보고 안 되면 C# 엔진을 쓰며, 그 사유를 요약에 남긴다. 라벨은 쓴 엔진의 것이다.

결과: <out>/records.jsonl(방출한 라벨), <out>/gate0_summary.json(판정 GO / NO-GO), <out>/engine.log.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 python tools/dread_exit_gate0.py --ckpt dread_ema.pt --out runs/gate0 \
      --device cuda:0 --precision bf16 --cuda-graph --workers 8 --envs-per-worker 8
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import queue
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from sts2env.env import EngineError, _Process, dotnet_path  # noqa: E402
from sts2env.protocol import ActionKind, DecisionKind, parse  # noqa: E402
from sts2rl import hard_case  # noqa: E402

CHARACTER = "FOOL"
SLOT = 0
GAIN_S1_MIN = 0.03              # 2단계로 넘어갈 1단계 이득
T_CAP = 1e6                     # 분산 0인 짝지은 차의 t(JSON에 Infinity를 쓰지 않는다)
GO_MIN_RECORDS, GO_MIN_Z, GO_MAX_REGRESSION, GO_MIN_GAIN = 50, 3.0, 0.05, 0.03
MAX_CONSECUTIVE_ERRORS = 5
SURV_WIN_INDEX = 3              # surv 로짓의 마일스톤 [1막, 2막, 3막 보스1, 최종 클리어] 중 최종 클리어


# ---------------------------------------------------------------- 통계·시드

def paired_stats(x, y) -> dict:
    """짝지은 차 x − y의 n, 평균, 표준오차, t. n < 2면 se·t는 0."""
    d = np.asarray(x, np.float64) - np.asarray(y, np.float64)
    if d.ndim != 1 or not len(d):
        raise ValueError("paired_stats: 길이가 같은 비어 있지 않은 1차원 표본이 필요하다")
    n, mean = len(d), float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if se > 1e-12:
        t = max(-T_CAP, min(T_CAP, mean / se))
    else:
        se, t = 0.0, math.copysign(T_CAP, mean) if n > 1 and abs(mean) > 1e-12 else 0.0
    return {"n": n, "mean": mean, "se": se, "t": float(t)}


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

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rust-bin", default="", help="fool-envd(--engine auto·rust에서 시험한다)")
    p.add_argument("--engine", choices=("auto", "rust", "csharp"), default="auto")
    p.add_argument("--out", required=True, help="결과 디렉터리(records.jsonl이 이미 있으면 거부)")
    p.add_argument("--weights", default="auto", help="auto | sf_x | ema | ema_state | state")
    p.add_argument("--score-head", choices=("auto", "surv_win", "v_pub"), default="auto",
                   help="롤아웃 점수. auto: 생존 헤드가 있으면 surv_win(최종 클리어 확률), 없으면 v_pub")
    p.add_argument("--game-mode", choices=("dread", "standard"), default="dread")
    p.add_argument("--device", default="cpu", help="cpu | cuda:0")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="fp32", help="bf16은 트렁크만(공개 가치 헤드 체크포인트)")
    p.add_argument("--cuda-graph", action="store_true", help="surv_win에서는 무시한다")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--envs-per-worker", type=int, default=4, help="워커당 엔진 프로세스(추론 배치 크기). C#은 하나에 약 200 MB")
    p.add_argument("--threads", type=int, default=1, help="워커당 torch 스레드")
    p.add_argument("--target-records", type=int, default=200)
    p.add_argument("--max-roots", type=int, default=4000)
    p.add_argument("--max-runs", type=int, default=100000, help="대상 국면이 나오지 않을 때의 상한")
    p.add_argument("--k-top", type=int, default=4)
    p.add_argument("--m1", type=int, default=6)
    p.add_argument("--m2", type=int, default=10)
    p.add_argument("--m-holdout", type=int, default=32)
    p.add_argument("--seed-prefix", default="EXITG0")
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--rooms", default="Boss,Elite", help="대상 방(Boss, Elite, Monster). Elite는 1막만")
    p.add_argument("--gain-all-min", type=float, default=0.04)
    p.add_argument("--gain-s2-min", type=float, default=0.03)
    p.add_argument("--t-all-min", type=float, default=2.2)
    p.add_argument("--max-p-greedy", type=float, default=0.95)
    p.add_argument("--max-combat-steps", type=int, default=0, help="롤아웃 한 번의 걸음 상한(0: 체크포인트 계약)")
    a = p.parse_args(argv)
    if min(a.workers, a.envs_per_worker, a.threads, a.m1, a.m2, a.m_holdout, a.target_records, a.max_roots, a.max_runs) < 1:
        p.error("개수 인자는 1 이상")
    if a.k_top < 2:
        p.error("--k-top ≥ 2")
    a.rooms = frozenset(x.strip().capitalize() for x in a.rooms.split(",") if x.strip())
    if not a.rooms or a.rooms - {"Boss", "Elite", "Monster"}:
        p.error("--rooms는 Boss, Elite, Monster 중에서")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        check_prefix(a.seed_prefix, a.start_seed)       # 평가 시드면 체크포인트를 읽기 전에 멈춘다
    except (ValueError, hard_case.HardCaseError) as e:
        raise SystemExit(str(e))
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


if __name__ == "__main__":
    sys.exit(main())
