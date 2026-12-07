"""짝 분기 자식 과제 훅(설계서 5.5절, W3-2): `G0-C` 전투 밖 후회 프로브이자 `T2-D` 짝 분기 수집의 원형.

- 런의 전투 밖 결정(기본: 카드 보상·이벤트·상점·휴식) 가운데 결정적 표본(`stride`)을 골라 정책 상위 두 후보를 뽑는다.
  `threshold`를 주면 로짓 격차 `margin < threshold`인 경합 결정만 고른다(`T2-D`처럼 경합에 수집을 몰 때).
- 두 후보마다 `worlds`개의 자식 과제를 `run.spawn`으로 등록한다. 자식은 C#의 `replay`(지금까지의 행동 재생) +
  `branch`(보이지 않는 미래 재추첨) + `first`(후보 실행)로 시작하고, 드라이버가 보통 런처럼 그리디로 끝까지 둔다.
  두 후보는 같은 `branch` 값을 쓰므로 월드끼리 공통 난수(CRN) 짝이 된다.
- 훅은 상태를 갖지 않는다. 런마다의 상태는 `run.state["ooc_regret"]`에만 둔다. 자식 런과 전투 과제는 프로브하지 않는다.
- `aggregate_ooc_regret`는 기록만 읽는 순수 함수다. `(부모, 스텝)`으로 묶어 후보별 월드 승패를 모으고, 월드 절반으로 고르고
  나머지 절반으로 평가한다(`G0-C` 정의, `fable_arch_training_leap_research_20261206.md`). 경합 결정(`margin < contested`)을 따로 낸다.
"""
from __future__ import annotations

import hashlib
import math
import random
import statistics as st
from collections.abc import Iterable
from typing import Any

import numpy as np

from .contract import Cap, EpisodeKind, ResetSpec
from .hooks import Aggregator, Hook
from .sink import key_id

PROBE = "ooc_regret"
OOC_KINDS = ("CARD_REWARD", "EVENT", "SHOP", "REST_SITE")
CONTESTED = 0.3             # G0-C의 경합 결정 기준(로짓 격차)


def stable_hash(*parts: object) -> int:
    """프로세스마다 달라지는 `hash()` 대신 쓰는 결정적 해시(blake2b 8바이트)."""
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "little")


def _is_macro(obs: Any) -> bool:
    """`sts2rl.actor.is_macro`와 같은 판정(전투 밖, 전투·게임 끝·정체가 아닌 결정). torch를 끌어오지 않으려고 이름으로 비교한다."""
    return not obs.in_combat and obs.decision.name not in ("COMBAT", "GAME_OVER", "STUCK")


def top2(logits: np.ndarray, n: int) -> tuple[int, int, float] | None:
    """유효 후보(유한 로짓) 상위 둘과 로짓 격차. 유효 후보가 둘 미만이면 None. 동점은 앞 번호가 먼저다."""
    lg = np.asarray(logits, dtype=np.float64)[:n]
    ok = np.flatnonzero(np.isfinite(lg))
    if ok.size < 2:
        return None
    order = ok[np.argsort(-lg[ok], kind="stable")]
    a, b = int(order[0]), int(order[1])
    return a, b, float(lg[a] - lg[b])


class OocRegretHook(Hook):
    """전투 밖 경합 결정의 상위 두 후보를 CRN 월드에서 끝까지 두어 보는 자식 과제를 등록한다."""
    name = PROBE
    version = 1
    requires = frozenset({Cap.REPLAY, Cap.BRANCH, Cap.FIRST})      # rust-envd 명세는 검증 단계에서 거부된다
    wants: tuple[str, ...] = ()                                    # 로짓만 쓴다

    def __init__(self, stride: int = 7, worlds: int = 8, kinds: Iterable[str] = OOC_KINDS, threshold: float | None = None,
                 salt: str = ""):
        if stride < 1 or worlds < 2:
            raise ValueError("stride ≥ 1, worlds ≥ 2여야 한다(월드 절반으로 고르고 절반으로 평가한다)")
        if threshold is not None and not threshold > 0:
            raise ValueError("threshold는 양수이거나 None이다")
        self.stride, self.worlds, self.kinds = int(stride), int(worlds), frozenset(kinds)
        self.threshold, self.salt = threshold, salt

    def on_run_start(self, run):
        run.state[self.name] = []

    def sampled(self, seed: str, step: int) -> bool:
        return stable_hash(self.salt, seed, step) % self.stride == 0

    def on_step(self, run, obs, out, action):
        if run.key.get("parent") is not None or int(run.kind) != EpisodeKind.RUN or not _is_macro(obs):
            return
        if obs.decision.name not in self.kinds:
            return
        seed, step = run.key["seed"], len(run.actions)         # on_step은 행동을 덧붙이기 전에 불린다: 지금까지의 행동 열
        if not self.sampled(seed, step):
            return
        got = top2(out.logits, obs.num_actions)
        if got is None:
            return
        a, b, margin = got
        if self.threshold is not None and not margin < self.threshold:
            return
        played = int(action)
        cands = (a, b)
        replay = tuple(int(x) for x in run.actions)
        for rank, cand in enumerate(cands):
            for world in range(self.worlds):                    # 두 후보가 같은 branch 값을 쓴다: 공통 난수
                tag = {"probe": self.name, "step": step, "rank": rank, "cand": cand, "world": world, "margin": round(margin, 6),
                       "kind": obs.decision.name, "played": cand == played, "stride": self.stride}
                run.spawn(ResetSpec(EpisodeKind.RUN, seed=seed, ascension=run.spec.ascension, replay=replay,
                                    branch=world + 1, first=cand, tag=tag, game_mode=run.spec.game_mode), tag)
        run.state[self.name].append({"step": step, "kind": obs.decision.name, "cands": list(cands), "played": played,
                                     "margin": round(margin, 6), "act": int(obs.act), "floor": int(obs.floor)})

    def on_run_end(self, run, final, result):
        if run.key.get("parent") is not None:
            return None
        return {"probes": run.state.get(self.name, []), "stride": self.stride, "worlds": self.worlds}


# ---------------------------------------------------------------- 집계 ----

def _mean_se(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "se": None}
    sd = st.pstdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": st.mean(xs), "se": sd / math.sqrt(len(xs))}


def _decisions(records: Iterable[dict]) -> tuple[dict, dict, int]:
    """자식 기록 → {(부모, 스텝): {"tag": 첫 태그, "wins": {rank: {world: 승|None}}}}, 부모 런의 프로브 산출, 정체 자식 수."""
    groups: dict[tuple[str, int], dict] = {}
    parents: dict[str, dict] = {}
    stuck = 0
    for r in records:
        key = r["key"]
        tag = key.get("tag")
        if key.get("parent") is None:
            if PROBE in r.get("hooks", {}):
                parents[key_id(key)] = r["hooks"][PROBE]
            continue
        if not isinstance(tag, dict) or tag.get("probe") != PROBE:
            continue
        res = r["result"]
        g = groups.setdefault((key["parent"], int(tag["step"])), {"tag": tag, "wins": {0: {}, 1: {}}, "played1": False})
        if int(tag["rank"]) == 1 and tag.get("played"):
            g["played1"] = True
        win = None if res.get("stuck") else float(bool(res.get("win")))
        stuck += win is None
        g["wins"][int(tag["rank"])][int(tag["world"])] = win
    return groups, parents, stuck


def aggregate_ooc_regret(records: Iterable[dict], *, contested: float = CONTESTED, seed: int = 0) -> dict:
    """`G0-C` 요약. 결정마다 두 후보가 모두 정체 없이 끝난 월드만 짝으로 쓴다(CRN 짝 보존).

    - `diff`: 결정마다 (대안 승률 − 실제로 둔 후보 승률)의 전 월드 평균. 대안 쪽이 평균적으로 나은지.
    - `naive_regret`: 전 월드에서 고른 최선 − 둔 후보. 같은 월드로 고르고 평가해 위로 치우친다(승자의 저주).
    - `recoverable`: 월드 절반으로 고르고(동률이면 둔 후보) 나머지 절반에서 둔 후보 대비 이득. G0-C의 회수 가능 후회.
    - `per_run`: 런당 회수 가능 후회 추정 = 결정당 `recoverable` × 표본 결정 수 / 런 × `stride`(표본화 역보정).
    """
    groups, parents, stuck = _decisions(records)
    rows: list[dict] = []
    for (parent, step), g in sorted(groups.items()):
        tag, w0, w1 = g["tag"], g["wins"][0], g["wins"][1]
        worlds = sorted(w for w in set(w0) & set(w1) if w0[w] is not None and w1[w] is not None)
        if len(worlds) < 2:
            continue
        played = 1 if g["played1"] else 0          # 둘 다 아니면(다른 훅이 행동을 재정의) 상위 후보가 기준이다
        alt = 1 - played
        wins = (w0, w1)
        mean = lambda r, ws: sum(wins[r][w] for w in ws) / len(ws)            # noqa: E731
        rng = random.Random(stable_hash(seed, parent, step))
        ws = list(worlds)
        rng.shuffle(ws)
        a, b = ws[: len(ws) // 2], ws[len(ws) // 2:]
        pick = alt if mean(alt, a) > mean(played, a) else played
        rows.append({"parent": parent, "step": step, "kind": tag.get("kind"), "margin": float(tag.get("margin", math.inf)),
                     "worlds": len(worlds), "diff": mean(alt, worlds) - mean(played, worlds),
                     "naive": max(mean(alt, worlds), mean(played, worlds)) - mean(played, worlds),
                     "gain": mean(pick, b) - mean(played, b), "stride": int(tag.get("stride", 1))})

    def block(rs: list[dict], runs: int) -> dict:
        out = {"decisions": len(rs), "diff": _mean_se([r["diff"] for r in rs]), "naive_regret": _mean_se([r["naive"] for r in rs]),
               "recoverable": _mean_se([r["gain"] for r in rs])}
        gain = out["recoverable"]["mean"]
        stride = max((r["stride"] for r in rs), default=1)
        out["per_run"] = gain * len(rs) / runs * stride if gain is not None and runs else None
        return out

    runs = len(parents) or len({r["parent"] for r in rows})
    by_kind = {}
    for k in sorted({r["kind"] for r in rows if r["kind"] is not None}):
        by_kind[k] = block([r for r in rows if r["kind"] == k], runs)
    return {"runs": runs, "stuck_children": stuck, "contested_threshold": contested,
            "probed": sum(len(p.get("probes", [])) for p in parents.values()) if parents else None,
            "all": block(rows, runs), "contested": block([r for r in rows if r["margin"] < contested], runs),
            "by_kind": by_kind}


class OocRegret(Aggregator):
    name = PROBE

    def __init__(self, contested: float = CONTESTED):
        self.contested = contested

    def reduce(self, records):
        return aggregate_ooc_regret(records, contested=self.contested)
