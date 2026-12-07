"""Python 구동 드라이버 `PyDriver`(설계서 4.5절, 경로 P-CS·P-RS): `evaluator.play` 루프를 `EnvPool`·`PolicyRunner`·훅 위로 옮긴 것.

`evaluator.play`(오라클, 수정 금지)에서 그대로 가져온 의미:
- 엔진이 비면 다음 과제를 연다. 과제가 떨어지면 그 슬롯은 쉰다. `stop`이 서면 진행 중인 런은 기록하지 않고 끝낸다.
- 프레임이 `done`·`stuck`이거나 후보가 0개면 그 프레임으로 끝낸다. 승리는 `victory and not stuck`이다.
- 아니면 스텝 수를 1 올리고 차례로 본다. ① 런 과제의 전투당 스텝 한도(전투 밖 프레임에서 기준점을 다시 잡는다)
  ② 과제 종류별 스텝 한도(`steps > 한도`) ③ 런 시간 한도. 넘으면 그 프레임으로 정체 종료한다.
- 엔진 오류는 마지막 관측의 층·막·체력으로 정체 종료한다. 첫 관측 전 오류면 체력 기준은 (0, 1)이다.
- 5초마다 응답 대기 중인 엔진을 보고, 런 시작 뒤 `time_s + kill_grace_s`가 지났으면 엔진을 한 번 종료한다(풀이 새 엔진으로 교체).
- 2 ms 동안 프레임을 모아 한 배치로 추론한다. 정체 런은 reset 요청 원문과 행동 열을 `stuck.jsonl`에 남긴다.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from .envpool import RUN, EnvFault, Frame
from .sink import make_record

if TYPE_CHECKING:
    from .contract import ResetSpec
    from .envpool import EnvPool
    from .policy import PolicyRunner
    from .sink import ShardSink

CHECK_EVERY_S = 5.0     # 무응답 엔진 점검 주기(evaluator.play와 같다)
GATHER_S = 0.002        # 프레임 모아 받기(evaluator.play와 같다)
POLL_S = 1.0


@dataclass(frozen=True)
class Limits:
    """런 한도(I-5). 기본값이 없다: 계약 기본값이나 명세의 명시값으로만 만들고 매니페스트에 남긴다. None은 한도 없음."""
    run_steps: int | None
    combat_steps: int | None
    fight_steps: int | None
    time_s: float | None
    kill_grace_s: float = 60.0      # evaluator.play의 고정값

    @classmethod
    def ability_test_compat(cls) -> "Limits":
        """과거 `tools/ability_test.py` 결과와 맞출 때(caps {"run": 6000}, time_cap 600초)."""
        return cls(run_steps=6000, combat_steps=None, fight_steps=None, time_s=600.0)

    def as_dict(self) -> dict:
        return asdict(self)


class StepOut(NamedTuple):
    """배치 출력 `PolicyOut`의 한 행."""
    logits: np.ndarray
    value: float
    extras: dict


@dataclass(eq=False)
class RunCtx:
    """런 하나의 수명 동안만 존재한다(설계서 4.6절). 훅별 런 상태는 `state[hook.name]`에 둔다."""
    key: dict
    kind: Any
    spec: Any
    slot: int
    t0: float
    actions: list[int] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    steps: int = 0
    fight0: int = 0
    hp0: tuple[int, int] | None = None
    first: Any = None
    last: Any = None
    recent: deque = field(default_factory=lambda: deque(maxlen=40))
    overrides: Counter = field(default_factory=Counter)
    children: list = field(default_factory=list)

    def spawn(self, spec: "ResetSpec", tag: object = None) -> None:
        """자식 과제 등록(훅 전용). 부모 키를 달고 과제 줄 맨 앞에 들어간다."""
        self.children.append((spec, tag))


def _row(out: Any, k: int) -> StepOut:
    return StepOut(out.logits[k], float(out.value[k]), {n: v[k] for n, v in (getattr(out, "extras", None) or {}).items()})


def run_identity(runner: "PolicyRunner", pool: "EnvPool", limits: Limits, hooks: Sequence[Any], arm: str) -> dict:
    """재개·비교의 열쇠(설계서 4.7절): 체크포인트·가중치 변형·정밀도(provenance), 계약 지문, 엔진 지문, arm, 한도, 훅 버전."""
    return {"policy": dict(runner.provenance), "contract": runner.contract.fingerprint(), "engine": pool.fingerprint(),
            "arm": arm, "limits": limits.as_dict(), "hooks": {h.name: int(getattr(h, "version", 1)) for h in hooks}}


class PyDriver:
    def __init__(self, pool: "EnvPool", runner: "PolicyRunner", limits: Limits, *, arm: str, hooks: Sequence[Any] = (),
                 sink: "ShardSink | None" = None, log_dir: str | os.PathLike | None = None, select: Any = None,
                 keep_actions: bool = False, worker: str = "w000", clock: Callable[[], float] = time.monotonic):
        if not isinstance(limits, Limits):
            raise TypeError("limits는 Limits로 명시한다(I-5)")
        names = [h.name for h in hooks]
        if len(set(names)) != len(names):
            raise ValueError(f"훅 이름 중복: {names}")
        self.pool, self.runner, self.limits, self.arm, self.hooks = pool, runner, limits, arm, tuple(hooks)
        self.sink, self.select, self.keep_actions, self.clock = sink, select, keep_actions, clock
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.want = tuple(sorted({w for h in self.hooks for w in getattr(h, "wants", ())}))
        self.prov = {"spec": sink.fp if sink is not None else None, "worker": worker, "driver": "py", "backend": pool.backend}
        self.skipped = 0

    def _key(self, spec: Any, parent: str | None = None) -> dict:
        return {"arm": self.arm, "seed": spec.seed, "asc": spec.ascension, "character": self.runner.contract.character,
                "parent": parent, "tag": spec.tag, "kind": "run" if int(spec.kind) == RUN else "combat"}

    def run(self, tasks: Iterable["ResetSpec"], stop: Any = None) -> list[dict]:
        """과제(`ResetSpec`)를 끝까지 돌리고 이번에 끝난 런 기록을 돌려준다. `sink`가 있으면 이미 기록된 키는 건너뛴다."""
        pool, lim, clock = self.pool, self.limits, self.clock
        it = iter(tasks)
        queue: deque = deque()          # 훅이 spawn한 자식 과제 (spec, key)
        live: dict[int, RunCtx] = {}
        inflight: set[int] = set()
        ready: dict[int, Frame] = {}
        killed: set[int] = set()
        out: list[dict] = []
        exhausted = False

        def next_task():
            nonlocal exhausted
            while queue or not exhausted:
                if queue:
                    spec, key = queue.popleft()
                else:
                    spec = next(it, None)
                    if spec is None:
                        exhausted = True
                        continue
                    key = self._key(spec)
                if self.sink is not None and self.sink.has(key):
                    self.skipped += 1
                    continue
                return spec, key
            return None

        def launch(slot: int) -> None:
            item = next_task()
            if item is None:
                return
            spec, key = item
            run = live[slot] = RunCtx(key, spec.kind, spec, slot, clock())
            for h in self.hooks:
                getattr(h, "on_run_start", _nop)(run)
            pool.reset(slot, spec)
            inflight.add(slot)

        def finish(slot: int, final: Any, stuck: bool, why: str | None) -> None:
            run = live.pop(slot)
            ready.pop(slot, None)
            killed.discard(slot)
            hp0, mhp = run.hp0 or (0, 1)
            p = final if final is not None else run.last
            res = {"win": bool(p is not None and p.victory) and not stuck, "floor": int(p.floor) if p is not None else 0,
                   "act": int(p.act) if p is not None else 0, "stuck": bool(stuck), "err": why, "steps": run.steps,
                   "secs": round(clock() - run.t0, 3), "hp_delta": ((p.hp if p is not None else 0) - hp0) / mhp}
            hk = {}
            for h in self.hooks:
                r = getattr(h, "on_run_end", _nop)(run, p, res)
                if r is not None:
                    hk[h.name] = r
            rec = make_record(run.key, res, run.actions, prov=self.prov, hooks=hk, keep_actions=self.keep_actions)
            if run.overrides:
                rec["overrides"] = dict(run.overrides)
            if stuck:
                self._log_stuck(run, p, why)
            if self.sink is not None:
                self.sink.write(rec)
            out.append(rec)
            kid = _key_str(run.key)
            for spec, tag in run.children:
                queue.append((spec, dict(self._key(spec, parent=kid), tag=tag if tag is not None else spec.tag)))
            launch(slot)
            for s in range(len(pool)):          # 과제가 떨어져 쉬던 슬롯도 자식 과제를 받는다
                if queue and s not in live:
                    launch(s)

        def receive(f: Frame | EnvFault) -> None:
            inflight.discard(f.slot)
            run = live[f.slot]
            if isinstance(f, EnvFault):
                finish(f.slot, None, True, f.reason)
                return
            o = f.obs
            run.last = o
            if run.hp0 is None:
                run.first, run.hp0 = o, (o.hp, max(1, o.max_hp))
            if o.done or o.stuck or o.num_actions == 0:
                finish(f.slot, o, bool(o.stuck), "엔진 정체 판정" if o.stuck else None)
                return
            run.steps += 1
            run.recent.append(f"{o.decision.name}:{o.num_actions}")
            if int(run.kind) == RUN and lim.fight_steps:
                if not o.in_combat:
                    run.fight0 = run.steps
                elif run.steps - run.fight0 > lim.fight_steps:
                    finish(f.slot, o, True, f"단일 전투 {lim.fight_steps}스텝 초과")
                    return
            cap = lim.run_steps if int(run.kind) == RUN else lim.combat_steps
            if cap is not None and run.steps > cap:
                finish(f.slot, o, True, f"{cap}스텝 초과")
                return
            if lim.time_s and clock() - run.t0 > lim.time_s:
                finish(f.slot, o, True, f"{lim.time_s:.0f}초 초과({run.steps}스텝)")
                return
            ready[f.slot] = f

        for slot in range(len(pool)):
            launch(slot)
        next_check = clock() + CHECK_EVERY_S
        while (inflight or ready) and not (stop is not None and stop.is_set()):
            for f in pool.poll(timeout=POLL_S):
                receive(f)
            if lim.time_s and clock() >= next_check:
                next_check = clock() + CHECK_EVERY_S
                for s in sorted(inflight):
                    run = live.get(s)
                    if run is not None and s not in killed and clock() - run.t0 > lim.time_s + lim.kill_grace_s:
                        killed.add(s)
                        pool.kill(s, f"{lim.time_s:.0f}초 초과({run.steps}스텝), 엔진 무응답으로 프로세스 종료")
            deadline = clock() + GATHER_S
            while ready and inflight and clock() < deadline:
                for f in pool.poll(timeout=max(0.0, deadline - clock())):
                    receive(f)
            if ready:
                self._act(live, ready, inflight)
        return out

    def _act(self, live: dict[int, RunCtx], ready: dict[int, Frame], inflight: set[int]) -> None:
        slots = list(ready)
        frames = [ready[s] for s in slots]
        kw = {"want": self.want} if self.select is None else {"select": self.select, "want": self.want}
        acts, pout = self.runner.act([f.obs for f in frames], [f.kind for f in frames], **kw)
        for k, (s, f) in enumerate(zip(slots, frames)):
            run, row, a = live[s], _row(pout, k), int(acts[k])
            for h in self.hooks:
                c = getattr(h, "choose", _nop)(run, f.obs, row)
                if c is not None:
                    a = int(c)
                    run.overrides[h.name] += 1
                    break
            if not 0 <= a < f.obs.num_actions:
                raise ValueError(f"슬롯 {s}: 행동 {a}가 후보 범위 0..{f.obs.num_actions - 1} 밖이다")
            for h in self.hooks:
                getattr(h, "on_step", _nop)(run, f.obs, row, a)
            run.actions.append(a)
            inflight.add(s)
            self.pool.step(s, a)
        ready.clear()

    def _log_stuck(self, run: RunCtx, o: Any, why: str | None) -> None:
        """정체 현장 기록(evaluator.play의 stuck.jsonl과 같은 필드): reset 요청 원문과 행동 열로 그대로 재현할 수 있다."""
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        req = self.pool.last_request(run.slot)
        line = {"time": round(time.time(), 1), "key": run.key, "reason": why, "act": int(o.act) if o is not None else 0,
                "floor": int(o.floor) if o is not None else 0, "steps": run.steps, "recent": list(run.recent),
                "req": {"op": "reset", **(req or {})}, "actions": run.actions}
        with open(self.log_dir / "stuck.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")


def _nop(*_a, **_k) -> None:
    return None


def _key_str(key: dict) -> str:
    return json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
