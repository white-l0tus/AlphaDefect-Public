"""스텝 훅과 집계기(설계서 4.6절·5.4절).

- 훅은 상태를 갖지 않는다. 런마다의 상태는 `run.state[훅 이름]`에만 둔다(런이 재개의 단위다).
- 내장 훅은 `ability_test` 기록 형식(`cards`·`ancient`·`route`)을 그대로 재현한다. 판정과 합산은 기존 함수
  (`card_offer`, `ancient_offer`, `card_counts`, `RouteTrack` 등)를 호출만 한다.
- 집계기는 `sts2eval.run/1` 기록만 읽는 순수 함수다. 한국어 명칭은 `render`에서만 입힌다.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from sts2env.protocol import DecisionKind
from sts2rl.actor import ancient_offer, cand_name, card_offer, is_macro
from sts2rl.evaluator import RouteTrack, card_counts, merge_cards, merge_route

from .contract import EpisodeKind
from .report import KorNames, Report, md_table, pct

if TYPE_CHECKING:
    from sts2env.protocol import Obs

    from .driver_py import RunCtx, StepOut
    from .policy import Precision

REROLL_PREFIX = "HOLD_ON_"          # 미끄러운 다리: 고를 때마다 제거할 카드가 다시 뽑힌다


@runtime_checkable
class EvalHook(Protocol):
    """`PyDriver`가 등록 순서대로 부르는 동기 훅."""
    name: str
    version: int                                # 올리면 재개가 기존 기록과 섞기를 거부한다
    requires: frozenset[str]                    # 환경 능력: "replay", "branch" 등
    wants: tuple[str, ...]                      # 추가 정책 출력
    precision: "Precision | None"               # 강제 정밀도

    def on_run_start(self, run: "RunCtx") -> None: ...
    def choose(self, run: "RunCtx", obs: "Obs", out: "StepOut") -> int | None: ...
    def on_step(self, run: "RunCtx", obs: "Obs", out: "StepOut", action: int) -> None: ...
    def on_run_end(self, run: "RunCtx", final: "Obs | None", result: dict) -> Any: ...


class Hook:
    """아무것도 하지 않는 기본 구현. `on_run_end`의 반환값이 기록의 `hooks[name]`이 된다."""
    name: str
    version = 1
    requires: frozenset[str] = frozenset()
    wants: tuple[str, ...] = ()
    precision = None

    def on_run_start(self, run): ...
    def choose(self, run, obs, out): return None
    def on_step(self, run, obs, out, action): ...
    def on_run_end(self, run, final, result): return None


class _MacroHook(Hook):
    """런의 전투 밖 결정만 보는 내장 훅(`evaluator.play`의 기록 조건과 같다)."""

    def __init__(self, vocab: Sequence[str] | None = None):
        if vocab is None:
            from sts2rl.catalog import Catalog
            vocab = Catalog().vocab
        self.vocab = vocab

    def initial(self) -> Any:
        return {}

    def on_run_start(self, run):
        run.state[self.name] = self.initial()

    def on_step(self, run, obs, out, action):
        if int(run.kind) == EpisodeKind.RUN and is_macro(obs):
            self.record(run.state[self.name], obs, action)

    def record(self, state: Any, obs, action: int) -> None:
        raise NotImplementedError


class CardPickHook(_MacroHook):
    """카드 보상 화면: `{카드: [1·2·3막 제시, 1·2·3막 선택]}`, `_SCREEN`은 화면 수와 건너뛴 수."""
    name = "card_stats"

    def record(self, state, obs, action):
        if obs.decision == DecisionKind.CARD_REWARD:
            names, picked = card_offer(obs, action, self.vocab)
            state[int(obs.floor), names] = (int(obs.act), picked)     # 같은 보상에 다시 들어오면 마지막 선택만

    def on_run_end(self, run, final, result):
        return card_counts(run.state[self.name])


class AncientHook(_MacroHook):
    """고대 존재의 유물 제시(니오우와 2·3막). 선택지 키가 `<unk>`여도 선택지에 달린 유물 ID로 센다. 형식은 `card_stats`와 같다."""
    name = "ancient_stats"

    def record(self, state, obs, action):
        if (offer := ancient_offer(obs, action, self.vocab)) is not None:
            state[int(obs.floor), offer[0]] = (int(obs.act), offer[1])

    def on_run_end(self, run, final, result):
        return card_counts(run.state[self.name])


class EventChoiceHook(_MacroHook):
    """이벤트 선택 경로: 방문마다 `{act, floor, event, path}`. 카드 선택 같은 하위 화면은 세지 않는다."""
    name = "event_stats"

    def record(self, state, obs, action):
        if obs.decision != DecisionKind.EVENT:
            return
        key = cand_name(obs, action, self.vocab)
        if not key.startswith("EVENTOPT:") or ".pages." not in key:
            return
        event = key.removeprefix("EVENTOPT:").split(".pages.")[0]
        state.setdefault((int(obs.act), int(obs.floor), event), []).append(key)

    def on_run_end(self, run, final, result):
        return [{"act": a, "floor": f, "event": e, "path": p} for (a, f, e), p in run.state[self.name].items()]


class RouteHook(_MacroHook):
    """막별 경로: Boss까지 간 막마다 `[막, 정예, 휴식, 불 있는 정예, 최대 정예, 최대 휴식, 최대 불 있는 정예, 같은 정예 수의 최대 휴식]`."""
    name = "route"

    def initial(self):
        return RouteTrack()

    def record(self, state, obs, action):
        if obs.decision == DecisionKind.MAP:
            state.step(obs, action, self.vocab)

    def on_run_end(self, run, final, result):
        return run.state[self.name].result()


# ---------------------------------------------------------------- 집계기 ----

class Aggregator:
    name: str                   # 읽는 훅의 이름
    precision = None

    def reduce(self, records: Iterable[dict]) -> dict:
        raise NotImplementedError

    def render(self, summary: dict, names: KorNames) -> Report:
        raise NotImplementedError

    def pick(self, records: Iterable[dict]) -> list[tuple[dict, Any]]:
        """(런 결과, 훅 산출) 목록. 자식 런과 전투 과제는 뺀다. arm이 섞였거나 훅 산출이 없으면 예외."""
        out, arms = [], set()
        for r in records:
            key = r["key"]
            if key.get("parent") is not None or key.get("kind") == "combat":
                continue
            arms.add(key.get("arm"))
            if self.name not in r["hooks"]:
                raise KeyError(f"시드 {key.get('seed')}의 기록에 훅 {self.name!r} 산출이 없다")
            out.append((r["result"], r["hooks"][self.name]))
        if len(arms) > 1:
            raise ValueError(f"arm이 섞였다: {sorted(map(str, arms))}. arm별로 나눠 집계한다")
        return out


def _head(title: str, summary: dict) -> str:
    return f"# {title}\n\n- 런 {summary['runs']:,}판, 승리 {summary['wins']:,}판({pct(summary['wins'], summary['runs'])})\n\n"


def _totals(runs: list[tuple[dict, Any]]) -> dict:
    return {"runs": len(runs), "wins": sum(bool(res["win"]) for res, _ in runs)}


class CardStats(Aggregator):
    name, title, prefix, noun = "card_stats", "카드 선택 통계", "CARD", "카드"
    note = ""

    def reduce(self, records):
        runs = self.pick(records)
        return {**_totals(runs), "counts": merge_cards(v for _, v in runs)}

    def render(self, summary, names):
        items = [(k, v) for k, v in summary["counts"].items() if k != "_SCREEN"]
        items.sort(key=lambda kv: (-sum(kv[1][3:]), -sum(kv[1][:3]), kv[0]))
        rows, raw = [], []
        for ident, v in items:
            key = f"{self.prefix}.{ident}"
            rows.append([names.md(key), sum(v[:3]), sum(v[3:]), pct(sum(v[3:]), sum(v[:3])), *(pct(v[3 + a], v[a]) for a in range(3))])
            raw.append([ident, names.name(key), *v])
        text = _head(self.title, summary)
        if screen := summary["counts"].get("_SCREEN"):
            text += f"- 선택 화면 {sum(screen[:3]):,}회, 아무것도 고르지 않음 {pct(sum(screen[3:]), sum(screen[:3]))}\n\n"
        text += self.note
        text += md_table([self.noun, "제시", "선택", "선택률", "1막", "2막", "3막"], rows, "lrrrrrr")
        head = ["id", "name_ko", "offer_act1", "offer_act2", "offer_act3", "pick_act1", "pick_act2", "pick_act3"]
        return Report(self.name, text, {self.name: (head, raw)})


class AncientStats(CardStats):
    name, title, prefix, noun = "ancient_stats", "고대 존재 유물 선택 통계", "RELIC", "유물"
    note = "- 유물이 둘 이상 달린 일반 이벤트 화면도 함께 센다(`ability_test`의 `ancient`와 같은 판정)\n\n"


def reroll_split(path: Sequence[str]) -> tuple[int, tuple[str, ...]]:
    """선택 경로 → (리롤 횟수, 리롤을 뺀 선택들)."""
    rest = tuple(k for k in path if not k.rsplit(".", 1)[-1].startswith(REROLL_PREFIX))
    return len(path) - len(rest), rest


class EventStats(Aggregator):
    """같은 이벤트라도 리롤 횟수와 선택 경로가 다르면 다른 선택지로 센다."""
    name = "event_stats"

    def reduce(self, records):
        runs = self.pick(records)
        rows: dict[tuple, list[int]] = {}
        for res, visits in runs:
            for v in visits:
                rerolls, rest = reroll_split(v["path"])
                c = rows.setdefault((v["event"], rerolls, rest), [0] * 5)      # [방문, 승리, 1·2·3막 방문]
                c[0] += 1
                c[1] += bool(res["win"])
                c[2 + min(max(v["act"], 0), 2)] += 1
        return {**_totals(runs), "rows": [{"event": e, "rerolls": k, "path": list(p), "n": c[0], "wins": c[1], "by_act": c[2:]}
                                          for (e, k, p), c in sorted(rows.items())]}

    def render(self, summary, names):
        visits: dict[str, int] = {}
        for r in summary["rows"]:
            visits[r["event"]] = visits.get(r["event"], 0) + r["n"]
        rerolled = {r["event"] for r in summary["rows"] if r["rerolls"]}
        text, raw = _head("이벤트 선택 통계", summary), []
        for ancient, section in ((False, "이벤트"), (True, "고대 존재")):
            events = sorted((e for e in visits if names.is_ancient(e) == ancient), key=lambda e: (-visits[e], e))
            if not events:
                continue
            text += f"## {section}\n\n"
            if ancient:
                text += "- 선택지 키가 없는 2·3막 고대 존재의 유물 선택은 `ancient_stats`에 있다\n\n"
            for e in events:
                title = names.name(f"EVENT.{e}")
                text += f"### {title}\n\n- ID `{e}`, 방문 {visits[e]:,}회\n\n"
                rows = []
                for r in sorted((r for r in summary["rows"] if r["event"] == e), key=lambda r: (r["rerolls"], -r["n"], r["path"])):
                    label = " → ".join(names.option(k) for k in r["path"]) or "선택 없이 종료"
                    if e in rerolled:
                        label = f"리롤 {r['rerolls']}회 → {label}"
                    ids = " > ".join(k.rsplit(".", 1)[-1] for k in r["path"])
                    rows.append([label, f"`{ids}`" if ids else "–", r["n"], pct(r["n"], visits[e]), pct(r["wins"], r["n"])])
                    raw.append([e, title, r["rerolls"], ids, label, r["n"], r["wins"], *r["by_act"]])
                text += md_table(["선택", "ID", "횟수", "비율", "승률"], rows, "llrrr") + "\n"
        head = ["event", "name_ko", "rerolls", "path", "path_ko", "n", "wins", "act1", "act2", "act3"]
        return Report(self.name, text.rstrip("\n") + "\n", {self.name: (head, raw)})


class RouteStats(Aggregator):
    name = "route"
    COLS = ("정예", "휴식", "불 있는 정예", "최대 정예", "최대 휴식", "최대 불 있는 정예", "같은 정예 수의 최대 휴식")

    def reduce(self, records):
        runs = self.pick(records)
        return {**_totals(runs), "acts": merge_route(v for _, v in runs)}

    def render(self, summary, names):
        rows, raw = [], []
        for act, (n, *sums) in sorted(summary["acts"].items()):
            rows.append([f"{int(act) + 1}막", n, *(f"{x / n:.2f}" for x in sums)])
            raw.append([int(act) + 1, n, *sums])
        text = _head("경로 통계", summary) + "- Boss까지 간 막만 세며 값은 막당 평균이다\n\n"
        text += md_table(["막", "표본", *self.COLS], rows, "l" + "r" * 8)
        head = ["act", "n", "elites", "rests", "elites_with_rest", "max_elites", "max_rests", "max_elites_with_rest", "max_rests_same_elites"]
        return Report(self.name, text, {self.name: (head, raw)})


# 명세의 내장 이름(설계서 4.11절). 등록 프레임워크는 두지 않는다
HOOKS = {h.name: h for h in (CardPickHook, EventChoiceHook, AncientHook, RouteHook)}
AGGREGATORS = {a.name: a for a in (CardStats, EventStats, AncientStats, RouteStats)}
