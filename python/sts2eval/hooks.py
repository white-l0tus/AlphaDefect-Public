"""스텝 훅과 집계기(설계서 4.6절·5.4절).

- 훅은 상태를 갖지 않는다. 런마다의 상태는 `run.state[훅 이름]`에만 둔다(런이 재개의 단위다).
- 내장 훅은 `ability_test` 기록 형식(`cards`·`ancient`·`route`)을 그대로 재현한다. 판정과 합산은 기존 함수
  (`card_offer`, `ancient_offer`, `card_counts`, `RouteTrack` 등)를 호출만 한다.
- 집계기는 `sts2eval.run/1` 기록만 읽는 순수 함수다. 한국어 명칭은 `render`에서만 입힌다.
- `TraceProbeHook`은 `.s2t` 쓰기(트레이스 설계서 5.2·5.4절)를 켰을 때만 붙는다. 기록(`hooks`)에는 아무것도 더하지 않는다.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone
from sts2rl.actor import ancient_offer, cand_name, card_offer, is_macro
from sts2rl.evaluator import RouteTrack, card_counts, merge_cards, merge_route, run_pos
from sts2trace import ext as trace_ext, schema as trace_schema
from sts2trace.bank import MAP_ACT_NS

from .contract import EpisodeKind
from .report import KorNames, Report, md_table, pct
from .sink import key_id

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


# ---------------------------------------------------------------- 트레이스 프로브 ----

# 이벤트에서 시작한 전투는 조우 ID로 가른다(확정 단계의 `rs.event_combat`와 같은 집합)
EVENT_FIGHT = re.compile(r"_EVENT_(V\d+_)?ENCOUNTER$")
# "Ancient"은 일부러 뺀다: 확정 단계는 고대 존재 노드로 옮긴 직후의 방 표지를 읽지 못해 UNKNOWN으로 적는다(T-9: 그쪽이 기준)
MAP_ROOMS = {"Monster": trace_schema.MapRoom.Monster, "Elite": trace_schema.MapRoom.Elite, "RestSite": trace_schema.MapRoom.Rest,
             "Shop": trace_schema.MapRoom.Shop, "Treasure": trace_schema.MapRoom.Treasure,
             "Unknown": trace_schema.MapRoom.Question, "Boss": trace_schema.MapRoom.Boss}
_ITEM = re.compile(r"^(CARD|RELIC|POTION)\.[A-Z0-9_]+$")
_SHELF = (TokenKind.CARD, TokenKind.RELIC, TokenKind.POTION)


def _held(o, kind: int, zone: int) -> list[int]:
    ti = o.tok_ints
    return [i for i in range(len(ti)) if ti[i, 0] == kind and ti[i, 2] == zone]


def _global(o, feat: int) -> int:
    ti = o.tok_ints
    return int(o.tok_feats[0, feat]) if len(ti) and ti[0, 0] == TokenKind.GLOBAL else 0


class TraceProbe:
    """런 하나를 프레임으로 따라가며 코어 요약·`ooc.choices/1`·`deck.final/1`을 모은다.

    정의는 확정 단계(`sts2-replay finalize`)를 따른다(T-9). 프레임으로 알 수 없는 것(`map_fork_ok`, `loop_cuts`,
    상태 해시, 무진전 판패 구분)은 비워 두거나 사망으로 적고 확정 단계가 고친다.
    하나는 알면서 다르다: `enc_hp0`은 기존 `extra.combat.hp`(첫 결정에 보이는 체력, 가져오기와 같은 값)다. 확정 단계는
    전투 시작 회복(피가 담긴 병 등)을 반영하기 전 체력을 적는데, 프레임에서는 방 입장 회복과 가를 수 없다.
    `offset`은 접두(`replay`·`first`)를 둔 자식 런의 첫 프레임 위치다. 요약은 본 구간만 담는다."""

    def __init__(self, vocab: Sequence[str], offset: int = 0):
        self.vocab, self.offset, self.k = vocab, offset, offset
        self.start: tuple[int, int] | None = None
        self.hp_alive = 0                      # 마지막으로 끝나지 않은 프레임의 체력(승리 화면은 0을 보낸다)
        self.enc: list[dict] = []
        self.fighting = False
        self.map: list[dict] = []
        self.map_pending: int | None = None
        self.marker = trace_schema.MapRoom.UNKNOWN
        self.last: Any = None
        self.card_offers: dict = {}
        self.relic_offers: dict = {}
        self.events: dict = {}
        self.rests: list[dict] = []
        self.shops: dict = {}
        self.picking: tuple[int, list] | None = None      # (층, 카드 선택을 받아 적을 목록): 대장간·카드 제거

    def _name(self, vid: int) -> str:
        return self.vocab[vid] if 0 < vid < len(self.vocab) else "-"

    # ------------------------------------------------------------ 요약 ----

    def observe(self, o) -> None:
        if o is self.last:
            return
        self.last = o
        if self.start is None:
            self.start = (int(o.hp), int(o.max_hp))
        live = bool(o.in_combat) and not o.done
        if live and not self.fighting:
            self._open_fight(o)
        elif not live and self.fighting:
            self._close_fight(o)
        self.fighting = live
        if live:
            e = self.enc[-1]
            e["steps"] += 1
            e["turns"] = max(e["turns"], _global(o, 9))
        if not o.done:
            self.hp_alive = int(o.hp)
        if o.decision == DecisionKind.MAP and not o.done:
            self.map.append({"step": self.k, "floor": int(o.floor), "room": int(trace_schema.MapRoom.UNKNOWN),
                             "hp": int(o.hp), "act": int(o.act)})
            self.map_pending = len(self.map) - 1
        else:
            self.map_pending = None

    def _open_fight(self, o) -> None:
        info = (o.extra or {}).get("combat") or {}
        enc = str(info.get("encounter") or "")
        room = (trace_schema.Room.Event if EVENT_FIGHT.search(enc) else
                trace_schema.Room.__members__.get(str(info.get("room")), trace_schema.Room.UNKNOWN))
        self.enc.append({
            "step0": self.k, "steps": 0, "turns": 0, "floor": int(o.floor), "act": int(o.act), "room": int(room),
            "id": trace_ext.canon("ENCOUNTER", enc), "outcome": int(trace_schema.Outcome.INCOMPLETE),
            "hp0": int(info.get("hp", o.hp)), "hp1": int(o.hp), "max_hp": int(info.get("max_hp", o.max_hp)),
            "pots0": int(info.get("potions", len(_held(o, TokenKind.POTION, Zone.ALLY)))), "pots_used": 0,
            "deck": int(info.get("deck", 0)), "relics": int(info.get("relics", 0)), "upgrades": int(info.get("upgrades", 0))})

    def _close_fight(self, o) -> None:
        e = self.enc[-1]
        lost = bool(o.done) and not o.victory
        e["hp1"] = max(0, int(o.hp)) if lost else int(o.hp)
        e["outcome"] = int(trace_schema.Outcome.DEATH if lost else trace_schema.Outcome.WIN)

    def act(self, o, action: int) -> None:
        """프레임 `o`에서 후보 `action`을 고르기 직전."""
        self.observe(o)
        kind = int(o.cand_ints[action][0])
        if self.fighting and kind == ActionKind.USE_POTION:
            self.enc[-1]["pots_used"] += 1
        if self.map_pending is not None:
            if kind == ActionKind.MAP_MOVE:
                name = cand_name(o, action, self.vocab).removeprefix("MAPNODE:")
                self.marker = MAP_ROOMS.get(name, trace_schema.MapRoom.UNKNOWN)
            self.map[self.map_pending]["room"] = int(self.marker)
        self._ooc(o, action, kind)
        self.k += 1

    # ------------------------------------------------------------ 비전투 선택 ----

    def _ooc(self, o, action: int, kind: int) -> None:
        if o.decision == DecisionKind.CARD_SELECT:
            if self.picking and self.picking[0] == int(o.floor) and kind == ActionKind.SELECT_CARD and not o.in_combat:
                name = cand_name(o, action, self.vocab)
                if name.startswith("CARD."):
                    self.picking[1].append(name)
            return
        self.picking = None
        if not is_macro(o):
            return
        act, floor = int(o.act), int(o.floor)
        if o.decision == DecisionKind.CARD_REWARD:
            names, picked = card_offer(o, action, self.vocab)
            if names:                                    # 같은 보상에 다시 들어오면 마지막 선택만
                self.card_offers[floor, names] = {
                    "act": act, "floor": floor, "offered": [trace_ext.canon("CARD", n) for n in names],
                    "picked": None if picked is None else trace_ext.canon("CARD", picked)}
        elif o.decision == DecisionKind.EVENT:
            if (offer := ancient_offer(o, action, self.vocab)) is not None:
                self._relic_offer(act, floor, offer[0], offer[1], "ancient")
            key = cand_name(o, action, self.vocab)
            if key.startswith("EVENTOPT:") and ".pages." in key:
                event = key.removeprefix("EVENTOPT:").split(".pages.")[0]
                self.events.setdefault((act, floor, event), []).append(key)
        elif o.decision == DecisionKind.TREASURE:
            picks = {j: cand_name(o, j, self.vocab).removeprefix("RELIC.")
                     for j in range(o.num_actions) if int(o.cand_ints[j][0]) == ActionKind.PICK_RELIC}
            if picks:
                self._relic_offer(act, floor, tuple(picks.values()), picks.get(action), "treasure")
        elif o.decision == DecisionKind.REST_SITE:
            if kind == ActionKind.REST_OPTION:
                row = {"act": act, "floor": floor, "choice": cand_name(o, action, self.vocab).removeprefix("REST:"), "cards": []}
                self.rests.append(row)
                self.picking = (floor, row["cards"])
        elif o.decision == DecisionKind.SHOP:
            self._shop(o, action, kind, act, floor)

    def _relic_offer(self, act: int, floor: int, offered: tuple, picked: str | None, source: str) -> None:
        self.relic_offers[floor, offered] = {
            "act": act, "floor": floor, "offered": [trace_ext.canon("RELIC", n) for n in offered],
            "picked": None if picked is None else trace_ext.canon("RELIC", picked), "source": source}

    def _shop(self, o, action: int, kind: int, act: int, floor: int) -> None:
        row = self.shops.setdefault((act, floor), {"act": act, "floor": floor, "offered": [], "bought": [], "removed": []})
        shelf = [self._name(int(o.tok_ints[i, 1])) for k in _SHELF for i in _held(o, k, Zone.OFFER)]
        shelf += [cand_name(o, j, self.vocab) for j in range(o.num_actions) if int(o.cand_ints[j][0]) == ActionKind.BUY]
        row["offered"] += [n for n in dict.fromkeys(shelf) if _ITEM.match(n) and n not in row["offered"]]
        if kind == ActionKind.BUY:
            name = cand_name(o, action, self.vocab)
            if _ITEM.match(name):
                row["bought"].append(name)
            else:                                        # 카드 제거 서비스: 이어지는 카드 선택이 지운 카드다
                self.picking = (floor, row["removed"])

    def choices(self) -> dict:
        rows = {"card_offers": list(self.card_offers.values()), "relic_offers": list(self.relic_offers.values()),
                "events": [{"act": a, "floor": f, "event": trace_ext.canon("EVENT", e), "path": p}
                           for (a, f, e), p in self.events.items()],
                "rests": [{k: v for k, v in r.items() if k != "cards" or v} for r in self.rests],
                "shops": list(self.shops.values())}
        out = {}
        for section, items in rows.items():              # 어휘에 없는 ID가 든 행은 버린다(반쪽 행은 통계를 흔든다)
            good = []
            for row in items:
                try:
                    trace_ext.check_ooc_choices({section: [row]})
                except ValueError:
                    continue
                good.append(row)
            if good:
                out[section] = good
        return out

    # ------------------------------------------------------------ 끝 ----

    def _deck(self, o) -> dict | None:
        cards = [[self._name(int(o.tok_ints[i, 1])), int(o.tok_feats[i, 3])] for i in _held(o, TokenKind.CARD, Zone.DECK)]
        deck = {"cards": cards, "relics": [self._name(int(o.tok_ints[i, 1])) for i in _held(o, TokenKind.RELIC, Zone.ALLY)]}
        if not cards:
            return None
        try:
            trace_ext.check_deck_final(deck)
        except ValueError:
            return None
        return deck

    def finish(self, final, *, win: bool, stuck: bool) -> dict:
        """`{"core": RunCore 필드, "ext": 확장}`. 정체·한도·엔진 오류의 결과와 원인은 부르는 쪽이 채운다."""
        if final is None:
            return {"core": {}, "ext": {}}
        self.observe(final)                              # 이미 행동을 고른 프레임(엔진 오류)이면 아무것도 하지 않는다
        won = win and not stuck
        core: dict = {"act": int(final.act), "floor": int(final.floor), "hp_end": max(0, self.hp_alive if won else int(final.hp)),
                      "max_hp_end": int(final.max_hp), "gold_end": max(0, int(final.gold))}
        ext: dict = {}
        if not self.offset:
            core["hp_start"], core["max_hp_start"] = self.start
        if not final.in_combat and (deck := self._deck(final)) is not None:
            core.update(deck_end=len(deck["cards"]), relics_end=len(deck["relics"]),
                        potions_end=len(_held(final, TokenKind.POTION, Zone.ALLY)), potion_slots=_global(final, 11))
            ext[trace_ext.DECK_FINAL] = deck
        for name in ("step0", "steps", "turns", "floor", "act", "room", "id", "outcome", "hp0", "hp1", "max_hp", "pots0",
                     "pots_used", "deck", "relics", "upgrades"):
            core[f"enc_{name}"] = [e[name] for e in self.enc]
        for name in ("step", "floor", "room", "hp"):
            core[f"map_{name}"] = [m[name] for m in self.map]
        if self.map:
            ext[MAP_ACT_NS] = [m["act"] for m in self.map]
        if choices := self.choices():
            ext[trace_ext.OOC_CHOICES] = choices
        if not self.offset:
            combats = [{"floor": e["floor"], "act": e["act"], "room": trace_schema.Room(e["room"]).name} for e in self.enc]
            _, pos, core["boss_ord"] = run_pos({"act": core["act"], "floor": core["floor"], "combats": combats})
            core["floor_in_act"] = max(0, pos)
        if won:
            core.update(result=int(trace_schema.Result.WIN), cause=int(trace_schema.Cause.VICTORY), death_enc=0)
        elif final.done and not stuck:
            died = bool(self.enc) and self.enc[-1]["outcome"] == trace_schema.Outcome.DEATH
            core.update(result=int(trace_schema.Result.LOSS),
                        cause=int(trace_schema.Cause.DEATH_COMBAT if died else trace_schema.Cause.DEATH_OTHER),
                        death_enc=len(self.enc) if died else -1)
        return {"core": core, "ext": ext}


class TraceProbeHook(Hook):
    """`TraceSink`의 짝. 런마다 `TraceProbe`를 돌리고 결과를 쌓아 두면 싱크가 같은 키의 기록을 쓸 때 가져간다.
    `on_run_end`가 None을 돌려주므로 `sts2eval.run/1` 기록은 꺼졌을 때와 같다. 행동 열은 전투 과제에서도 넘긴다."""
    name = "trace_probe"

    def __init__(self, vocab: Sequence[str] | None = None):
        if vocab is None:
            from sts2rl.catalog import Catalog
            vocab = Catalog().vocab
        self.vocab = vocab
        self.pending: dict[str, dict] = {}

    def on_run_start(self, run):
        if int(run.kind) == EpisodeKind.RUN:
            spec = run.spec
            run.state[self.name] = TraceProbe(self.vocab, offset=len(spec.replay) + (spec.first is not None))

    def on_step(self, run, obs, out, action):
        if (probe := run.state.get(self.name)) is not None:
            probe.act(obs, action)

    def on_run_end(self, run, final, result):
        probe = run.state.get(self.name)
        data = probe.finish(final, win=result["win"], stuck=result["stuck"]) if probe else {"core": {}, "ext": {}}
        data.update(actions=list(run.actions), replay=list(run.spec.replay), branch=run.spec.branch, first=run.spec.first)
        self.pending[key_id(run.key)] = data
        return None

    def take(self, key: dict) -> dict | None:
        return self.pending.pop(key_id(key), None)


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
