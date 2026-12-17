"""평가 계약(설계서 §4.2): 체크포인트에서 유도하는 평가 조건의 단일 진실 원천.

`EvalContract.from_checkpoint(blob)`이 체크포인트의 `config`·`obs_format`·`vocab_n`만 읽어 reset 옵션, 조립 옵션
(`dedup`·`attend`·`xmem`·`domain_calc`·`tactical_calc`·`tc_zero`), 가치 헤드, 한도를 정한다. 사람이 손으로 적는 값이 아니다.

- 재정의는 `with_override(reason=..., **필드)`로만 한다. 사유 없는 변경 경로는 없다. `dataclasses.replace`로 필드를 바꾸면
  `__post_init__`이 체크포인트에서 유도한 원본(`_base`)과 대조해 예외를 낸다. 직접 생성도 막는다.
- reset 요청 딕셔너리는 `reset_request(spec, caps)`만 만든다(I-3). 호출자는 `ResetSpec`의 필드만 채운다.
  `route_summary`·`loop_cut`·`stall_turns`·`obs_format`·`auto_gold`·`privileged`는 `ResetSpec`에 없다(S4·S5·S10 차단).
  계약이 요구하는데 백엔드 능력(`caps`)에 없으면 실행 전에 `CapabilityError`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from enum import IntEnum

from sts2env.protocol import TAC_VER_TURN, check_tac_cap, format_for

VOCAB_N_LEGACY = 1873       # train.py·ability_test.py와 같은 규칙: vocab_n을 기록하기 전 체크포인트의 어휘 크기
GAME_MODES = ("standard", "dread")


class ContractError(ValueError):
    """계약을 유도할 수 없거나, 사유 없이 바꾸려 했거나, 계약과 맞지 않는 사용."""


class CapabilityError(ContractError):
    """계약이 요구하는 reset 기능을 백엔드가 지원하지 않는다."""


class EpisodeKind(IntEnum):
    COMBAT = 0          # actor.MODE_COMBAT
    RUN = 1             # actor.MODE_RUN


class Cap:
    """백엔드 reset 능력 이름(설계서 §4.4 능력표). 환경 풀이 `caps`로 넘긴다."""
    RUN = "run"
    COMBAT = "combat"
    ANY_CHARACTER = "any_character"         # 없으면 "character:<이름>"이 있어야 한다
    OBS_FORMAT = "obs_format"               # 캐릭터 기본 형식과 다른 관측 형식 지정
    ROUTE_SUMMARY = "route_summary"
    LOOP_CUT = "loop_cut"
    STALL_TURNS = "stall_turns"
    SNAPSHOTS = "snapshots"
    AUTO_GOLD_OFF = "auto_gold_off"
    REPLAY = "replay"
    BRANCH = "branch"
    FIRST = "first"
    DREAD = "dread"                         # game_mode="dread"
    TACTICAL_CALC = "tactical_calc"         # reset의 tactical_calc=true: Rust 전술 확장 블록(설계서 3.3절). Rust 백엔드만 광고한다(CAPS_CSHARP에 없음)

    @staticmethod
    def character(name: str) -> str:
        return f"character:{name}"


CAPS_CSHARP = frozenset({Cap.RUN, Cap.COMBAT, Cap.ANY_CHARACTER, Cap.OBS_FORMAT, Cap.ROUTE_SUMMARY, Cap.LOOP_CUT, Cap.STALL_TURNS,
                         Cap.SNAPSHOTS, Cap.AUTO_GOLD_OFF, Cap.REPLAY, Cap.BRANCH, Cap.FIRST, Cap.DREAD})
# DREAD: fool-envd가 reset의 game_mode="dread"를 받는다(feat/dread-py의 Rust 수집기와 같다). 능력표는 계약·명세 지문에 들어가지 않는다
CAPS_RUST_ENVD = frozenset({Cap.RUN, Cap.COMBAT, Cap.character("FOOL"), Cap.ROUTE_SUMMARY, Cap.LOOP_CUT, Cap.STALL_TURNS, Cap.SNAPSHOTS,
                            Cap.DREAD, Cap.TACTICAL_CALC})


@dataclass(frozen=True)
class Limits:
    """런 한도(I-5). 계약이 체크포인트 config에서 유도하거나(`EvalContract.limits`) 명세가 명시한다. 기본값이 없고 None은 한도 없음.
    `evaluator.play`의 `caps`·`time_cap`과 같은 의미이며 `PyDriver`가 그대로 집행한다."""
    run_steps: int | None           # config.max_steps_run        (caps["run"])
    combat_steps: int | None        # config.max_steps_combat     (caps["combat"])
    fight_steps: int | None         # config.max_steps_fight      (caps["fight"]: 런 안 단일 전투, None이면 한도 없음)
    time_s: float | None            # config.eval_time_cap(초)    (play의 time_cap)
    kill_grace_s: float = 60.0      # evaluator.play의 고정값: time_s + 이 값이 지나도 무응답이면 엔진 종료

    @classmethod
    def ability_test_compat(cls) -> "Limits":
        """과거 `tools/ability_test.py` 결과와 맞출 때의 한도(caps {"run": 6000}, 600초). 계약에는 `with_override(reason=..., limits=...)`로만 쓴다."""
        return cls(run_steps=6000, combat_steps=None, fight_steps=None, time_s=600.0)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ResetSpec:
    """reset 한 번의 과제 내용. 평가 조건(경로 요약·절단·형식·금화·특권)은 여기 없고 계약이 채운다."""
    kind: EpisodeKind
    seed: str | None = None
    ascension: int = 10
    combat_spec: dict | None = field(default=None, hash=False)     # kind == COMBAT일 때
    replay: tuple[int, ...] = ()        # 능력 "replay"
    branch: int | None = None           # 능력 "branch": 보이지 않는 미래 재추첨
    first: int | None = None            # 능력 "first"
    snapshots: bool | None = None       # None: 런은 True(evaluator와 같음), 전투는 보내지 않음(C#이 전투에서 무시)
    tag: object = field(default=None, hash=False)                  # 기록에 그대로 실린다
    game_mode: str = "standard"         # 능력 "dread": 승천처럼 과제의 내용이다(체크포인트에서 유도하지 않는다)

    def __post_init__(self):
        if not isinstance(self.kind, EpisodeKind):
            raise TypeError(f"ResetSpec.kind는 EpisodeKind여야 한다(받은 값 {self.kind!r}). 정수 리터럴은 받지 않는다")
        if self.kind == EpisodeKind.RUN and (not isinstance(self.seed, str) or not self.seed or self.combat_spec is not None):
            raise ContractError("RUN 과제에는 seed(문자열)가 필요하고 combat_spec은 없어야 한다")
        if self.kind == EpisodeKind.COMBAT and (not isinstance(self.combat_spec, dict) or self.seed is not None):
            raise ContractError("COMBAT 과제에는 combat_spec(딕셔너리)이 필요하고 seed는 없어야 한다")
        if self.game_mode not in GAME_MODES:
            raise ContractError(f"game_mode는 {GAME_MODES} 중 하나")
        if self.game_mode == "dread" and self.ascension != 10:
            raise ContractError("공포 모드는 승천 10만 있다(엔진이 10으로 고정한다)")


_FIELDS = ("character", "game_version", "obs_format", "route_summary", "loop_cut", "stall_turns", "auto_gold",
           "dedup", "attend", "xmem", "value_head", "heads", "vocab_n", "limits", "domain_calc", "tactical_calc", "tactical_calc_cap", "tc_zero")
# 켜졌을 때만 as_dict·지문에 싣는 필드(꺼진 값 = 그 필드가 생기기 전 계약): 기존 체크포인트의 계약 지문이 그대로다
# tactical_calc: 망 구조(ModelConfig.tactical_calc, 0 꺼짐, 1·2·3 스키마 판)에서 유도. tactical_calc_cap: v3 턴 탐색의 노드 상한(v3 가 아니면 0). tc_zero: 입력 절제 블록 이름 튜플(tactical_calc.BLOCKS; 평가 전용 재정의)
_OPT_IN = {"domain_calc": False, "tactical_calc": 0, "tactical_calc_cap": 0, "tc_zero": ()}


def _cfg_get(cfg: dict, key: str):
    """체크포인트 config의 값. 키가 없으면 TrainConfig 기본값(그 필드가 생기기 전 체크포인트의 실제 동작)."""
    if key in cfg:
        return cfg[key]
    from sts2rl.config import TrainConfig
    f = TrainConfig.__dataclass_fields__[key]
    return f.default_factory() if f.default is dataclasses.MISSING else f.default


def _jsonable(v):
    if isinstance(v, (frozenset, set)):
        return sorted(_jsonable(x) for x in v)
    if dataclasses.is_dataclass(v):
        return {k: _jsonable(x) for k, x in dataclasses.asdict(v).items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


@dataclass(frozen=True)
class EvalContract:
    character: str
    game_version: str | None        # catalog_version(없으면 None: 기록용, 행동에 영향 없음)
    obs_format: int
    route_summary: bool
    loop_cut: bool
    stall_turns: int                # 0이면 무진전 판패 꺼짐
    auto_gold: bool
    dedup: str                      # "off" / "all" / "ooc" / "combat"
    attend: bool
    xmem: bool
    value_head: str                 # "v_pub" / "v"
    heads: frozenset                # 선택 출력: "v", "v_pub", "v_pub_hl", "surv", "aux"
    vocab_n: int
    limits: Limits
    domain_calc: bool = False       # Proposal 3 도메인 계산기(조립에서 glob_dc·cand_dc). 망 구조(ModelConfig.domain_calc)에서 유도
    tactical_calc: int = 0          # Rust 전술 계산기(Rust가 내는 확장 블록 glob_tc·cand_tc). 망 구조(ModelConfig.tactical_calc)에서 유도. 켜면 Cap.TACTICAL_CALC 필요
    tactical_calc_cap: int = 0      # 스키마 v3 턴 탐색의 노드 상한(TrainConfig.tactical_calc_cap). v3 가 아니면 0
    tc_zero: tuple = ()             # 전술 블록 입력 절제(설계서 6.4절): 0으로 가릴 블록 이름들. 체크포인트에서 유도하지 않고 with_override 로만 바꾼다
    overrides: tuple = ()           # ((필드, 값, 사유), ...)
    _base: tuple = field(default=(), repr=False, compare=False)     # from_checkpoint가 유도한 원본 ((필드, 값), ...)

    def __post_init__(self):
        if not self._base:
            raise ContractError("EvalContract는 EvalContract.from_checkpoint(blob)으로만 만든다")
        base = dict(self._base)
        reasons = {}
        for k, _, why in self.overrides:
            if not isinstance(why, str) or not why.strip():
                raise ContractError(f"계약 재정의({k})에 사유가 없다")
            reasons[k] = why
        for k in _FIELDS:
            if getattr(self, k) != base[k] and k not in reasons:
                raise ContractError(f"계약 필드 {k}를 사유 없이 바꿨다({base[k]!r} → {getattr(self, k)!r}). "
                                    "contract.with_override(reason=..., ...)을 쓴다")

    @classmethod
    def from_checkpoint(cls, blob: dict) -> "EvalContract":
        from sts2rl.features import dedup_from_config
        from sts2rl.model import ModelConfig
        cfg = blob.get("config")
        if not isinstance(cfg, dict) or not isinstance(cfg.get("model"), dict):
            raise ContractError("체크포인트에 config.model이 없어 평가 계약을 유도할 수 없다")
        if "obs_format" not in blob:
            raise ContractError("체크포인트에 obs_format이 없다(이 체크포인트의 관측 형식을 알 수 없다)")
        mc = ModelConfig(**cfg["model"])
        character = _cfg_get(cfg, "character")
        if blob.get("character") is not None and blob["character"] != character:
            raise ContractError(f"체크포인트의 character {blob['character']!r}와 config.character {character!r}가 다르다")
        eval_st = _cfg_get(cfg, "eval_stall_turns")
        st = eval_st if eval_st is not None else _cfg_get(cfg, "stall_turns")      # TrainConfig.cut_flags(evaluating=True)와 같은 규칙
        start, span = _cfg_get(cfg, "manual_gold_start"), _cfg_get(cfg, "manual_gold_span")
        if start is not None and blob.get("version") is None:
            raise ContractError("manual_gold_start가 있는데 체크포인트 version이 없어 auto_gold를 정할 수 없다")
        manual_gold = start is not None and blob["version"] >= start + span      # evaluator.py의 평가 규칙
        heads = {"v"} if not mc.public_value_head else {"v", "v_pub"}
        heads |= {"v_pub_hl"} if mc.public_value_head and mc.public_value_hl and mc.value_hl else set()
        heads |= {"surv"} if mc.survival_head else set()
        heads |= {"aux"} if mc.combat_aux else set()
        heads |= {"aux_v5"} if mc.combat_aux_v5 else set()
        heads |= {"cand_room"} if mc.cand_room_head else set()
        heads |= {"hp_dist"} if mc.combat_hp_dist else set()
        steps_fight = _cfg_get(cfg, "max_steps_fight")
        vals = dict(character=str(character), game_version=blob.get("catalog_version"), obs_format=int(blob["obs_format"]),
                    route_summary=bool(_cfg_get(cfg, "route_summary")), loop_cut=bool(_cfg_get(cfg, "loop_cut")),
                    stall_turns=int(st) if st and st > 0 else 0, auto_gold=not manual_gold, dedup=dedup_from_config(cfg),
                    attend=bool(mc.macro_attend), xmem=bool(mc.xmem_attn), value_head="v_pub" if mc.public_value_head else "v",
                    heads=frozenset(heads), vocab_n=int(blob.get("vocab_n") or VOCAB_N_LEGACY),
                    limits=Limits(run_steps=int(_cfg_get(cfg, "max_steps_run")), combat_steps=int(_cfg_get(cfg, "max_steps_combat")),
                                  fight_steps=None if steps_fight is None else int(steps_fight),
                                  time_s=float(_cfg_get(cfg, "eval_time_cap"))),
                    domain_calc=bool(mc.domain_calc), tactical_calc=int(mc.tactical_calc),
                    tactical_calc_cap=check_tac_cap(_cfg_get(cfg, "tactical_calc_cap")) if int(mc.tactical_calc) >= TAC_VER_TURN else 0, tc_zero=())
        return cls(**vals, _base=tuple(vals.items()))

    def with_override(self, *, reason: str, **fields) -> "EvalContract":
        """절제 실험 등: `contract.with_override(reason="부정 대조", route_summary=False)`. 재정의는 overrides에 남는다."""
        if not isinstance(reason, str) or not reason.strip():
            raise ContractError("계약 재정의에는 사유(reason)가 필요하다")
        if not fields:
            raise ContractError("바꿀 필드가 없다")
        bad = sorted(set(fields) - set(_FIELDS))
        if bad:
            raise ContractError(f"계약 필드가 아니다: {bad}")
        from sts2rl.features import DEDUP_MODES
        if "dedup" in fields and fields["dedup"] not in DEDUP_MODES:
            raise ContractError(f"dedup은 {DEDUP_MODES} 중 하나")
        if "value_head" in fields and fields["value_head"] not in self.heads:
            raise ContractError(f"value_head {fields['value_head']!r}가 이 체크포인트의 헤드 {sorted(self.heads)}에 없다")
        if "limits" in fields and not isinstance(fields["limits"], Limits):
            raise ContractError("limits는 Limits여야 한다")
        if "tc_zero" in fields:
            from sts2rl.tactical_calc import check_blocks
            try:
                fields["tc_zero"] = check_blocks(fields["tc_zero"])
            except ValueError as exc:
                raise ContractError(str(exc)) from None
            if fields["tc_zero"] and not self.tactical_calc:
                raise ContractError("tc_zero 는 tactical_calc 체크포인트에서만 의미가 있다")
        if "tactical_calc_cap" in fields:
            if self.tactical_calc < TAC_VER_TURN:
                raise ContractError("tactical_calc_cap 은 tactical_calc=3 체크포인트에서만 의미가 있다")
            try:
                fields["tactical_calc_cap"] = check_tac_cap(fields["tactical_calc_cap"])
            except (TypeError, ValueError) as exc:
                raise ContractError(str(exc)) from None
        ov = self.overrides + tuple((k, fields[k], reason) for k in sorted(fields))
        return dataclasses.replace(self, **fields, overrides=ov)

    def collate_kwargs(self) -> dict:
        """`features.collate_ragged`에 항상 명시 인자로 넘길 조립 옵션(I-2). 전역값(ATTEND·XMEM·DEDUP)과 무관해진다."""
        kw = {"attend": self.attend, "dedup": self.dedup, "xmem": self.xmem, "domain_calc": self.domain_calc}
        if self.tactical_calc:      # 꺼져 있으면 키 자체가 없다(기존 계약의 collate_kwargs 가 그대로)
            kw["tactical_calc"] = True
            if self.tc_zero:
                kw["tc_zero"] = tuple(self.tc_zero)
        return kw

    def tactical_request(self) -> dict:
        """전술 블록을 켜는 요청 필드(reset, fool-envd configure 의 defaults). 꺼져 있으면 빈 사전, 노드 상한은 v3 에서만 싣는다."""
        if not self.tactical_calc:
            return {}
        return {"tactical_calc": True} | ({"tactical_calc_cap": self.tactical_calc_cap} if self.tactical_calc_cap else {})

    def reset_request(self, spec: ResetSpec, caps: frozenset) -> dict:
        """reset 요청(`op` 제외)을 만드는 유일한 곳. 런 요청은 `evaluator.py`의 평가 요청과 같은 키를 쓴다."""
        if not isinstance(spec, ResetSpec):
            raise TypeError("reset_request에는 ResetSpec을 넘긴다")

        def need(cap: str, why: str) -> None:
            if cap not in caps:
                raise CapabilityError(f"계약·과제가 {why}을(를) 요구하는데 백엔드 능력에 {cap!r}가 없다")
        cuts = {}
        if self.tactical_calc:
            need(Cap.TACTICAL_CALC, "tactical_calc")
        if self.loop_cut:
            need(Cap.LOOP_CUT, "loop_cut"); cuts["loop_cut"] = True
        if self.stall_turns > 0:
            need(Cap.STALL_TURNS, "stall_turns"); cuts["stall_turns"] = int(self.stall_turns)
        if spec.kind == EpisodeKind.RUN:
            need(Cap.RUN, "런 과제")
            if Cap.ANY_CHARACTER not in caps:
                need(Cap.character(self.character), f"캐릭터 {self.character}")
            snaps = True if spec.snapshots is None else bool(spec.snapshots)
            if snaps:
                need(Cap.SNAPSHOTS, "snapshots")
            if self.route_summary:
                need(Cap.ROUTE_SUMMARY, "route_summary")
            req = {"mode": "run", "character": self.character, "ascension": int(spec.ascension), "seed": spec.seed,
                   "snapshots": snaps, "route_summary": self.route_summary}
            if not self.auto_gold:
                need(Cap.AUTO_GOLD_OFF, "auto_gold=false"); req["auto_gold"] = False
            if self.obs_format != format_for(self.character):
                need(Cap.OBS_FORMAT, f"obs_format={self.obs_format}"); req["obs_format"] = self.obs_format
        else:
            need(Cap.COMBAT, "전투 과제")
            req = {"mode": "combat", "spec": spec.combat_spec}
            if spec.snapshots:
                need(Cap.SNAPSHOTS, "snapshots"); req["snapshots"] = True
        req.update(cuts)
        if self.tactical_calc:
            req.update(self.tactical_request())
        if spec.game_mode != "standard":
            need(Cap.DREAD, f"game_mode={spec.game_mode}"); req["game_mode"] = spec.game_mode
        if spec.replay:
            need(Cap.REPLAY, "replay"); req["replay"] = [int(a) for a in spec.replay]
        if spec.branch is not None:
            need(Cap.BRANCH, "branch"); req["branch"] = int(spec.branch)
        if spec.first is not None:
            need(Cap.FIRST, "first"); req["first"] = int(spec.first)
        if spec.tag is not None:
            req["tag"] = spec.tag
        return req

    def as_dict(self) -> dict:
        d = {k: _jsonable(getattr(self, k)) for k in _FIELDS if k not in _OPT_IN or getattr(self, k) != _OPT_IN[k]}
        d["overrides"] = [[k, repr(v), why] for k, v, why in self.overrides]
        return d

    def fingerprint(self) -> str:
        """정렬 JSON의 blake2b 8바이트(16진). 재개·비교의 열쇠."""
        s = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.blake2b(s.encode(), digest_size=8).hexdigest()
