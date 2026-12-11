"""표준 확장 `ooc.choices/1`·`deck.final/1`(설계서 5.4절)과 벤치마크 모델 카드(5.5절).

게임 엔티티는 캐논 ID(`CARD.*`, `RELIC.*`, `POTION.*`, `ENCOUNTER.*`, `EVENT.*`)만 적는다. 표시 이름은 읽는 쪽이 입힌다.

`ooc.choices/1` (JSON, 모든 항목은 선택):
    card_offers  [{act, floor, offered: [CARD.*], picked: CARD.* | null, source?}]
    relic_offers [{act, floor, offered: [RELIC.*], picked: RELIC.* | null, source?}]
    events       [{act, floor, event: EVENT.*, path: [선택지 키]}]
    rests        [{act, floor, choice: "HEAL" | "SMITH" | …, cards?: [CARD.*]}]
    shops        [{act, floor, offered: [ID], bought: [ID], removed: [CARD.*]}]

`deck.final/1` (JSON): {cards: [[CARD.*, 강화 수]], relics: [RELIC.*]}
"""
from __future__ import annotations

import re

OOC_CHOICES = "ooc.choices/1"
DECK_FINAL = "deck.final/1"
OOC_SECTIONS = ("card_offers", "relic_offers", "events", "rests", "shops")
MODEL_CARD_KEYS = ("model_id", "display_name", "project", "param_count", "active_param_count", "arch", "search_budget",
                   "source_url")
_ID = re.compile(r"^(CARD|RELIC|POTION|ENCOUNTER|EVENT)\.[A-Z0-9_]+$")


def canon(kind: str, ident: str) -> str:
    """`TOADPOLES_WEAK` → `ENCOUNTER.TOADPOLES_WEAK`. 이미 접두가 있으면 그대로."""
    return ident if not ident or "." in ident else f"{kind}.{ident}"


def bare(ident: str) -> str:
    return ident.partition(".")[2] or ident


def _want(ident: object, kinds: tuple[str, ...], where: str) -> None:
    if not (isinstance(ident, str) and (m := _ID.match(ident)) and m[1] in kinds):
        raise ValueError(f"{where}: 캐논 ID({'·'.join(k + '.*' for k in kinds)})가 아니다: {ident!r}")


def check_ooc_choices(x: object) -> None:
    if not isinstance(x, dict) or set(x) - set(OOC_SECTIONS):
        raise ValueError(f"{OOC_CHOICES}: 최상위 키는 {OOC_SECTIONS}만 허용한다")
    for section, rows in x.items():
        for k, row in enumerate(rows):
            where = f"{OOC_CHOICES}.{section}[{k}]"
            if not isinstance(row, dict):
                raise ValueError(f"{where}: 객체가 아니다")
            if section in ("card_offers", "relic_offers"):
                kind = ("CARD",) if section == "card_offers" else ("RELIC",)
                for i in row.get("offered", []):
                    _want(i, kind, where)
                if row.get("picked") is not None:
                    _want(row["picked"], kind, where)
            elif section == "events":
                _want(row.get("event"), ("EVENT",), where)
            elif section == "rests":
                for i in row.get("cards", []):
                    _want(i, ("CARD",), where)
            else:
                for i in [*row.get("offered", []), *row.get("bought", [])]:
                    _want(i, ("CARD", "RELIC", "POTION"), where)
                for i in row.get("removed", []):
                    _want(i, ("CARD",), where)


def check_deck_final(x: object) -> None:
    if not isinstance(x, dict) or set(x) - {"cards", "relics"}:
        raise ValueError(f"{DECK_FINAL}: 최상위 키는 cards, relics만 허용한다")
    for item in x.get("cards", []):
        if not (isinstance(item, (list, tuple)) and len(item) == 2 and type(item[1]) is int and item[1] >= 0):
            raise ValueError(f"{DECK_FINAL}: cards 항목은 [CARD.*, 강화 수]다: {item!r}")
        _want(item[0], ("CARD",), DECK_FINAL)
    for i in x.get("relics", []):
        _want(i, ("RELIC",), DECK_FINAL)


CHECKS = {OOC_CHOICES: check_ooc_choices, DECK_FINAL: check_deck_final}


def check_model_card(card: object) -> None:
    if not isinstance(card, dict) or set(card) - set(MODEL_CARD_KEYS):
        extra = sorted(set(card) - set(MODEL_CARD_KEYS)) if isinstance(card, dict) else card
        raise ValueError(f"model_card의 키는 {MODEL_CARD_KEYS}만 허용한다: {extra!r}")
