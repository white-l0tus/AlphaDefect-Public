"""리플레이 없는 집계(설계서 5.3절): 보스별 승률, 7층 엘리트 사망률, 포션 미사용 사망률, `ooc.choices/1`·`deck.final/1`.

생산자(arm)별로 따로 센다. 값을 모르는 행(예: 가져온 기록의 종료 포션 수)은 분모에서 빼고 `n`으로 드러낸다.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from . import dataset, ext as extmod
from .index import col


def _rate(hit: int, n: int) -> dict:
    return {"n": n, "hit": hit, "rate": hit / n if n else None}


def _ooc(ooc: dict, x: dict) -> None:
    for section in ("card_offers", "relic_offers"):
        for row in x.get(section, ()):
            table = ooc[section]
            table["screens"] += 1
            table["skipped"] += row.get("picked") is None
            for i in set(row.get("offered", ())):
                table["offered"][i] += 1
            if row.get("picked") is not None:
                table["picked"][row["picked"]] += 1
    for row in x.get("events", ()):
        ooc["events"][row["event"]][" > ".join(map(str, row.get("path", ())))] += 1
    for row in x.get("rests", ()):
        ooc["rests"][str(row.get("choice"))] += 1
    for row in x.get("shops", ()):
        shop = ooc["shops"]
        shop["visits"] += 1
        shop["bought"].update(row.get("bought", ()))
        shop["removed"].update(row.get("removed", ()))


def _new_ooc() -> dict:
    offers = lambda: {"screens": 0, "skipped": 0, "offered": Counter(), "picked": Counter()}
    return {"runs": 0, "card_offers": offers(), "relic_offers": offers(), "events": defaultdict(Counter), "rests": Counter(),
            "shops": {"visits": 0, "bought": Counter(), "removed": Counter()}}


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    return x


def compute(ds: dataset.Dataset, *, producer: str | None = None) -> dict:
    where = None if producer is None else col("producer") == producer
    runs = ds.runs(columns=["producer", "key_hash", "result", "potions_end"], where=where).to_pylist()
    out: dict[str, dict] = {}
    result_of = {r["key_hash"]: r["result"] for r in runs}
    for r in runs:
        p = out.setdefault(str(r["producer"]), {"results": Counter(), "potion_deaths": [0, 0]})
        p["results"][r["result"] or "RESULT_UNSET"] += 1
        if r["result"] == "LOSS" and r["potions_end"] is not None:
            p["potion_deaths"][1] += 1
            p["potion_deaths"][0] += r["potions_end"] > 0

    enc_where = (col("room") == "Boss") | (col("floor") == 7) | (col("outcome") == "death")
    if where is not None:
        enc_where = where & enc_where
    cols = ["producer", "act", "floor", "room", "encounter", "boss_ord", "outcome", "pots0", "pots_used"]
    bosses: dict = defaultdict(lambda: [0, 0])
    elite7: dict = defaultdict(lambda: [0, 0])
    held: dict = defaultdict(lambda: [0, 0])
    for e in ds.encounters(columns=cols, where=enc_where).to_pylist():
        p, known = str(e["producer"]), e["outcome"] in ("win", "death", "stall_loss")
        if e["room"] == "Boss" and known:
            b = bosses[p, e["act"], e["encounter"], e["boss_ord"]]
            b[0] += e["outcome"] == "win"
            b[1] += 1
        if e["room"] == "Elite" and e["floor"] == 7 and known:
            elite7[p][0] += e["outcome"] == "death"
            elite7[p][1] += 1
        if e["outcome"] == "death" and e["pots0"] is not None and e["pots_used"] is not None:
            held[p][0] += e["pots0"] > 0 and e["pots_used"] == 0
            held[p][1] += 1

    # 확장은 색인에 없으므로 세그먼트를 직접 읽는다
    ooc: dict = {}
    decks: dict = {}
    for rec in ds.iter(sections=("core", "ext")):
        if producer is not None and rec.arm != producer:
            continue
        p = str(rec.arm)
        if x := rec.ext.get(extmod.OOC_CHOICES):
            table = ooc.setdefault(p, _new_ooc())
            table["runs"] += 1
            _ooc(table, x)
        if x := rec.ext.get(extmod.DECK_FINAL):
            table = decks.setdefault(p, {"runs": 0, "cards": defaultdict(lambda: [0, 0]), "relics": defaultdict(lambda: [0, 0])})
            table["runs"] += 1
            win = result_of.get(rec.core.key_hash) == "WIN"
            for name, held_ids in (("cards", {c for c, _ in x.get("cards", ())}), ("relics", set(x.get("relics", ())))):
                for i in held_ids:
                    table[name][i][0] += win
                    table[name][i][1] += 1

    report = {}
    for p, data in sorted(out.items()):
        n = sum(data["results"].values())
        report[p] = {
            "runs": n, "results": dict(data["results"]), "win_rate": data["results"].get("WIN", 0) / n if n else None,
            "bosses": [{"act": act, "encounter": enc, "boss_ord": ord_, "n": b[1], "wins": b[0], "win_rate": b[0] / b[1]}
                       for (pp, act, enc, ord_), b in sorted(bosses.items(), key=lambda kv: tuple(map(str, kv[0]))) if pp == p],
            "elite_floor7_death": _rate(*elite7[p]),
            "loss_with_potions_left": _rate(*data["potion_deaths"]),
            "death_fight_potions_unused": _rate(*held[p]),
        }
        if p in ooc:
            report[p]["ooc_choices"] = _plain(ooc[p])
        if p in decks:
            report[p]["deck_final"] = {"runs": decks[p]["runs"], **{
                name: {i: {"runs": v[1], "win_rate": v[0] / v[1]} for i, v in sorted(decks[p][name].items())}
                for name in ("cards", "relics")}}
    return {"dataset": str(ds.path), "fingerprint": ds.fingerprint, "producers": report}


def _pct(r: dict) -> str:
    return "자료 없음" if not r["n"] else f"{100 * r['rate']:.2f}% ({r['hit']}/{r['n']})"


def render(report: dict, names=None, top: int = 15) -> str:
    """Markdown. `names`는 `sts2eval.report.KorNames`(없으면 ID 그대로)."""
    name = (lambda i: names.name(i) if names and i else str(i))
    lines = []
    for p, d in report["producers"].items():
        win = "자료 없음" if d["win_rate"] is None else f"{100 * d['win_rate']:.2f}%"
        lines += [f"## {p}", "", f"- 런 {d['runs']}개, 승률 {win}, 결과 {d['results']}",
                  f"- 7층 엘리트 사망률: {_pct(d['elite_floor7_death'])}",
                  f"- 포션을 남긴 패배 비율: {_pct(d['loss_with_potions_left'])}",
                  f"- 사망 전투에서 포션 미사용 비율: {_pct(d['death_fight_potions_unused'])}", ""]
        if d["bosses"]:
            lines += ["| 막 | 보스 | 순번 | 전투 수 | 승률 |", "| ---: | :--- | ---: | ---: | ---: |"]
            lines += [f"| {b['act'] + 1 if b['act'] is not None else '?'} | {name(b['encounter'])} | {b['boss_ord']} | {b['n']} "
                      f"| {100 * b['win_rate']:.2f}% |" for b in d["bosses"]]
            lines.append("")
        if o := d.get("ooc_choices"):
            lines.append(f"### 비전투 선택 (`ooc.choices/1` {o['runs']}런)")
            lines.append("")
            for section, title in (("card_offers", "카드"), ("relic_offers", "유물")):
                t = o[section]
                if not t["screens"]:
                    continue
                lines += [f"{title} 화면 {t['screens']}회, 건너뜀 {t['skipped']}회", "",
                          f"| {title} | 제시 | 선택 | 선택률 |", "| :--- | ---: | ---: | ---: |"]
                for i, n in sorted(t["offered"].items(), key=lambda kv: (-kv[1], kv[0]))[:top]:
                    k = t["picked"].get(i, 0)
                    lines.append(f"| {name(i)} | {n} | {k} | {100 * k / n:.1f}% |")
                lines.append("")
            if o["rests"]:
                lines += [f"- 휴식 선택: {dict(o['rests'])}"]
            if o["shops"]["visits"]:
                lines += [f"- 상점 방문 {o['shops']['visits']}회, 구매 {sum(o['shops']['bought'].values())}건, "
                          f"카드 제거 {sum(o['shops']['removed'].values())}건"]
            if o["events"]:
                lines += [f"- 이벤트 방문 {sum(sum(c.values()) for c in o['events'].values())}회, {len(o['events'])}종"]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
