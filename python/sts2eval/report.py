"""리포트 어댑터(설계서 4.10절): 공식 한국어 명칭 `KorNames`, GFM 표·CSV 도우미, 표기 규칙 린트 `lint_markdown`.

- 기록에는 ID만 담고 한국어 명칭은 여기서만 입힌다. 수집 장비에 `localization_kor/`가 없어도 수집은 된다.
- 풀지 못한 키를 추측으로 메우지 않는다. ID를 그대로 두고 `missing`에 남기며, 허용 목록 밖의 미해결 키가 있으면 `Report.save`가 실패한다.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from sts2env.gamever import GAME_VERSION

ENV_ROOT = "STS2_LOCALIZATION_KOR"

# 어휘 키 접두 → TSV의 종류(앞에서부터 찾는다)
PREFIX_KINDS = {"CARD": ("card",), "RELIC": ("relic",), "POTION": ("potion",), "POWER": ("power",), "ENCHANTMENT": ("enchantment",),
                "CHARACTER": ("character",), "ACT": ("act",), "ENCOUNTER": ("encounter",), "MONSTER": ("monster",),
                "EVENT": ("event", "ancient")}
# TSV에 없는 TSV 종류의 보조 원천(게임 원문 JSON의 `<ID>.title`)
JSON_FALLBACK = {"relic": ("relics",), "event": ("events",), "ancient": ("ancients",)}
# v0.114.0 어휘 중 리포트에 쓰는 종류에서 공식 명칭이 없는 키(2026-12-07 전수 측정). 시험·폐기 항목이라 통계에 나오지 않아야 한다
ALLOW_MISSING = frozenset(
    {"CARD.SCARE", "CARD.MOCK_TURN_END_IN_HAND_RECORDER_CARD", "CARD.DINGY_DAGGER", "CARD.RAPID_SHOT", "EVENT.DEPRECATED_ANCIENT_EVENT",
     "EVENTOPT:DOLL_ROOM.pages.TAKE.options.TAKE", "EVENTOPT:THE_LANTERN_KEY.pages.DONE.options.RETURN_THE_KEY",
     "ENCOUNTER.BATTLEWORN_DUMMY_EVENT_ENCOUNTER"}
    | {f"ENCOUNTER.MOCK_{x}_ENCOUNTER" for x in ("ARTIFACT", "ATTACK_AND_SUMMON", "BOSS", "ELITE", "MONSTER", "NO_REWARDS", "PLATING",
                                                "TWO_MONSTER")})


def _find_root(version: str) -> Path:
    env = os.environ.get(ENV_ROOT)
    if env:
        cands = [Path(env)]
    else:
        here = Path(__file__).resolve()
        cands = [p / "localization_kor" for p in (*here.parents, Path.cwd(), *Path.cwd().parents)]
        cands.append(Path.home() / "sts2" / "localization_kor")      # 연구 저장소 밖의 worktree에서 돌 때
    for c in cands:
        if (c / f"names_{version}.tsv").is_file():
            return c
    raise FileNotFoundError(f"names_{version}.tsv를 찾지 못했다. {ENV_ROOT}를 지정한다. 찾아본 곳: {[str(c) for c in cands]}")


def _clean(s: str) -> str:
    """게임 문자열에서 BBCode 태그와 자리표시자(`#C{Count}`, `{Relic}`)를 걷어 낸다. 자리표시자는 `…`로 남긴다."""
    s = re.sub(r"\s*#\w?\{[^}]*\}", "", s)
    s = re.sub(r"\{[^}]*\}", "…", s)
    return re.sub(r"\[/?[a-z_]+\]", "", s).strip()


class KorNames:
    def __init__(self, root: str | os.PathLike | None = None, version: str = GAME_VERSION,
                 allow: Iterable[str] = ALLOW_MISSING):
        self.root = Path(root) if root is not None else _find_root(version)
        self.version, self.allow = version, frozenset(allow)
        self.tsv: dict[tuple[str, str], str] = {}
        for line in (self.root / f"names_{version}.tsv").read_text(encoding="utf-8-sig").splitlines()[1:]:
            p = line.split("\t")
            if len(p) >= 3 and p[2]:
                self.tsv[p[0], p[1]] = p[2]
        self.json = {n: json.loads((self.root / version / f"{n}.json").read_text(encoding="utf-8-sig"))
                     for n in ("events", "ancients", "relics")}
        self.missing: list[str] = []

    def _miss(self, key: str, fallback: str) -> str:
        if key not in self.missing:
            self.missing.append(key)
        return fallback

    def unresolved(self) -> list[str]:
        """허용 목록 밖의 미해결 키."""
        return [k for k in self.missing if k not in self.allow]

    def _lookup(self, kind: str, ident: str) -> str | None:
        s = self.tsv.get((kind, ident))
        for f in JSON_FALLBACK.get(kind, ()):
            s = s or self.json[f].get(f"{ident}.title")
        return _clean(s) if s else None

    def name(self, key: str) -> str:
        """어휘 키 → 공식 명칭. 예: `CARD.HOBBLING_SHOT`, `EVENT.TANX`, `EVENTOPT:…`. 풀지 못하면 키 그대로."""
        if key.startswith("EVENTOPT:"):
            return self.option(key)
        prefix, _, ident = key.partition(".")
        for kind in PREFIX_KINDS.get(prefix, ()):
            if (s := self._lookup(kind, ident)) is not None:
                return s
        return self._miss(key, key)

    def md(self, key: str) -> str:
        """`**발목 사격** (`HOBBLING_SHOT`)`. 풀지 못한 키는 굵게 하지 않고 ID만 쓴다."""
        ident = key.split(":", 1)[-1] if key.startswith("EVENTOPT:") else key.partition(".")[2] or key
        s = self.name(key)
        return f"`{ident}`" if s == key else f"{bold(s)} (`{ident}`)"

    def is_ancient(self, event_id: str) -> bool:
        return ("ancient", event_id) in self.tsv

    def option(self, key: str) -> str:
        """`EVENTOPT:<이벤트>.pages.<쪽>.options.<선택>` → 선택지 제목. 니오우 선택지는 선택 ID가 유물 ID라 유물 명칭을 쓴다."""
        path = key.removeprefix("EVENTOPT:")
        for f in ("events", "ancients"):
            if s := self.json[f].get(f"{path}.title"):
                return _clean(s)
        event, ident = path.split(".", 1)[0], path.rsplit(".", 1)[-1]
        if self.is_ancient(event) and (s := self._lookup("relic", ident)) is not None:
            return s
        return self._miss(key, path)


# ---------------------------------------------------------------- 표·CSV·보고서 ----

def _is_punct(c: str) -> bool:
    return unicodedata.category(c)[0] in "PS"


def bold(text: str) -> str:
    """앞뒤 구두점을 표식 밖으로 뺀 굵은 글씨. 뒤에 한글 조사가 붙어도 CommonMark에서 깨지지 않는다."""
    i, j = 0, len(text)
    while i < j and (_is_punct(text[i]) or text[i].isspace()):
        i += 1
    while j > i and (_is_punct(text[j - 1]) or text[j - 1].isspace()):
        j -= 1
    if i >= j:
        return text
    head, body, tail = text[:i], text[i:j], text[j:]
    return f"{head}**{body}**{tail}"


def md_table(headers: Sequence[str], rows: Iterable[Sequence[object]], align: str | None = None) -> str:
    """GFM 표. `align`은 열마다 `l`·`r`·`c` 한 글자. 셀에 세로선이나 줄바꿈이 있으면 예외(표가 깨진다)."""
    align = align or "l" * len(headers)
    if len(align) != len(headers):
        raise ValueError(f"align {align!r}의 길이가 열 수 {len(headers)}와 다르다")

    def line(cells: Sequence[object]) -> str:
        out = [str(c) for c in cells]
        if len(out) != len(headers):
            raise ValueError(f"열 수 불일치: {out}")
        if any("|" in c or "\n" in c for c in out):
            raise ValueError(f"표 셀에 세로선이나 줄바꿈이 있다: {out}")
        return "| " + " | ".join(out) + " |"

    sep = "| " + " | ".join({"l": ":---", "r": "---:", "c": ":---:"}[a] for a in align) + " |"
    return "\n".join([line(headers), sep, *map(line, rows)]) + "\n"


def csv_bytes(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> bytes:
    """BOM이 붙은 UTF-8 CSV(엑셀에서 한글이 깨지지 않는다)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def pct(num: float, den: float) -> str:
    return f"{100.0 * num / den:.1f}%" if den else "–"


class LintError(ValueError):
    """리포트가 표기 규칙을 어기거나 허용 목록 밖의 미해결 명칭이 있다."""


@dataclass
class Report:
    name: str
    markdown: str
    tables: dict[str, tuple[list[str], list[list]]] = field(default_factory=dict)     # CSV 이름 → (머리, 행)

    def save(self, out_dir: str | os.PathLike, names: KorNames | None = None) -> list[Path]:
        """`<name>.md`와 `<표 이름>.csv`를 쓴다. 린트나 명칭 해결에 실패하면 아무것도 쓰지 않고 `LintError`."""
        bad = [str(i) for i in lint_markdown(self.markdown)]
        if names is not None and names.unresolved():
            bad.append(f"미해결 명칭: {names.unresolved()}")
        if bad:
            raise LintError(f"{self.name}: " + "; ".join(bad))
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = [out / f"{self.name}.md"]
        paths[0].write_text(self.markdown, encoding="utf-8")
        for stem, (headers, rows) in self.tables.items():
            paths.append(out / f"{stem}.csv")
            paths[-1].write_bytes(csv_bytes(headers, rows))
        return paths


# ---------------------------------------------------------------- 표기 린트 ----

class LintIssue(NamedTuple):
    line: int
    code: str       # "latex" · "tilde" · "table-pipe" · "bold"
    message: str

    def __str__(self) -> str:
        return f"{self.line}행 [{self.code}] {self.message}"


_FENCE = re.compile(r"^[ \t>]*(`{3,}|~{3,})(.*)$")
_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.S)
_URL = re.compile(r"(?<=\]\()[^)\s]*|<[a-z][a-z0-9+.-]*:[^>\s]*>|https?://[^\s)>|`]+")
_LATEX = re.compile(r"\$\$|\$(?![\s$])[^$\n]*?(?<![\s$])\$(?!\d)")
_DELIM_ROW = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_BLOCK_START = re.compile(r"^\s*([-+*]\s|\d+[.)]\s|#{1,6}\s|\|)")
_QUOTE = re.compile(r"^[ \t]*(>[ \t]?)*")
_RULE = re.compile(r"^\s*([*_-])(\s*\1){2,}\s*$")


def _cells(line: str) -> int:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return s.count("|") + 1


def _mask(text: str) -> str:
    """이스케이프·코드 안쪽·링크 주소를 가린다. 줄 수와 코드 표식(백틱)은 남겨 굵은 글씨 경계 판정을 지킨다."""
    text = re.sub(r"\\[!-/:-@\[-`{-~]", "..", text)
    text = _CODE.sub(lambda m: m[1] + re.sub(r"[^\n]", "x", m[2]) + m[1], text)
    return _URL.sub(lambda m: "x" * len(m[0]), text)


def _bold_issues(block: str, first: int) -> Iterable[LintIssue]:
    """한 단락(또는 목록 항목·표 행)의 `**`를 차례로 여닫음으로 짝지어 CommonMark 6.2의 flanking 조건을 본다."""
    runs = list(re.finditer(r"\*{2,}", block))
    for n, m in enumerate(runs):
        prev = block[m.start() - 1] if m.start() else " "
        nxt = block[m.end()] if m.end() < len(block) else " "
        line = first + block.count("\n", 0, m.start())
        ctx = block[max(0, m.start() - 12):m.end() + 6].replace("\n", " ")
        if n % 2 == 0:
            if nxt.isspace() or (_is_punct(nxt) and not (prev.isspace() or _is_punct(prev))):
                yield LintIssue(line, "bold", f"여는 `**`가 인식되지 않는다: {ctx!r}")
        elif prev.isspace() or (_is_punct(prev) and not (nxt.isspace() or _is_punct(nxt))):
            yield LintIssue(line, "bold", f"닫는 `**`가 인식되지 않는다: {ctx!r}")
    if len(runs) % 2:
        yield LintIssue(first + block.count("\n", 0, runs[-1].start()), "bold", "짝이 없는 `**`")


def lint_markdown(text: str) -> list[LintIssue]:
    """`AGENTS.md` 표기 규칙 위반을 찾는다: 달러 수식, 물결표, 표 셀의 세로선, 깨지는 한국어 굵은 글씨. 코드 블록은 보지 않는다."""
    raw = text.replace("\r\n", "\n").split("\n")
    fence = None
    for n, ln in enumerate(raw):            # 코드 블록의 줄은 비운다(행 번호는 유지)
        m = _FENCE.match(ln)
        if fence is None and m and not (m[1][0] == "`" and "`" in m[2]):
            fence, raw[n] = m[1], ""
        elif fence is not None:
            if m and m[1].startswith(fence) and not m[2].strip():
                fence = None
            raw[n] = ""
    blocks: list[tuple[int, list[str]]] = []
    for n, ln in enumerate(raw):
        body = _QUOTE.sub("", ln)
        if not body.strip() or _RULE.match(body):
            blocks.append((n + 1, []))
        elif (not blocks or not blocks[-1][1] or _BLOCK_START.match(body)
              or _QUOTE.sub("", blocks[-1][1][0]).lstrip().startswith(("|", "#"))):
            blocks.append((n + 1, [ln]))
        else:
            blocks[-1][1].append(ln)

    issues: list[LintIssue] = []
    masked: list[str] = [""] * len(raw)
    for first, lines in blocks:             # 코드 표식은 단락 안에서만 짝짓는다
        if not lines:
            continue
        block = _mask("\n".join(lines))
        masked[first - 1:first - 1 + len(lines)] = block.split("\n")
        issues.extend(_bold_issues(block, first))
    for n, ln in enumerate(masked):
        if _LATEX.search(ln):
            issues.append(LintIssue(n + 1, "latex", "달러 기호 수식은 렌더되지 않는다"))
        if "~" in ln:
            issues.append(LintIssue(n + 1, "tilde", "물결표는 취소선으로 렌더될 수 있다(범위는 –, 근삿값은 약·≈)"))

    n = 1
    while n < len(raw):
        head, sep = raw[n - 1], raw[n]
        if "|" not in head or "|" not in sep or not _DELIM_ROW.match(_QUOTE.sub("", sep)):
            n += 1
            continue
        ncols = _cells(_QUOTE.sub("", sep))
        k = n - 1
        while k < len(raw) and "|" in raw[k]:
            if k != n:
                esc = re.sub(r"\\.", "..", _QUOTE.sub("", raw[k]))
                got = _cells(esc)
                if any("|" in m[2] for m in _CODE.finditer(esc)) or got > ncols or (k == n - 1 and got != ncols):
                    issues.append(LintIssue(k + 1, "table-pipe", f"표 셀에 이스케이프하지 않은 세로선(열 {ncols}개, 읽힌 칸 {got}개)"))
            k += 1
        n = k + 1
    return sorted(issues)
