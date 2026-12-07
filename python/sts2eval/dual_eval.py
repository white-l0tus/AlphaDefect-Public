"""이중 평가 대조(게이트 G3-a): 옛 `ability_test` 결과와 `sts2eval` 결과를 시드별로 비교한다.

  python -m sts2eval.dual_eval <ability_test 디렉터리|JSONL> <sts2eval 출력 디렉터리|JSONL> [--spec SPEC] [--arm greedy] [--json FILE]

판정: 명세(기본 val1000_csharp.toml)의 시드가 양쪽에 모두 있고 승패·층·막·정체가 전부 같아야 통과다. 첫 분기 시드는
명세의 시드 순서로 센다. 카드·고대 존재·경로 훅이 양쪽에 있으면 다른 시드 수를 참고로 함께 낸다(판정에는 넣지 않는다).
체크포인트 하나의 결과다. G3-a는 연속 3개 체크포인트의 통과를 요구한다.
종료 코드: 0 통과, 2 기각, 1 입력 오류.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .driver_rust import adapt_ability_test
from .sink import read_runs
from .spec import SpecError, load_spec

FIELDS = ("win", "floor", "act", "stuck")
HOOKS = ("card_stats", "ancient_stats", "route")
VAL1000_SPEC = Path(__file__).resolve().parent / "specs" / "val1000_csharp.toml"
SHOW = 20


class DualEvalError(ValueError):
    """비교할 수 없는 입력(파일 없음, 같은 시드의 서로 다른 기록, 승천·캐릭터·체크포인트 버전 불일치)."""


def _jsonl(path: Path) -> list[dict]:
    """JSONL 한 파일. 잘린 줄도 오류다(끝난 평가만 비교한다)."""
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                raise DualEvalError(f"{path}:{n}: JSON이 아니다") from None
    return out


def load_ability_test(path: str | Path) -> tuple[list[dict], set]:
    """(`sts2eval.run/1`로 바꾼 기록, 체크포인트 버전 집합). 디렉터리면 `runs_s*.jsonl` 전부를 읽는다."""
    p = Path(path)
    files = sorted(p.glob("runs_s*.jsonl")) if p.is_dir() else [p] if p.is_file() else []
    if not files:
        raise DualEvalError(f"{p}: ability_test 결과(runs_s*.jsonl)가 없다")
    rows = [r for f in files for r in _jsonl(f)]
    return [adapt_ability_test(r, arm="greedy") for r in rows], {r.get("version") for r in rows} - {None}


def load_sts2eval(path: str | Path) -> tuple[list[dict], set]:
    """(기록, 체크포인트 버전 집합). 디렉터리면 `runs/*.jsonl`과 매니페스트를 읽는다."""
    p = Path(path)
    if p.is_dir():
        recs, _ = read_runs(p)
        m = p / "manifest.json"
        ver = json.loads(m.read_text(encoding="utf-8"))["identity"].get("policy", {}).get("version") if m.is_file() else None
    elif p.is_file():
        recs, ver = _jsonl(p), None
    else:
        raise DualEvalError(f"{p}: sts2eval 결과가 없다")
    if not recs:
        raise DualEvalError(f"{p}: 기록이 없다")
    return recs, {ver} - {None}


def _by_seed(recs: list[dict], side: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in recs:
        seed = r["key"]["seed"]
        prev = out.setdefault(seed, r)
        if prev is not r and (prev["key"], prev["result"], prev["hooks"]) != (r["key"], r["result"], r["hooks"]):
            raise DualEvalError(f"{side}: 시드 {seed}에 서로 다른 기록이 둘 이상 있다(승천·arm이 섞였거나 다시 돌린 결과)")
    return out


def compare(ref: list[dict], new: list[dict], *, seeds: Sequence[str], arm: str = "greedy") -> dict:
    """`seeds` 순서로 시드별 대조. 양쪽 모두 `seeds`를 빠짐없이 담아야 통과한다(밖의 시드는 세기만 한다)."""
    if not seeds:
        raise DualEvalError("비교할 시드 목록이 비어 있다")
    a = _by_seed(ref, "ability_test")
    b = _by_seed([r for r in new if r["key"]["arm"] == arm], f"sts2eval[{arm}]")
    miss_a, miss_b = [s for s in seeds if s not in a], [s for s in seeds if s not in b]
    paired = [s for s in seeds if s in a and s in b]
    diffs, hook_diffs = [], {}
    for s in paired:
        ra, rb = a[s], b[s]
        for k in ("asc", "character"):
            if ra["key"][k] != rb["key"][k]:
                raise DualEvalError(f"시드 {s}: {k}가 다르다({ra['key'][k]} ≠ {rb['key'][k]})")
        d = {k: [ra["result"][k], rb["result"][k]] for k in FIELDS if ra["result"][k] != rb["result"][k]}
        if d:
            diffs.append({"seed": s, "index": seeds.index(s), "diff": d, "err": rb["result"].get("err")})
        for h in HOOKS:
            if h in ra["hooks"] and h in rb["hooks"]:
                hook_diffs[h] = hook_diffs.get(h, 0) + (ra["hooks"][h] != rb["hooks"][h])
    n = len(paired)
    return {"gate": "G3-a", "pass": not (miss_a or miss_b or diffs), "n_expected": len(seeds), "n_paired": n,
            "n_match": n - len(diffs), "match_rate": (n - len(diffs)) / n if n else 0.0,
            "wins": [sum(bool(a[s]["result"]["win"]) for s in paired), sum(bool(b[s]["result"]["win"]) for s in paired)],
            "missing_ref": miss_a, "missing_new": miss_b, "extra_ref": len(a.keys() - set(seeds)),
            "extra_new": len(b.keys() - set(seeds)), "first_divergence": diffs[0] if diffs else None, "diverged": diffs,
            "hook_diff_seeds": hook_diffs}


def render(r: dict) -> str:
    lines = [f"G3-a {'통과' if r['pass'] else '기각'}: 일치 {r['n_match']}/{r['n_paired']} ({r['match_rate']:.2%}), "
             f"기대 {r['n_expected']}시드, 승수 ability_test {r['wins'][0]} · sts2eval {r['wins'][1]}"]
    for side, key in (("ability_test", "missing_ref"), ("sts2eval", "missing_new")):
        if r[key]:
            lines.append(f"{side}에 없는 시드 {len(r[key])}개: {', '.join(r[key][:SHOW])}")
    if r["first_divergence"]:
        f = r["first_divergence"]
        lines.append(f"첫 분기 시드: {f['seed']} (명세 순번 {f['index']}) {f['diff']}" + (f" · {f['err']}" if f["err"] else ""))
        lines.append(f"분기 시드 {len(r['diverged'])}개: {', '.join(d['seed'] for d in r['diverged'][:SHOW])}")
    if r["hook_diff_seeds"]:
        lines.append("훅이 다른 시드 수(참고): " + ", ".join(f"{k} {v}" for k, v in r["hook_diff_seeds"].items()))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sts2eval.dual_eval", description=__doc__.splitlines()[0])
    ap.add_argument("ref", help="ability_test --out 디렉터리(runs_s*.jsonl) 또는 JSONL")
    ap.add_argument("new", help="sts2eval run --out 디렉터리 또는 JSONL")
    ap.add_argument("--spec", default=str(VAL1000_SPEC), help="비교할 시드 목록의 명세")
    ap.add_argument("--arm", default="greedy")
    ap.add_argument("--json", help="판정 전체를 쓸 파일")
    a = ap.parse_args(argv)
    try:
        ref, va = load_ability_test(a.ref)
        new, vb = load_sts2eval(a.new)
        if va and vb and va != vb:
            raise DualEvalError(f"체크포인트 버전이 다르다: ability_test {sorted(va)} · sts2eval {sorted(vb)}")
        if len(va) > 1:
            raise DualEvalError(f"ability_test 결과에 버전이 섞였다: {sorted(va)}")
        r = compare(ref, new, seeds=load_spec(a.spec).seeds, arm=a.arm)
    except (DualEvalError, SpecError, OSError, KeyError) as e:
        print(f"입력 오류: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    r["versions"] = {"ref": sorted(va), "new": sorted(vb)}
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(render(r))
    return 0 if r["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
