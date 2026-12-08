"""`python -m sts2trace info | check | index | dump | stats | import | export | doctor`."""
from __future__ import annotations

import argparse
import json
import sys

from . import codec, dataset, seedguard


def _print(x: object, pretty: bool = True) -> None:
    print(json.dumps(x, ensure_ascii=False, indent=1 if pretty else None, default=str))


def cmd_info(a) -> int:
    ds = dataset.open_dataset(a.path)
    segs, runs, size = ds.segments(), 0, 0
    for p in segs:
        with codec.SegmentReader(p) as r:
            runs += r.n_runs
        size += p.stat().st_size
    m = ds.manifest
    _print({"path": str(ds.path), "fingerprint": ds.fingerprint, "purpose": m.get("purpose"), "segments": len(segs),
            "runs": runs, "bytes": size, "bytes_per_run": round(size / runs, 1) if runs else None,
            "producers": m.get("producers"), "ifaces": m.get("ifaces"), "seed_policy": m.get("seed_policy")})
    return 0


def cmd_check(a) -> int:
    report = dataset.open_dataset(a.path).check()
    _print(report)
    return 1 if report["truncated_tails"] else 0


def cmd_index(a) -> int:
    from . import index
    _print(index.build(dataset.open_dataset(a.path), force=a.force))
    return 0


def cmd_dump(a) -> int:
    from .dump import dump_record
    n = 0
    for rec in dataset.open_dataset(a.path).iter():
        if (a.seed and rec.core.seed != a.seed) or (a.producer and rec.arm != a.producer):
            continue
        _print(dump_record(rec, actions=a.actions, ext=not a.no_ext), a.pretty)
        n += 1
        if a.limit and n >= a.limit:
            break
    return 0


def cmd_stats(a) -> int:
    from . import stats
    report = stats.compute(dataset.open_dataset(a.path), producer=a.producer)
    if a.json:
        _print(report)
        return 0
    names = None
    if not a.ids:
        try:
            from sts2eval.report import KorNames
            names = KorNames()
        except (ImportError, OSError) as e:
            print(f"경고: 공식 한국어 명칭을 읽지 못해 ID로 쓴다: {e}", file=sys.stderr)
    print(stats.render(report, names), end="")
    return 0


def cmd_import(a) -> int:
    from . import importer
    common = {"name": a.name, "verify": not a.no_verify, "seed_pool_dir": a.seed_pool_dir}
    if a.what == "bank":
        _print(importer.import_bank(a.src, a.out, **common))
        return 0
    cards = None
    if a.model_cards:
        with open(a.model_cards, encoding="utf-8") as f:
            cards = json.load(f)
    policy = {k: v for k, v in (("seed_set_id", a.seed_set_id), ("seed_list_sha256", a.seed_list_sha256)) if v}
    _print(importer.import_eval(a.src, a.out, model_cards=cards, seed_policy=policy or None, **common))
    return 0


def cmd_export(a) -> int:
    from . import exporter
    ds = dataset.open_dataset(a.path)
    if a.what == "bank":
        n = exporter.export_bank(ds, a.out, override_reason=a.allow_eval_seeds, seed_pool_dir=a.seed_pool_dir)
        _print({"entries": n, "out": a.out})
    else:
        _print({"runs": exporter.export_eval(ds, a.out), "out": a.out})
    return 0


def cmd_doctor(a) -> int:
    report: dict = {}
    for mod in ("zstandard", "numpy", "pyarrow"):
        try:
            report[mod] = __import__(mod).__version__
        except ImportError:
            report[mod] = None
    try:
        g = seedguard.SeedGuard(a.seed_pool_dir)
        report["seed_pool"] = {"dir": str(g.pool_dir), "seeds": len(g.pool), "sha256": g.pool_sha256}
    except seedguard.SeedPoolUnavailable as e:
        report["seed_pool"] = {"error": str(e)}
    _print(report)
    return 0 if report["zstandard"] and "error" not in report["seed_pool"] else 1


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m sts2trace", description="S2T 트레이스 도구")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    for name, fn, help_ in (("info", cmd_info, "데이터셋 요약"), ("check", cmd_check, "V0: 체크섬·레코드 검사")):
        add(name, fn, help_).add_argument("path")
    p = add("index", cmd_index, "Parquet 색인 만들기")
    p.add_argument("path")
    p.add_argument("--force", action="store_true")
    p = add("dump", cmd_dump, "런을 JSON으로")
    p.add_argument("path")
    p.add_argument("--seed")
    p.add_argument("--producer")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--actions", action="store_true", help="행동 열 전체")
    p.add_argument("--no-ext", action="store_true")
    p.add_argument("--pretty", action="store_true")
    p = add("stats", cmd_stats, "보스별 승률, 7층 엘리트·포션 미사용 사망률, 비전투 선택")
    p.add_argument("path")
    p.add_argument("--producer")
    p.add_argument("--json", action="store_true")
    p.add_argument("--ids", action="store_true", help="한국어 명칭 대신 ID")

    p = add("import", cmd_import, "기존 기록 → 새 데이터셋")
    p.add_argument("what", choices=("eval", "sts2eval", "bank"))
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--name")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--model-cards", help="{arm: model_card} JSON 파일")
    p.add_argument("--seed-set-id")
    p.add_argument("--seed-list-sha256")
    p.add_argument("--seed-pool-dir")
    p = add("export", cmd_export, "데이터셋 → 기존 형식")
    p.add_argument("what", choices=("eval", "sts2eval", "bank"))
    p.add_argument("path")
    p.add_argument("out")
    p.add_argument("--allow-eval-seeds", metavar="사유", help="은행 내보내기의 평가 시드 가드 우회(곁 매니페스트에 남는다)")
    p.add_argument("--seed-pool-dir")
    add("doctor", cmd_doctor, "의존성·시드 풀 점검").add_argument("--seed-pool-dir")
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except BrokenPipeError:
        return 0
    except (codec.CorruptSegment, seedguard.SeedGuardError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
