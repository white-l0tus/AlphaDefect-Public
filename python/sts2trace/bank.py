"""트레이스 → hard-case 은행 v1 뷰(설계서 5.3·6.4절, 게이트 G2-4).

    from sts2trace import bank
    view = bank.select(ds, floor_min=6, floor_max=30, max_per_run=3)
    view.to_legacy_jsonl("bank.jsonl")                       # 학습의 HardCaseBank가 읽는 v1 파일

    python -m sts2trace.bank export <데이터셋> <bank.jsonl>   # 위와 같다. 은행에서 가져온 데이터셋은 원본 바이트를 되만든다

- 후보는 끝까지 가서 진 런의 지도 결정 가운데 층 범위 안의 것이고, 런마다 고르게 최대 `max_per_run`개다.
- `tools/hard_case_scout.py --trace-out`이 쓴 데이터셋은 헤더 원문을 들고 있어, 같은 실행의 `--out` 은행과 바이트가 같다.
- 학습 소비 경로다: 평가 시드·오염 행은 거부하고, 시드 풀을 못 읽어도 거부한다. 우회는 사유를 적는 인자뿐이고 곁 매니페스트에 남는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from . import schema, seedguard

if TYPE_CHECKING:           # dataset·exporter는 zstandard를 끌어오므로 함수 안에서 가져온다(scout·훅은 이 모듈의 가벼운 부분만 쓴다)
    from . import dataset

MAP_ACT_NS = "x.sts2trace.map_act/1"      # 지도 결정마다의 막(@map). 없으면 보스 전투에서 유도한다
HEADER_KEY = "scout_header"               # 데이터셋 META의 은행 헤더 원문(집계 수치 없이)
FLOOR_MIN, FLOOR_MAX, MAX_PER_RUN = 6, 30, 3


class BankError(RuntimeError):
    pass


def select_snapshots(cands: list, max_per_run: int) -> list:
    """층 순서의 후보에서 고르게 최대 max_per_run개(첫째와 마지막 포함, 1개면 가운데)."""
    n = len(cands)
    if n <= max_per_run:
        return list(cands)
    if max_per_run == 1:
        return [cands[n // 2]]
    import numpy as np
    return [cands[int(i)] for i in np.unique(np.linspace(0, n - 1, max_per_run).round().astype(int))]


def map_acts(rec: dataset.Record) -> list[int]:
    """지도 결정마다의 막(0부터). 기록한 값이 있으면 그것, 없으면 그 결정 전에 보스를 치른 막의 수(3막은 2로 자른다)."""
    from . import exporter
    c = rec.core
    stored = rec.ext.get(MAP_ACT_NS)
    if stored is None:
        stored = (rec.ext.get(exporter.BANK_NS) or {}).get("act")
    if stored is not None:
        if len(stored) != c.n_map:
            raise BankError(f"{c.seed!r}: 막 배열 {len(stored)}개가 지도 결정 {c.n_map}개와 다르다")
        return [int(a) for a in stored]
    if not (c.enc_room and c.enc_act and c.enc_step0):
        raise BankError(f"{c.seed!r}: 막을 알 수 없다({MAP_ACT_NS}도 전투 요약도 없다. 확정한 뒤 다시 뽑는다)")
    bosses = [(s, a) for s, a, r in zip(c.enc_step0, c.enc_act, c.enc_room) if r == schema.Room.Boss]
    return [min(2, len({a for s, a in bosses if s < step})) for step in c.map_step]


@dataclass
class Bank:
    header: dict
    entries: list[dict]
    bypassed: list[str] = field(default_factory=list)      # 우회 사유로 통과시킨 평가·오염 시드
    override_reason: str | None = None
    source_fingerprint: str | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def to_bytes(self) -> bytes:
        """`hard_case.write_bank`와 같은 직렬화."""
        from . import exporter
        head = json.dumps(self.header, ensure_ascii=False, separators=(",", ":"))
        rows = (exporter.bank_line(e["seed"], e["actions"], e["floor"], e["act"], e["death_floor"]) for e in self.entries)
        return "".join(x + "\n" for x in (head, *rows)).encode()

    def to_legacy_jsonl(self, out: str | os.PathLike) -> int:
        """원자적으로 쓰고 항목 수를 돌려준다."""
        from . import dataset
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        tmp.write_bytes(self.to_bytes())
        os.replace(tmp, out)
        if self.override_reason is not None:
            dataset.write_json_atomic(out.with_name(out.name + ".manifest.json"),
                                      {"override": {"reason": self.override_reason, "seeds": self.bypassed},
                                       "source_fingerprint": self.source_fingerprint, "tainted": True})
        return len(self.entries)


def _header_from_tables(rec: dataset.Record) -> dict:
    """헤더 원문이 없는 데이터셋: 레코드의 엔진·인터페이스·관측 표에서 호환 키를 만든다."""
    iface = rec.iface
    engine = next((e for e in rec.meta.get("engines", ()) if e.get("id") == iface.get("engine")), {})
    obs = next((o for o in rec.meta.get("obs", ()) if o.get("id") == rec.core.obs), {})
    header = {"type": "header", "version": 1, "engine_commit": engine.get("engine_commit"),
              "adapter_source_sha256": engine.get("adapter_source_sha256"), "game_mode": iface.get("game_mode"),
              "ascension": iface.get("ascension"), "character": iface.get("character"), "route_summary": obs.get("route_summary")}
    if missing := sorted(k for k, v in header.items() if v is None):
        raise BankError(f"{rec.locator}: 은행 헤더를 만들 값이 데이터셋에 없다: {missing}")
    cuts = {}
    if iface.get("loop_cut"):
        cuts["loop_cut"] = True
    if iface.get("stall_turns"):
        cuts["stall_turns"] = iface["stall_turns"]
    return {**header, "cut_flags": cuts}


def select(ds: dataset.Dataset, *, floor_min: int | None = None, floor_max: int | None = None, max_per_run: int | None = None,
           producer: str | None = None, fork_ok_only: bool = False, override_reason: str | None = None,
           seed_pool_dir=None) -> Bank:
    """은행 뷰. 범위 인자를 비우면 scout 헤더의 값, 그것도 없으면 6–30층·런당 3개다.
    `fork_ok_only`는 `map_fork_ok`(확정 단계가 채운다)가 선 결정만 남긴다."""
    if override_reason is not None and not override_reason.strip():
        raise BankError("우회 사유가 비어 있다")
    try:
        guard = seedguard.SeedGuard(seed_pool_dir)
    except seedguard.SeedPoolUnavailable:
        if override_reason is None:                                       # 닫힘 실패
            raise
        guard = None
    is_eval = guard.is_eval if guard else seedguard.has_eval_prefix

    raw = ds.manifest.get(HEADER_KEY)
    header = json.loads(raw) if raw else None
    scout = (header or {}).get("scout") or {}
    limits = {"floor_min": floor_min, "floor_max": floor_max, "max_per_run": max_per_run}
    for name, default in (("floor_min", FLOOR_MIN), ("floor_max", FLOOR_MAX), ("max_per_run", MAX_PER_RUN)):
        if limits[name] is None:
            limits[name] = scout.get(name, default)
    lo, hi, per_run = limits["floor_min"], limits["floor_max"], limits["max_per_run"]
    if per_run < 1 or not 0 <= lo <= hi:
        raise BankError("max_per_run ≥ 1, 0 ≤ floor_min ≤ floor_max")

    counts = dict.fromkeys(("runs", "wins", "losses", "stuck", "errors"), 0)
    entries: list[dict] = []
    bypassed: set[str] = set()
    built: dict | None = None
    for rec in ds.iter():
        c = rec.core
        if c.kind != schema.Kind.RUN or (producer is not None and rec.arm != producer):
            continue
        if c.flags & (schema.F_EVAL_SEED | schema.F_TAINTED) or c.seed_class == schema.SeedClass.EVAL or is_eval(c.seed):
            if override_reason is None:
                raise seedguard.EvalSeedError(f"평가 시드·오염 행은 은행으로 내보낼 수 없다: {c.seed!r}")
            bypassed.add(c.seed)
        if header is None:
            mine = _header_from_tables(rec)
            if built is not None and mine != built:
                raise BankError(f"{ds.path}: 인터페이스가 다른 런이 섞였다. producer로 나눠 뽑는다")
            built = mine
        if c.result == schema.Result.ERROR:
            counts["errors"] += 1
            continue
        counts["runs"] += 1
        counts["wins"] += c.result == schema.Result.WIN
        counts["losses"] += c.result == schema.Result.LOSS
        counts["stuck"] += c.result in (schema.Result.STUCK, schema.Result.TRUNCATED)
        if c.result != schema.Result.LOSS:
            continue
        if c.origin.kind != schema.OriginKind.SEED or rec.ctl:
            continue                              # 은행 항목은 시드와 행동만으로 재생해야 한다
        if rec.actions is None or c.flags & schema.F_NO_TAPE:
            raise BankError(f"{c.seed!r}: 행동 열이 없어 접두를 만들 수 없다(trace = \"full\"로 기록한 데이터셋이 필요하다)")
        if not c.n_map:
            continue
        acts = map_acts(rec)
        cands = [j for j, (step, floor) in enumerate(zip(c.map_step, c.map_floor))
                 if lo <= floor <= hi and step < len(rec.actions) and (not fork_ok_only or c.fork_ok(j))]
        entries += [{"seed": c.seed, "actions": [int(a) for a in rec.actions[:c.map_step[j]]], "floor": int(c.map_floor[j]),
                     "act": acts[j], "death_floor": int(c.floor)} for j in select_snapshots(cands, per_run)]
    entries.sort(key=lambda e: (e["seed"], len(e["actions"])))
    if header is None:
        if built is None:
            raise BankError(f"{ds.path}: 런이 없다")
        header = built
    elif "scout" in header:
        header = {**header, "scout": {**header["scout"], **limits, **counts, "snapshots": len(entries)}}
    return Bank(header, entries, sorted(bypassed), override_reason, ds.fingerprint)


def export_bank(ds: dataset.Dataset, out: str | os.PathLike, *, override_reason: str | None = None, seed_pool_dir=None,
                **limits) -> int:
    """`export bank`. 은행에서 가져온 데이터셋은 원본을 되만들고(Slice 1), 그 밖에는 `select` 뷰를 쓴다. 항목 수를 돌려준다."""
    from . import exporter
    if ds.manifest.get("import_bank"):
        if any(v is not None for v in limits.values()):
            raise BankError("가져온 은행은 원본 그대로 내보낸다(층·개수 인자를 쓰지 않는다)")
        return exporter.export_bank(ds, out, override_reason=override_reason, seed_pool_dir=seed_pool_dir)
    return select(ds, override_reason=override_reason, seed_pool_dir=seed_pool_dir, **limits).to_legacy_jsonl(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sts2trace.bank", description="트레이스 → hard-case 은행 v1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export")
    p.add_argument("path")
    p.add_argument("out")
    p.add_argument("--floor-min", type=int)
    p.add_argument("--floor-max", type=int)
    p.add_argument("--max-per-run", type=int)
    p.add_argument("--allow-eval-seeds", metavar="사유", help="평가 시드 가드 우회(곁 매니페스트에 남는다)")
    p.add_argument("--seed-pool-dir")
    a = ap.parse_args(argv)
    from . import dataset, exporter
    try:
        n = export_bank(dataset.open_dataset(a.path), a.out, override_reason=a.allow_eval_seeds, seed_pool_dir=a.seed_pool_dir,
                        floor_min=a.floor_min, floor_max=a.floor_max, max_per_run=a.max_per_run)
    except (BankError, exporter.ExportError, seedguard.SeedGuardError, FileNotFoundError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"entries": n, "out": a.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
