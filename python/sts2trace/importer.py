"""가져오기: 기존 기록을 읽어 새 데이터셋을 만든다. 원본은 바꾸지 않는다(설계서 6.3절).

- `import_eval`: `sts2eval.run/1` 샤드 JSONL(디렉터리 또는 파일). 행동 열이 없는 기록은 `no_tape` 요약 전용이 된다.
- `import_bank`: hard-case 은행 v1. 한 런의 접두들은 가장 긴 접두 하나와 `map_step`으로 합쳐 중복 저장을 없앤다.

둘 다 끝에 되읽어 내보낸 결과가 원본과 같은지 확인한다(`verify`). 옆의 임시 디렉터리에서 만들고 전부 통과해야
`out`으로 이름을 바꾸므로, 실패한 가져오기는 반쪽 데이터셋을 남기지 않는다.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import dataset, exporter, ext as extmod, schema
from .exporter import BANK_NS, IMPORT_NS, SEARCH_ENC_KEYS, SEARCH_NS
from .schema import Cause, Outcome, Result, RunCore

KEY_FIELDS = ("arm", "seed", "asc", "character", "parent", "tag", "kind")      # sts2eval.sink.KEY_FIELDS
_NO_FLUSH = float("inf")


class ImportFailed(RuntimeError):
    pass


@contextmanager
def _staging(out: str | os.PathLike) -> Iterator[tuple[Path, Path]]:
    """(최종 경로, 임시 디렉터리). 본문이 끝까지 돌면 임시 디렉터리가 최종 경로가 되고, 예외면 지운다."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ImportFailed(f"{out}: 이미 있다. 가져오기는 새 디렉터리에 쓴다")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.{os.getpid()}.partial"
    tmp.mkdir()
    try:
        yield out, tmp
        os.replace(tmp, out)                        # 빈 디렉터리 위로도 옮겨진다
    finally:
        shutil.rmtree(tmp, ignore_errors=True)      # 성공했으면 이미 없다


# ------------------------------------------------------------------ sts2eval ----

def read_eval(path: str | os.PathLike) -> tuple[list[dict], dict | None]:
    """(키 중복을 거른 기록, 매니페스트). 끝줄이 잘렸으면 건너뛴다(`sink.read_runs`와 같은 규칙)."""
    path = Path(path)
    manifest = None
    if path.is_dir():
        shards = sorted((path / "runs").glob("*.jsonl"))
        if (path / "manifest.json").is_file():
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    else:
        shards = [path]
    if not shards:
        raise ImportFailed(f"{path}: 읽을 JSONL이 없다")
    seen: dict[str, dict] = {}
    for p in shards:
        lines = p.read_bytes().split(b"\n")
        if lines.pop():
            warnings.warn(f"{p}: 개행으로 끝나지 않는 끝줄을 건너뛴다", stacklevel=2)
        for n, line in enumerate(lines, 1):
            try:
                r = json.loads(line)
            except ValueError:
                raise ImportFailed(f"{p}:{n}: JSON이 아니다") from None
            if r.get("schema") != exporter.EVAL_SCHEMA:
                raise ImportFailed(f"{p}:{n}: {exporter.EVAL_SCHEMA} 기록이 아니다")
            key = schema.dumps({k: r["key"].get(k) for k in KEY_FIELDS})
            if key in seen:
                if r.get("trace", {}).get("hash") != seen[key].get("trace", {}).get("hash"):
                    warnings.warn(f"{p}:{n}: 중복 키의 궤적 해시가 다르다: {key}", stacklevel=2)
                continue
            seen[key] = r
    return list(seen.values()), manifest


def _int(v: object, lo: int = 0, hi: int = 2**31 - 1) -> int | None:
    return v if type(v) is int and lo <= v <= hi else None


def _classify(result: dict, death: object) -> tuple[int, int]:
    err = result.get("err") or ""
    if result.get("win"):
        return Result.WIN, Cause.VICTORY
    for pattern, cause in ((r"단일 전투 \d+스텝 초과", Cause.FIGHT_CAP), (r"\d+스텝 초과|^step cap$", Cause.STEP_CAP),
                           (r"초 초과|^time cap$", Cause.TIME_CAP)):
        if re.search(pattern, err):
            return Result.TRUNCATED, cause
    if result.get("stuck"):
        if not err or "정체" in err:
            return Result.STUCK, Cause.ENGINE_STUCK
        return Result.ERROR, Cause.ENGINE_ERROR
    if err:
        return Result.ERROR, Cause.ENGINE_ERROR
    if isinstance(death, dict):
        return Result.LOSS, Cause.DEATH_OTHER if death.get("tag") == "non-combat" else Cause.DEATH_COMBAT
    return Result.LOSS, Cause.CAUSE_UNSET


def _fill_combats(c: RunCore, combats: list[dict]) -> dict:
    """전투 기록을 병렬 배열로. `search.ad/1`의 전투별 값을 돌려준다."""
    def get(x: dict, *names: str):
        return next((x[n] for n in names if x.get(n) is not None), None)

    aliases = {"hp": ("hp", "hp0")}
    for key, name in exporter.COMBAT_ARRAYS:
        values = [_int(get(x, *aliases.get(key, (key,))), -(2**31) if name in ("enc_hp0", "enc_hp1", "enc_max_hp") else 0)
                  for x in combats]
        if any(v is not None for v in values):
            setattr(c, name, [v or 0 for v in values])
    if any(x.get("room") for x in combats):
        c.enc_room = [int(schema.Room.__members__.get(str(x.get("room")), schema.Room.UNKNOWN)) for x in combats]
    ids = [get(x, "encounter", "enc") for x in combats]
    if any(ids):
        c.enc_id = [extmod.canon("ENCOUNTER", str(i)) if i else "" for i in ids]
    return {k: [x.get(k) for x in combats] for k in SEARCH_ENC_KEYS if any(k in x for x in combats)}


def eval_to_trace(r: dict, hook_versions: dict) -> tuple[RunCore, list[int] | None, dict]:
    """`sts2eval.run/1` 기록 하나의 (요약, 행동, 확장)."""
    result, trace, hooks = r.get("result") or {}, r.get("trace") or {}, r.get("hooks") or {}
    c = RunCore()
    c.result, c.cause = map(int, _classify(result, r.get("death")))
    c.err = result.get("err") if isinstance(result.get("err"), str) else ""
    c.act, c.floor = _int(result.get("act")), _int(result.get("floor"))
    pos = result.get("pos")
    if isinstance(pos, list) and len(pos) == 3 and all(_int(x) is not None for x in pos):
        c.floor_in_act, c.boss_ord = pos[1], pos[2]
    secs = result.get("secs")
    if isinstance(secs, (int, float)):
        c.secs = struct.unpack("<f", struct.pack("<f", secs))[0]

    ext: dict = {}
    for name, value in hooks.items():
        if name not in ("diagnostics", "search"):
            ext[f"hook.{name}/{int(hook_versions.get(name, 1))}"] = value
    search = {}
    diag = hooks.get("diagnostics")
    combats = diag.get("combats") if isinstance(diag, dict) else None
    if isinstance(diag, dict) and set(diag) - {"combats"}:
        ext["hook.diagnostics/1"] = diag                     # 모르는 항목이 있으면 원문도 남긴다
    if combats and all(isinstance(x, dict) for x in combats):
        if per_enc := _fill_combats(c, combats):
            search["enc"] = per_enc
    if "search" in hooks:
        search["run"] = hooks["search"]
    if search:
        ext[SEARCH_NS] = search

    if c.result == Result.WIN:
        c.death_enc = 0
    elif c.cause == Cause.DEATH_OTHER:
        c.death_enc = -1
    if combats and c.n_enc:
        n = c.n_enc
        outcome = [int(Outcome.WIN)] * n
        last = combats[-1]
        if c.result == Result.LOSS:
            if last.get("floor") == result.get("floor") and c.cause != Cause.DEATH_OTHER:
                outcome[-1], c.death_enc, c.cause = int(Outcome.DEATH), n, int(Cause.DEATH_COMBAT)
            else:
                c.death_enc, c.cause = -1, int(Cause.DEATH_OTHER)
        elif c.result != Result.WIN:
            outcome[-1] = int(Outcome.INCOMPLETE if last.get("hp1") is None else Outcome.UNKNOWN)
        c.enc_outcome = outcome

    actions = trace.get("actions")
    c.steps = _int(trace.get("n")) if actions is None else len(actions)
    c.steps = c.steps if c.steps is not None else (_int(result.get("steps")) or 0)
    if isinstance(trace.get("hash"), str):
        c.tape_hash = schema.hex_u64(trace["hash"])
        if actions is not None and schema.tape_hash(actions) != c.tape_hash:
            raise ImportFailed(f"{r['key']}: trace.hash가 행동 열과 맞지 않는다")
    return c, None if actions is None else [int(a) for a in actions], ext


def _eval_tables(records: list[dict], manifest: dict | None) -> dict:
    identity = (manifest or {}).get("identity") or {}
    game_mode = ((manifest or {}).get("spec") or {}).get("game_mode")
    contract = (manifest or {}).get("contract") or {}
    engine = identity.get("engine") or {}
    backends = sorted({str((r.get("prov") or {}).get("backend")) for r in records})
    engines, ifaces, obs = [], [], []
    if engine:
        hello = engine.get("hello") or {}
        keep = ("engine_commit", "adapter_source_sha256", "vocab_sha256", "tables_sha256", "game_version", "headless_sha256",
                "sts2_sha256")
        rust = bool(hello)
        engines.append({"id": 0, "impl": "rust" if rust else "csharp",
                        **{k: v for k, v in {**engine, **hello}.items() if k in keep}})
    if contract:
        if not engines:
            engines.append({"id": 0})
        first = records[0]["key"] if records else {}
        rust = backends == ["rust-eval"] or backends == ["rust"] or bool(engine.get("hello"))
        ifaces.append({"id": 0, "engine": 0, "kind": "ad_host/2" if rust else "cs_headless/1",
                       "character": contract.get("character"), "ascension": first.get("asc"), "game_mode": game_mode,
                       **{k: contract.get(k) for k in ("loop_cut", "stall_turns", "auto_gold")}})
        obs.append({"id": 0, "obs_format": contract.get("obs_format"), "route_summary": contract.get("route_summary")})
    producers = []
    for arm in dict.fromkeys(r["key"]["arm"] for r in records):
        row = {"arm": arm}
        for src, dest in (("policy", "policy"), ("contract", "contract_fp"), ("limits", "limits"), ("hooks", "hooks")):
            if src in identity:
                row[dest] = identity[src]
        producers.append(row)
    return {"engines": engines, "ifaces": ifaces, "obs": obs, "producers": producers}


def import_eval(src: str | os.PathLike, out: str | os.PathLike, *, name: str | None = None, model_cards: dict | None = None,
                seed_policy: dict | None = None, block_runs: int = 256, level: int = 19, verify: bool = True,
                seed_pool_dir=None) -> dict:
    """`model_cards`: {arm: model_card}, `seed_policy`: `{pools, seed_set_id, seed_list_sha256}` 등."""
    with _staging(out) as (final, tmp):
        stats = _import_eval(src, tmp, name=name or final.name, model_cards=model_cards, seed_policy=seed_policy,
                             block_runs=block_runs, level=level, verify=verify, seed_pool_dir=seed_pool_dir)
    return dict(stats, out=str(final))


def _import_eval(src, out: Path, *, name, model_cards, seed_policy, block_runs, level, verify, seed_pool_dir) -> dict:
    records, manifest = read_eval(src)
    tables = _eval_tables(records, manifest)
    for row in tables["producers"]:
        if model_cards and row["arm"] in model_cards:
            row["model_card"] = model_cards[row["arm"]]
    provs: dict[str, int] = {}
    for r in records:
        provs.setdefault(schema.dumps(r.get("prov")), len(provs))
    prov_list = [json.loads(p) for p in provs]
    extra = {"import_provs": prov_list, "import_source": {"format": exporter.EVAL_SCHEMA, "runs": len(records)}}
    if manifest:
        extra["import_manifest"] = manifest
    hook_versions = ((manifest or {}).get("identity") or {}).get("hooks") or {}
    game_mode = int(((manifest or {}).get("spec") or {}).get("game_mode") == "dread")

    with dataset.Writer(out, purpose="eval", name=name, seed_policy=seed_policy, extra=extra, block_runs=block_runs,
                        block_bytes=1 << 22, flush_s=_NO_FLUSH, level=level, seed_pool_dir=seed_pool_dir, **tables) as w:
        for r in records:
            core, actions, ext = eval_to_trace(r, hook_versions)
            core.game_mode = game_mode
            key = r["key"]
            # 되만들 때 보이는 그대로의 코어로 patch를 계산한다
            view = RunCore(**{**core.__dict__, "seed": key["seed"], "ascension": key.get("asc") or 0,
                              "character": key.get("character") or "",
                              "kind": int(schema.Kind.COMBAT if key.get("kind") == "combat" else schema.Kind.RUN),
                              "tag": b"" if key.get("tag") is None else schema.dumps(key["tag"]).encode(),
                              "flags": core.flags | (schema.F_NO_TAPE if actions is None else 0)})
            p = provs[schema.dumps(r.get("prov"))]
            normalized = json.loads(schema.dumps(ext))            # 저장 뒤 읽히는 값(튜플 → 목록 등)
            base = exporter.eval_base(view, actions, normalized, key["arm"], prov_list[p])
            patch = exporter.diff(base, r)
            ext[IMPORT_NS] = {"p": p, **({"patch": patch} if patch else {})}
            w.add(key={**key, "asc": view.ascension, "character": view.character, "kind": view.kind}, actions=actions,
                  core=core, ext=ext)
    stats = {"runs": len(records), "no_tape": sum("actions" not in (r.get("trace") or {}) for r in records)}
    if verify:
        ds = dataset.open_dataset(out)
        got = list(exporter.eval_lines(ds))
        want = [schema.dumps(r) for r in records]
        if got != want:
            bad = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            raise ImportFailed(f"왕복 검증 실패: {len(want)}건 중 {bad}번째부터 다르다")
        stats["verified"] = True
    return stats


# ------------------------------------------------------------------ 은행 ----

def read_bank(path: str | os.PathLike) -> tuple[str, dict, list[tuple[str, dict]]]:
    """(헤더 원문, 헤더, [(항목 원문, 항목)]). 개행 없는 끝줄(쓰는 중)은 버린다."""
    lines = Path(path).read_bytes().split(b"\n")
    if lines.pop():
        warnings.warn(f"{path}: 개행으로 끝나지 않는 끝줄을 버린다", stacklevel=2)
    if not lines:
        raise ImportFailed(f"{path}: 헤더 행이 없다")
    rows = []
    for n, raw in enumerate(lines, 1):
        try:
            text = raw.decode()
            value = json.loads(text)
        except ValueError:
            raise ImportFailed(f"{path}:{n}: JSON이 아니다") from None
        rows.append((text, value))
    header_line, header = rows[0]
    if not (isinstance(header, dict) and header.get("type") == "header" and header.get("version") == 1):
        raise ImportFailed(f"{path}: 첫 행이 version 1 헤더가 아니다")
    ints = lambda *xs: all(type(x) is int and x >= 0 for x in xs)
    for n, (_, e) in enumerate(rows[1:], 2):
        if not (isinstance(e, dict) and set(e) == {"seed", "actions", "floor", "act", "death_floor"}
                and isinstance(e["seed"], str) and e["seed"] and isinstance(e["actions"], list)
                and ints(*e["actions"], e["floor"], e["act"], e["death_floor"]) and e["act"] <= 2):
            raise ImportFailed(f"{path}:{n}: 잘못된 은행 항목")
    return header_line, header, rows[1:]


def _group(entries: list[tuple[str, dict]]) -> list[list[tuple[int, str, dict]]]:
    """같은 런(시드, 사망 층, 접두가 서로 이어짐)의 항목을 묶는다."""
    groups: dict[tuple[str, int], list[list]] = {}
    for i, (raw, e) in enumerate(entries):
        a = e["actions"]
        for g in groups.setdefault((e["seed"], e["death_floor"]), []):
            longest = g[0]
            n = min(len(longest), len(a))
            if longest[:n] == a[:n]:
                if len(a) > len(longest):
                    g[0] = a
                g[1].append((i, raw, e))
                break
        else:
            groups[e["seed"], e["death_floor"]].append([a, [(i, raw, e)]])
    return [g[1] for gs in groups.values() for g in gs]


def import_bank(src: str | os.PathLike, out: str | os.PathLike, *, name: str | None = None, block_runs: int = 256,
                level: int = 19, verify: bool = True, seed_pool_dir=None) -> dict:
    """평가 시드가 하나라도 있으면(또는 시드 풀을 못 읽으면) 예외다."""
    with _staging(out) as (final, tmp):
        stats = _import_bank(src, tmp, name=name or final.name, block_runs=block_runs, level=level, verify=verify,
                             seed_pool_dir=seed_pool_dir)
    return dict(stats, out=str(final))


def _import_bank(src, out: Path, *, name, block_runs, level, verify, seed_pool_dir) -> dict:
    header_line, header, entries = read_bank(src)
    cuts = header.get("cut_flags") or {}
    scout = header.get("scout") or {}
    engines = [{"id": 0, "impl": "rust", "engine_commit": header.get("engine_commit"),
                "adapter_source_sha256": header.get("adapter_source_sha256")}]
    ifaces = [{"id": 0, "engine": 0, "kind": "ad_host/2", "character": header.get("character"),
               "ascension": header.get("ascension"), "game_mode": header.get("game_mode"),
               "loop_cut": cuts.get("loop_cut"), "stall_turns": cuts.get("stall_turns")}]
    obs = [{"id": 0, "route_summary": header.get("route_summary")}]
    arm = "hard_case_scout"
    producers = [{"arm": arm, "policy": {"sha256": scout.get("ckpt_sha256"), "weights": scout.get("weights"),
                                         "precision": scout.get("precision")}}]
    extra = {"import_bank": {"header_line": header_line, "entries": len(entries)}}
    mode = schema.GAME_MODES.index(header["game_mode"]) if header.get("game_mode") in schema.GAME_MODES else 0

    groups = _group(entries)
    counts: dict[str, int] = {}
    with dataset.Writer(out, purpose="scout", name=name, engines=engines, ifaces=ifaces, obs=obs, producers=producers,
                        extra=extra, block_runs=block_runs, block_bytes=1 << 22, flush_s=_NO_FLUSH, level=level,
                        seed_pool_dir=seed_pool_dir) as w:
        for group in sorted(groups, key=lambda g: g[0][0]):
            group = sorted(group, key=lambda x: (len(x[2]["actions"]), x[0]))
            longest = group[-1][2]["actions"]
            seed, death_floor = group[0][2]["seed"], group[0][2]["death_floor"]
            k = counts[seed] = counts.get(seed, -1) + 1
            core = RunCore(result=int(Result.LOSS), floor=death_floor, game_mode=mode,
                           map_step=[len(e["actions"]) for _, _, e in group], map_floor=[e["floor"] for _, _, e in group])
            info: dict = {"line": [i for i, _, _ in group], "act": [e["act"] for _, _, e in group]}
            raws = {str(j): raw for j, (_, raw, e) in enumerate(group)
                    if raw != exporter.bank_line(e["seed"], e["actions"], e["floor"], e["act"], e["death_floor"])}
            if raws:
                info["raw"] = raws
            w.add(key={"arm": arm, "seed": seed, "asc": header.get("ascension") or 0, "character": header.get("character") or "",
                       "tag": {"bank_group": k} if k else None, "kind": "run"},
                  actions=longest, core=core, ext={BANK_NS: info})
    stats = {"entries": len(entries), "runs": len(groups)}
    if verify:
        data, _ = exporter.bank_bytes(dataset.open_dataset(out), seed_pool_dir=seed_pool_dir)
        source = Path(src).read_bytes()
        if data != source[:source.rfind(b"\n") + 1]:
            raise ImportFailed("왕복 검증 실패: 되만든 은행이 원본과 바이트가 다르다")
        stats["verified"] = True
    return stats
