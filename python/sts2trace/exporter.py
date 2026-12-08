"""내보내기: `.s2t` → `sts2eval.run/1` JSONL, hard-case 은행 v1 JSONL(설계서 6.3–6.4절, G1-3).

평가 기록은 코어·행동·확장에서 되만든 뒤, 되만들 수 없는 차이만 담은 `x.sts2trace.import/1`의 patch를 적용한다.
은행은 학습 소비 경로다: 평가 시드·오염 행은 거부한다. 우회는 사유를 적는 인자뿐이고 곁 매니페스트에 남는다.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

from . import dataset, ext as extmod, schema, seedguard

EVAL_SCHEMA = "sts2eval.run/1"
IMPORT_NS = "x.sts2trace.import/1"
BANK_NS = "x.sts2trace.bank/1"
SEARCH_NS = "search.ad/1"
SEARCH_ENC_KEYS = ("searches", "changed", "search_ms")
# 전투 기록의 키 ↔ 병렬 배열
COMBAT_ARRAYS = (("hp", "enc_hp0"), ("hp1", "enc_hp1"), ("decisions", "enc_steps"), ("max_hp", "enc_max_hp"),
                 ("potions", "enc_pots0"), ("deck", "enc_deck"), ("relics", "enc_relics"), ("upgrades", "enc_upgrades"),
                 ("act", "enc_act"), ("floor", "enc_floor"))
_STUCK = (schema.Result.STUCK, schema.Result.TRUNCATED, schema.Result.ERROR)


class ExportError(RuntimeError):
    pass


# ------------------------------------------------------------------ patch ----

def same(a: object, b: object) -> bool:
    """JSON 값의 형까지 같은 동치(1 ≠ 1.0 ≠ true)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float):
        return repr(a) == repr(b)
    return a == b


def diff(base: object, target: object) -> dict | None:
    """`apply(base, diff(base, target)) == target`. 같으면 None."""
    if same(base, target):
        return None
    if isinstance(base, dict) and isinstance(target, dict):
        out: dict = {}
        changed = {k: d for k in base.keys() & target.keys() if (d := diff(base[k], target[k])) is not None}
        if changed:
            out["d"] = changed
        if added := {k: target[k] for k in target.keys() - base.keys()}:
            out["a"] = added
        if removed := sorted(base.keys() - target.keys()):
            out["x"] = removed
        return out
    if isinstance(base, list) and isinstance(target, list) and len(base) == len(target):
        return {"l": {str(i): d for i, (a, b) in enumerate(zip(base, target)) if (d := diff(a, b)) is not None}}
    return {"v": target}


def apply(base: object, patch: dict | None) -> object:
    if patch is None:
        return base
    if "v" in patch:
        return patch["v"]
    if "l" in patch:
        out = list(base)
        for i, d in patch["l"].items():
            out[int(i)] = apply(out[int(i)], d)
        return out
    out = {k: v for k, v in base.items() if k not in patch.get("x", ())}
    for k, d in patch.get("d", {}).items():
        out[k] = apply(out[k], d)
    out.update(patch.get("a", {}))
    return out


# ------------------------------------------------------------------ sts2eval ----

def _combats(core: schema.RunCore, search: dict) -> list[dict]:
    out = []
    per_enc = search.get("enc", {})
    for j in range(core.n_enc):
        c: dict = {}
        if core.enc_room:
            c["room"] = schema.Room(core.enc_room[j]).name if core.enc_room[j] in schema.Room._value2member_map_ else None
        if core.enc_id:
            c["encounter"] = extmod.bare(core.enc_id[j]) if core.enc_id[j] else None
        for key, name in COMBAT_ARRAYS:
            if values := getattr(core, name):
                c[key] = values[j]
        if "hp" in c and "hp1" in c:
            c["hp_lost"] = c["hp"] - c["hp1"]
        for key in SEARCH_ENC_KEYS:
            if key in per_enc:
                c[key] = per_enc[key][j]
        out.append(c)
    return out


def eval_base(core: schema.RunCore, actions, ext: dict, arm: str, prov: dict) -> dict:
    """코어·행동·확장만으로 만든 `sts2eval.run/1` 기록(patch 적용 전)."""
    tag = json.loads(core.tag) if core.tag else None
    key = {"arm": arm, "seed": core.seed, "asc": core.ascension, "character": core.character, "parent": None, "tag": tag,
           "kind": "run" if core.kind == schema.Kind.RUN else "combat"}
    result = {"win": core.result == schema.Result.WIN, "stuck": core.result in _STUCK, "err": core.err or None,
              "floor": core.floor, "act": core.act, "steps": core.steps,
              "secs": None if core.secs is None else round(core.secs, 3)}
    if core.floor_in_act is not None:
        result["pos"] = [core.act, core.floor_in_act, core.boss_ord]
    trace = {"hash": None if core.tape_hash is None else schema.u64_hex(core.tape_hash), "n": core.steps}
    if actions is not None and not core.flags & schema.F_NO_TAPE:
        trace["actions"] = [int(a) for a in actions]
    hooks = {ns[5:].rsplit("/", 1)[0]: value for ns, value in ext.items() if ns.startswith("hook.")}
    search = ext.get(SEARCH_NS) or {}
    if "run" in search:
        hooks["search"] = search["run"]
    combats = _combats(core, search)
    if combats:
        hooks["diagnostics"] = {"combats": combats}
    death = None
    if core.cause == schema.Cause.DEATH_COMBAT and core.death_enc and 0 < core.death_enc <= len(combats):
        c = combats[core.death_enc - 1]
        death = {"room": c.get("room"), "act": c.get("act"), "floor": c.get("floor"), "enc": c.get("encounter"),
                 "tag": f"{c.get('room')}:{c.get('act')}"}
    elif core.cause == schema.Cause.DEATH_OTHER:
        death = {"tag": "non-combat", "floor": core.floor}
    return {"schema": EVAL_SCHEMA, "key": key, "result": result, "death": death, "trace": trace, "prov": prov, "hooks": hooks}


def eval_record(rec: dataset.Record) -> dict:
    """런 하나의 `sts2eval.run/1` 기록. 가져온 기록이면 원본과 정규형이 같다."""
    info = rec.ext.get(IMPORT_NS)
    if info is None:             # 가져온 것이 아닌 네이티브 기록
        prov = {"spec": rec.meta.get("dataset_fingerprint"), "worker": rec.core.worker, "driver": "s2t",
                "backend": rec.iface.get("kind")}
    else:
        prov = rec.meta.get("import_provs", [{}])[info["p"]]
    base = eval_base(rec.core, rec.actions, rec.ext, rec.arm, prov)
    return apply(base, info.get("patch")) if info else base


def eval_lines(ds: dataset.Dataset) -> Iterator[str]:
    for rec in ds.iter():
        yield schema.dumps(eval_record(rec))


def export_eval(ds: dataset.Dataset, out_dir: str | os.PathLike) -> int:
    """`<out>/runs/w000.jsonl`과 (가져온 원본에 있었으면) `<out>/manifest.json`. 런 수를 돌려준다."""
    out = Path(out_dir)
    path = out / "runs" / "w000.jsonl"
    if path.exists():
        raise ExportError(f"이미 있는 출력: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for line in eval_lines(ds):
            f.write(line + "\n")
            n += 1
    if manifest := ds.manifest.get("import_manifest"):
        dataset.write_json_atomic(out / "manifest.json", manifest)
    return n


# ------------------------------------------------------------------ 은행 ----

def bank_line(seed: str, actions: list[int], floor: int, act: int, death_floor: int) -> str:
    return json.dumps({"seed": seed, "actions": actions, "floor": floor, "act": act, "death_floor": death_floor},
                      ensure_ascii=False, separators=(",", ":"))


def bank_bytes(ds: dataset.Dataset, *, override_reason: str | None = None, seed_pool_dir=None) -> tuple[bytes, list[str]]:
    """(은행 파일 바이트, 우회로 내보낸 평가·오염 시드). 헤더는 가져온 원문 그대로다."""
    bank = ds.manifest.get("import_bank")
    if not bank:
        raise ExportError(f"{ds.path}: 은행에서 가져온 데이터셋이 아니다(`bank.select`는 Slice 2)")
    if override_reason is not None and not override_reason.strip():
        raise ExportError("우회 사유가 비어 있다")
    try:
        guard = seedguard.SeedGuard(seed_pool_dir)
    except seedguard.SeedPoolUnavailable:
        if override_reason is None:                                                       # 닫힘 실패
            raise
        guard = None
    is_eval = guard.is_eval if guard else seedguard.has_eval_prefix
    rows: dict[int, str] = {}
    bypassed: set[str] = set()
    for rec in ds.iter():
        c, info = rec.core, rec.ext.get(BANK_NS)
        if info is None:
            raise ExportError(f"{rec.locator}: 은행 항목이 아닌 레코드")
        if c.flags & (schema.F_EVAL_SEED | schema.F_TAINTED) or c.seed_class == schema.SeedClass.EVAL or is_eval(c.seed):
            if override_reason is None:
                raise seedguard.EvalSeedError(f"평가 시드·오염 행은 은행으로 내보낼 수 없다: {c.seed!r}")
            bypassed.add(c.seed)
        for j, (line, act) in enumerate(zip(info["line"], info["act"])):
            raw = info.get("raw", {}).get(str(j))
            rows[line] = raw if raw is not None else bank_line(c.seed, [int(a) for a in rec.actions[:c.map_step[j]]],
                                                               c.map_floor[j], act, c.floor)
    if sorted(rows) != list(range(bank["entries"])):
        raise ExportError(f"{ds.path}: 은행 항목 {len(rows)}건이 원본 {bank['entries']}건과 다르다")
    text = "".join(x + "\n" for x in [bank["header_line"], *(rows[i] for i in range(len(rows)))])
    return text.encode(), sorted(bypassed)


def export_bank(ds: dataset.Dataset, out: str | os.PathLike, *, override_reason: str | None = None, seed_pool_dir=None) -> int:
    data, bypassed = bank_bytes(ds, override_reason=override_reason, seed_pool_dir=seed_pool_dir)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    if override_reason is not None:
        dataset.write_json_atomic(out.with_name(out.name + ".manifest.json"),
                                  {"override": {"reason": override_reason, "seeds": bypassed},
                                   "source_fingerprint": ds.fingerprint, "tainted": True})
    return data.count(b"\n") - 1
