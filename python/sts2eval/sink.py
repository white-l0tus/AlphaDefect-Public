"""런 기록 `sts2eval.run/1`의 샤드 JSONL 쓰기와 단일 디렉터리 재개(설계서 4.7절, 부록 B, 불변식 I-10).

- 런 하나가 한 줄이다. 한 줄은 `O_APPEND` 파일에 `os.write` 한 번으로 쓰고(원자적 추가), `fsync_s`초마다 `fsync`한다.
- 재개할 때 자기 샤드의 마지막 줄이 개행으로 끝나지 않거나 JSON으로 읽히지 않으면 그 줄만 잘라 낸다. 중간 줄 파손은 예외다.
- 재개는 매니페스트의 `identity`(체크포인트·가중치 변형·계약·엔진·정밀도·arm·한도·훅 버전)가 같을 때만 허용한다.
- 이미 기록된 키는 `has`로 건너뛰고, 같은 키를 두 번 쓰면 예외다(중복 0).
- `TraceSink`(기본 꺼짐)는 같은 기록을 S2T 세그먼트(`.s2t`)에도 쓴다(트레이스 설계서 6.4절). JSONL은 꺼졌을 때와 같다.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

SCHEMA = "sts2eval.run/1"
MANIFEST_SCHEMA = "sts2eval.manifest/1"
KEY_FIELDS = ("arm", "seed", "asc", "character", "parent", "tag", "kind")
TRACE_MODES = ("off", "summary", "full")      # summary: 코어 요약과 확장만(행동 열 없음)


class ResumeMismatch(RuntimeError):
    """같은 출력 디렉터리에 다른 조건으로 이어 쓰려 했다(I-10). 새 디렉터리를 써야 한다."""


class DuplicateRecord(RuntimeError):
    """이미 기록된 키를 다시 쓰려 했다."""


class CorruptShard(RuntimeError):
    """샤드 중간 줄이 JSON이 아니다(잘린 끝줄이 아닌 파손)."""


def _dumps(x: object) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(x: object) -> str:
    """정렬 JSON의 blake2b 8바이트(16진 16자). 계약 지문(설계서 4.2절)과 같은 규칙."""
    return hashlib.blake2b(_dumps(x).encode(), digest_size=8).hexdigest()


def key_id(key: dict) -> str:
    """기록 키의 정규 문자열. `tag`가 딕셔너리여도 해시 가능한 키가 된다."""
    return _dumps({k: key.get(k) for k in KEY_FIELDS})


def trace_hash(actions: Iterable[int]) -> str:
    h = hashlib.blake2b(digest_size=8)
    for a in actions:
        h.update(int(a).to_bytes(4, "little", signed=True))
    return h.hexdigest()


def make_record(key: dict, result: dict, actions: list[int], *, prov: dict, hooks: dict, keep_actions: bool = False,
                death: object = None) -> dict:
    trace = {"hash": trace_hash(actions), "n": len(actions), **({"actions": list(map(int, actions))} if keep_actions else {})}
    return {"schema": SCHEMA, "key": {k: key.get(k) for k in KEY_FIELDS}, "result": result, "death": death,
            "trace": trace, "prov": prov, "hooks": hooks}


def _flatten(x: object, pre: str = "") -> dict[str, object]:
    if isinstance(x, dict):
        out: dict[str, object] = {}
        for k, v in x.items():
            out.update(_flatten(v, f"{pre}.{k}" if pre else str(k)))
        return out
    return {pre: x}


def identity_diff(a: dict, b: dict) -> list[str]:
    """두 identity의 다른 필드 경로(짝비교·재개 오류 보고용)."""
    fa, fb = _flatten(a), _flatten(b)
    return sorted(k for k in fa.keys() | fb.keys() if fa.get(k, ...) != fb.get(k, ...))


def _write_json_atomic(path: Path, obj: object) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _repair(path: Path) -> int:
    """잘린 끝줄을 잘라 낸다. 잘라 낸 바이트 수를 돌려준다."""
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1            # 개행으로 끝나지 않는 꼬리는 버린다
    if keep:
        prev = data.rfind(b"\n", 0, keep - 1) + 1
        try:
            json.loads(data[prev:keep])
        except ValueError:                   # 마지막 완결 줄도 JSON이 아니면 그 줄만 버린다
            keep = prev
    if keep < len(data):
        with open(path, "r+b") as f:
            f.truncate(keep)
            f.flush()
            os.fsync(f.fileno())
    return len(data) - keep


def _read_shard(path: Path, *, tolerate_tail: bool) -> Iterator[dict]:
    lines = path.read_bytes().split(b"\n")
    tail = lines.pop()                       # 개행 뒤 조각(정상이면 빈 바이트)
    if tail and not tolerate_tail:
        raise CorruptShard(f"{path}: 개행으로 끝나지 않는 줄")
    for n, ln in enumerate(lines):
        try:
            yield json.loads(ln)
        except ValueError:
            if tolerate_tail and n == len(lines) - 1 and not tail:
                return
            raise CorruptShard(f"{path}:{n + 1}: JSON이 아니다") from None


def read_runs(out_dir: str | os.PathLike) -> tuple[list[dict], int]:
    """디렉터리의 모든 샤드를 읽어 키 중복을 걸러 낸 기록과 중복 수를 돌려준다(다른 워커의 잘린 끝줄은 건너뛴다)."""
    seen: dict[str, dict] = {}
    dups = 0
    for p in sorted((Path(out_dir) / "runs").glob("*.jsonl")):
        for r in _read_shard(p, tolerate_tail=True):
            k = key_id(r["key"])
            if k in seen:
                dups += 1
                if r.get("trace", {}).get("hash") != seen[k].get("trace", {}).get("hash"):
                    print(f"경고: 키 {k}의 중복 기록 궤적 해시가 다르다", flush=True)
                continue
            seen[k] = r
    return list(seen.values()), dups


class ShardSink:
    """출력 디렉터리 하나에 샤드 하나를 이어 쓴다. `identity`가 매니페스트와 다르면 열지 않는다."""

    def __init__(self, out_dir: str | os.PathLike, identity: dict, *, manifest: dict | None = None, shard: str = "w000",
                 fsync_s: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.dir = Path(out_dir)
        (self.dir / "runs").mkdir(parents=True, exist_ok=True)
        self.identity, self.fp = identity, fingerprint(identity)
        self.shard, self.fsync_s, self._clock = shard, float(fsync_s), clock
        self.path = self.dir / "runs" / f"{shard}.jsonl"
        mpath = self.dir / "manifest.json"
        if mpath.exists():
            m = json.loads(mpath.read_text(encoding="utf-8"))
            if m.get("fingerprint") != self.fp:
                diff = identity_diff(m.get("identity") or {}, identity)
                raise ResumeMismatch(f"{self.dir}: 매니페스트와 조건이 다르다 {diff}. 새 출력 디렉터리를 쓴다(I-10)")
        else:
            m = {"schema": MANIFEST_SCHEMA, "identity": identity, "fingerprint": self.fp, "sessions": [], **(manifest or {})}
        self.repaired = _repair(self.path) if self.path.exists() else 0
        recs, self.dups = read_runs(self.dir)
        if self.dups:
            raise DuplicateRecord(f"{self.dir}: 기존 기록에 키 중복 {self.dups}건")
        self.done = {key_id(r["key"]) for r in recs}
        self.resumed = len(self.done)
        m["sessions"].append({"shard": shard, "pid": os.getpid(), "start": time.time(), "resumed": self.resumed,
                              "repaired_bytes": self.repaired})
        self.manifest, self._mpath = m, mpath
        _write_json_atomic(mpath, m)
        self._fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        self._last_sync = clock()
        self.written = 0

    def has(self, key: dict) -> bool:
        return key_id(key) in self.done

    def write(self, rec: dict) -> None:
        k = key_id(rec["key"])
        if k in self.done:
            raise DuplicateRecord(f"이미 기록된 키 {k}")
        b = (_dumps(rec) + "\n").encode()
        if os.write(self._fd, b) != len(b):      # 일반 파일의 O_APPEND 쓰기는 한 번에 끝난다. 아니면 다음 재개가 잘린 줄을 버린다
            raise OSError(f"{self.path}: 한 줄을 한 번에 쓰지 못했다")
        self.done.add(k)
        self.written += 1
        if self._clock() - self._last_sync >= self.fsync_s:
            os.fsync(self._fd)
            self._last_sync = self._clock()

    def close(self, summary: dict | None = None) -> None:
        if self._fd < 0:
            return
        os.fsync(self._fd)
        os.close(self._fd)
        self._fd = -1
        self.manifest["sessions"][-1].update(end=time.time(), written=self.written, **({"summary": summary} if summary else {}))
        _write_json_atomic(self._mpath, self.manifest)

    def __enter__(self) -> "ShardSink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------- S2T 이중 기록 ----

_ENGINE_KEYS = ("engine_commit", "adapter_source_sha256", "vocab_sha256", "tables_sha256", "game_version", "headless_sha256",
                "sts2_sha256")


def trace_tables(identity: dict, manifest: dict) -> dict:
    """샤드의 `identity`와 매니페스트(`spec`, `contract`)에서 데이터셋의 엔진·인터페이스·관측·생산자 표를 만든다."""
    engine_fp = identity.get("engine") or {}
    hello = engine_fp.get("hello") or {}
    spec, contract = manifest.get("spec") or {}, manifest.get("contract") or {}
    rust = bool(hello) or engine_fp.get("backend") == "rust-envd"
    engine = {"id": 0, "impl": "rust" if rust else "csharp",
              **{k: v for k, v in {**engine_fp, **hello}.items() if k in _ENGINE_KEYS and v is not None}}
    if rust and sys.platform == "linux":          # `replay_fp`가 `sts2-replay`의 것과 같으려면 대상 트리플이 있어야 한다
        engine["target"] = f"{platform.machine()}-unknown-linux-gnu"
    iface = {"id": 0, "engine": 0, "kind": "ad_host/2" if rust else "cs_headless/1", "character": contract.get("character"),
             "ascension": spec.get("ascension"), "game_mode": spec.get("game_mode", "standard"),
             **{k: contract.get(k) for k in ("loop_cut", "stall_turns", "auto_gold")},
             **({"auto_relics": True, "bonus_hp": 0} if rust else {})}
    obs = {"id": 0, "obs_format": contract.get("obs_format"), "route_summary": contract.get("route_summary")}
    arms = spec.get("arms") or str(identity.get("arm", "")).split("+")
    producers = [{"arm": a, "policy": identity.get("policy"), "contract_fp": identity.get("contract"),
                  "limits": identity.get("limits"), "hooks": identity.get("hooks")} for a in arms]
    return {"engines": [engine], "ifaces": [iface], "obs": [obs], "producers": producers}


class TraceSink(ShardSink):
    """`ShardSink`에 `.s2t` 쓰기를 더한 것. 행동 열과 요약은 `probe`(`hooks.TraceProbeHook`)에서 가져온다.

    트레이스는 블록 단위로 쓰므로(`flush`는 청크가 끝날 때 부른다) 죽으면 JSONL보다 늦을 수 있다. 그래서 `has`는 **둘 다**
    있어야 참이고, JSONL에만 있는 런을 다시 돌리면 트레이스에만 쓴다(궤적 해시가 같으면 JSONL의 기록 그대로)."""

    def __init__(self, out_dir: str | os.PathLike, identity: dict, *, trace_dir: str | os.PathLike, probe, mode: str = "full",
                 manifest: dict | None = None, shard: str = "w000", **kw):
        if mode not in TRACE_MODES[1:]:
            raise ValueError(f"트레이스 모드는 {TRACE_MODES[1:]} 중 하나: {mode!r}")
        super().__init__(out_dir, identity, manifest=manifest, shard=shard, **kw)
        try:
            self._open_trace(Path(trace_dir), identity, mode, probe, shard)
        except BaseException:
            super().close()
            raise

    def _open_trace(self, trace_dir: Path, identity: dict, mode: str, probe, shard: str) -> None:
        from sts2trace import dataset       # zstandard는 트레이스를 켤 때만 필요하다
        self.trace_dir, self.trace_mode, self.probe = trace_dir, mode, probe
        self.hook_versions = identity.get("hooks") or {}
        spec = self.manifest.get("spec") or {}
        self.game_mode = spec.get("game_mode", "standard")
        backend = (identity.get("engine") or {}).get("backend")
        self.prov = {"spec": self.fp, "worker": shard, "driver": "py", "backend": backend}
        kept = {k: self.manifest[k] for k in ("schema", "identity", "fingerprint", "spec", "contract", "contract_fp")
                if k in self.manifest}
        try:
            self.writer = dataset.Writer(trace_dir, purpose="eval", identity={"eval": identity, "trace": mode}, shard=shard,
                                         name=spec.get("name"), extra={"import_provs": [self.prov], "import_manifest": kept},
                                         **trace_tables(identity, self.manifest))
        except dataset.ResumeMismatch as e:
            raise ResumeMismatch(str(e)) from None
        self._traced: set[str] = set()
        self._scanned: tuple = ()
        self._scan()

    def _scan(self) -> None:
        """트레이스에 있는 키. 세그먼트가 바뀌지 않았으면 다시 읽지 않는다."""
        from sts2trace import dataset, exporter
        ds = dataset.open_dataset(self.trace_dir)
        sig = tuple((p.name, p.stat().st_size) for p in ds.segments())
        if sig != self._scanned:
            self._traced |= {key_id(exporter.eval_record(r)["key"]) for r in ds.iter()}
            self._scanned = sig

    def has(self, key: dict) -> bool:
        k = key_id(key)
        if k not in self.done:
            return False
        if k not in self._traced:
            self._scan()                      # 다른 워커가 쓴 것(회수한 청크)
        return k in self._traced

    def write(self, rec: dict) -> None:
        k = key_id(rec["key"])
        data = self.probe.take(rec["key"])
        if data is None:
            raise RuntimeError(f"트레이스 프로브의 산출이 없다(TraceProbeHook이 드라이버에 있어야 한다): {k}")
        if k not in self.done:
            super().write(rec)
        elif k in self._traced:
            raise DuplicateRecord(f"이미 기록된 키 {k}")
        else:                                 # JSONL에는 있고 트레이스에서만 잃은 런
            old = next((r for r in read_runs(self.dir)[0] if key_id(r["key"]) == k), None)
            if old is not None and old["trace"].get("hash") == rec["trace"].get("hash"):
                rec = old
            else:
                print(f"경고: 키 {k}를 다시 돌린 궤적이 JSONL 기록과 다르다(비결정)", flush=True)
        if k not in self._traced:
            self._write_trace(rec, data)
            self._traced.add(k)

    def _write_trace(self, rec: dict, data: dict) -> None:
        from sts2trace import exporter, importer, schema
        rec = json.loads(_dumps(rec))         # JSONL에서 읽히는 모양(튜플 → 목록 등)
        core, _, ext = importer.eval_to_trace(rec, self.hook_versions)
        if data["core"]:
            for name in schema.ENC_FIELDS:    # 전투 배열은 프로브의 것으로 통째로 바꾼다(길이가 같아야 한다)
                setattr(core, name, [])
            for name, value in data["core"].items():
                setattr(core, name, value)
        ext.update(data["ext"])

        key = rec["key"]
        replay, branch, first = data["replay"], data["branch"], data["first"]
        tape = [*replay, *([] if first is None else [first]), *data["actions"]]
        ctl = [] if branch is None else [schema.Ctl.branch(len(replay), branch)]
        origin = schema.Origin.prefix(replay) if replay else schema.Origin()
        if self.trace_mode == "full":
            actions = tape
            core.steps, core.tape_hash = len(tape), schema.tape_hash(tape, ctl)
            flags = core.flags & ~schema.F_NO_TAPE
        else:
            actions, ctl = None, []
            flags = core.flags | schema.F_NO_TAPE
        core.flags = flags
        core.game_mode = schema.GAME_MODES.index(self.game_mode)
        kind = int(schema.Kind.COMBAT if key.get("kind") == "combat" else schema.Kind.RUN)
        wkey = {**key, "seed": key.get("seed") or "", "asc": key.get("asc") or 0, "character": key.get("character") or "",
                "kind": kind}
        # 되만들 때 보이는 그대로의 코어로 patch를 계산한다(`sts2trace.importer`와 같은 방식)
        view = dataclasses.replace(core, seed=wkey["seed"], ascension=wkey["asc"], character=wkey["character"], kind=kind,
                                   tag=b"" if key.get("tag") is None else schema.dumps(key["tag"]).encode())
        base = exporter.eval_base(view, actions, json.loads(schema.dumps(ext)), key["arm"], self.prov)
        patch = exporter.diff(base, rec)
        ext[exporter.IMPORT_NS] = {"p": 0, **({"patch": patch} if patch else {})}
        self.writer.add(key=wkey, actions=actions, core=core, origin=origin, ctl=ctl, ext=ext)

    def flush(self) -> None:
        self.writer.flush()

    def close(self, summary: dict | None = None) -> None:
        try:
            self.writer.close()
        finally:
            super().close(summary)
