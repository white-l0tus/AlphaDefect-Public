"""`python -m sts2eval` 명령줄(설계서 4.7·4.8·4.11절, W2-2·W2-4).

  run SPEC --ckpt FILE --out DIR [--workers N] [--detach] [--dry-run] [--no-canary] [--trace-out DIR]
  worker DIR --shard wNNN          (내부: 발사기·join이 띄운다)
  join DIR --workers N · yield DIR --workers K · stop DIR · status DIR [--json]
  diff DIR_A DIR_B [--arm-a A] [--arm-b B] [--json] · canary SPEC --ckpt FILE --out DIR · doctor
  report DIR [--agg NAME ...] [--arm A] [--out RDIR] · lint-md FILE ... · serve --ckpt FILE --socket PATH [...]

접합(Wave 2 통합): 백엔드 rust-eval → `driver_rust.RustEvalDriver`(워커당 `sts2eval serve` 추론 서버 하나),
내장 훅 → `hooks.HOOKS`, 리포트 → `hooks.AGGREGATORS` + `report.KorNames`·린트, 자원 계획·PID 파일·종료·게시판 → `pod`.

종료 코드: 0 정상, 1 오류, 2 명세·사용법 오류, 3 카나리아 불합격, 4 승률 인계철선, 5 중지됨.
종료는 PID 파일의 검증된 PID·PGID에만 한다(이름 패턴으로 찾아 죽이는 코드가 없다).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from itertools import groupby
from pathlib import Path

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")
if __name__ == "__main__":      # python -m sts2eval: numpy(OpenBLAS)·torch가 임포트되기 전에 스레드 수를 고정한다(설계서 4.9절)
    for _k in THREAD_ENV:
        os.environ.setdefault(_k, "1")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")

from . import pod  # noqa: E402  (스레드 고정 뒤에 임포트한다)
from .queue import Heartbeat, LeaseLost, QueueError, WorkQueue, sync_done, worker_token  # noqa: E402
from .sink import ResumeMismatch, read_runs  # noqa: E402
from .spec import ExperimentSpec, SpecError, load_spec, parse_spec  # noqa: E402
CANARY_SEEDS = tuple(f"CANARY{i:04d}" for i in range(24))
CANARY_LOOSE_MISS, SEARCH_SLACK = 2, 4          # 느슨한 구성은 22/24 이상, 탐색 arm은 그리디 승수 − 4 이상
TRIP_Z, TRIP_MARGIN, TRIP_MIN = 3.2905, 0.10, 30    # 99.9% 상한, 여유 10%p, 30판 이후
EXIT_ERR, EXIT_USAGE, EXIT_CANARY, EXIT_TRIP, EXIT_STOPPED = 1, 2, 3, 4, 5
SUPERVISE_S = 5.0
STOP_PATTERN = "sts2eval"                         # 종료 대상 명령줄에 반드시 있어야 하는 문자열(pod.verify_*)
CORES_PER_WORKER = {"csharp": 2, "rust-envd": 2, "rust-eval": 2}   # 첫 계획은 워커당 2코어[추정](설계서 4.9절)
PRESSURE_EVERY_S = 30.0


def pin_threads(rayon: int = 1) -> None:
    """스레드 고정. 자식(워커·엔진)은 시작 때부터 물려받는다. 이미 임포트된 torch는 바로 맞춘다."""
    for k in THREAD_ENV:
        os.environ.setdefault(k, "1")
    os.environ.setdefault("RAYON_NUM_THREADS", str(rayon))
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))


def set_nice(target: int, profile: str | None = None) -> None:
    """nice는 절대값으로 맞춘다(부모에게서 물려받은 값에 더하지 않는다). ionice는 프로파일(pod.PROFILES) 등급, 없으면 2·7."""
    cur = os.getpriority(os.PRIO_PROCESS, 0)
    if cur < target:
        os.setpriority(os.PRIO_PROCESS, 0, target)
    cls = pod.PROFILES[profile].ionice if profile else ("-c", "2", "-n", "7")
    try:
        subprocess.run(["ionice", *cls, "-p", str(os.getpid())], check=False, capture_output=True)
    except OSError:
        pass


def _jdump(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _jload(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


# ---------------------------------------------------------------- 카나리아·인계철선(4.8절)

def _flat(rec: dict) -> tuple[str, dict]:
    """`sts2eval.run/1` 기록 또는 평평한 골든 줄(ability_test: seed·win·floor)을 (시드, 비교 필드)로."""
    if "schema" in rec:
        r = rec["result"]
        return rec["key"]["seed"], {"win": bool(r["win"]), "floor": int(r["floor"]), "steps": r.get("steps"),
                                    "trace": (rec.get("trace") or {}).get("hash"), "_rec": rec}
    out = {"win": bool(rec["win"]), "floor": int(rec["floor"])}
    out.update({k: rec[k] for k in ("steps", "trace") if rec.get(k) is not None})
    return rec.get("seed") or rec["tag"], out


def canary_verdict(cand: list[dict], ref: list[dict], *, strict: bool, seeds=CANARY_SEEDS) -> dict:
    """엄격(C#·CPU·fp32_strict): 24시드 전부 승패·층(+기준에 있으면 스텝·궤적 해시) 일치. 그 밖: 승패·층 일치 22시드 이상."""
    from .stats import first_divergence
    c, r = dict(map(_flat, cand)), dict(map(_flat, ref))
    rows, ok = [], 0
    for s in seeds:
        a, b = c.get(s), r.get(s)
        if a is None or b is None:
            rows.append({"seed": s, "diff": ["missing:" + ("cand" if a is None else "ref")]})
            continue
        fields = ("win", "floor") + (("steps", "trace") if strict else ())
        d = [f for f in fields if f in b and a.get(f) != b[f]]
        if d:
            fd = first_divergence(a["_rec"], b["_rec"]) if "_rec" in b else -1
            rows.append({"seed": s, "diff": d, "cand": {f: a.get(f) for f in fields}, "ref": {f: b.get(f) for f in fields},
                         "first_divergence": fd})
        else:
            ok += 1
    need = len(seeds) if strict else len(seeds) - CANARY_LOOSE_MISS
    return {"pass": ok >= need, "strict": strict, "match": ok, "need": need, "n": len(seeds), "mismatch": rows}


def search_verdict(greedy_wins: int, arm_wins: int, slack: int = SEARCH_SLACK) -> dict:
    return {"pass": arm_wins >= greedy_wins - slack, "greedy_wins": greedy_wins, "arm_wins": arm_wins, "slack": slack}


def tripwire(records: list[dict], arm: str, expect: float, *, margin: float = TRIP_MARGIN, min_runs: int = TRIP_MIN,
             z: float = TRIP_Z) -> dict:
    """`min_runs`판 이후 승률의 99.9% Wilson 상한이 `expect − margin`보다 낮으면 `tripped`."""
    from .stats import wilson
    rs = [r for r in records if r["key"]["arm"] == arm]
    n, w = len(rs), sum(bool(r["result"]["win"]) for r in rs)
    hi = wilson(w, n, z)[1]
    thr = expect - margin
    return {"arm": arm, "n": n, "wins": w, "rate": w / n if n else None, "upper": hi, "expect": expect, "threshold": thr,
            "tripped": n >= min_runs and hi < thr}


def resolve_expect(spec: ExperimentSpec, ckpt: str) -> tuple[float | None, str]:
    if "expect" in spec.tripwire:
        return float(spec.tripwire["expect"]), "spec"
    if spec.game_mode != "standard":     # 사이드카의 승률은 표준 모드 값이라 쓰지 않는다
        return None, "기대 승률 없음: 인계철선 꺼짐(공포 모드는 명세 [tripwire].expect만 쓴다)"
    for suf in (".val1000.json", ".eval.json"):      # 체크포인트 사이드카(직전 val1000 결과)
        p = Path(str(ckpt) + suf)
        if p.is_file() and isinstance((v := _jload(p)), dict) and v.get("win_rate") is not None:
            return float(v["win_rate"]), str(p)
    return None, "기대 승률 없음: 인계철선 꺼짐(명세 [tripwire].expect 또는 체크포인트 사이드카 .val1000.json)"


# ---------------------------------------------------------------- 실행 단위 조립

def resolve_hooks(names) -> list:
    """`모듈:클래스`는 그대로 임포트한다. 내장 이름은 `sts2eval.hooks.HOOKS` 표 하나로 푼다(2H)."""
    out = []
    for n in names:
        if ":" in n:
            mod, cls = n.split(":", 1)
            out.append(getattr(importlib.import_module(mod), cls)())
            continue
        from .hooks import HOOKS
        if n not in HOOKS:
            raise SpecError(f"모르는 내장 훅 {n!r}: {sorted(HOOKS)}")
        out.append(HOOKS[n]())
    return out


def _file_digest(path: Path) -> str:
    import hashlib
    h = hashlib.blake2b(digest_size=8)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Unit:
    """한 프로세스의 러너·풀·훅·샤드·arm별 드라이버(워커와 카나리아가 함께 쓴다)."""

    def __init__(self, spec: ExperimentSpec, ckpt: str, out: Path, shard: str, expect_fp: str | None = None):
        self.spec, self.rust = spec, None
        if spec.backend == "rust-eval":
            self._init_rust(spec, ckpt, Path(out), shard, expect_fp)
            return
        from .driver_py import PyDriver, run_identity
        from .envpool import open_pool
        from .policy import MERGED, PolicyRunner, load_policy
        from .sink import ShardSink, TraceSink
        lp = load_policy(ckpt, weights=spec.weights, device=spec.device)
        self.lp, self.contract = lp, spec.apply(lp.contract)
        if expect_fp is not None and self.contract.fingerprint() != expect_fp:
            raise ResumeMismatch(f"{out}: 계약 지문이 run.json과 다르다({expect_fp} → {self.contract.fingerprint()})")
        self.runner = PolicyRunner(lp.net, self.contract, device=spec.device, precision=spec.precision, provenance=lp.provenance)
        hooks = resolve_hooks(spec.hooks)
        self.pool = open_pool(spec.backend, spec.envs, self.contract, log_dir=out / "logs")
        try:
            ident = run_identity(self.runner, self.pool, self.contract.limits, hooks, arm="+".join(spec.arms))
            if spec.game_mode != "standard":    # 표준 모드 샤드에 이어 쓰지 못하게 한다(키에는 모드가 없다)
                ident["game_mode"] = spec.game_mode
            manifest = {"spec": spec.as_dict(), "contract": self.contract.as_dict(), "contract_fp": self.contract.fingerprint()}
            if spec.trace == "off":
                self.sink = ShardSink(out, ident, shard=shard, manifest=manifest)
            else:       # 프로브는 identity를 만든 뒤에 붙인다: JSONL 기록(prov.spec 포함)이 트레이스를 끈 것과 같다
                from .hooks import TraceProbeHook
                probe = TraceProbeHook()
                self.sink = TraceSink(out, ident, trace_dir=spec.trace_dir(out), probe=probe, mode=spec.trace, shard=shard,
                                      manifest=manifest)
                hooks = [*hooks, probe]
        except BaseException:
            self.pool.close()
            raise
        sel = {"greedy": None, "merged": MERGED}
        self.drivers = {a: PyDriver(self.pool, self.runner, self.contract.limits, arm=a, hooks=hooks, sink=self.sink,
                                    log_dir=out / "logs", select=sel[a], keep_actions=spec.keep_actions, worker=shard)
                        for a in spec.arms}

    def _init_rust(self, spec: ExperimentSpec, ckpt: str, out: Path, shard: str, expect_fp: str | None) -> None:
        """rust-eval: 청크마다 run_eval 한 번(arm별), 추론은 워커당 `sts2eval serve` 서버 하나(remote:소켓)."""
        from contextlib import ExitStack

        from sts2env.runtime import find_rust_bin

        from .driver_rust import RustEvalDriver
        from .policy import load_policy
        from .sink import ShardSink, fingerprint
        lp = load_policy(ckpt, weights=spec.weights, device="cpu")       # 계약·출처만(추론은 서버 프로세스가 한다)
        self.lp, self.contract = lp, spec.apply(lp.contract)
        if expect_fp is not None and self.contract.fingerprint() != expect_fp:
            raise ResumeMismatch(f"{out}: 계약 지문이 run.json과 다르다({expect_fp} → {self.contract.fingerprint()})")
        rust = spec.rust or {}
        binary = find_rust_bin("run_eval", rust.get("binary"))
        arm_args = {a: spec.rust_arm_args(a) for a in spec.arms}
        ident = {"policy": dict(lp.provenance), "contract": self.contract.fingerprint(),
                 "engine": {"backend": "rust-eval", "run_eval": _file_digest(Path(binary))}, "arm": "+".join(spec.arms),
                 "limits": self.contract.limits.as_dict(), "hooks": {},
                 "rust": {"arm_args": {a: list(v) for a, v in arm_args.items()}, "value_mode": rust.get("value_mode", "contract"),
                          "precision": spec.precision}}
        self.sink = ShardSink(out, ident, shard=shard, manifest={"spec": spec.as_dict(), "contract": self.contract.as_dict(),
                                                                   "contract_fp": self.contract.fingerprint()})
        # AF_UNIX 경로는 108바이트 제한이라 출력 디렉터리가 아니라 임시 디렉터리에 둔다(출력·샤드마다 고유)
        sock = Path(tempfile.gettempdir()) / f"sts2eval-{fingerprint([str(out.resolve()), shard, os.getpid()])}.sock"
        self.rust = {a: RustEvalDriver(model=rust.get("model", ckpt), socket_path=sock, binary=binary, arm=a, arm_args=arm_args[a],
                                       spec=self.sink.fp, worker=shard) for a in spec.arms}
        for d in self.rust.values():
            d.context.update(asc=spec.ascension, character=self.contract.character)
        self.raw_dir = out / "rust_raw" / shard
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self._stack = ExitStack()
        try:
            self._restart = self._stack.enter_context(next(iter(self.rust.values())).inference_server(
                ckpt, device=spec.device, precision=spec.precision, value_mode=rust.get("value_mode", "contract"),
                weights=spec.weights, tc_zero=tuple(self.contract.tc_zero)))        # 전술 블록 입력 절제(명세 [override] tc_zero)는 서버가 적용한다
        except BaseException:
            self._stack.close()
            self.sink.close()
            raise

    def _run_rust_chunk(self, tasks: list[dict], stop: threading.Event) -> None:
        """arm별로 아직 기록되지 않은 시드만 모아 run_eval 한 번. 시드 우선 순서를 arm별로 묶어 프로세스 수를 줄인다.

        run_eval 실행 중에는 중단할 수 없다(청크 경계에서만 stop을 본다). 이미 기록된 키는 쓰지 않는다(중복 0).
        """
        by_arm: dict[str, list[str]] = {}
        for t in tasks:
            key = {"arm": t["arm"], "seed": t["seed"], "asc": int(t["asc"]), "character": self.contract.character,
                   "parent": None, "tag": None, "kind": "run"}
            if not self.sink.has(key):
                by_arm.setdefault(t["arm"], []).append(t["seed"])
        for arm, seeds in by_arm.items():
            if stop.is_set():
                return
            stem = self.raw_dir / f"{arm}_{seeds[0]}_{len(seeds)}"
            seeds_file = stem.with_suffix(".seeds.json")
            seeds_file.write_text(json.dumps(seeds), encoding="utf-8")
            for rec in self.rust[arm].run_chunk(seeds_file, stem.with_suffix(".jsonl"), count=len(seeds),
                                                restart_server=self._restart):
                if not self.sink.has(rec["key"]):
                    self.sink.write(rec)

    def run_chunk(self, tasks: list[dict], stop: threading.Event) -> None:
        if self.rust is not None:
            return self._run_rust_chunk(tasks, stop)
        from .contract import EpisodeKind, ResetSpec
        for arm, grp in groupby(tasks, key=lambda t: t["arm"]):
            if stop.is_set():
                return
            self.drivers[arm].run([ResetSpec(EpisodeKind.RUN, t["seed"], ascension=int(t["asc"]), game_mode=self.spec.game_mode)
                                   for t in grp], stop=stop)
        if flush := getattr(getattr(self, "sink", None), "flush", None):    # 트레이스 블록은 청크를 끝냈다고 알리기 전에 쓴다
            flush()

    def close(self) -> None:
        if self.rust is not None:
            try:
                self._stack.close()
            finally:
                self.sink.close()
            return
        self.sink.close()
        self.pool.close()


class PressureGate:
    """실행 중 감시(설계서 4.9절): `PRESSURE_EVERY_S`마다 cgroup 사용량을 재고, 여유 코어·메모리 상한을 넘으면 새 청크를 임대하지 않는다."""

    def __init__(self, every_s: float = PRESSURE_EVERY_S, probe=None, clock=time.monotonic):
        self.every_s, self._probe, self._clock = every_s, probe or (lambda: pod.pressure(sample_s=3.0)), clock
        self._at, self._last = -float("inf"), []

    def __call__(self) -> list[str]:
        if self._clock() - self._at >= self.every_s:
            self._last, self._at = self._probe(), self._clock()
            if self._last:
                print(f"자원 압박: 새 청크 임대를 멈춘다 {self._last}", flush=True)
        return self._last


def work_loop(q: WorkQueue, sink, run_chunk, token: str, stop: threading.Event, stop_file: Path | None = None,
              idle_s: float = 2.0, renew_s: float = 30.0, gate=None) -> dict:
    """청크를 임대해 돌린다. 중지·양보면 임대를 반납하고, 다 끝나면 `done`으로 옮긴다. 큐가 비면 끝난다.

    `gate()`가 비어 있지 않은 사유 목록을 돌려주면(자원 압박) 새 청크를 임대하지 않고 기다린다.
    """
    st = {"done": 0, "released": 0, "lost": 0}
    while not stop.is_set() and not (stop_file is not None and stop_file.exists()):
        if gate is not None and gate():
            stop.wait(idle_s)
            continue
        lease = q.claim(token)
        if lease is None:
            if q.finished():
                break
            stop.wait(idle_s)           # 다른 워커의 임대가 회수되어 돌아올 수 있다
            continue
        sync_done(sink)
        with Heartbeat(lease, renew_s) as hb:
            run_chunk(lease.tasks, stop)
        try:
            if stop.is_set() or hb.lost.is_set():
                lease.release()
                st["released"] += 1
            else:
                lease.done()
                st["done"] += 1
        except LeaseLost:
            st["lost"] += 1
    return st


# ---------------------------------------------------------------- 프로세스 안전(PID 파일만, pod.py에 위임)

VERDICT = {"terminated": "TERM으로 종료", "killed": "KILL로 종료", "not_running": "이미 없다(PID 파일 정리)"}


def check_target(pid: int, *, group: bool) -> str | None:
    """종료해도 되는지(pod.verify_target·verify_process). 거부 사유(문자열) 또는 None."""
    try:
        (pod.verify_target if group else pod.verify_process)(pod.read_procs(), pid, STOP_PATTERN, self_pid=os.getpid())
    except pod.PodError as e:
        return str(e)
    return None


def terminate(pid_file: Path, *, wait_s: float = 20.0, guard: pod.PodGuard | None = None) -> str:
    """PID 파일 하나의 검증된 종료. 독립 세션 리더면 그 그룹 전체(`PodGuard.stop`), 아니면 그 PID만(`stop_process`)."""
    guard = guard or pod.PodGuard()
    try:
        pid, _ = pod.read_pid_file(pid_file)
        p = pod.read_procs().get(pid)
        group = p is not None and p.pgid == p.sid == pid
        verdict = (guard.stop if group else guard.stop_process)(pid_file, STOP_PATTERN, term_wait_s=wait_s, kill_wait_s=10.0)
    except pod.UnsafeStop as e:
        return f"거부: {e}"
    except FileNotFoundError:
        return "PID 파일이 없다"
    except pod.PodError as e:
        return f"실패: {e}"
    return f"{VERDICT[verdict]}({'PGID' if group else 'PID'} {pid})"


def _pidof(path: Path) -> int | None:
    try:
        return pod.read_pid_file(path)[0]
    except (FileNotFoundError, pod.PodError):
        return None


def _alive(pid: int | None) -> bool:
    try:
        return bool(pid) and Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def live_workers(out: Path) -> dict[str, int]:
    """`workers/<shard>.pid` 중 살아 있는 것. 죽은 워커의 예약 파일은 지운다."""
    live = {}
    for p in sorted((out / "workers").glob("*.pid")):
        pid = _pidof(p)
        if _alive(pid):
            live[p.stem] = pid
        elif pid is not None or time.time() - p.stat().st_mtime > 60:
            p.unlink(missing_ok=True)
    return live


def spawn_worker(out: Path, *, detach: bool) -> tuple[str, subprocess.Popen]:
    (out / "workers").mkdir(exist_ok=True)
    live_workers(out)
    for k in range(10_000):
        shard = f"w{k:03d}"
        try:                                    # O_EXCL 예약: 동시에 join해도 샤드 이름이 겹치지 않는다
            os.close(os.open(out / "workers" / f"{shard}.pid", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
            break
        except FileExistsError:
            continue
    (out / "logs").mkdir(exist_ok=True)
    log = open(out / "logs" / f"{shard}.log", "ab")
    p = subprocess.Popen([sys.executable, "-m", "sts2eval", "worker", str(out), "--shard", shard], stdout=log,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=detach)
    pod.write_pid_file(out / "workers" / f"{shard}.pid", p.pid)
    return shard, p


# ---------------------------------------------------------------- 명령

def _prepare(spec: ExperimentSpec, ckpt: str, out: Path, contract, expect: tuple) -> dict:
    run = {"spec": spec.as_dict(), "spec_fp": spec.fingerprint(), "ckpt": str(Path(ckpt).resolve()),
           "contract_fp": contract.fingerprint(), "expect": expect[0], "expect_src": expect[1]}
    old = _jload(out / "run.json")
    if old is not None:
        bad = [k for k in ("spec_fp", "ckpt", "contract_fp") if old.get(k) != run[k]]
        if bad:
            raise ResumeMismatch(f"{out}: run.json과 {bad}가 다르다. 새 출력 디렉터리를 쓴다(I-10)")
        return old
    out.mkdir(parents=True, exist_ok=True)
    _jdump(out / "run.json", run)
    return run


def _spec_of(run: dict) -> ExperimentSpec:
    return parse_spec({k: v for k, v in run["spec"].items() if v is not None})


def _abort(out: Path, reason: str, unit_contract, spec: ExperimentSpec, **detail) -> None:
    """진단 묶음: 계약 전체, 조립 옵션, 정밀도, 카나리아 대조표, 사유별 상세."""
    _jdump(out / "ABORTED.json", {"reason": reason, "time": time.time(), "contract": unit_contract,
                                  "precision": spec.precision, "device": spec.device, "backend": spec.backend,
                                  "canary": _jload(out / "canary.json"), **detail})
    (out / "STOP").touch()


def reference_play(ckpt: str, spec: ExperimentSpec, contract, seeds) -> list[dict]:
    """기준 구현 `evaluator.play`(오라클, 수정 금지)를 계약 그대로 CPU·fp32로 한 번 더 돌린다. 승패·층만 비교에 쓴다."""
    import sts2rl.features as F
    from sts2rl.actor import MODE_RUN
    from sts2rl.evaluator import play

    from .contract import CAPS_CSHARP, EpisodeKind, ResetSpec
    from .policy import load_policy
    net = load_policy(ckpt, weights=spec.weights, device="cpu").net
    it = iter(seeds)

    def next_task():
        s = next(it, None)
        return None if s is None else (contract.reset_request(ResetSpec(EpisodeKind.RUN, s, ascension=spec.ascension, tag=s,
                                                                        game_mode=spec.game_mode), CAPS_CSHARP), MODE_RUN, "run")
    lim = contract.limits
    caps = {k: v for k, v in (("run", lim.run_steps), ("fight", lim.fight_steps)) if v}
    old = F.ATTEND, F.XMEM, F.DOMAIN_CALC, F.TACTICAL_CALC
    F.ATTEND, F.XMEM, F.DOMAIN_CALC, F.TACTICAL_CALC = contract.attend, contract.xmem, contract.domain_calc, bool(contract.tactical_calc)       # play는 조립 옵션을 전역값으로 읽는다
    try:
        res = play(net, "cpu", next_task, spec.envs, threading.Event(), None, caps, None, policy={"dedup": contract.dedup},
                   time_cap=lim.time_s)
    finally:
        F.ATTEND, F.XMEM, F.DOMAIN_CALC, F.TACTICAL_CALC = old
    return [{"seed": r["tag"], "win": r["win"], "floor": r["floor"]} for r in res]


def run_canary(spec: ExperimentSpec, ckpt: str, out: Path, *, contract_fp: str | None = None) -> dict:
    arms = ("greedy",) + tuple(a for a in spec.arms if a != "greedy")
    cspec = dataclasses.replace(spec, seeds=CANARY_SEEDS, arms=arms, hooks=(), trace="off", trace_out=None)
    cdir = out / "canary"
    u = Unit(cspec, ckpt, cdir, "w000", contract_fp)
    try:
        stop = threading.Event()
        u.run_chunk(cspec.tasks(), stop)
    finally:
        u.close()
    recs, _ = read_runs(cdir)
    by = {a: [r for r in recs if r["key"]["arm"] == a] for a in arms}
    golden = spec.canary.get("golden")
    ref = [json.loads(ln) for ln in Path(golden).read_text(encoding="utf-8").splitlines() if ln.strip()] if golden else \
        reference_play(ckpt, spec, u.contract, CANARY_SEEDS)
    strict = spec.backend == "csharp" and not spec.device.startswith("cuda") and spec.precision == "fp32_strict"
    v = canary_verdict(by["greedy"], ref, strict=strict)
    gw = sum(bool(r["result"]["win"]) for r in by["greedy"])
    v["arms"] = {a: search_verdict(gw, sum(bool(r["result"]["win"]) for r in by[a])) for a in arms[1:] if a != "merged"}
    v["pass"] = v["pass"] and all(x["pass"] for x in v["arms"].values())
    v.update(reference=golden or "evaluator.play", contract_fp=u.contract.fingerprint(), time=time.time())
    _jdump(out / "canary.json", v)
    return v


def cmd_run(a) -> int:
    spec = load_spec(a.spec).with_trace(None if a.trace_out is None else str(Path(a.trace_out).resolve()))
    ckpt = a.ckpt or spec.ckpt
    if not ckpt:
        raise SpecError("체크포인트가 없다(--ckpt 또는 명세 ckpt)")
    out = Path(a.out)
    if a.detach and not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        argv = [x for x in sys.argv[1:] if x != "--detach"]
        log = open(out / "launcher.log", "ab")
        p = subprocess.Popen([sys.executable, "-m", "sts2eval", *argv], stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)       # setsid: 세션 리더 = PGID
        print(f"발사: PID/PGID {p.pid}, 로그 {out / 'launcher.log'}, 중지 python -m sts2eval stop {out}")
        return 0
    pin_threads()
    from .policy import load_policy
    contract = spec.apply(load_policy(ckpt, weights=spec.weights, device="cpu").contract)
    expect = resolve_expect(spec, ckpt)
    tasks = spec.tasks()
    if a.dry_run:
        print(json.dumps({"spec": spec.name, "backend": spec.backend, "contract": contract.as_dict(),
                          "contract_fp": contract.fingerprint(), "limits": contract.limits.as_dict(), "tasks": len(tasks),
                          "chunks": -(-len(tasks) // spec.chunk), "workers": a.workers or spec.workers, "envs": spec.envs,
                          "canary": not a.no_canary and spec.canary.get("enabled", True),
                          "tripwire": {"expect": expect[0], "source": expect[1]}}, ensure_ascii=False, indent=1, default=str))
        return 0
    set_nice(spec.nice, spec.profile)
    n_workers = a.workers or spec.workers
    try:                                                    # I-11: 계획이 cgroup 예산을 넘으면 띄우지 않는다
        plan = pod.ResourcePlan.probe()
        plan.check(n_workers, CORES_PER_WORKER[spec.backend])
    except pod.PlanRejected as e:
        print(f"자원 계획 거부: {e}", file=sys.stderr)
        return EXIT_USAGE
    run = _prepare(spec, ckpt, out, contract, expect)
    q = WorkQueue.create(out, tasks, spec.chunk)
    pod.write_pid_file(out / "run.pid", os.getpid())
    for f in ("STOP", "ABORTED.json"):
        if (out / f).exists():
            print(f"{out / f}가 있다. 원인을 확인하고 지운 뒤 다시 실행한다", file=sys.stderr)
            return EXIT_ERR
    job = re.sub(r"[^A-Za-z0-9_.-]", "_", f"sts2eval-{spec.name}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}")
    board = pod.JobBoard()
    try:
        board_on = board.register(job, owner=f"sts2eval {spec.name}", command=" ".join(["python -m sts2eval", *sys.argv[1:]]),
                                  log_file=out / "launcher.log", pid_file=out / "run.pid",
                                  processes=f"발사기 PID {os.getpid()}, 워커 {n_workers}개",
                                  resources=f"CPU {n_workers * CORES_PER_WORKER[spec.backend]}코어(nice {spec.nice}) · "
                                            f"장치 {spec.device} · 할당 {plan.cores}코어 중 다른 작업 {plan.other_cores}",
                                  output=out, progress=f"0 / {len(tasks)}")
    except pod.PodError as e:
        print(f"게시판 등록 실패(계속 진행): {e}", file=sys.stderr)
        board_on = False
    code = EXIT_ERR
    try:
        code = _run_after_prepare(a, spec, ckpt, out, run, q, contract, n_workers)
        return code
    finally:
        if board_on:
            try:
                board.finish(job, {0: "완료", EXIT_CANARY: "카나리아 불합격", EXIT_TRIP: "인계철선 중단",
                                   EXIT_STOPPED: "중지됨"}.get(code, f"오류(종료 코드 {code})"),
                             progress=f"기록 {len(read_runs(out)[0])} / {len(tasks)}")
            except Exception as e:                      # 게시판 갱신 실패가 실행 결과를 가리지 않게 한다
                print(f"게시판 종료 기록 실패: {e}", file=sys.stderr)


def _run_after_prepare(a, spec: ExperimentSpec, ckpt: str, out: Path, run: dict, q: WorkQueue, contract, n_workers: int) -> int:
    if a.no_canary or not spec.canary.get("enabled", True):
        _jdump(out / "canary_skipped.json", {"time": time.time(), "by": "--no-canary" if a.no_canary else "spec"})
    elif not q.finished() and not (_jload(out / "canary.json") or {}).get("pass"):     # 끝난 큐에는 카나리아가 필요 없다
        v = run_canary(spec, ckpt, out, contract_fp=run["contract_fp"])
        print(f"카나리아: {'통과' if v['pass'] else '불합격'} {v['match']}/{v['n']} (기준 {v['reference']})", flush=True)
        if not v["pass"]:
            _abort(out, "canary", contract.as_dict(), spec, collate=contract.collate_kwargs())
            return EXIT_CANARY
    return supervise(out, spec, q, n_workers, run, contract)


def supervise(out: Path, spec: ExperimentSpec, q: WorkQueue, n: int, run: dict, contract) -> int:
    """워커 감독. SIGTERM·SIGINT(전경 Ctrl-C)는 워커에 TERM을 전해 임대를 반납시킨다. 끝나면 신호 처리기를 되돌린다."""
    stopping = threading.Event()
    old = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return _supervise(out, spec, q, n, run, contract, stopping)
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


def _supervise(out: Path, spec: ExperimentSpec, q: WorkQueue, n: int, run: dict, contract, stopping: threading.Event) -> int:
    procs = [spawn_worker(out, detach=False)[1] for _ in range(n if not q.finished() else 0)]
    arm = spec.tripwire.get("arm", spec.arms[0])
    code = 0
    while True:
        back = q.reap()
        if back:
            print(f"회수한 임대: {back}", flush=True)
        recs, dups = read_runs(out)
        if run["expect"] is not None:
            tw = tripwire(recs, arm, run["expect"], margin=float(spec.tripwire.get("margin", TRIP_MARGIN)),
                          min_runs=int(spec.tripwire.get("min_runs", TRIP_MIN)))
            if tw["tripped"]:
                _abort(out, "tripwire", contract.as_dict(), spec, collate=contract.collate_kwargs(), tripwire=tw)
                print(f"승률 인계철선: {arm} {tw['wins']}/{tw['n']}, 99.9% 상한 {tw['upper']:.3f} < 문턱 {tw['threshold']:.3f}", flush=True)
                code = EXIT_TRIP
        if code or stopping.is_set():
            for p in procs:
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)       # 워커는 임대를 반납하고 끝난다
            for p in procs:
                p.wait()
            return code or EXIT_STOPPED
        if q.finished() and all(p.poll() is not None for p in procs):
            break
        if all(p.poll() is not None for p in procs) and not live_workers(out):
            print(f"모든 워커가 끝났는데 큐가 남았다 {q.counts()}. logs/w*.log를 본다", file=sys.stderr)
            return EXIT_ERR
        stopping.wait(SUPERVISE_S)
    from .stats import summarize
    recs, dups = read_runs(out)
    _jdump(out / "summary.json", {"arms": {x: summarize(r for r in recs if r["key"]["arm"] == x) for x in spec.arms},
                                  "dups": dups, "time": time.time()})
    print(f"완료: 기록 {len(recs)}, 중복 {dups}", flush=True)
    return 0


def cmd_worker(a) -> int:
    pin_threads()
    out = Path(a.dir)
    run = _jload(out / "run.json")
    spec = _spec_of(run)
    set_nice(spec.nice, spec.profile)
    pidf = out / "workers" / f"{a.shard}.pid"
    pidf.parent.mkdir(exist_ok=True)
    pod.write_pid_file(pidf, os.getpid())
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):         # 양보·중지·Ctrl-C: 진행 중인 런을 버리고 임대를 반납한다
        signal.signal(sig, lambda *_: stop.set())
    try:
        u = Unit(spec, run["ckpt"], out, a.shard, run["contract_fp"])
        try:
            st = work_loop(WorkQueue(out), u.sink, u.run_chunk, worker_token(a.shard), stop, out / "STOP", gate=PressureGate())
        finally:
            u.close()
        print(f"{a.shard}: {st}", flush=True)
    finally:
        pidf.unlink(missing_ok=True)
    return 0


def cmd_join(a) -> int:
    out = Path(a.dir)
    WorkQueue(out)
    for _ in range(a.workers):
        shard, p = spawn_worker(out, detach=True)
        print(f"합류: {shard} PID {p.pid}")
    return 0


def cmd_yield(a) -> int:
    out = Path(a.dir)
    live = live_workers(out)
    for shard in sorted(live, reverse=True)[:a.workers]:
        print(f"양보 {shard}: {terminate(out / 'workers' / f'{shard}.pid')}")
    return 0


def cmd_stop(a) -> int:
    out = Path(a.dir)
    pid = _pidof(out / "run.pid")
    if pid is not None and _alive(pid):
        print(f"발사기: {terminate(out / 'run.pid')}")
    for shard in live_workers(out):
        print(f"워커 {shard}: {terminate(out / 'workers' / f'{shard}.pid')}")
    return 0


def status(out: Path) -> dict:
    from .stats import summarize
    recs, dups = read_runs(out)
    arms = sorted({r["key"]["arm"] for r in recs})
    st = {"dir": str(out), "records": len(recs), "dups": dups, "arms": {x: summarize(r for r in recs if r["key"]["arm"] == x) for x in arms},
          "workers": live_workers(out) if (out / "workers").is_dir() else {}, "launcher": _pidof(out / "run.pid"),
          "aborted": _jload(out / "ABORTED.json"), "canary": {k: v for k, v in (_jload(out / "canary.json") or {}).items()
                                                               if k in ("pass", "match", "n", "reference")}}
    try:
        q = WorkQueue(out)
        st["queue"] = {**q.counts(), "leases": [list(x) for x in q.leases()]}
    except QueueError:
        st["queue"] = None
    return st


def cmd_status(a) -> int:
    st = status(Path(a.dir))
    if a.json:
        print(json.dumps(st, ensure_ascii=False, indent=1, default=str))
        return 0
    q = st["queue"] or {}
    print(f"{st['dir']}: 기록 {st['records']} (중복 {st['dups']}) · 큐 대기 {q.get('pending', '-')} / 임대 {q.get('claimed', '-')} / "
          f"완료 {q.get('done', '-')} · 워커 {len(st['workers'])}")
    for arm, s in st["arms"].items():
        print(f"  {arm}: {s['wins']}/{s['n']} = {s['rate']:.2%} (95% {s['ci95'][0]:.2%}–{s['ci95'][1]:.2%}), 정체 {s['stuck']}")
    if st["canary"]:
        print(f"  카나리아: {st['canary']}")
    if st["aborted"]:
        print(f"  중단: {st['aborted']['reason']}")
    return 0


def cmd_diff(a) -> int:
    from .stats import diff
    side = []
    for d, arm in ((Path(a.a), a.arm_a), (Path(a.b), a.arm_b)):
        recs, _ = read_runs(d)
        arms = {r["key"]["arm"] for r in recs}
        if arm is None and len(arms) > 1:
            raise SpecError(f"{d}에 arm이 여럿이다 {sorted(arms)}: --arm-a/--arm-b로 고른다")
        side.append(([r for r in recs if arm is None or r["key"]["arm"] == arm], (_jload(d / "manifest.json") or {}).get("identity")))
    r = diff(side[0][0], side[1][0], ident_a=side[0][1], ident_b=side[1][1])
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    if r["identity_mismatch"]:
        print(f"주의: 실행 조건이 다르다 {r['identity_mismatch']}")
    t, z = r["table"], r["paired_z"]
    print(f"짝 {r['n_pairs']} (A만 {r['only_a']}, B만 {r['only_b']}) · A {r['a']['rate']:.2%} · B {r['b']['rate']:.2%} · "
          f"Δ {r['delta'] * 100:+.2f}%p\n  둘 다 {t['both']} · A만 승 {t['a_only']} · B만 승 {t['b_only']} · 둘 다 패 {t['neither']}"
          f"\n  McNemar p = {r['mcnemar_p']:.4g} · z = {z['z']:.3f} · 같은 궤적 {r['same_trace']}")
    for k, step in r["diverged"][:10]:
        print(f"  분기 {k}: 첫 분기 스텝 {step if step >= 0 else '모름(행동 열 없음)'}")
    return 0


def cmd_canary(a) -> int:
    pin_threads()
    spec = load_spec(a.spec)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v = run_canary(spec, a.ckpt or spec.ckpt, out)
    print(json.dumps(v, ensure_ascii=False, indent=1, default=str))
    return 0 if v["pass"] else EXIT_CANARY


def cmd_report(a) -> int:
    """기록 → 집계기(`hooks.AGGREGATORS`) → 한국어 명칭(`report.KorNames`) → 린트 통과한 Markdown·CSV."""
    from .hooks import AGGREGATORS
    from .report import KorNames, LintError
    d = Path(a.dir)
    recs, _ = read_runs(d)
    names = a.agg or list(_spec_of(_jload(d / "run.json")).report if (d / "run.json").is_file() else [])
    if not names:
        raise SpecError("집계기가 없다(--agg 또는 명세 report = [...])")
    bad = sorted(set(names) - set(AGGREGATORS))
    if bad:
        raise SpecError(f"모르는 집계기 {bad}: {sorted(AGGREGATORS)}")
    arms = [a.arm] if a.arm else sorted({r["key"]["arm"] for r in recs})
    kor = KorNames(a.names)
    out, code = Path(a.out) if a.out else d / "report", 0
    for arm in arms:
        rs = [r for r in recs if r["key"]["arm"] == arm]
        for name in names:
            agg = AGGREGATORS[name]()
            summary = agg.reduce(rs)
            dest = out / arm if len(arms) > 1 or a.arm is None else out
            try:
                paths = agg.render(summary, kor).save(dest, kor)
            except LintError as e:
                print(f"리포트 거부 {arm}/{name}: {e}", file=sys.stderr)
                code = EXIT_ERR
                continue
            _jdump(dest / f"{name}.summary.json", summary)
            print(f"{arm}/{name}: " + ", ".join(map(str, paths)))
    return code


def cmd_lint_md(a) -> int:
    from .report import lint_markdown
    n = 0
    for f in a.files:
        for issue in lint_markdown(Path(f).read_text(encoding="utf-8")):
            print(f"{f}:{issue}")
            n += 1
    print(f"표기 린트: {len(a.files)}개 파일, 위반 {n}건", file=sys.stderr)
    return EXIT_ERR if n else 0


def cmd_serve(argv: list[str]) -> int:
    """ADINFER1 추론 서버(`policy_batch.serve`). torch 임포트 전에 스레드를 고정하고 nice 10(`search` 프로파일의 서버 몫)."""
    pin_threads()
    set_nice(pod.PROFILES["search"].server_nice)
    from .policy_batch import serve
    serve(argv)
    return 0


def cmd_doctor(a) -> int:
    from importlib.util import find_spec

    from sts2env.runtime import doctor
    print(doctor())
    threads = ", ".join(f"{k}={os.environ.get(k, '-')}" for k in THREAD_ENV)
    print(f"python {sys.version.split()[0]} · 스레드 {threads}")
    for m in ("torch", "sts2eval.pod", "sts2eval.hooks", "sts2eval.report", "sts2eval.driver_rust", "sts2eval.policy_batch"):
        print(f"[{'정상' if find_spec(m) else '없음'}] {m}")
    try:
        plan = pod.ResourcePlan.probe(sample_s=1.0)
        print(f"cgroup 할당 {plan.cores}코어 · 여유 {pod.spare_cores(plan.cores)} · 다른 작업 {plan.other_cores} · "
              f"CPU 예산 {plan.cpu_budget()} · 메모리 잔여 {plan.mem_budget() >> 20} MiB")
    except (OSError, ValueError, KeyError) as e:
        print(f"[없음] 자원 계획: {e}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["serve"]:                   # 인자는 policy_batch.serve가 그대로 해석한다
        return cmd_serve(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m sts2eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("spec")
    p.add_argument("--ckpt")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int)
    p.add_argument("--detach", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-canary", action="store_true")
    p.add_argument("--trace-out", help="S2T 트레이스 데이터셋 디렉터리(기본 꺼짐)")
    p = sub.add_parser("worker")
    p.add_argument("dir")
    p.add_argument("--shard", required=True)
    for name in ("join", "yield"):
        p = sub.add_parser(name)
        p.add_argument("dir")
        p.add_argument("--workers", type=int, required=True)
    sub.add_parser("stop").add_argument("dir")
    p = sub.add_parser("status")
    p.add_argument("dir")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--arm-a")
    p.add_argument("--arm-b")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("canary")
    p.add_argument("spec")
    p.add_argument("--ckpt")
    p.add_argument("--out", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.add_argument("--agg", nargs="+")
    p.add_argument("--arm")
    p.add_argument("--out")
    p.add_argument("--names", help="localization_kor 루트(기본: STS2_LOCALIZATION_KOR 또는 자동 탐색)")
    sub.add_parser("lint-md").add_argument("files", nargs="+")
    sub.add_parser("serve", help="ADINFER1 추론 서버(인자는 python -m sts2eval.policy_batch --help)")
    a = ap.parse_args(argv)
    fn = {"run": cmd_run, "worker": cmd_worker, "join": cmd_join, "yield": cmd_yield, "stop": cmd_stop, "status": cmd_status,
          "diff": cmd_diff, "canary": cmd_canary, "doctor": cmd_doctor, "report": cmd_report, "lint-md": cmd_lint_md}[a.cmd]
    try:
        return fn(a)
    except (SpecError, QueueError, ResumeMismatch) as e:
        print(f"오류: {e}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
