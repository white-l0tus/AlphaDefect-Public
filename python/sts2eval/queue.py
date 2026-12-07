"""파일 기반 청크 작업 큐(설계서 4.7절, W2-2). 서버도 DB도 없다.

- 발사기가 과제 목록을 청크 파일로 나눠 `queue/pending/`에 둔다. 계획(`plan.json`)의 지문이 같으면 다시 만들지 않고 이어 쓴다.
- 워커는 `os.rename`으로 청크를 `queue/claimed/<청크>@<워커>.json`으로 옮겨 임대한다. 같은 파일시스템의 `rename`은 원자적이라
  두 워커가 같은 청크를 잡을 수 없다. 임대 중에는 30초마다 수정 시각을 갱신하고, 마치면 `queue/done/`으로 옮긴다.
- 양보(`yield`)·중단 시 워커는 임대를 `pending`으로 반납한다. 이미 쓴 런은 `ShardSink.has`로 건너뛰므로 중복이 생기지 않는다.
- 발사기의 관리 루프(`reap`)가 주인 프로세스가 사라졌거나 갱신이 끊긴 임대를 `pending`으로 되돌린다.
- 훅이 만든 자식 과제는 `add`로 새 청크 파일이 된다(숨김 임시 파일에 쓴 뒤 `rename`).
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .sink import fingerprint, key_id, read_runs

DIRS = ("pending", "claimed", "done")
LEASE_RENEW_S = 30.0
LEASE_STALE_S = 120.0


class QueueError(RuntimeError):
    """같은 출력 디렉터리에 다른 과제 계획으로 큐를 만들려 했다."""


class LeaseLost(QueueError):
    """임대가 관리 루프에 회수되어 더는 내 것이 아니다(갱신이 끊겼던 경우)."""


def worker_token(shard: str) -> str:
    return f"{shard}+{socket.gethostname()}+{os.getpid()}"


def token_alive(token: str) -> bool:
    """같은 호스트면 PID 생존으로 판정한다. 다른 호스트의 워커는 알 수 없으므로 살아 있다고 보고 갱신 시각에 맡긴다."""
    try:
        _, host, pid = token.rsplit("+", 2)
        pid_n = int(pid)
    except ValueError:
        return False
    if host != socket.gethostname():
        return True
    try:
        os.kill(pid_n, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_new(path: Path, obj: object) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")         # 숨김 이름은 glob("*.json")에 걸리지 않는다
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class Lease:
    def __init__(self, q: "WorkQueue", path: Path, name: str, worker: str, tasks: list[dict]):
        self.q, self.path, self.name, self.worker, self.tasks = q, path, name, worker, tasks

    def _move(self, dst: Path) -> None:
        try:
            os.rename(self.path, dst)
        except FileNotFoundError:
            raise LeaseLost(f"임대 {self.name}({self.worker})가 회수되었다") from None

    def heartbeat(self) -> None:
        try:
            os.utime(self.path)
        except FileNotFoundError:
            raise LeaseLost(f"임대 {self.name}({self.worker})가 회수되었다") from None

    def done(self) -> None:
        self._move(self.q.dir / "done" / self.name)

    def release(self) -> None:
        self._move(self.q.dir / "pending" / self.name)


class Heartbeat:
    """임대 갱신 스레드. `with Heartbeat(lease):` 동안 `every`초마다 수정 시각을 갱신한다. 회수되면 `lost`가 선다."""

    def __init__(self, lease: Lease, every: float = LEASE_RENEW_S):
        self.lease, self.every, self.lost = lease, every, threading.Event()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            try:
                self.lease.heartbeat()
            except LeaseLost:
                self.lost.set()
                return

    def __enter__(self) -> "Heartbeat":
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join()


class WorkQueue:
    def __init__(self, out_dir: str | os.PathLike):
        self.dir = Path(out_dir) / "queue"
        if not (self.dir / "plan.json").is_file():
            raise QueueError(f"{self.dir}: 큐가 없다(sts2eval run이 만든다)")

    @classmethod
    def create(cls, out_dir: str | os.PathLike, tasks: list[dict], chunk: int) -> "WorkQueue":
        """과제 목록을 `chunk`개씩 나눠 큐를 만든다. 같은 계획의 큐가 있으면 그대로 연다(재개). 다르면 `QueueError`."""
        if chunk < 1:
            raise ValueError("chunk ≥ 1")
        d = Path(out_dir) / "queue"
        plan = {"fingerprint": fingerprint({"tasks": tasks, "chunk": chunk}), "tasks": len(tasks), "chunk": chunk,
                "chunks": (len(tasks) + chunk - 1) // chunk}
        if (d / "plan.json").is_file():
            old = json.loads((d / "plan.json").read_text(encoding="utf-8"))
            if old["fingerprint"] != plan["fingerprint"]:
                raise QueueError(f"{d}: 과제 계획이 다르다(과제 {old['tasks']} → {len(tasks)}, 청크 {old['chunk']} → {chunk}). "
                                 "새 출력 디렉터리를 쓴다(I-10)")
            return cls(out_dir)
        for s in DIRS:
            (d / s).mkdir(parents=True, exist_ok=True)
        have = {p.name.split("@")[0].removesuffix(".json") for s in DIRS for p in (d / s).glob("*.json")}
        for i in range(plan["chunks"]):         # 만들다 죽은 큐: 빠진 청크만 채운다(청크 내용은 결정적이다)
            name = f"c{i:06d}"
            if name not in have:
                _write_new(d / "pending" / f"{name}.json", {"tasks": tasks[i * chunk:(i + 1) * chunk]})
        _write_new(d / "plan.json", plan)        # 마지막에 써서 "다 만들었음" 표식으로 쓴다
        return cls(out_dir)

    def add(self, tasks: list[dict], prefix: str = "x") -> str:
        name = f"{prefix}{time.time_ns():020d}_{os.getpid()}.json"
        _write_new(self.dir / "pending" / name, {"tasks": tasks})
        return name

    def claim(self, worker: str) -> Lease | None:
        for p in sorted((self.dir / "pending").glob("*.json")):
            dst = self.dir / "claimed" / f"{p.stem}@{worker}.json"
            try:
                os.rename(p, dst)
            except FileNotFoundError:            # 다른 워커가 먼저 잡았다
                continue
            os.utime(dst)
            return Lease(self, dst, p.name, worker, json.loads(dst.read_text(encoding="utf-8"))["tasks"])
        return None

    def leases(self) -> list[tuple[str, str, float]]:
        """(청크 이름, 워커, 마지막 갱신 뒤 경과 초)."""
        now, out = time.time(), []
        for p in sorted((self.dir / "claimed").glob("*.json")):
            name, _, worker = p.stem.partition("@")
            try:
                out.append((f"{name}.json", worker, now - p.stat().st_mtime))
            except FileNotFoundError:
                pass
        return out

    def reap(self, stale_s: float = LEASE_STALE_S, alive: Callable[[str], bool] = token_alive) -> list[str]:
        """주인이 사라졌거나 `stale_s`초 넘게 갱신이 없는 임대를 `pending`으로 되돌리고 그 청크 이름을 돌려준다."""
        back = []
        for name, worker, age in self.leases():
            if age > stale_s or not alive(worker):
                try:
                    os.rename(self.dir / "claimed" / f"{name.removesuffix('.json')}@{worker}.json", self.dir / "pending" / name)
                    back.append(name)
                except FileNotFoundError:        # 그사이 주인이 마쳤거나 반납했다
                    pass
        return back

    def counts(self) -> dict[str, int]:
        return {s: sum(1 for _ in (self.dir / s).glob("*.json")) for s in DIRS}

    def finished(self) -> bool:
        c = self.counts()
        return c["pending"] == 0 and c["claimed"] == 0


def sync_done(sink) -> int:
    """다른 워커가 이미 쓴 키를 `sink`의 완료 집합에 합친다(회수된 청크를 다시 잡았을 때의 중복 방지). 새로 안 키 수를 돌려준다."""
    recs, _ = read_runs(sink.dir)
    new = {key_id(r["key"]) for r in recs} - sink.done
    sink.done |= new
    return len(new)
