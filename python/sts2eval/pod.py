"""포드 안전 계층(설계서 4.9절, 불변식 I-11). `experiments/advisor/ad_value_lrank/vast_common.sh`의 이식이다.

- `ResourcePlan`: cgroup 실할당 코어(`nproc` 미사용), 여유 코어 max(4, 10%), 다른 작업 사용분, 메모리 70% 상한.
- `PodGuard`: 독립 세션 발사(nice·ionice·스레드 고정), PID 파일로만 하는 안전 종료, `gdrive-sts2:` 백업.
- `JobBoard`: `/root/AGENT_JOBS.md`의 자기 블록만 등록·갱신·종료한다.

종료 대상은 PID 파일의 프로세스 그룹 하나(`stop`) 또는 검증된 단일 PID(`stop_process`)뿐이다. 이름 패턴으로 프로세스를 찾아 신호를 보내는 코드는 두지 않는다.
"""
from __future__ import annotations

import fcntl
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

MEM_FRACTION = 0.70
GDRIVE_PREFIX = "gdrive-sts2:"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS")
GENERIC_PATTERNS = frozenset({"bash", "sshd", "tmux", "python", "python3"})
SHELL_COMM = frozenset({"bash", "sh", "dash", "zsh", "fish", "systemd", "init"})


class PodError(RuntimeError):
    """포드 안전 규칙 위반. 실행·종료·백업을 거부한다."""


class PlanRejected(PodError):
    """자원 계획이 cgroup 예산을 넘는다(I-11). 띄우지 않는다."""


class UnsafeStop(PodError):
    """종료 대상 검증에 실패했다. 어떤 신호도 더 보내지 않는다."""


@dataclass(frozen=True)
class Profile:
    nice: int
    ionice: tuple[str, ...]
    gpu: bool
    max_workers: int | None  # None이면 CPU 예산이 곧 상한
    server_nice: int = 10


PROFILES = {
    "quiet-cpu": Profile(15, ("-c", "3"), False, 12),
    "gpu-shared": Profile(10, ("-c", "2", "-n", "7"), True, 4),
    "search": Profile(15, ("-c", "2", "-n", "7"), True, None),
}


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _kv(path: Path) -> dict[str, int]:
    """`cpu.stat`·`memory.stat`·`meminfo` 형식(이름 값 [단위])."""
    return {p[0].rstrip(":"): int(p[1]) for p in (line.split() for line in (_read(path) or "").splitlines()) if len(p) >= 2}


@dataclass(frozen=True)
class CgroupFS:
    """cgroup v1·v2 읽기. 경로는 테스트에서 바꿔 끼운다."""
    root: Path = Path("/sys/fs/cgroup")
    proc_cgroup: Path = Path("/proc/self/cgroup")
    meminfo: Path = Path("/proc/meminfo")
    shm: Path = Path("/dev/shm")

    def _chain(self, controller: str) -> Iterable[Path]:
        """자기 cgroup에서 마운트 루트까지의 디렉터리. `controller`가 ""이면 v2."""
        for line in (_read(self.proc_cgroup) or "").splitlines():
            _, names, path = line.split(":", 2)
            if controller not in names.split(","):
                continue
            for mount in dict.fromkeys([self.root / names, self.root / controller]):
                d = mount / path.lstrip("/")
                while d != mount:
                    yield d
                    d = d.parent
                yield mount

    def cores(self, affinity: int | None = None) -> int:
        """할당 코어(내림). 자기 cgroup부터 루트까지의 quota와 CPU affinity 가운데 최솟값."""
        best = float(affinity or len(os.sched_getaffinity(0)))
        for d in self._chain(""):
            quota, _, period = (_read(d / "cpu.max") or "max").partition(" ")
            if quota != "max":
                best = min(best, int(quota) / int(period))
        for d in self._chain("cpu"):
            quota, period = _read(d / "cpu.cfs_quota_us"), _read(d / "cpu.cfs_period_us")
            if quota and period and int(quota) > 0:
                best = min(best, int(quota) / int(period))
        return int(best)

    def cpu_seconds(self) -> float | None:
        """컨테이너 cgroup 전체의 누적 CPU 초(호스트의 다른 테넌트 제외)."""
        usec = _kv(self.root / "cpu.stat").get("usage_usec")
        if usec is not None:
            return usec / 1e6
        for name in ("cpuacct", "cpu,cpuacct"):
            ns = _read(self.root / name / "cpuacct.usage")
            if ns:
                return int(ns) / 1e9
        return None

    def used_cores(self, sample_s: float = 3.0, sleep: Callable[[float], None] = time.sleep) -> float:
        a = self.cpu_seconds()
        if a is None:  # cgroup 계정이 없으면 ps의 평균 점유율(자기 프로세스 그룹 제외)
            out = subprocess.run(["ps", "-eo", "pcpu=,pgid="], capture_output=True, text=True, check=True).stdout
            return sum(float(c) for c, g in map(str.split, out.splitlines()) if int(g) != os.getpgrp()) / 100
        sleep(sample_s)
        return (self.cpu_seconds() - a) / sample_s

    def mem_limit(self) -> int:
        limits = [_kv(self.meminfo)["MemTotal"] * 1024]
        files = [d / "memory.max" for d in self._chain("")] + [d / "memory.limit_in_bytes" for d in self._chain("memory")]
        limits += [int(v) for v in map(_read, files) if v and v != "max"]
        return min(limits)

    def mem_used(self) -> int:
        """프로세스 메모리(페이지 캐시 제외) + /dev/shm. cgroup에 이미 잡힌 shmem은 두 번 더하지 않는다."""
        try:
            st = os.statvfs(self.shm)
            shm = (st.f_blocks - st.f_bfree) * st.f_frsize
        except OSError:
            shm = 0
        for d, usage, prefix in ((self.root, "memory.current", ""), (self.root / "memory", "memory.usage_in_bytes", "total_")):
            current = _read(d / usage)
            if current:
                stat = _kv(d / "memory.stat")
                cache = stat.get(prefix + ("cache" if prefix else "file"), 0)
                return int(current) - cache + max(stat.get(prefix + "shmem", 0), shm)
        info = _kv(self.meminfo)  # 호스트 루트 cgroup: shm은 이미 사용량에 들어 있다
        return (info["MemTotal"] - info["MemAvailable"]) * 1024


def spare_cores(cores: int) -> int:
    """SSH·시스템 몫: max(4, 10% 올림). 107코어면 11을 비워 총사용 96 이하."""
    return max(4, math.ceil(cores / 10))


@dataclass(frozen=True)
class ResourcePlan:
    cores: int
    other_cores: int
    mem_limit: int
    mem_used: int

    @classmethod
    def probe(cls, fs: CgroupFS = CgroupFS(), *, sample_s: float = 3.0, other_cores: int | None = None) -> ResourcePlan:
        """`other_cores`를 주지 않으면 환경 변수 `OTHER_CORES`, 그것도 없으면 실측한다."""
        if other_cores is None:
            env = os.environ.get("OTHER_CORES")
            other_cores = int(env) if env else math.ceil(fs.used_cores(sample_s))
        return cls(fs.cores(), other_cores, fs.mem_limit(), fs.mem_used())

    def cpu_budget(self, reserved: int = 0) -> int:
        return self.cores - spare_cores(self.cores) - self.other_cores - reserved

    def mem_budget(self) -> int:
        return int(self.mem_limit * MEM_FRACTION) - self.mem_used

    def check(self, workers: int, cores_per_worker: int, *, reserved: int = 0, planned_bytes: int = 0) -> None:
        budget = self.cpu_budget(reserved)
        if workers < 1 or cores_per_worker < 1 or workers * cores_per_worker > budget:
            raise PlanRejected(f"CPU: 워커 {workers} × {cores_per_worker}코어 > 예산 {budget} (할당 {self.cores}, "
                               f"여유 {spare_cores(self.cores)}, 다른 작업 {self.other_cores}, 예약 {reserved})")
        if planned_bytes > self.mem_budget():
            raise PlanRejected(f"메모리: 예정 {planned_bytes >> 20} MiB > 잔여 {self.mem_budget() >> 20} MiB "
                               f"(한도 {self.mem_limit >> 20} MiB × {MEM_FRACTION})")

    def fit_workers(self, profile: str, cores_per_worker: int = 2, *, reserved: int = 0) -> int:
        """프로파일 상한을 예산 안으로 줄인 워커 수. 하나도 못 띄우면 예외."""
        n = self.cpu_budget(reserved) // cores_per_worker
        cap = PROFILES[profile].max_workers
        n = n if cap is None else min(n, cap)
        self.check(n, cores_per_worker, reserved=reserved)
        return n


def pressure(fs: CgroupFS = CgroupFS(), *, sample_s: float = 3.0) -> list[str]:
    """실행 중 감시. 비어 있지 않으면 워커는 새 청크를 임대하지 않는다."""
    out = []
    cores, used = fs.cores(), fs.used_cores(sample_s)
    if used > cores - spare_cores(cores):
        out.append(f"cpu: {used:.1f} > {cores - spare_cores(cores)}코어")
    mem, cap = fs.mem_used(), int(fs.mem_limit() * MEM_FRACTION)
    if mem > cap:
        out.append(f"mem: {mem >> 20} > {cap >> 20} MiB")
    return out


def mps_active(procs: Mapping[int, Proc] | None = None, pipe_dir: Path | None = None) -> bool:
    """CUDA MPS 사용 감지. 학습과 GPU를 나누면 평가의 치명적 오류가 번질 수 있다."""
    pipe = pipe_dir or Path(os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps"))
    return (pipe / "control").exists() or any(
        p.comm.startswith("nvidia-cuda-mps") for p in (read_procs() if procs is None else procs).values())


def thread_env(profile: str = "quiet-cpu", *, rayon_threads: int = 1, gpus: Sequence[int] = (),
               base: Mapping[str, str] | None = None) -> dict[str, str]:
    """자식 환경 변수. GPU를 명시하지 않으면 `CUDA_VISIBLE_DEVICES`를 비워 학습 GPU를 고르지 않는다."""
    if gpus and not PROFILES[profile].gpu:
        raise PlanRejected(f"프로파일 {profile}은 GPU를 쓰지 않는다: {list(gpus)}")
    if rayon_threads < 1:
        raise PlanRejected(f"rayon_threads={rayon_threads} (0은 호스트 전체 코어를 뜻한다)")
    env = dict(os.environ if base is None else base)
    env.update(dict.fromkeys(THREAD_VARS, "1"), RAYON_NUM_THREADS=str(rayon_threads),
               CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
    return env


def wrap_cmd(cmd: Sequence[str], nice: int, ionice: Sequence[str]) -> list[str]:
    """`nice`·`ionice` 접두. `nice -n`은 상대값이므로 현재 값과의 차이만 올린다."""
    head = ["nice", "-n", str(max(0, nice - os.nice(0)))]
    if shutil.which("ionice"):
        head += ["ionice", *ionice]
    return head + [str(c) for c in cmd]


def apply_self_limits(profile: str, *, rayon_threads: int = 1, gpus: Sequence[int] = ()) -> None:
    """진입점에서 `torch` 임포트 전에 부른다. 이미 임포트됐으면 스레드 수를 직접 낮춘다. 자식은 물려받는다."""
    p = PROFILES[profile]
    os.environ.update(thread_env(profile, rayon_threads=rayon_threads, gpus=gpus))
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)
    os.nice(max(0, p.nice - os.nice(0)))
    if shutil.which("ionice"):
        subprocess.run(["ionice", *p.ionice, "-p", str(os.getpid())], check=False)


# ---- 프로세스 표와 PID 파일 ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    pgid: int
    sid: int
    state: str
    start: int  # 부팅 후 시작 시각(틱). PID 재사용 판별용
    comm: str
    cmdline: str


def read_procs(proc: Path = Path("/proc")) -> dict[int, Proc]:
    out = {}
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text(errors="replace")
            cmdline = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue  # 읽는 사이에 끝난 프로세스
        comm = stat[stat.index("(") + 1:stat.rindex(")")]
        f = stat[stat.rindex(")") + 2:].split()
        out[int(d.name)] = Proc(int(d.name), int(f[1]), int(f[2]), int(f[3]), f[0], int(f[19]), comm, cmdline)
    return out


def _members(procs: Mapping[int, Proc], pgid: int) -> list[Proc]:
    return [p for p in procs.values() if p.pgid == pgid and p.state not in "ZX"]


def _protected(procs: Mapping[int, Proc], self_pid: int) -> tuple[set[int], set[int]]:
    """자기·부모·모든 조상의 PID와, 그들의 PGID·SID.

    자기 자신이 프로세스 표에 없으면(다른 PID 네임스페이스의 /proc, 읽기 실패) 조상을 알 수 없으므로 거부한다(fail-closed).
    SID까지 보호하는 이유: 조상이 아니게 된 로그인 셸(nohup·재부모화)의 그룹도 현재 세션의 일부다.
    """
    if self_pid not in procs:
        raise UnsafeStop(f"자기 PID {self_pid}가 프로세스 표에 없어 조상을 검증할 수 없다")
    pids: set[int] = set()
    p = self_pid
    while p > 1 and p not in pids:
        pids.add(p)
        p = procs[p].ppid if p in procs else 0
    groups = {g for q in pids if q in procs for g in (procs[q].pgid, procs[q].sid)}
    return pids | {0, 1}, groups | {0, 1}


def _protected_comm(comm: str, *, shells: bool = False) -> bool:
    return comm == "ssh" or comm.startswith(("sshd", "tmux")) or (shells and comm in SHELL_COMM)


def _check_group(procs: Mapping[int, Proc], pgid: int, self_pid: int) -> None:
    pids, pgids = _protected(procs, self_pid)
    if pgid in pgids or pgid in pids:
        raise UnsafeStop(f"PGID {pgid}는 현재 셸·부모·조상의 그룹 또는 세션이다")
    for m in _members(procs, pgid):
        if m.pid in pids or _protected_comm(m.comm):
            raise UnsafeStop(f"PGID {pgid}에 보호 대상이 있다: pid {m.pid} ({m.comm})")


def _verify_common(procs: Mapping[int, Proc], pid: int, pattern: str, start: int | None) -> Proc:
    """패턴·존재·PID 재사용·명령줄. 그룹·단일 종료가 함께 쓴다."""
    if len(pattern.strip()) < 4 or pattern.strip() in GENERIC_PATTERNS:
        raise UnsafeStop(f"명령줄 패턴이 너무 일반적이다: {pattern!r}")
    p = procs.get(pid)
    if p is None or pid <= 1 or p.state in "ZX":
        raise UnsafeStop(f"pid {pid}를 확인할 수 없다")
    if start is not None and p.start != start:
        raise UnsafeStop(f"pid {pid}는 재사용됐다(시작 시각 {p.start} ≠ 기록 {start})")
    if pattern not in p.cmdline:
        raise UnsafeStop(f"pid {pid}의 명령줄이 {pattern!r}와 다르다: {p.cmdline[:200]!r}")
    return p


def verify_process(procs: Mapping[int, Proc], pid: int, pattern: str, *, self_pid: int, start: int | None = None) -> int:
    """단일 프로세스 종료 대상 검증(감독자와 같은 그룹의 워커 등). 자기·조상·현재 그룹·세션 리더, ssh·sshd·tmux·셸은 거부한다."""
    p = _verify_common(procs, pid, pattern, start)
    pids, pgids = _protected(procs, self_pid)
    if pid in pids or pid in pgids:
        raise UnsafeStop(f"pid {pid}는 현재 셸·부모·조상이거나 그 그룹·세션의 리더다")
    if _protected_comm(p.comm, shells=True):
        raise UnsafeStop(f"pid {pid}는 보호 대상이다({p.comm})")
    return pid


def verify_target(procs: Mapping[int, Proc], pid: int, pattern: str, *, self_pid: int, start: int | None = None) -> int:
    """PID 파일의 프로세스가 우리가 띄운 독립 세션 리더인지 확인하고 PGID를 돌려준다."""
    p = _verify_common(procs, pid, pattern, start)
    if not (p.pgid == pid and p.sid == pid):
        raise UnsafeStop(f"pid {pid}는 세션 리더가 아니다(pgid {p.pgid}, sid {p.sid})")
    _check_group(procs, pid, self_pid)
    return pid


def write_pid_file(path: Path, pid: int, *, procs: Callable[[], Mapping[int, Proc]] = read_procs) -> None:
    """`PID\n시작 시각\n`을 원자적으로 쓴다(시작 시각으로 PID 재사용을 판별한다). 프로세스가 이미 없으면 PID만 쓴다."""
    path = Path(path)
    leader = procs().get(pid)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(f"{pid}\n{leader.start}\n" if leader else f"{pid}\n")
    os.replace(tmp, path)


def read_pid_file(path: Path) -> tuple[int, int | None]:
    """첫 줄 PID, 둘째 줄 시작 시각(셸 발사기의 PID 파일에는 없다)."""
    words = Path(path).read_text().split()
    if not words or not all(w.isdigit() for w in words[:2]):
        raise UnsafeStop(f"PID 파일 형식이 아니다: {path}")
    return int(words[0]), int(words[1]) if len(words) > 1 else None


def _leader_gone(procs: Mapping[int, Proc], pid: int, start: int | None) -> bool:
    p = procs.get(pid)
    return p is None or p.state in "ZX" or (start is not None and p.start != start)


class PodGuard:
    """발사·중지·백업. 상태는 PID 파일에만 둔다."""

    def __init__(self, *, procs: Callable[[], Mapping[int, Proc]] = read_procs,
                 killpg: Callable[[int, int], None] = os.killpg, kill: Callable[[int, int], None] = os.kill,
                 sleep: Callable[[float], None] = time.sleep, self_pid: Callable[[], int] = os.getpid):
        self._procs, self._killpg, self._kill, self._sleep, self._self = procs, killpg, kill, sleep, self_pid

    def launch(self, cmd: Sequence[str], pid_file: Path, log_file: Path, *, profile: str = "quiet-cpu",
               rayon_threads: int = 1, gpus: Sequence[int] = (), env: Mapping[str, str] | None = None) -> subprocess.Popen:
        """독립 세션(pid = pgid = sid)으로 띄우고 PID 파일을 쓴다. 같은 PID 파일의 작업이 살아 있으면 거부한다."""
        pid_file, log_file, p = Path(pid_file), Path(log_file), PROFILES[profile]
        child_env = thread_env(profile, rayon_threads=rayon_threads, gpus=gpus, base=env)
        for d in (pid_file.parent, log_file.parent):
            d.mkdir(parents=True, exist_ok=True)
        if pid_file.exists():
            pid, start = read_pid_file(pid_file)  # 비어 있으면 다른 발사가 진행 중이므로 예외
            procs = self._procs()
            leader = procs.get(pid)
            reused = leader is not None and start is not None and leader.start != start
            if not reused and (_members(procs, pid) or not _leader_gone(procs, pid, start)):
                raise PodError(f"이미 실행 중(pgid {pid}): {pid_file}")
            pid_file.unlink()
        with open(pid_file, "x") as pf:
            try:
                with open(log_file, "ab") as out:
                    proc = subprocess.Popen(wrap_cmd(cmd, p.nice, p.ionice), stdin=subprocess.DEVNULL, stdout=out,
                                            stderr=subprocess.STDOUT, env=child_env, start_new_session=True)
            except BaseException:
                pid_file.unlink()
                raise
            leader = self._procs().get(proc.pid)
            pf.write(f"{proc.pid}\n{leader.start}\n" if leader else f"{proc.pid}\n")
        return proc

    def stop(self, pid_file: Path, pattern: str, *, term_wait_s: float = 60.0, kill_wait_s: float = 10.0) -> str:
        """검증 → 그 PGID에만 TERM → 대기 → 재검증 → KILL. 반환: `not_running`·`terminated`·`killed`."""
        pid_file = Path(pid_file)
        pid, start = read_pid_file(pid_file)
        procs = self._procs()
        if _leader_gone(procs, pid, start):
            leader = procs.get(pid)
            reused = leader is not None and start is not None and leader.start != start
            orphans = [] if reused else [m.pid for m in _members(procs, pid)]
            if orphans:  # 리더 없이는 명령줄을 확인할 수 없으므로 사람이 본다
                raise UnsafeStop(f"리더 {pid}는 끝났지만 그룹에 남은 프로세스가 있다: {orphans}")
            pid_file.unlink()
            return "not_running"
        pgid = verify_target(procs, pid, pattern, self_pid=self._self(), start=start)
        start = procs[pid].start
        for sig, wait_s, verdict in ((signal.SIGTERM, term_wait_s, "terminated"), (signal.SIGKILL, kill_wait_s, "killed")):
            procs = self._procs()
            _check_group(procs, pgid, self._self())
            log.info("%s → PGID %d", sig.name, pgid)
            try:
                self._killpg(pgid, sig)
            except ProcessLookupError:
                pass
            if self._wait_gone(pgid, start, wait_s):
                pid_file.unlink()
                return verdict
        raise PodError(f"KILL 후에도 PGID {pgid}가 남아 있다")

    def stop_process(self, pid_file: Path, pattern: str, *, term_wait_s: float = 20.0, kill_wait_s: float = 10.0) -> str:
        """그룹 리더가 아닌 단일 프로세스(감독자와 같은 그룹의 워커)의 종료. 검증 → 그 PID에만 TERM → 대기 → 재검증 → KILL.

        PID 파일에 시작 시각이 없으면(구 형식) 검증 시점의 시작 시각으로 고정해 대기·KILL 사이의 PID 재사용을 막는다.
        """
        pid_file = Path(pid_file)
        pid, start = read_pid_file(pid_file)
        procs = self._procs()
        if _leader_gone(procs, pid, start):
            pid_file.unlink()
            return "not_running"
        verify_process(procs, pid, pattern, self_pid=self._self(), start=start)
        start = procs[pid].start
        for sig, wait_s, verdict in ((signal.SIGTERM, term_wait_s, "terminated"), (signal.SIGKILL, kill_wait_s, "killed")):
            procs = self._procs()
            if _leader_gone(procs, pid, start):
                pid_file.unlink(missing_ok=True)
                return "terminated"                 # TERM 대기 직후에 끝났다
            verify_process(procs, pid, pattern, self_pid=self._self(), start=start)
            log.info("%s → PID %d", sig.name, pid)
            try:
                self._kill(pid, sig)
            except ProcessLookupError:
                pass
            if self._wait_pid_gone(pid, start, wait_s):
                pid_file.unlink(missing_ok=True)
                return verdict
        raise PodError(f"KILL 후에도 PID {pid}가 남아 있다")

    def _wait_pid_gone(self, pid: int, start: int, wait_s: float, step: float = 0.2) -> bool:
        for i in range(int(wait_s / step) + 1):
            if _leader_gone(self._procs(), pid, start):
                return True
            if i < int(wait_s / step):
                self._sleep(step)
        return False

    def _wait_gone(self, pgid: int, start: int, wait_s: float, step: float = 0.5) -> bool:
        for i in range(int(wait_s / step) + 1):
            procs = self._procs()
            leader = procs.get(pgid)
            if (leader is not None and leader.start != start) or not _members(procs, pgid):
                return True
            if i < int(wait_s / step):
                self._sleep(step)
        return False

    def backup(self, src: Path, dest: str, *, extra: Sequence[str] = (), run: Callable = subprocess.run,
               which: Callable = shutil.which) -> bool:
        """`gdrive-sts2:`로만 올린다. 실패(일 상한·네트워크·rclone 없음)는 False이며 다음 회차에 다시 한다."""
        if not dest.startswith(GDRIVE_PREFIX):
            raise PodError(f"원격에서는 {GDRIVE_PREFIX}만 쓴다: {dest}")
        if not Path(src).exists():
            raise PodError(f"백업 원본이 없다: {src}")
        if which("rclone") is None:
            log.warning("rclone이 없어 백업을 건너뛴다: %s", src)
            return False
        cmd = ["rclone", "copy", str(src), dest, "--drive-stop-on-upload-limit", "--transfers", "4", "--checkers", "8", *extra]
        code = run(wrap_cmd(cmd, 15, ("-c", "2", "-n", "7")), check=False).returncode
        if code:
            log.warning("백업 실패(rclone %d): %s → %s", code, src, dest)
        return code == 0


# ---- 게시판 -----------------------------------------------------------------------------------------------------------

def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%m-%d %H:%M")


def _clean(value: object) -> str:
    """한 줄로 접고 블록 표식을 만들 수 없게 한다."""
    return re.sub(r"\s+", " ", str(value)).replace("<!--", "< !--").strip()


class JobBoard:
    """`AGENT_JOBS.md`의 `<!-- job:ID -->` 블록. 잠금을 잡고 쓰기 직전에 다시 읽으며 자기 블록만 바꾼다.

    게시판 파일이 없으면(포드가 아닌 곳) 경고하고 False를 돌려준다.
    """

    def __init__(self, path: Path | str | None = None, *, now: Callable[[], str] = _utc):
        self.path = Path(path or os.environ.get("AGENT_JOBS", "/root/AGENT_JOBS.md"))
        self._now = now

    def register(self, job_id: str, *, owner: str, command: str, log_file: object, pid_file: object, processes: str,
                 resources: str, output: object, expected_end: str = "미정", progress: str = "시작") -> bool:
        now = self._now()
        fields = {"담당": owner, "상태": "진행 중", "시각(UTC)": f"시작 {now} · 예상 종료 {expected_end} · 마지막 갱신 {now}",
                  "명령": command, "로그": f"{log_file} · PID 파일: {pid_file}", "프로세스": processes, "자원": resources,
                  "출력": output, "진행": progress}

        def add(text: str) -> str:
            if self._span(text, job_id):
                raise PodError(f"이미 등록된 작업: {job_id}")
            return text + ("" if not text or text.endswith("\n") else "\n") + self._render(job_id, fields)

        return self._edit(job_id, add)

    def update(self, job_id: str, *, status: str | None = None, progress: str | None = None, processes: str | None = None,
               expected_end: str | None = None) -> bool:
        return self._update(job_id, None if expected_end is None else f"예상 종료 {expected_end}",
                            {"상태": status, "진행": progress, "프로세스": processes})

    def finish(self, job_id: str, status: str = "완료", *, progress: str | None = None) -> bool:
        return self._update(job_id, f"종료 {self._now()}", {"상태": status, "진행": progress})

    def _update(self, job_id: str, end_part: str | None, changes: Mapping[str, str | None]) -> bool:
        def change(text: str) -> str:
            span = self._span(text, job_id)
            if not span:
                raise PodError(f"등록되지 않은 작업: {job_id}")
            lines = text[span[0]:span[1]].splitlines()[1:-1]
            fields = dict(line[2:].split(": ", 1) for line in lines if line.startswith("- ") and ": " in line)
            start, end, _ = fields["시각(UTC)"].split(" · ")
            fields["시각(UTC)"] = f"{start} · {end_part or end} · 마지막 갱신 {self._now()}"
            fields.update({k: v for k, v in changes.items() if v is not None})
            return text[:span[0]] + self._render(job_id, fields) + text[span[1]:]

        return self._edit(job_id, change)

    @staticmethod
    def _render(job_id: str, fields: Mapping[str, object]) -> str:
        body = "".join(f"- {k}: {_clean(v)}\n" for k, v in fields.items())
        return f"<!-- job:{job_id} -->\n{body}<!-- /job:{job_id} -->\n"

    @staticmethod
    def _span(text: str, job_id: str) -> tuple[int, int] | None:
        head, tail = f"<!-- job:{job_id} -->", f"<!-- /job:{job_id} -->"
        a = text.find(head)
        if a < 0:
            return None
        b = text.find(tail, a)
        if b < 0 or "<!-- job:" in text[a + len(head):b]:
            raise PodError(f"게시판 블록이 깨졌다(닫는 표식 없음): {job_id}")
        b += len(tail)
        return a, b + 1 if text[b:b + 1] == "\n" else b

    def _edit(self, job_id: str, change: Callable[[str], str]) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", job_id):
            raise PodError(f"작업 ID 형식: {job_id!r}")
        if not self.path.exists():
            log.warning("게시판이 없다: %s (작업 %s)", self.path, job_id)
            return False
        path = self.path.resolve()
        with open(f"{path}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            text = change(path.read_bytes().decode())
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_bytes(text.encode())
            shutil.copymode(path, tmp)
            os.replace(tmp, path)
        return True
