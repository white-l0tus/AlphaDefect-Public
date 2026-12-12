"""sts2eval_pod 공용 테스트 도구."""
from pathlib import Path
from sts2eval.pod import (CgroupFS, PodGuard, Proc)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def cgfs(tmp_path: Path, proc_cgroup: str = "0::/a/b\n", mem_total_gib: int = 512) -> CgroupFS:
    write(tmp_path / "cgroup", proc_cgroup)
    write(tmp_path / "meminfo", f"MemTotal: {mem_total_gib << 20} kB\nMemAvailable: {(mem_total_gib - 10) << 20} kB\n")
    (tmp_path / "fs").mkdir(exist_ok=True)
    return CgroupFS(root=tmp_path / "fs", proc_cgroup=tmp_path / "cgroup", meminfo=tmp_path / "meminfo",
                    shm=tmp_path / "no_shm")


# ---- 프로세스 표와 종료 대상 검증 ------------------------------------------------------------------------------------------

def proc(pid, ppid=1, pgid=None, sid=None, state="S", start=100, comm="python", cmdline="python -m sts2eval run spec"):
    pgid = pid if pgid is None else pgid
    return Proc(pid, ppid, pgid, pgid if sid is None else sid, state, start, comm, cmdline)


def table(*procs):
    return {p.pid: p for p in procs}


# 10 sshd → 20 bash(부모 셸) → 30 현재 셸, 500 대상 작업(세션 리더)과 워커 501
SHELLS = (proc(10, comm="sshd", cmdline="sshd: root"), proc(20, ppid=10, comm="bash", cmdline="bash sts2eval"),
          proc(30, ppid=20, comm="bash", cmdline="bash sts2eval"))


class FakeWorld:
    """신호를 실제로 보내지 않는 프로세스 표. `dies[sig]`에 있는 PID가 그 신호에 사라진다."""

    def __init__(self, procs, dies):
        self.procs, self.dies, self.sent = dict(procs), dies, []

    def killpg(self, pgid, sig):
        self.sent.append((pgid, sig))
        for pid in self.dies.get(sig, ()):
            self.procs.pop(pid, None)

    def kill(self, pid, sig):
        self.sent.append(("pid", pid, sig))
        for p in self.dies.get(sig, ()):
            self.procs.pop(p, None)

    def guard(self):
        # 현재 셸(30)과 조상(20·10)은 언제나 표에 있다(실제 /proc과 같다). 자기 PID가 없으면 stop은 거부한다(fail-closed)
        return PodGuard(procs=lambda: {**table(*SHELLS), **self.procs}, killpg=self.killpg, kill=self.kill,
                        sleep=lambda s: None, self_pid=lambda: 30)


def pid_file(tmp_path, text="500\n100\n"):
    path = tmp_path / "job.pid"
    path.write_text(text)
    return path
