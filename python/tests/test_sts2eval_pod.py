"""`sts2eval.pod`(설계서 4.9절) 단위 테스트. cgroup·프로세스 표·게시판은 임시 파일과 가짜 신호로 검증하고,
실제 신호는 이 테스트가 직접 띄운 독립 세션에만 보낸다."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sts2eval import pod
from sts2eval.pod import (CgroupFS, JobBoard, PlanRejected, PodError, PodGuard, Proc, ResourcePlan, UnsafeStop, read_procs,
                          spare_cores, thread_env, verify_target)

GiB = 1 << 30


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def cgfs(tmp_path: Path, proc_cgroup: str = "0::/a/b\n", mem_total_gib: int = 512) -> CgroupFS:
    write(tmp_path / "cgroup", proc_cgroup)
    write(tmp_path / "meminfo", f"MemTotal: {mem_total_gib << 20} kB\nMemAvailable: {(mem_total_gib - 10) << 20} kB\n")
    (tmp_path / "fs").mkdir(exist_ok=True)
    return CgroupFS(root=tmp_path / "fs", proc_cgroup=tmp_path / "cgroup", meminfo=tmp_path / "meminfo",
                    shm=tmp_path / "no_shm")


# ---- cgroup -----------------------------------------------------------------------------------------------------------

def test_cores_v2_takes_minimum_up_to_root_and_floors(tmp_path):
    fs = cgfs(tmp_path)
    write(fs.root / "cpu.max", "10750000 100000\n")  # 107.5코어
    write(fs.root / "a/cpu.max", "max 100000\n")
    write(fs.root / "a/b/cpu.max", "20000000 100000\n")
    assert fs.cores(affinity=256) == 107
    write(fs.root / "a/cpu.max", "800000 100000\n")
    assert fs.cores(affinity=256) == 8
    assert fs.cores(affinity=6) == 6


@pytest.mark.parametrize("mount", ["cpu", "cpu,cpuacct"])
def test_cores_v1_cfs_quota(tmp_path, mount):
    fs = cgfs(tmp_path, "4:cpu,cpuacct:/docker/x\n3:memory:/docker/x\n")
    write(fs.root / mount / "cpu.cfs_quota_us", "1600000\n")
    write(fs.root / mount / "cpu.cfs_period_us", "100000\n")
    assert fs.cores(affinity=128) == 16
    write(fs.root / mount / "cpu.cfs_quota_us", "-1\n")
    assert fs.cores(affinity=128) == 128


def test_cores_without_limit_is_affinity(tmp_path):
    assert cgfs(tmp_path).cores(affinity=12) == 12


def test_used_cores_samples_cpu_stat(tmp_path):
    fs = cgfs(tmp_path)
    write(fs.root / "cpu.stat", "usage_usec 1000000\nuser_usec 1\n")
    advance = lambda s: write(fs.root / "cpu.stat", f"usage_usec {1000000 + int(20 * s * 1e6)}\n")
    assert fs.used_cores(3.0, sleep=advance) == pytest.approx(20.0)


def test_memory_limit_and_usage_do_not_double_count_shm(tmp_path, monkeypatch):
    fs = cgfs(tmp_path)
    write(fs.root / "memory.max", "max\n")
    write(fs.root / "a/memory.max", f"{367 * GiB}\n")
    assert fs.mem_limit() == 367 * GiB
    write(fs.root / "memory.current", f"{100 * GiB}\n")
    write(fs.root / "memory.stat", f"anon 1\nfile {30 * GiB}\nshmem {20 * GiB}\n")
    assert fs.mem_used() == 90 * GiB  # 100 − 30(캐시, shmem 포함) + 20(shmem)
    shm = tmp_path / "shm"
    shm.mkdir()
    monkeypatch.setattr(pod.os, "statvfs", lambda p: os.statvfs_result((4096, GiB, 100, 75, 75, 0, 0, 0, 0, 255)))
    assert CgroupFS(fs.root, fs.proc_cgroup, fs.meminfo, shm).mem_used() == 95 * GiB  # df 25 GiB가 shmem보다 크다


def test_memory_without_cgroup_accounting_uses_meminfo(tmp_path):
    fs = cgfs(tmp_path, mem_total_gib=32)
    assert (fs.mem_limit(), fs.mem_used()) == (32 * GiB, 10 * GiB)


# ---- 자원 계획 ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cores,spare", [(8, 4), (40, 4), (41, 5), (64, 7), (107, 11)])
def test_spare_cores(cores, spare):
    assert spare_cores(cores) == spare


def test_plan_budget_and_rejection():
    plan = ResourcePlan(cores=107, other_cores=40, mem_limit=100 * GiB, mem_used=50 * GiB)
    assert plan.cpu_budget() == 56
    assert plan.cpu_budget(reserved=6) == 50
    plan.check(28, 2, planned_bytes=20 * GiB)
    with pytest.raises(PlanRejected):
        plan.check(29, 2)
    with pytest.raises(PlanRejected):
        plan.check(1, 1, planned_bytes=21 * GiB)  # 50 + 21 > 70
    assert plan.fit_workers("quiet-cpu") == 12
    assert plan.fit_workers("gpu-shared") == 4
    assert plan.fit_workers("search", cores_per_worker=1) == 56
    with pytest.raises(PlanRejected):
        ResourcePlan(8, 4, GiB, 0).fit_workers("quiet-cpu")  # 8 − 4 − 4 = 0


def test_probe_rounds_other_jobs_up_and_honors_override(tmp_path, monkeypatch):
    fs = cgfs(tmp_path)
    write(fs.root / "cpu.max", "800000 100000\n")
    write(fs.root / "cpu.stat", "usage_usec 0\n")
    monkeypatch.delenv("OTHER_CORES", raising=False)
    monkeypatch.setattr(pod.os, "sched_getaffinity", lambda _: range(64))
    monkeypatch.setattr(CgroupFS, "used_cores", lambda self, sample_s=3.0: 1.2)
    assert ResourcePlan.probe(fs).other_cores == 2
    monkeypatch.setenv("OTHER_CORES", "3")
    plan = ResourcePlan.probe(fs)
    assert (plan.cores, plan.other_cores) == (8, 3)


def test_pressure_reports_intrusion(tmp_path, monkeypatch):
    fs = cgfs(tmp_path, mem_total_gib=100)
    monkeypatch.setattr(pod.os, "sched_getaffinity", lambda _: range(16))
    monkeypatch.setattr(CgroupFS, "used_cores", lambda self, sample_s=3.0: 11.0)
    assert pod.pressure(fs) == []
    monkeypatch.setattr(CgroupFS, "used_cores", lambda self, sample_s=3.0: 12.5)
    monkeypatch.setattr(CgroupFS, "mem_used", lambda self: 71 * GiB)
    assert [r.split(":")[0] for r in pod.pressure(fs)] == ["cpu", "mem"]


# ---- 실행 래퍼 ----------------------------------------------------------------------------------------------------------

def test_thread_env_pins_threads_and_hides_gpus_by_default():
    env = thread_env("quiet-cpu", rayon_threads=3, base={"CUDA_VISIBLE_DEVICES": "0,1", "KEEP": "y"})
    assert all(env[v] == "1" for v in pod.THREAD_VARS)
    assert (env["RAYON_NUM_THREADS"], env["CUDA_VISIBLE_DEVICES"], env["KEEP"]) == ("3", "", "y")
    assert thread_env("gpu-shared", gpus=[3], base={})["CUDA_VISIBLE_DEVICES"] == "3"
    with pytest.raises(PlanRejected):
        thread_env("quiet-cpu", gpus=[0])
    with pytest.raises(PlanRejected):
        thread_env(rayon_threads=0)


def test_wrap_cmd_adds_only_missing_niceness(monkeypatch):
    monkeypatch.setattr(pod.os, "nice", lambda inc: 10)
    monkeypatch.setattr(pod.shutil, "which", lambda name: "/usr/bin/" + name)
    assert pod.wrap_cmd(["x", "y"], 15, ("-c", "3")) == ["nice", "-n", "5", "ionice", "-c", "3", "x", "y"]
    assert pod.wrap_cmd(["x"], 0, ("-c", "3"))[2] == "0"


def test_mps_detection(tmp_path):
    assert not pod.mps_active({}, tmp_path)
    assert pod.mps_active({5: proc(5, comm="nvidia-cuda-mps")}, tmp_path)


# ---- 프로세스 표와 종료 대상 검증 ------------------------------------------------------------------------------------------

def proc(pid, ppid=1, pgid=None, sid=None, state="S", start=100, comm="python", cmdline="python -m sts2eval run spec"):
    pgid = pid if pgid is None else pgid
    return Proc(pid, ppid, pgid, pgid if sid is None else sid, state, start, comm, cmdline)


def table(*procs):
    return {p.pid: p for p in procs}


# 10 sshd → 20 bash(부모 셸) → 30 현재 셸, 500 대상 작업(세션 리더)과 워커 501
SHELLS = (proc(10, comm="sshd", cmdline="sshd: root"), proc(20, ppid=10, comm="bash", cmdline="bash sts2eval"),
          proc(30, ppid=20, comm="bash", cmdline="bash sts2eval"))
JOB = (proc(500), proc(501, ppid=500, pgid=500))


def test_read_procs_parses_comm_with_spaces_and_parens(tmp_path):
    rest = ["S", "7", "42", "42"] + ["0"] * 15 + ["9999"] + ["0"] * 5
    write(tmp_path / "42/stat", f"42 (tmux: server) x)) {' '.join(rest)}\n")
    write(tmp_path / "42/cmdline", "tmux\0new\0")
    write(tmp_path / "self/stat", "ignored")
    p = read_procs(tmp_path)[42]
    assert (p.comm, p.ppid, p.pgid, p.sid, p.start, p.cmdline) == ("tmux: server) x)", 7, 42, 42, 9999, "tmux new")


def test_verify_target_accepts_isolated_session_leader():
    assert verify_target(table(*SHELLS, *JOB), 500, "sts2eval", self_pid=30, start=100) == 500


@pytest.mark.parametrize("pid", [30, 20, 10])  # 현재 셸, 부모, 조상(sshd)
def test_verify_target_refuses_self_and_ancestors(pid):
    shells = [proc(p.pid, ppid=p.ppid, comm=p.comm, cmdline="x sts2eval") for p in SHELLS]
    with pytest.raises(UnsafeStop):
        verify_target(table(*shells), pid, "sts2eval", self_pid=30)


def test_verify_target_refuses_group_of_current_shell():
    procs = table(proc(500), proc(30, ppid=20, pgid=500, comm="bash"))
    with pytest.raises(UnsafeStop):
        verify_target(procs, 500, "sts2eval", self_pid=30)


@pytest.mark.parametrize("comm", ["sshd", "sshd-session", "ssh", "tmux: server", "tmux: client"])
def test_verify_target_refuses_group_with_ssh_or_tmux(comm):
    procs = table(*SHELLS, *JOB, proc(502, ppid=500, pgid=500, comm=comm))
    with pytest.raises(UnsafeStop):
        verify_target(procs, 500, "sts2eval", self_pid=30)


@pytest.mark.parametrize("target,pattern,start", [
    (proc(500, pgid=499), "sts2eval", None),      # 그룹 리더 아님
    (proc(500, sid=20), "sts2eval", None),        # 세션 리더 아님
    (proc(500), "run_eval", None),                # 명령줄 불일치
    (proc(500), "python", None),                  # 너무 일반적인 패턴
    (proc(500), "", None),
    (proc(500), "sts2eval", 99),                  # PID 재사용
])
def test_verify_target_refusals(target, pattern, start):
    with pytest.raises(UnsafeStop):
        verify_target(table(*SHELLS, target), 500, pattern, self_pid=30, start=start)


class FakeWorld:
    """신호를 실제로 보내지 않는 프로세스 표. `dies[sig]`에 있는 PID가 그 신호에 사라진다."""

    def __init__(self, procs, dies):
        self.procs, self.dies, self.sent = dict(procs), dies, []

    def killpg(self, pgid, sig):
        self.sent.append((pgid, sig))
        for pid in self.dies.get(sig, ()):
            self.procs.pop(pid, None)

    def guard(self):
        return PodGuard(procs=lambda: dict(self.procs), killpg=self.killpg, sleep=lambda s: None)


def pid_file(tmp_path, text="500\n100\n"):
    path = tmp_path / "job.pid"
    path.write_text(text)
    return path


def test_stop_terminates_only_the_group(tmp_path):
    world = FakeWorld(table(*SHELLS, *JOB), {signal.SIGTERM: [500, 501]})
    path = pid_file(tmp_path)
    assert world.guard().stop(path, "sts2eval") == "terminated"
    assert world.sent == [(500, signal.SIGTERM)] and not path.exists()


def test_stop_escalates_when_workers_outlive_leader(tmp_path):
    world = FakeWorld(table(*JOB), {signal.SIGTERM: [500], signal.SIGKILL: [501]})
    assert world.guard().stop(pid_file(tmp_path), "sts2eval", term_wait_s=1) == "killed"
    assert world.sent == [(500, signal.SIGTERM), (500, signal.SIGKILL)]


def test_stop_reverifies_before_kill(tmp_path):
    world = FakeWorld(table(*JOB), {})
    world.dies = {signal.SIGTERM: []}
    original = world.killpg

    def killpg(pgid, sig):
        original(pgid, sig)
        world.procs[777] = proc(777, pgid=500, comm="sshd")

    world.killpg = killpg
    path = pid_file(tmp_path)
    with pytest.raises(UnsafeStop):
        world.guard().stop(path, "sts2eval", term_wait_s=0)
    assert world.sent == [(500, signal.SIGTERM)] and path.exists()


def test_stop_keeps_pid_file_when_group_survives_kill(tmp_path):
    path = pid_file(tmp_path)
    with pytest.raises(PodError):
        FakeWorld(table(*JOB), {}).guard().stop(path, "sts2eval", term_wait_s=0, kill_wait_s=0)
    assert path.exists()


@pytest.mark.parametrize("procs", [{}, table(proc(500, start=555)), table(proc(500, state="Z"))])
def test_stop_stale_pid_file_sends_nothing(tmp_path, procs):
    world, path = FakeWorld(procs, {}), pid_file(tmp_path)
    assert world.guard().stop(path, "sts2eval") == "not_running"
    assert world.sent == [] and not path.exists()


@pytest.mark.parametrize("text,procs", [
    ("500\n100\n", table(proc(501, pgid=500))),  # 리더 없이 남은 워커
    ("500\n100\n", table(proc(500, cmdline="train.py"))),
    ("-1\n", {}), ("", {}), ("abc\n", {}),
])
def test_stop_refusals_send_nothing(tmp_path, text, procs):
    world, path = FakeWorld(procs, {}), pid_file(tmp_path, text)
    with pytest.raises(UnsafeStop):
        world.guard().stop(path, "sts2eval")
    assert world.sent == [] and path.exists()


def wait_for(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timeout"
        time.sleep(0.05)


def test_launch_and_stop_real_session(tmp_path):
    ready = tmp_path / "ready"
    worker = f"import signal,time,pathlib; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path({str(ready)!r}).touch(); time.sleep(60)"
    leader = ("import subprocess,sys,time,os; "
              f"subprocess.Popen([sys.executable,'-c',{worker!r}]); "
              "print(os.environ['OMP_NUM_THREADS'], os.environ['RAYON_NUM_THREADS'], os.nice(0), flush=True); "
              "time.sleep(60)  # pod_test_marker")
    guard, path, out = PodGuard(), tmp_path / "run/job.pid", tmp_path / "run/job.log"
    proc_ = guard.launch([sys.executable, "-c", leader], path, out, rayon_threads=2)
    try:
        assert os.getpgid(proc_.pid) == proc_.pid == os.getsid(proc_.pid)
        assert pod.read_pid_file(path)[0] == proc_.pid and pod.read_pid_file(path)[1] is not None
        wait_for(lambda: ready.exists() and out.read_text().endswith("\n"))
        assert out.read_text().split() == ["1", "2", str(max(15, os.nice(0)))]
        with pytest.raises(PodError):
            guard.launch([sys.executable, "-c", "pass"], path, out)
        with pytest.raises(UnsafeStop):
            guard.stop(path, "some_other_job")
        assert proc_.poll() is None
        assert guard.stop(path, "pod_test_marker", term_wait_s=1, kill_wait_s=10) == "killed"  # 워커가 TERM을 무시한다
        assert proc_.wait(timeout=10) == -signal.SIGTERM and not path.exists()
        wait_for(lambda: not pod._members(read_procs(), proc_.pid))
    finally:
        if proc_.poll() is None or pod._members(read_procs(), proc_.pid):
            os.killpg(proc_.pid, signal.SIGKILL)
            proc_.wait(timeout=10)


def test_launch_failure_leaves_no_pid_file(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("no exec")

    monkeypatch.setattr(subprocess, "Popen", boom)
    with pytest.raises(OSError):
        PodGuard().launch(["x"], tmp_path / "j.pid", tmp_path / "j.log")
    assert not (tmp_path / "j.pid").exists()


def test_module_has_no_name_based_kill():
    source = Path(pod.__file__).read_text()
    assert not any(word in source for word in ("pkill", "killall", "os.kill(", "pgrep"))


# ---- 게시판 -------------------------------------------------------------------------------------------------------------

OTHER = "# 작업 게시판\n\n- [RUNNING] run10_v4a | 학습 | pgid 1234\n"


def board(tmp_path, clock):
    path = tmp_path / "AGENT_JOBS.md"
    path.write_text(OTHER)
    path.chmod(0o664)
    return JobBoard(path, now=lambda: clock[0])


def register(b, job="w1-1"):
    return b.register(job, owner="sts2eval w1", command="python -m sts2eval run s.toml", log_file="/o/launcher.log",
                      pid_file="/o/run.pid", processes="PGID 41233", resources="CPU 64코어(nice 15)", output="/o")


def test_job_board_lifecycle_touches_only_own_block(tmp_path):
    clock = ["12-07 05:32"]
    b = board(tmp_path, clock)
    assert register(b)
    text = b.path.read_text()
    assert text.startswith(OTHER + "<!-- job:w1-1 -->\n") and text.endswith("<!-- /job:w1-1 -->\n")
    for line in ("- 상태: 진행 중", "- 시각(UTC): 시작 12-07 05:32 · 예상 종료 미정 · 마지막 갱신 12-07 05:32",
                 "- 로그: /o/launcher.log · PID 파일: /o/run.pid", "- 자원: CPU 64코어(nice 15)"):
        assert line in text

    register(b, "w1-10")  # 접두가 같은 다른 작업
    with b.path.open("a") as f:
        f.write("- 다른 에이전트의 메모\n")
    before = b.path.read_text()
    other_block = before[before.index("<!-- job:w1-10 -->"):]

    clock[0] = "12-07 05:47"
    b.update("w1-1", progress="base 4,120 / 10,000", expected_end="12-07 06:05")
    text = b.path.read_text()
    assert "- 시각(UTC): 시작 12-07 05:32 · 예상 종료 12-07 06:05 · 마지막 갱신 12-07 05:47" in text
    assert "- 진행: base 4,120 / 10,000" in text and text.endswith(other_block) and text.startswith(OTHER)

    clock[0] = "12-07 06:01"
    b.finish("w1-1")
    text = b.path.read_text()
    assert "- 상태: 완료" in text and "· 종료 12-07 06:01 · 마지막 갱신 12-07 06:01" in text
    assert text.endswith(other_block) and b.path.stat().st_mode & 0o777 == 0o664
    assert not list(tmp_path.glob(".*.tmp"))


def test_job_board_rejects_bad_input_without_writing(tmp_path):
    b = board(tmp_path, ["t"])
    register(b)
    before = b.path.read_text()
    with pytest.raises(PodError):
        register(b)
    with pytest.raises(PodError):
        b.update("unknown", progress="x")
    with pytest.raises(PodError):
        b.update("bad id -->", progress="x")
    assert b.path.read_text() == before
    b.update("w1-1", progress="한 줄\n<!-- /job:w1-1 -->")  # 표식 주입은 접힌다
    assert b.path.read_text().count("<!-- /job:w1-1 -->") == 1


def test_job_board_refuses_broken_block(tmp_path):
    b = board(tmp_path, ["t"])
    broken = OTHER + "<!-- job:w1-1 -->\n- 상태: 진행 중\n<!-- job:x -->\n<!-- /job:x -->\n"
    b.path.write_text(broken)
    with pytest.raises(PodError):
        b.finish("w1-1")
    assert b.path.read_text() == broken


def test_job_board_missing_file_is_reported(tmp_path, caplog):
    assert register(JobBoard(tmp_path / "none.md")) is False
    assert not (tmp_path / "none.md").exists() and "none.md" in caplog.text


# ---- 백업 --------------------------------------------------------------------------------------------------------------

def test_backup_uses_scoped_remote_only(tmp_path):
    calls = []

    def run(cmd, check):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, len(calls) - 1)

    guard, have = PodGuard(), lambda name: "/usr/bin/rclone"
    for dest in ("gdrive:sts2-archive/x", "/tmp/x", "gdrive-sts2x:y"):
        with pytest.raises(PodError):
            guard.backup(tmp_path, dest, run=run, which=have)
    with pytest.raises(PodError):
        guard.backup(tmp_path / "missing", "gdrive-sts2:x", run=run, which=have)
    assert calls == []
    assert guard.backup(tmp_path, "gdrive-sts2:fool114/eval", run=run, which=have) is True
    cmd = calls[0]
    assert cmd[0] == "nice" and "--drive-stop-on-upload-limit" in cmd
    assert cmd[cmd.index("rclone"):][:4] == ["rclone", "copy", str(tmp_path), "gdrive-sts2:fool114/eval"]
    assert guard.backup(tmp_path, "gdrive-sts2:x", run=run, which=have) is False  # rclone 실패
    assert guard.backup(tmp_path, "gdrive-sts2:x", run=run, which=lambda name: None) is False
    assert len(calls) == 2


def test_apply_self_limits_in_child_process():
    code = ("import os; from sts2eval import pod; pod.apply_self_limits('quiet-cpu', rayon_threads=2); import torch; "
            "print(os.nice(0), os.environ['OMP_NUM_THREADS'], os.environ['RAYON_NUM_THREADS'], torch.get_num_threads(), "
            "repr(os.environ['CUDA_VISIBLE_DEVICES']))")
    env = {**os.environ, "PYTHONPATH": str(Path(pod.__file__).parents[1])}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == [str(max(15, os.nice(0))), "1", "2", "1", "''"]
