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
from sts2eval.pod import (CgroupFS, JobBoard, PodError, PodGuard, UnsafeStop, read_procs)

from tests.support.sts2eval_pod import (
    FakeWorld,
    cgfs,
    pid_file,
    proc,
    table,
    write,
)

GiB = 1 << 30


# ---- cgroup -----------------------------------------------------------------------------------------------------------

@pytest.mark.integration
def test_cores_v2_takes_minimum_up_to_root_and_floors(tmp_path):
    fs = cgfs(tmp_path)
    write(fs.root / "cpu.max", "10750000 100000\n")  # 107.5코어
    write(fs.root / "a/cpu.max", "max 100000\n")
    write(fs.root / "a/b/cpu.max", "20000000 100000\n")
    assert fs.cores(affinity=256) == 107
    write(fs.root / "a/cpu.max", "800000 100000\n")
    assert fs.cores(affinity=256) == 8
    assert fs.cores(affinity=6) == 6


@pytest.mark.integration
@pytest.mark.parametrize("mount", ["cpu", "cpu,cpuacct"])
def test_cores_v1_cfs_quota(tmp_path, mount):
    fs = cgfs(tmp_path, "4:cpu,cpuacct:/docker/x\n3:memory:/docker/x\n")
    write(fs.root / mount / "cpu.cfs_quota_us", "1600000\n")
    write(fs.root / mount / "cpu.cfs_period_us", "100000\n")
    assert fs.cores(affinity=128) == 16
    write(fs.root / mount / "cpu.cfs_quota_us", "-1\n")
    assert fs.cores(affinity=128) == 128


@pytest.mark.integration
def test_cores_without_limit_is_affinity(tmp_path):
    assert cgfs(tmp_path).cores(affinity=12) == 12


@pytest.mark.integration
def test_used_cores_samples_cpu_stat(tmp_path):
    fs = cgfs(tmp_path)
    write(fs.root / "cpu.stat", "usage_usec 1000000\nuser_usec 1\n")
    advance = lambda s: write(fs.root / "cpu.stat", f"usage_usec {1000000 + int(20 * s * 1e6)}\n")
    assert fs.used_cores(3.0, sleep=advance) == pytest.approx(20.0)


@pytest.mark.integration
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


@pytest.mark.integration
def test_memory_without_cgroup_accounting_uses_meminfo(tmp_path):
    fs = cgfs(tmp_path, mem_total_gib=32)
    assert (fs.mem_limit(), fs.mem_used()) == (32 * GiB, 10 * GiB)


@pytest.mark.integration
def test_mps_detection(tmp_path):
    assert not pod.mps_active({}, tmp_path)
    assert pod.mps_active({5: proc(5, comm="nvidia-cuda-mps")}, tmp_path)
JOB = (proc(500), proc(501, ppid=500, pgid=500))


@pytest.mark.integration
def test_read_procs_parses_comm_with_spaces_and_parens(tmp_path):
    rest = ["S", "7", "42", "42"] + ["0"] * 15 + ["9999"] + ["0"] * 5
    write(tmp_path / "42/stat", f"42 (tmux: server) x)) {' '.join(rest)}\n")
    write(tmp_path / "42/cmdline", "tmux\0new\0")
    write(tmp_path / "self/stat", "ignored")
    p = read_procs(tmp_path)[42]
    assert (p.comm, p.ppid, p.pgid, p.sid, p.start, p.cmdline) == ("tmux: server) x)", 7, 42, 42, 9999, "tmux new")


@pytest.mark.integration
def test_write_pid_file_records_start_time(tmp_path):
    path = tmp_path / "x.pid"
    pod.write_pid_file(path, os.getpid())
    pid, start = pod.read_pid_file(path)
    assert pid == os.getpid() and start == read_procs()[os.getpid()].start


@pytest.mark.integration
def test_stop_keeps_pid_file_when_group_survives_kill(tmp_path):
    path = pid_file(tmp_path)
    with pytest.raises(PodError):
        FakeWorld(table(*JOB), {}).guard().stop(path, "sts2eval", term_wait_s=0, kill_wait_s=0)
    assert path.exists()


@pytest.mark.integration
@pytest.mark.parametrize("procs", [{}, table(proc(500, start=555)), table(proc(500, state="Z"))])
def test_stop_stale_pid_file_sends_nothing(tmp_path, procs):
    world, path = FakeWorld(procs, {}), pid_file(tmp_path)
    assert world.guard().stop(path, "sts2eval") == "not_running"
    assert world.sent == [] and not path.exists()


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
def test_launch_failure_leaves_no_pid_file(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("no exec")

    monkeypatch.setattr(subprocess, "Popen", boom)
    with pytest.raises(OSError):
        PodGuard().launch(["x"], tmp_path / "j.pid", tmp_path / "j.log")
    assert not (tmp_path / "j.pid").exists()


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
def test_job_board_refuses_broken_block(tmp_path):
    b = board(tmp_path, ["t"])
    broken = OTHER + "<!-- job:w1-1 -->\n- 상태: 진행 중\n<!-- job:x -->\n<!-- /job:x -->\n"
    b.path.write_text(broken)
    with pytest.raises(PodError):
        b.finish("w1-1")
    assert b.path.read_text() == broken


@pytest.mark.integration
def test_job_board_missing_file_is_reported(tmp_path, caplog):
    assert register(JobBoard(tmp_path / "none.md")) is False
    assert not (tmp_path / "none.md").exists() and "none.md" in caplog.text


@pytest.mark.integration
def test_apply_self_limits_in_child_process():
    code = ("import os; from sts2eval import pod; pod.apply_self_limits('quiet-cpu', rayon_threads=2); import torch; "
            "print(os.nice(0), os.environ['OMP_NUM_THREADS'], os.environ['RAYON_NUM_THREADS'], torch.get_num_threads(), "
            "repr(os.environ['CUDA_VISIBLE_DEVICES']))")
    env = {**os.environ, "PYTHONPATH": str(Path(pod.__file__).parents[1])}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == [str(max(15, os.nice(0))), "1", "2", "1", "''"]
