"""`sts2eval.pod`(설계서 4.9절) 단위 테스트. cgroup·프로세스 표·게시판은 임시 파일과 가짜 신호로 검증하고,
실제 신호는 이 테스트가 직접 띄운 독립 세션에만 보낸다."""
import signal
import subprocess

import pytest

from sts2eval import pod
from sts2eval.pod import (CgroupFS, PlanRejected, PodError, PodGuard, ResourcePlan, UnsafeStop, spare_cores, thread_env, verify_process, verify_target)

from tests.support.sts2eval_pod import (
    FakeWorld,
    SHELLS,
    cgfs,
    pid_file,
    proc,
    table,
    write,
)

GiB = 1 << 30


# ---- 자원 계획 ----------------------------------------------------------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("cores,spare", [(8, 4), (40, 4), (41, 5), (64, 7), (107, 11)])
def test_spare_cores(cores, spare):
    assert spare_cores(cores) == spare


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
def test_pressure_reports_intrusion(tmp_path, monkeypatch):
    fs = cgfs(tmp_path, mem_total_gib=100)
    monkeypatch.setattr(pod.os, "sched_getaffinity", lambda _: range(16))
    monkeypatch.setattr(CgroupFS, "used_cores", lambda self, sample_s=3.0: 11.0)
    assert pod.pressure(fs) == []
    monkeypatch.setattr(CgroupFS, "used_cores", lambda self, sample_s=3.0: 12.5)
    monkeypatch.setattr(CgroupFS, "mem_used", lambda self: 71 * GiB)
    assert [r.split(":")[0] for r in pod.pressure(fs)] == ["cpu", "mem"]


# ---- 실행 래퍼 ----------------------------------------------------------------------------------------------------------

@pytest.mark.unit
def test_thread_env_pins_threads_and_hides_gpus_by_default():
    env = thread_env("quiet-cpu", rayon_threads=3, base={"CUDA_VISIBLE_DEVICES": "0,1", "KEEP": "y"})
    assert all(env[v] == "1" for v in pod.THREAD_VARS)
    assert (env["RAYON_NUM_THREADS"], env["CUDA_VISIBLE_DEVICES"], env["KEEP"]) == ("3", "", "y")
    assert thread_env("gpu-shared", gpus=[3], base={})["CUDA_VISIBLE_DEVICES"] == "3"
    with pytest.raises(PlanRejected):
        thread_env("quiet-cpu", gpus=[0])
    with pytest.raises(PlanRejected):
        thread_env(rayon_threads=0)


@pytest.mark.unit
def test_wrap_cmd_adds_only_missing_niceness(monkeypatch):
    monkeypatch.setattr(pod.os, "nice", lambda inc: 10)
    monkeypatch.setattr(pod.shutil, "which", lambda name: "/usr/bin/" + name)
    assert pod.wrap_cmd(["x", "y"], 15, ("-c", "3")) == ["nice", "-n", "5", "ionice", "-c", "3", "x", "y"]
    assert pod.wrap_cmd(["x"], 0, ("-c", "3"))[2] == "0"
JOB = (proc(500), proc(501, ppid=500, pgid=500))


@pytest.mark.unit
def test_verify_target_accepts_isolated_session_leader():
    assert verify_target(table(*SHELLS, *JOB), 500, "sts2eval", self_pid=30, start=100) == 500


@pytest.mark.unit
@pytest.mark.parametrize("pid", [30, 20, 10])  # 현재 셸, 부모, 조상(sshd)
def test_verify_target_refuses_self_and_ancestors(pid):
    shells = [proc(p.pid, ppid=p.ppid, comm=p.comm, cmdline="x sts2eval") for p in SHELLS]
    with pytest.raises(UnsafeStop):
        verify_target(table(*shells), pid, "sts2eval", self_pid=30)


@pytest.mark.unit
def test_verify_target_refuses_group_of_current_shell():
    procs = table(proc(500), proc(30, ppid=20, pgid=500, comm="bash"))
    with pytest.raises(UnsafeStop):
        verify_target(procs, 500, "sts2eval", self_pid=30)


@pytest.mark.unit
@pytest.mark.parametrize("comm", ["sshd", "sshd-session", "ssh", "tmux: server", "tmux: client"])
def test_verify_target_refuses_group_with_ssh_or_tmux(comm):
    procs = table(*SHELLS, *JOB, proc(502, ppid=500, pgid=500, comm=comm))
    with pytest.raises(UnsafeStop):
        verify_target(procs, 500, "sts2eval", self_pid=30)


@pytest.mark.unit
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


@pytest.mark.unit
def test_verify_refuses_when_self_is_not_in_process_table():
    """다른 PID 네임스페이스의 /proc 등으로 자기·조상을 볼 수 없으면 아무것도 죽이지 않는다(fail-closed)."""
    with pytest.raises(UnsafeStop, match="자기 PID"):
        verify_target(table(*JOB), 500, "sts2eval", self_pid=30)
    with pytest.raises(UnsafeStop, match="자기 PID"):
        verify_process(table(*JOB), 501, "sts2eval", self_pid=30)


@pytest.mark.unit
def test_verify_target_refuses_own_session_even_if_not_ancestor():
    """현재 셸의 세션 리더(재부모화된 로그인 셸 등, 조상 사슬 밖)의 그룹은 거부한다."""
    me = proc(30, ppid=1, pgid=30, sid=400, comm="python", cmdline="python x")
    login = proc(400, ppid=1, comm="bash", cmdline="bash -l sts2eval")
    with pytest.raises(UnsafeStop, match="세션"):
        verify_target(table(me, login), 400, "sts2eval", self_pid=30)


@pytest.mark.unit
def test_verify_process_single_worker():
    worker = proc(501, ppid=500, pgid=500, sid=500, comm="python3", cmdline="python -m sts2eval worker /o --shard w000")
    procs = table(*SHELLS, proc(500), worker)
    assert verify_process(procs, 501, "sts2eval", self_pid=30, start=100) == 501
    for bad in (proc(501, ppid=500, pgid=500, sid=500, comm="bash", cmdline="bash sts2eval"),     # 셸
                proc(501, ppid=500, pgid=500, sid=500, comm="sshd", cmdline="sshd: sts2eval"),    # sshd
                proc(501, ppid=500, pgid=500, sid=500, state="Z")):                               # 좀비
        with pytest.raises(UnsafeStop):
            verify_process(table(*SHELLS, proc(500), bad), 501, "sts2eval", self_pid=30)
    for pid in (30, 20, 10):                                          # 자기·부모·조상
        shells = [proc(p.pid, ppid=p.ppid, comm="python", cmdline="x sts2eval") for p in SHELLS]
        with pytest.raises(UnsafeStop):
            verify_process(table(*shells), pid, "sts2eval", self_pid=30)
    with pytest.raises(UnsafeStop):
        verify_process(procs, 501, "run_eval", self_pid=30)            # 명령줄 불일치
    with pytest.raises(UnsafeStop):
        verify_process(procs, 501, "sts2eval", self_pid=30, start=99)  # PID 재사용


@pytest.mark.unit
def test_stop_terminates_only_the_group(tmp_path):
    world = FakeWorld(table(*SHELLS, *JOB), {signal.SIGTERM: [500, 501]})
    path = pid_file(tmp_path)
    assert world.guard().stop(path, "sts2eval") == "terminated"
    assert world.sent == [(500, signal.SIGTERM)] and not path.exists()


@pytest.mark.unit
def test_stop_escalates_when_workers_outlive_leader(tmp_path):
    world = FakeWorld(table(*JOB), {signal.SIGTERM: [500], signal.SIGKILL: [501]})
    assert world.guard().stop(pid_file(tmp_path), "sts2eval", term_wait_s=1) == "killed"
    assert world.sent == [(500, signal.SIGTERM), (500, signal.SIGKILL)]


@pytest.mark.unit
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


@pytest.mark.unit
def test_stop_process_terms_only_that_pid(tmp_path):
    worker = proc(501, ppid=500, pgid=500, sid=500)
    world = FakeWorld(table(proc(500), worker), {signal.SIGTERM: [501]})
    path = pid_file(tmp_path, "501\n100\n")
    assert world.guard().stop_process(path, "sts2eval") == "terminated"
    assert world.sent == [("pid", 501, signal.SIGTERM)] and not path.exists() and 500 in world.procs


@pytest.mark.unit
def test_stop_process_escalates_and_reverifies(tmp_path):
    world = FakeWorld(table(proc(501, pgid=500, sid=500)), {signal.SIGKILL: [501]})
    assert world.guard().stop_process(pid_file(tmp_path, "501\n"), "sts2eval", term_wait_s=0) == "killed"
    assert world.sent == [("pid", 501, signal.SIGTERM), ("pid", 501, signal.SIGKILL)]
    # TERM 뒤 PID가 다른 프로세스로 바뀌면(시작 시각 다름) KILL을 보내지 않는다
    world = FakeWorld(table(proc(501, pgid=500, sid=500)), {})
    original = world.kill

    def kill(pid, sig):
        original(pid, sig)
        world.procs[501] = proc(501, pgid=500, sid=500, start=777)

    world.kill = kill
    assert world.guard().stop_process(pid_file(tmp_path, "501\n"), "sts2eval", term_wait_s=0) == "terminated"
    assert world.sent == [("pid", 501, signal.SIGTERM)]


@pytest.mark.unit
def test_stop_process_refusals_send_nothing(tmp_path):
    for target, text in ((proc(501, pgid=500, sid=500, cmdline="train.py"), "501\n"),
                         (proc(20, ppid=10, comm="bash", cmdline="bash sts2eval"), "20\n")):
        world, path = FakeWorld(table(target), {}), pid_file(tmp_path, text)
        with pytest.raises(UnsafeStop):
            world.guard().stop_process(path, "sts2eval")
        assert world.sent == [] and path.exists()


# ---- 백업 --------------------------------------------------------------------------------------------------------------

@pytest.mark.unit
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
