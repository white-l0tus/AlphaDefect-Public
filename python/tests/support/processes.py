"""CPU 전용 반복 검사에서 깨끗한 서버 프로세스의 torch 임포트를 재사용한다."""
import multiprocessing as mp
import sys

import torch.multiprocessing as torch_mp


def cpu_context():
    if sys.platform != "linux":
        return mp.get_context("spawn")
    # 스레드가 있는 pytest 워커 자체를 fork하지 않는다. 실제 학습 CLI는 원래의 spawn을 사용한다.
    mp.set_forkserver_preload(["torch", "torch._dynamo", "sts2rl.train"])
    return mp.get_context("forkserver")


def cpu_workers(fn, *, args, nprocs):
    torch_mp.start_processes(fn, args=args, nprocs=nprocs, start_method=cpu_context().get_start_method())


def use_cpu_workers(monkeypatch):
    """합성 CPU 학습에서만 프로세스 생성 방식을 바꾼다. 전역 multiprocessing 설정은 유지한다."""
    from types import SimpleNamespace
    from sts2rl import ddp, train

    def context(method):
        assert method == "spawn"
        return cpu_context()

    for module in (train, ddp):
        monkeypatch.setattr(module, "mp", SimpleNamespace(get_context=context))
