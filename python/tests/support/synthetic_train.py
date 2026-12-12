"""실제 학습·추론 서버에 결정적인 수집 입력을 공급한다."""
import signal
import traceback
from contextlib import contextmanager

import numpy as np

from sts2rl import actor, train
from sts2rl.features import Ragged
from sts2rl.prep import collect_and_prep
from tests.support.batches import ListSource, _common
from tests.support.collector import _RunEnv
from tests.support.models import varied_frame


@contextmanager
def training_session(monkeypatch):
    """CLI를 같은 프로세스에서 반복할 때 시그널 처리기를 복구한다."""
    handler = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(train, "start_sampler", lambda *args: None)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, handler)


def scripted_actor(rank, cfg, weights_path, out_queue, stop, infer_sock):
    actor._STOP = stop
    try:
        actor._actor_loop(rank, cfg, weights_path, out_queue, stop, _RunEnv(stop, runs=None), infer_sock=infer_sock)
    except Exception:
        out_queue.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        out_queue.cancel_join_thread()


def replay_batch(st, src, version, cfg, **kwargs):
    """동기·준비 프로세스 두 경로에서 동일한 버전의 전투 배치를 만든다."""
    n = cfg.batch_steps
    item = {
        "mode": train.MODE_COMBAT, "slot": None, "stuck": 0, "win": True,
        "ragged": Ragged.from_obs([varied_frame(2 + i % 5, i) for i in range(n)], np.full(n, train.MODE_COMBAT)),
        "macro": np.zeros(n, bool), "hp_delta": -0.2,
    }
    _common(np.random.default_rng(49), item, n, version, cfg.model.fh_dims)
    item["vers"].fill(version)
    item["forced"].fill(False)
    item.pop("det", None)
    item["fh_m"][:] = np.arange(n) % 3 != 0
    item.pop("phi_label", None)
    return collect_and_prep(st, ListSource([("traj", 0, item)]), version, cfg, **kwargs)
