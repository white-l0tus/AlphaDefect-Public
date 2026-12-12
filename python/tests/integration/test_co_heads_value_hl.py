"""co_heads + value_hl 같이 켰을 때의 회귀 테스트 (B-1: 학습 루프의 `hl_c` 변수 가림).

  python -m pytest -q python/tests/integration/test_co_heads_value_hl.py

학습 루프 앞에서 만든 `hl_c = hl_consts(net.hl_edges)`(HL 상수 3개)를 결과 헤드 분기가 로짓 텐서로 다시 대입해,
다음 소배치의 `hl_target(R, net.hl_edges, cfg.hl_sigma, hl_c)`가
`lo, hi, width = consts`에서 `ValueError: too many values to unpack`으로 죽었다.
합성 배치로 `train.main`을 그대로 돌린다(엔진·GPU 불필요).
"""
from __future__ import annotations

import json
import signal

import numpy as np
import pytest
from tests.support.batches import ListSource, _common, _log_lines
from tests.support.models import varied_frame

from sts2rl import train
from sts2rl.features import Ragged

pytestmark = pytest.mark.integration

ROWS, MINIBATCH, EPOCHS = 32, 8, 2


def test_co_heads_with_value_hl(tmp_path, monkeypatch):
    collect = train.collect_and_prep

    def replay(st, src, version, cfg, **kwargs):
        rng = np.random.default_rng(49)
        item = {
            "mode": train.MODE_COMBAT,
            "slot": None,
            "stuck": 0,
            "win": True,
            "ragged": Ragged.from_obs([varied_frame(2 + i % 5, i) for i in range(ROWS)], np.full(ROWS, train.MODE_COMBAT)),
            "macro": np.zeros(ROWS, bool),
            "hp_delta": -0.2,
        }
        _common(rng, item, ROWS, version, cfg.model.fh_dims)
        item["vers"].fill(version)
        item["forced"].fill(False)
        item.pop("det", None)
        item.pop("phi_label", None)
        item["co_m"][:] = True      # 모든 소배치에서 결과 헤드 분기가 돌게 한다
        return collect(st, ListSource([("traj", 0, item)]), version, cfg, **kwargs)

    hl_target = train.hl_target
    consts_seen = []

    def spy(r, edges, sigma, consts=None):
        consts_seen.append(consts)
        return hl_target(r, edges, sigma, consts)

    monkeypatch.setattr(train, "collect_and_prep", replay)
    monkeypatch.setattr(train, "start_sampler", lambda *args: None)
    monkeypatch.setattr(train, "hl_target", spy)
    config = {
        "actors": 0,
        "eval_runs": 0,
        "learner_threads": 1,
        "batch_steps": ROWS,
        "total_steps": ROWS,
        "minibatch": MINIBATCH,
        "epochs": EPOCHS,
        "target_kl": 1e9,       # 중간에 멈추지 않고 모든 소배치를 돈다
        "co_heads": True,
        "model": {"d": 64, "heads": 4, "layers": 1, "value_hl": True},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    run_dir = tmp_path / "run"
    handler = signal.getsignal(signal.SIGTERM)
    rng_state = np.random.get_state()
    try:
        np.random.seed(9876)
        train.main(["--config", str(path), "--learner-device", "cpu", "--run-dir", str(run_dir)])
    finally:
        signal.signal(signal.SIGTERM, handler)
        np.random.set_state(rng_state)

    log = _log_lines(run_dir)[-1]
    assert log["nan_skipped"] == 0 and log["epochs"] == EPOCHS
    # 두 헤드가 실제로 학습 경로를 탔는지
    assert log["co_n"] == ROWS and log["co_hp_loss"] > 0 and log["loss_hl"] > 0
    # 가치 헤드 쪽 호출은 소배치마다 처음 만든 HL 상수(파이썬 실수 3개)를 그대로 받아야 한다
    value_consts = [c for c in consts_seen if c is not None]
    assert len(value_consts) == EPOCHS * ROWS // MINIBATCH
    assert len(set(value_consts)) == 1 and all(isinstance(x, float) for x in value_consts[0])
