"""bucketnet_surv 공용 테스트 도구."""
from __future__ import annotations

import numpy as np
from tests.support.checkpoints import write_ckpt
from tests.support.architecture import net_of

from sts2eval.policy import PolicyRunner
from sts2rl.features import Ragged, collate_ragged


def policy(tmp_path, arch):
    path = tmp_path / "model.pt"
    write_ckpt(path, net_of(**arch))
    return PolicyRunner.from_checkpoint(path, precision="fp32_strict")


def batch_of(reference, frames):
    return collate_ragged(Ragged.from_obs(frames, np.ones(len(frames), np.int64)), **reference.contract.collate_kwargs())
