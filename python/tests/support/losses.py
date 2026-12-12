"""wave1_speed 공용 테스트 도구."""
from __future__ import annotations

import numpy as np
import torch


from sts2env.protocol import TokenKind  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from tests.support.models import mixed_obs, varied_frame  # noqa: E402


def bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.dtype == torch.bool else a, b)


# ---------------------------------------------------------------- L1-d / L1-e 数据侧

def _data(n_frames=40, seed=0):
    obs, modes = [], []
    base, base_modes = mixed_obs()
    for i in range(n_frames):
        if i % 3 == 0:
            obs.append(varied_frame(3 + i % 4, seed * 1000 + i)); modes.append(0)
        else:
            obs.append(base[i % len(base)]); modes.append(int(base_modes[i % len(base)]))
    r = Ragged.from_obs(obs, np.asarray(modes))
    rng = np.random.default_rng(seed)
    hit = rng.choice(len(r.tok_ints), size=max(1, len(r.tok_ints) // 25), replace=False)
    r.tok_ints[hit, 0] = int(TokenKind.OPTION)
    r.tok_feats[hit, 15] = rng.integers(1, 50, len(hit))
    other = np.setdiff1d(np.flatnonzero(r.tok_ints[:, 0] == int(TokenKind.OPTION)), hit)
    r.tok_feats[other, 15] = 0
    return r


def _per_step(r, seed=0, frac=False):
    rng = np.random.default_rng(seed)
    n = len(r)
    w = (rng.random(n) < 0.8).astype(np.float32)
    if frac:
        w = w * rng.random(n).astype(np.float32)
    return {"ppo_w": w, "ppo_klw": (rng.random(n) < 0.7).astype(np.float32), "aux_m": (rng.random(n) < 0.4).astype(np.float32),
            "ppo_a": np.zeros(n, np.int64)}
