"""Gate-only interpreter hook: seeds the *global* NumPy / random RNGs in every gate process, including ``spawn``
children (DDP ranks, the prep process, the fixture actor), which inherit PYTHONPATH but not the parent's RNG state.

Why: sts2rl.train draws minibatch permutations, the combat-value subsample, PPG / phi / survival picks from the
unseeded global ``np.random`` (TrainConfig.seed only seeds torch), so two otherwise identical learner runs differ.
Active only when REFACTOR_GATE_NP_SEED is set (replay.py sets it); does nothing otherwise.
"""
import os

_seed = os.environ.get("REFACTOR_GATE_NP_SEED")
if _seed is not None:
    import random

    import numpy as np

    random.seed(int(_seed))
    np.random.seed(int(_seed))
