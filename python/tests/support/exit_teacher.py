"""exit_teacher 공용 테스트 도구."""
from __future__ import annotations
from sts2rl import exit_teacher as et


# ================================================================ 5. 보정기

def synth(rng, n, a, b, scale=2.0):
    z = rng.normal(0, scale, n)
    y = (rng.random(n) < et.sigmoid(a * z + b)).astype(int)
    return z, y
