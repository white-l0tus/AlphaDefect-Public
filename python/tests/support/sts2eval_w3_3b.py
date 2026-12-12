"""sts2eval_w3_3b 공용 테스트 도구."""
from __future__ import annotations


def dec(seed, v, q1, *, greedy=0, prior=None, qr=None, room="Boss"):
    m = len(q1)
    return {"seed": seed, "room": room, "kind": "turn", "v": v, "greedy": greedy, "prior": prior or [0.5] + [0.5 / (m - 1)] * (m - 1),
            "q1": q1, "qr": qr or [[v] * len(q1[0]) for _ in q1], "ql": q1, "hp_end": [[1] * len(q1[0])] * m,
            "died": [[False] * len(q1[0])] * m, "errors": 0}
