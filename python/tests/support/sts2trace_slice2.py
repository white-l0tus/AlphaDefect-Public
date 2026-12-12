"""sts2trace_slice2 공용 테스트 도구."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
from sts2env.protocol import (CAND_FEATS, CAND_INTS, HEADER_INTS, TOK_FEATS, TOK_INTS, TOK_PRIV, ActionKind as A,  # noqa: E402
                              DecisionKind as D, Obs, TokenKind as T, Zone)
from sts2eval.sink import key_id, read_runs  # noqa: E402
from sts2trace import dataset, exporter, schema  # noqa: E402

VOCAB = ["<pad>", "CARD.ALPHA", "CARD.BETA", "RELIC.ONE", "RELIC.TWO", "MAPNODE:Monster", "MAPNODE:Elite", "REST:SMITH",
         "SHOP:CARD_REMOVAL", "POTION.BREW", "ALT:SKIP", "EVENTOPT:NEOW.pages.INITIAL.options.ONE",
         "EVENTOPT:NEOW.pages.INITIAL.options.TWO"]
V = {name: i for i, name in enumerate(VOCAB)}


def frame(decision=D.COMBAT, cands=((A.END_TURN,),), toks=(), *, floor=1, act=0, hp=50, max_hp=70, gold=99, done=False,
          victory=False, stuck=False, extra=None, turn=0, slots=3, in_combat=None):
    """후보: (행동 종류[, 어휘 이름[, 가리키는 기록]]). 기록: (종류, 어휘 이름, 구역[, aux[, 특징3]]). 0번 기록은 전역이다."""
    all_toks = [(T.GLOBAL, None, Zone.NONE), *toks]
    n, m = len(all_toks), 0 if done else len(cands)
    ti, tf = np.zeros((n, TOK_INTS), np.int32), np.zeros((n, TOK_FEATS), np.float32)
    for i, t in enumerate(all_toks):
        kind, name, zone, aux, f3 = (*t, 0, 0)[:5] if len(t) < 5 else t
        ti[i] = (int(kind), V.get(name, 0), int(zone), -1, V.get(aux, 0) if isinstance(aux, str) else aux)
        tf[i, 3] = f3
    tf[0, 9], tf[0, 11] = turn, slots
    ci = np.zeros((m, CAND_INTS), np.int32)
    for k, c in enumerate(cands[:m]):
        kind, name, ref = (*c, None, None)[:3]
        ci[k] = (int(kind), -1 if ref is None else ref, -1, V.get(name, 0), 0)
    h = np.zeros(HEADER_INTS, np.int32)
    inside = decision == D.COMBAT if in_combat is None else in_combat
    h[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15]] = [27, int(decision), n, m, done, victory, act, floor, hp, max_hp, gold, inside,
                                                     stuck]
    return Obs(h, ti, tf, np.zeros((n, TOK_PRIV), np.float32), ci, np.zeros((m, CAND_FEATS), np.float32), extra=extra)


def assert_same_records(out: Path, trace_dir: Path | None = None) -> dict:
    """G2-2: JSONL의 기록과 `.s2t`에서 되만든 기록이 키별로 같다. {시드: 트레이스 레코드}를 돌려준다."""
    want = {key_id(r["key"]): r for r in read_runs(out)[0]}
    got, recs = {}, {}
    for rec in dataset.open_dataset(trace_dir or out / "trace").iter():
        e = exporter.eval_record(rec)
        got[key_id(e["key"])] = e
        recs[rec.core.seed if rec.core.origin.kind == schema.OriginKind.SEED else f"{rec.core.seed}+child"] = rec
    assert got.keys() == want.keys()
    for k in want:
        assert exporter.same(got[k], want[k]), exporter.diff(got[k], want[k])
    return recs


# ---------------------------------------------------------------- G2-1: 기본 꺼짐

def _raw(**kw):
    return {"name": "n", "backend": "csharp", "seeds": ["A"], "weights": "ema", **kw}
