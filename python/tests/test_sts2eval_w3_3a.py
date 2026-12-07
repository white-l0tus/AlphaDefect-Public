"""sts2eval 절편 3A의 Fast Gate: run_search 로더 위임(W3-4).

  PYTHONPATH=python pytest -q python/tests/test_sts2eval_w3_3a.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "python" / "tests"), str(ROOT / "tools"), str(ROOT / "tools" / "future")]

import run_search as RS  # noqa: E402
import sts2env.env  # noqa: E402
from sts2eval import LoadError, load_policy  # noqa: E402
from sts2rl import features  # noqa: E402
from test_sts2eval_policy import combat_frame, small_net, write_ckpt  # noqa: E402

# ---------------------------------------------------------------- 로더 위임(W3-4)


class _NoEngine:
    def __init__(self, *a, **kw):
        pass

    def close(self):
        pass


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """엔진 프로세스만 가짜로 바꾼 run_search의 실제 적재 경로. 조립 기본값 전역은 되돌린다."""
    monkeypatch.setattr(sts2env.env, "_Process", _NoEngine)
    for g in ("DEDUP", "ATTEND", "XMEM"):
        monkeypatch.setattr(features, g, getattr(features, g))

    def make(ckpt, *extra, ema=False):
        a = RS.parse(["--seeds", "-", "--ckpt", str(ckpt), "--out", str(tmp_path), "--sims", "0", "--device", "cpu", *extra])
        a.ema = ema             # boss_pimc·tree_search의 --ema
        a.k_shard = 0
        return RS.RunTreeRunner(a)
    return make


def _same_state(net, expect):
    got = net.state_dict()
    assert set(got) == set(expect)
    for k in got:
        assert torch.equal(got[k], expect[k].to(got[k].dtype)), k


@pytest.mark.parametrize("kind,ema,key", [("infer", False, "state"), ("full", False, "state"),
                                          ("actor", False, "state"), ("actor", True, "ema_state")])
def test_runner_loads_requested_weights(tmp_path, runner, kind, ema, key):
    p = tmp_path / "c.pt"
    blob = write_ckpt(p, small_net(), kind=kind)
    r = runner(p, ema=ema)
    _same_state(r.net, load_policy(p, weights=key).net.state_dict())
    k = next(n for n, v in blob[key].items() if v.is_floating_point() and v.dim() >= 2 and float(v.abs().sum()) > 0)
    assert torch.equal(r.net.state_dict()[k], blob[key][k])
    assert r.version == 1000 and not r.net.training
    r.close()


@pytest.mark.parametrize("kind", ["infer", "full"])
def test_runner_ema_has_no_silent_fallback(tmp_path, runner, kind):
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), kind=kind)
    with pytest.raises(LoadError):
        runner(p, ema=True)


@pytest.mark.parametrize("extra,dedup", [((), "all"), (("--no-action-dedup",), "off")])
def test_runner_dedup_override_still_forwards(tmp_path, runner, extra, dedup):
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), action_dedup=True, action_dedup_scope="all")
    r = runner(p, *extra)
    assert r.dedup == r.net.action_dedup == dedup
    logits, values = r.ev.forward([combat_frame()], [RS.MODE_RUN])      # W1-7 전방 대조를 지난다
    assert len(logits) == len(values) == 1
    r.close()


def test_runner_zeroes_new_vocab_and_prints(tmp_path, runner, monkeypatch):
    from sts2rl.catalog import Catalog
    n = Catalog().vocab_size
    p = tmp_path / "c.pt"
    write_ckpt(p, small_net(), vocab_n=n - 5)
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    r = runner(p)
    assert f"词表 {n - 5} → {n} 项" in buf.getvalue()
    _same_state(r.net, load_policy(p, weights="state").net.state_dict())
    r.close()
