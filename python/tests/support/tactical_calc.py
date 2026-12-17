"""tactical_calc 공용 테스트 도구."""
from __future__ import annotations

import dataclasses
import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
from sts2env.protocol import TAC_CAND, TAC_GLOB, tac_cand_width  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402
from tests.support.models import randomize_zero  # noqa: E402
from tests.support.checkpoints import combat_frame  # noqa: E402
from tests.support.architecture import RUN9, SMALL  # noqa: E402
OUT_KEYS = ("v_pub", "v_pub_hl", "aux", "surv", "g")


@pytest.fixture(autouse=True)
def _restore_globals():
    saved = FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC, FEAT.TACTICAL_CALC
    yield
    FEAT.ATTEND, FEAT.XMEM, FEAT.DOMAIN_CALC, FEAT.TACTICAL_CALC = saved


# ================================================================ 합성 블록·배치 도우미

def attach_tc(frames, seed=0, dom=None, ver=1):
    """프레임마다 유한한 합성 블록(범위 [−1, 2], valid=1, 23열 권능 번호)을 붙인다."""
    rng = np.random.default_rng(seed)
    out = []
    for i, o in enumerate(frames):
        g = rng.uniform(-1, 2, TAC_GLOB).astype(np.float32)
        g[0] = 1.0
        g[23] = float(rng.integers(0, 13) if dom is None else dom)
        c = rng.uniform(-1, 2, (len(o.cand_ints), tac_cand_width(ver))).astype(np.float32)
        c[:, 0] = 1.0
        out.append(dataclasses.replace(o, tac_glob=g, tac_cand=c))
    return out


def mcfg(dc=False, tc=0, **kw):
    return ModelConfig(**{**SMALL, **RUN9, **kw, "domain_calc": dc, "tactical_calc": tc})


def make_net(seed=0, dc=False, tc=0, **kw):
    torch.manual_seed(seed)
    net = PolicyValueNet(mcfg(dc, tc, **kw)).eval()
    randomize_zero(net, seed)
    return net


def outs(net, b, fn="forward_all"):
    with torch.no_grad():
        if fn == "forward_all":
            lg, v, phi, ex = net.forward_all(b, private_value=True)
            return {"logits": lg, "value": v, "phi": phi, **{k: ex[k] for k in OUT_KEYS if k in ex}}
        if fn == "forward_actor":
            return dict(zip(("logits", "value", "phi"), net.forward_actor(b)))
        return dict(zip(("logits", "value"), net.forward_infer(b)))


def same(a: dict, b: dict, bytewise=False):
    assert a.keys() == b.keys()
    for k in a:
        if bytewise:
            assert a[k].dtype == b[k].dtype and torch.equal(a[k].contiguous().view(torch.uint8), b[k].contiguous().view(torch.uint8)), k
        else:
            assert torch.equal(a[k], b[k]), (k, float((a[k] - b[k]).nan_to_num().abs().max()))


# ================================================================ 5. 평가 계약·ADINFER2

def _blob(dc=False, tc=0, character=None, **cfg_kw):
    mc = ModelConfig(**{**SMALL, **RUN9, "domain_calc": dc, "tactical_calc": tc})
    cfg = TrainConfig(model=mc, **cfg_kw).to_dict()
    if character:
        cfg["character"] = character
    return {"config": cfg, "obs_format": 27, "version": 1}


# ================================================================ 6. 와이어: 수집기·평가 풀

def make_body(obs, ids, section=None, n_ext=None, tag=b"TAC1", widths=(TAC_GLOB, TAC_CAND), nbytes=None, tail=b"", fmt=27):
    """fool-envd poll 응답 본문(형식 27·28)을 합성한다. section 이 주어지면 확장 구획 1개를 붙인다."""
    n = len(obs)
    b = bytearray(struct.pack("<I", n))
    b += np.asarray(ids, "<i4").tobytes() + np.zeros(n, "u1").tobytes()
    headers = np.stack([o.header for o in obs]).astype("<i4")
    headers[:, 0] = fmt
    b += headers.tobytes()
    b += np.concatenate([[0], np.cumsum([len(o.tok_ints) for o in obs])]).astype("<i8").tobytes()
    b += np.concatenate([[0], np.cumsum([len(o.cand_ints) for o in obs])]).astype("<i8").tobytes()
    b += np.concatenate([o.tok_ints for o in obs]).astype("<i4").tobytes()
    b += np.concatenate([o.tok_feats[:, :22] for o in obs]).astype("<f4").tobytes()
    b += np.concatenate([o.tok_priv for o in obs]).astype("<f4").tobytes()
    b += np.concatenate([o.cand_ints for o in obs]).astype("<i4").tobytes()
    b += np.concatenate([o.cand_feats[:, :14] for o in obs]).astype("<f4").tobytes()
    b += struct.pack("<I", 0) + struct.pack("<I", 0)                       # 부가 기록, 오류 기록
    if section is None and n_ext is None:
        return bytes(b) + struct.pack("<I", 0) + tail                      # 끝의 "확장 구획 수" u32 = 0(예전 본문과 바이트 동일)
    g, c = section
    payload = struct.pack("<II", *widths) + np.asarray(g, "<f4").tobytes() + np.asarray(c, "<f4").tobytes()
    b += struct.pack("<I", 1 if n_ext is None else n_ext) + tag + struct.pack("<I", len(payload) if nbytes is None else nbytes)
    return bytes(b) + payload + tail


def _frames27(k=3):
    frames = [combat_frame(3, fmt=27), combat_frame(2, fmt=27), combat_frame(4, fmt=27)][:k]
    return frames


# ================================================================ 8. Gate 0-d 센서스 도구

def _census():
    spec = importlib.util.spec_from_file_location("tactical_census", ROOT / "tools" / "tactical_census.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _g(**kw):
    g = [0.0] * 24
    g[0] = 1.0
    for k, v in kw.items():
        g[int(k[1:])] = v
    return g
