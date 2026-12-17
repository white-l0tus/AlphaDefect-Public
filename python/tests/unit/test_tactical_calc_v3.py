"""전술 계산기 스키마 v3(model.tactical_calc=3: 턴 탐색 3열)의 Python 쪽.

- 와이어: 폭 (24, 19) 해석, v1·v2 폭 불변, 판과 폭이 어긋나면 즉시 오류
- tactical_calc_cap: 설정 검증, 기본값 생략, 수집기 요청·평가 계약·헬로·매니페스트로 전달
- tc=2 → tc=3 이식: 출력이 비트 단위로 같다(max_abs_diff 0.0), 새 열로 기울기가 흐른다
- 실제 fool-envd 로 RustCollector 를 돌리는 짧은 확인(실행 파일이 없거나 v3 를 모르면 건너뜀)
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import struct
import subprocess
import threading
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.support.tactical_calc import (  # noqa: F401
    _blob,
    _frames27,
    _restore_globals,
    attach_tc,
    make_body,
    make_net,
    outs,
)
from sts2env import protocol as P
from sts2env.env import EngineError
from sts2env.protocol import TAC_CAND, TAC_CAND_TURN, TAC_GLOB, ActionKind
from sts2eval import adinfer
from sts2eval.contract import CAPS_RUST_ENVD, ContractError, EpisodeKind, EvalContract, ResetSpec
from sts2rl import tactical_calc as TC
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import PolicyValueNet, load_state
from sts2rl.model_state import expand_tactical_state
from tests.support.domain import _obs

pytestmark = pytest.mark.unit
READ_LIMIT_S = 5.0      # 파이프 읽기 한 번의 상한(넘으면 엔진을 죽여 EngineError 로 끝낸다)


# ================================================================ 1. 프로토콜·와이어

def test_widths_by_version():
    assert [P.tac_cand_width(v) for v in P.TAC_VERS] == [16, 16, 19] and TAC_CAND == 16 and TAC_CAND_TURN == 19
    for bad in (0, 4, -1):
        with pytest.raises(ValueError):
            P.tac_cand_width(bad)
    assert P.check_tac_cap(1) == 1 and P.check_tac_cap(1 << 16) == 1 << 16
    for bad in (0, -1, (1 << 16) + 1, 1.5, True):
        with pytest.raises(ValueError):
            P.check_tac_cap(bad)


def test_single_frame_block_v3():
    g, c = np.arange(TAC_GLOB, dtype=np.float32), np.arange(2 * 19, dtype=np.float32).reshape(2, 19)
    pg, pc = P.parse_tac({"ver": 3, "g": g.tolist(), "c": c.tolist()}, 2, 3)
    assert np.array_equal(pg, g) and np.array_equal(pc, c) and pc.dtype == np.float32
    assert P.parse_tac({"ver": 3, "g": g.tolist(), "c": []}, 0, 3)[1].shape == (0, 19)
    for tac, ver in (({"ver": 3, "g": g.tolist(), "c": c[:, :16].tolist()}, 3),        # v3 인데 16열
                     ({"ver": 2, "g": g.tolist(), "c": c.tolist()}, 2),                # v2 인데 19열
                     ({"ver": 2, "g": g.tolist(), "c": c[:, :16].tolist()}, 3),        # 판이 다름
                     ({"ver": 3, "g": g.tolist(), "c": c[:1].tolist()}, 3),            # 행 수가 다름
                     ({"ver": 4, "g": g.tolist(), "c": c.tolist()}, 4)):
        with pytest.raises(ValueError):
            P.parse_tac(tac, 2, ver)


@pytest.mark.parametrize("pool", [False, True])
def test_batch_block_v3(pool):
    from sts2env.rust_collector import decode_batch
    from sts2eval.envpool import _decode_envd
    decode = _decode_envd if pool else decode_batch
    frames, ids = attach_tc(_frames27(), seed=9, ver=3), [5, 2, 7]
    g, c = np.stack([f.tac_glob for f in frames]), np.concatenate([f.tac_cand for f in frames])
    body = make_body(frames, ids, section=(g, c), widths=(24, 19))
    got = dict(decode(body, set(ids), 3))
    for k, i in enumerate(ids):
        np.testing.assert_array_equal(got[i].tac_glob, frames[k].tac_glob)
        np.testing.assert_array_equal(got[i].tac_cand, frames[k].tac_cand)
        assert got[i].tac_cand.shape == (len(frames[k].cand_ints), 19)
    old = make_body(frames, ids, section=(g, c[:, :16]))
    for ver in (1, 2):
        np.testing.assert_array_equal(dict(decode(old, set(ids), ver))[5].tac_cand, frames[0].tac_cand[:, :16])
        with pytest.raises(EngineError, match="width"):
            decode(body, set(ids), ver)
    with pytest.raises(EngineError, match="width"):
        decode(old, set(ids), 3)


# ================================================================ 2. 노드 상한

def test_cap_config_default_is_omitted():
    base = ["--env-backend", "rust", "--eval-runs", "0", "--model-tactical-calc", "3"]
    cfg = TrainConfig.from_args(base)
    assert cfg.model.tactical_calc == 3 and cfg.tactical_calc_cap == 1024
    assert "tactical_calc_cap" not in cfg.to_dict() and "tactical_calc_cap" not in TrainConfig().to_dict()
    assert TrainConfig.from_args(base + ["--tactical-calc-cap", "256"]).to_dict()["tactical_calc_cap"] == 256
    for argv in (base + ["--tactical-calc-cap", "0"], base + ["--tactical-calc-cap", "65537"],
                 [*base[:-1], "2", "--tactical-calc-cap", "256"], ["--tactical-calc-cap", "256"]):
        with pytest.raises(SystemExit):
            TrainConfig.from_args(argv)


def _requests(monkeypatch, tc, cap=None, drop=0.0):
    """엔진 없이 RustCollector 를 만들어 (수집기, 보낸 요청들)을 돌려준다."""
    import sts2env.rust_collector as RC
    sent = []
    monkeypatch.setattr(RC, "find_rust_envd", lambda explicit=None: "/bin/cat")
    monkeypatch.setattr(RC.RustCollector, "write", lambda self, req: sent.append(req))
    monkeypatch.setattr(RC.RustCollector, "read", lambda self: b"{}")
    cfg = TrainConfig(env_backend="rust", envs_per_actor=2, tac_drop_p=drop, **({} if cap is None else {"tactical_calc_cap": cap}))
    cfg.model.tactical_calc = tc
    return RC.RustCollector(cfg, subprocess.DEVNULL), sent


def test_collector_sends_cap_only_for_v3(monkeypatch):
    for tc, cap, extra in ((0, None, None), (1, None, {"tactical_calc": True}), (2, None, {"tactical_calc": True}),
                           (3, None, {"tactical_calc": True, "tactical_calc_cap": 1024}), (3, 256, {"tactical_calc": True, "tactical_calc_cap": 256})):
        col, sent = _requests(monkeypatch, tc, cap)
        with closing(col):
            col.send(0, {"op": "reset", "mode": "run", "seed": "S"})
            assert sent[0].get("defaults") == extra
            assert col.pending[0] == {"op": "reset", "mode": "run", "seed": "S", "env": 0, **(extra or {})}
            assert sent[0]["config"]["expected"].get("tactical_calc_ver") == (tc or None)
    with pytest.raises(ValueError, match="tactical_calc_cap"):
        _requests(monkeypatch, 3, 0)


def test_collector_drop_v3(monkeypatch):
    """드롭은 v2 와 같다: 전역 0–22열과 후보 블록 전체(새 3열 포함)가 0, 권능·모드 열은 남는다."""
    frames, ids = attach_tc(_frames27(2), seed=6, ver=3, dom=13), [0, 1]
    body = make_body(frames, ids, section=(np.stack([f.tac_glob for f in frames]), np.concatenate([f.tac_cand for f in frames])), widths=(24, 19))
    col, _ = _requests(monkeypatch, 3, drop=0.999999)
    with closing(col):
        col.read = lambda: body
        col.pending = {0: {"op": "reset"}, 1: {"op": "reset"}}
        for k, o in col.recv_ready(0.0):
            assert not o.tac_glob[:23].any() and o.tac_glob[23] == 13
            assert not o.tac_cand.any() and o.tac_cand.shape == frames[k].tac_cand.shape == (len(o.cand_ints), 19)
    g, c = TC.drop_frames(np.ones((2, 24), np.float32), np.ones((5, 19), np.float32), np.array([0, 3, 5]), 0.999999, np.random.default_rng(0), 3)
    assert not g[:, :23].any() and g[:, 23].all() and not c.any()


def test_contract_carries_cap():
    spec = ResetSpec(EpisodeKind.RUN, "SEED000001")
    c2, c3 = (EvalContract.from_checkpoint(_blob(False, tc, "FOOL")) for tc in (2, 3))
    c256 = EvalContract.from_checkpoint(_blob(False, 3, "FOOL", tactical_calc_cap=256))
    assert (c2.tactical_calc_cap, c3.tactical_calc_cap, c256.tactical_calc_cap) == (0, 1024, 256)
    assert "tactical_calc_cap" not in c2.as_dict() and c3.as_dict()["tactical_calc_cap"] == 1024
    assert len({c2.fingerprint(), c3.fingerprint(), c256.fingerprint()}) == 3
    assert "tactical_calc_cap" not in c2.reset_request(spec, CAPS_RUST_ENVD)
    req = c256.reset_request(spec, CAPS_RUST_ENVD)
    assert req["tactical_calc"] is True and req["tactical_calc_cap"] == 256
    assert c3.collate_kwargs() == c2.collate_kwargs()
    assert c3.with_override(reason="절제", tactical_calc_cap=256).tactical_request() == {"tactical_calc": True, "tactical_calc_cap": 256}
    with pytest.raises(ContractError, match="tactical_calc=3"):
        c2.with_override(reason="x", tactical_calc_cap=256)
    with pytest.raises(ContractError, match="tactical_calc_cap"):
        c3.with_override(reason="x", tactical_calc_cap=0)


def test_hello_v3(tmp_path):
    h = adinfer.hello(3, 256)
    assert h == b"ADINFER2" + struct.pack("<IIIII", 34, 22, 14, 24, 19) + b"TACV" + struct.pack("<II", 3, 256)
    assert adinfer.parse_hello(h) == 3 and adinfer.hello(3) == adinfer.hello(3, 1024)
    assert adinfer.hello(2) == adinfer.hello(1) and adinfer.parse_hello(adinfer.hello(2)) == 1
    for bad in (h[:-4], h[:28], h + b"\0", h[:-4] + struct.pack("<I", 0), adinfer.hello(2) + h[28:]):
        with pytest.raises(ValueError):
            adinfer.parse_hello(bad)
    path = tmp_path / "a.pt"
    torch.save({"config": {"model": {"tactical_calc": 3}, "tactical_calc_cap": 256}}, path)
    assert adinfer.checkpoint_hello(path) == h and adinfer.checkpoint_tactical_calc(path) == 3
    torch.save({"config": {"model": {"tactical_calc": 2}}}, path)
    assert adinfer.checkpoint_hello(path) == adinfer.hello(2)
    assert adinfer.checkpoint_hello(tmp_path / "missing.pt") == adinfer.hello(0)
    # Rust 저장소의 전송 서버(infer_server.py)가 보내는 헬로와 같다
    server = Path(__file__).resolve().parents[4] / "spire-mentor/sts2-rs/crates/sts2-alphadefect/gpu/infer_server.py"
    if server.is_file() and "TURN_CAP" in (text := server.read_text(encoding="utf-8")):
        assert "def hello_bytes" in text
        spec = importlib.util.spec_from_file_location("sts2_adinfer_transport_v3", server)
        wire = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wire)
        assert wire.hello_bytes(3, 256) == h and wire.hello_bytes(0) == adinfer.hello(0)


def test_aoti_example_frame_v3():
    from sts2eval.export_aoti import frame_bytes
    c = EvalContract.from_checkpoint(_blob(False, 3, "FOOL"))
    o = P.parse(frame_bytes(c, macro=False, minimal=False), 3)
    assert o.tac_cand.shape == (len(o.cand_ints), 19)


# ================================================================ 3. 모델·이식

def _parent(dc=False):
    """0 아닌 전술 가중치를 가진 tc=2 망."""
    net = make_net(0, dc=dc, tc=2)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in net.tc.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        net.tc.dom.weight[0].zero_()
        net.tc.gm.weight[0].zero_()
    return net


def _batches(seed=4):
    """같은 프레임의 (16열 배치, 앞 16열이 같은 19열 배치)."""
    obs, modes = _obs()
    wide = attach_tc(obs, seed=seed, ver=3)
    narrow = [dataclasses.replace(o, tac_cand=o.tac_cand[:, :16]) for o in wide]
    return [collate_ragged(Ragged.from_obs(x, modes), tactical_calc=True).to("cpu") for x in (narrow, wide)]


def _max_abs_diff(a, b):
    assert a.keys() == b.keys()
    worst = 0.0
    for k in a:
        assert torch.equal(torch.isfinite(a[k]), torch.isfinite(b[k])), k
        m = torch.isfinite(a[k])
        worst = max(worst, float((a[k][m] - b[k][m]).abs().max()) if m.any() else 0.0)
        assert torch.equal(a[k], b[k]) or torch.equal(a[k].nan_to_num(), b[k].nan_to_num()), k
    return worst


@pytest.mark.parametrize("dc", [False, True])
def test_warm_start_v2_to_v3_is_exact(dc):
    parent = _parent(dc)
    child = PolicyValueNet(dataclasses.replace(parent.cfg, tactical_calc=3)).eval()
    load_state(child, parent.state_dict())
    w = child.tc.cand.weight
    assert w.shape == (parent.cfg.d, 19) and torch.equal(w[:, :16], parent.tc.cand.weight) and not w[:, 16:].any()
    b2, b3 = _batches()
    assert b2["cand_tc"].shape[1] == 16 and b3["cand_tc"].shape[1] == 19 and b3["cand_tc"][:, 16:].any()
    for fn in ("forward_all", "forward_actor", "forward_infer"):
        assert _max_abs_diff(outs(parent, b2, fn), outs(child, b3, fn)) == 0.0
    # 대조: 새 열의 가중치가 0 이 아니면 출력이 바뀐다(새 열이 실제로 계산에 들어간다)
    with torch.no_grad():
        child.tc.cand.weight[:, 16:] = 0.3
    assert not torch.equal(outs(parent, b2)["logits"], outs(child, b3)["logits"])


def test_strict_expand_covers_v1_v2_and_refuses_narrowing():
    parent, v1 = _parent(), make_net(1, tc=1)
    child = PolicyValueNet(dataclasses.replace(parent.cfg, tactical_calc=3))
    for src in (parent, v1):                        # init_weights_from 경로(transfer.py)는 strict 적재다
        state = dict(src.state_dict())
        expand_tactical_state(state, child.state_dict())
        child.load_state_dict(state, strict=True)
    with pytest.raises(RuntimeError):
        load_state(_parent(), child.state_dict())   # v3 → v2 는 조용히 자르지 않는다
    state = dict(parent.state_dict())
    expand_tactical_state(state, parent.state_dict())
    assert all(torch.equal(state[k], v) for k, v in parent.state_dict().items())


def test_new_columns_learn_and_older_teacher_reads_v3_batch():
    from sts2rl.ckpt_io import build_teacher
    parent = _parent()
    child = PolicyValueNet(dataclasses.replace(parent.cfg, tactical_calc=3)).train()
    load_state(child, parent.state_dict())
    assert sum(p.numel() for p in child.tc.parameters()) == 58 * child.cfg.d
    b2, b3 = _batches()
    lg = child.forward_all(b3, private_value=True)[0]
    torch.where(lg.isfinite(), lg, torch.zeros_like(lg)).square().sum().backward()
    assert child.tc.cand.weight.grad[:, 16:].abs().sum(0).gt(0).all()
    teacher = build_teacher({"config": {"model": dataclasses.asdict(parent.cfg)}, "state": parent.state_dict()}, child.cfg, "cpu")
    assert _max_abs_diff(outs(teacher, b2), outs(teacher, b3)) == 0.0      # 교사는 앞 16열만 읽는다
    with pytest.raises(SystemExit):
        build_teacher({"config": {"model": dataclasses.asdict(child.cfg)}, "state": child.state_dict()}, parent.cfg, "cpu")


def test_zero_blocks_v3():
    g, c = np.ones((2, 24), np.float32), np.ones((3, 19), np.float32)
    kind = np.array([ActionKind.PLAY_CARD, ActionKind.USE_POTION, ActionKind.END_TURN])
    gz, cz = TC.zero_blocks(g, c, kind, ("all",))
    assert not gz.any() and not cz.any()
    _, cz = TC.zero_blocks(g, c, kind, ("potion_rows", "survive"))
    assert not cz[1].any() and cz[0, 16:].all()


def test_policy_runner_and_frame_guard_v3():
    from sts2eval.envpool import FrameGuard, FrameGuardError
    from sts2eval.policy import FrameError, PolicyRunner
    from tests.support.checkpoints import combat_frame
    parent = _parent()
    child = PolicyValueNet(dataclasses.replace(parent.cfg, tactical_calc=3)).eval()
    load_state(child, parent.state_dict())
    contract = EvalContract.from_checkpoint({"config": TrainConfig(model=child.cfg).to_dict(), "obs_format": 27, "version": 1})
    frames = attach_tc([combat_frame(3, fmt=27), combat_frame(2, fmt=27)], seed=4, ver=3)
    narrow = dataclasses.replace(frames[0], tac_cand=frames[0].tac_cand[:, :16])
    runner = PolicyRunner(child, contract, device="cpu")
    assert np.isfinite(runner.forward(frames, [EpisodeKind.RUN] * 2).logits).any()
    FrameGuard(contract).check(frames[0], int(EpisodeKind.RUN))
    with pytest.raises(FrameError, match="폭·행 수"):
        runner.forward([narrow], [EpisodeKind.RUN])
    with pytest.raises(FrameGuardError, match="전술 확장 블록"):
        FrameGuard(contract).check(narrow, int(EpisodeKind.RUN))


# ================================================================ 4. 실제 엔진

def _hello(binary):
    p = subprocess.run([binary, "multi"], input=b'{"op":"hello"}\n', stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=READ_LIMIT_S)
    n, = struct.unpack("<I", p.stdout[:4])
    return json.loads(p.stdout[4:4 + n])


def _play(binary, tc, cap, steps=60, envs=4):
    """(프레임 목록). 행동은 프레임에서 정한 결정적 규칙이라 전술 블록 유무와 무관하게 같은 런이 나온다."""
    from sts2env.rust_collector import RustCollector
    cfg = TrainConfig(env_backend="rust", rust_bin=str(binary), envs_per_actor=envs, rust_env_threads=1, character="FOOL", tactical_calc_cap=cap,
                      solver_share=0.0, route_summary=True, eval_runs=0)
    cfg.model.tactical_calc = tc
    frames = []
    with closing(RustCollector(cfg, subprocess.DEVNULL)) as env:
        for i in range(envs):
            env.send(i, dict(op="reset", mode="run", character="FOOL", ascension=10, seed=f"TC3SMOKE{i}"))
        for t in range(steps):
            guard = threading.Timer(READ_LIMIT_S, env.process.kill)
            guard.start()
            try:
                got = env.recv_ready(timeout=1)
            finally:
                guard.cancel()
            for i, o in sorted(got, key=lambda x: x[0]):
                frames.append(o)
                if not o.header[4]:
                    env.send_step(i, (t * 7 + i) % o.num_actions)
            if not env.pending:
                break
    return frames


def test_live_rust_collector_v3(monkeypatch):
    from sts2env.runtime import find_rust_envd
    try:
        binary = str(find_rust_envd(os.environ.get("STS2_TC3_ENVD")))
        hello = _hello(binary)
    except (OSError, RuntimeError, subprocess.SubprocessError, struct.error) as exc:
        pytest.skip(f"fool-envd 없음: {exc}")
    if 3 not in hello.get("tactical_calc_vers", ()):
        pytest.skip(f"{binary}: 전술 스키마 v3 를 모른다")
    monkeypatch.setenv("FOOL_GAME_VERSION", hello["game_version"])       # 수집기는 이 값을 기대 판본으로 보낸다
    v2, v3, small = _play(binary, 2, 1024), _play(binary, 3, 1024), _play(binary, 3, 1)
    assert len(v2) == len(v3) == len(small) > 100
    turn = []
    for a, b, s in zip(v2, v3, small, strict=True):
        assert np.array_equal(a.header, b.header) and np.array_equal(a.cand_ints, b.cand_ints)
        assert b.tac_cand.shape == s.tac_cand.shape == (len(b.cand_ints), 19)
        assert np.array_equal(a.tac_glob, b.tac_glob) and np.array_equal(a.tac_cand, b.tac_cand[:, :16]) and np.array_equal(a.tac_cand, s.tac_cand[:, :16])
        turn.append(b.tac_cand[:, 16:])
        if not b.tac_glob[0]:                       # 전투 밖·지원하지 않는 상태는 0
            assert not turn[-1].any()
    turn = np.concatenate(turn)
    assert np.isfinite(turn).all() and (turn >= 0).all() and (turn <= 2).all() and set(np.unique(turn[:, 1])) <= {0.0, 1.0}
    assert turn[:, 0].any() and turn[:, 2].any()    # 실제 전투에서 후회·낭비 방어도가 나온다
