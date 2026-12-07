"""Pillar 1 프로토콜 2 다중 환경 수집기."""
import json
import struct
import subprocess

import numpy as np

from . import protocol as p
from .env import EngineError
from .runtime import RUST_TARGET, find_rust_envd

DEFAULT_BIN = RUST_TARGET / "release" / "fool-envd"      # 테스트가 참조. 실행 파일은 find_rust_envd가 찾는다


def decode_batch(body, expected):
    offset = 0

    def take(dtype, rows, cols=1):
        nonlocal offset
        arr = np.frombuffer(body, dtype, rows * cols, offset)
        offset += arr.nbytes
        return arr.reshape(rows, cols) if cols != 1 else arr

    def records():
        nonlocal offset
        result = {}
        for _ in range(int(take("<u4", 1)[0])):
            i, size = map(int, take("<u4", 2))
            if offset + size > len(body) or i not in expected or i in result:
                raise EngineError("invalid Rust sidecar record")
            result[i] = body[offset:offset + size].decode()
            offset += size
        return result

    n = int(take("<u4", 1)[0])
    ids = take("<i4", n)
    if n != len(expected) or set(ids) != expected:
        raise EngineError("unexpected Rust poll slots")
    status = take("u1", n)
    headers = take("<i4", n, p.HEADER_INTS)
    tok, cand = [take("<i8", n + 1) for _ in range(2)]
    for offsets, col in ((tok, 2), (cand, 3)):
        if offsets[0] or np.any(np.diff(offsets) < 0) or not np.array_equal(np.diff(offsets), headers[:, col]):
            raise EngineError("invalid Rust batch offsets")
    nt, nc = int(tok[-1]), int(cand[-1])
    ti = take("<i4", nt, p.TOK_INTS)
    tf = take("<f4", nt, p.TOK_FEATS_V28)
    tp = take("<f4", nt, p.TOK_PRIV)
    ci = take("<i4", nc, p.CAND_INTS)
    cf = take("<f4", nc, p.CAND_FEATS_V28)
    extras, errors = records(), records()
    if errors or status.any():
        raise EngineError(f"Rust collector slot errors: {errors}")
    if take("<u4", 1)[0] or offset != len(body) or np.any(headers[:, 0] != 27):
        raise EngineError("invalid Rust format 27 batch")
    tf = np.pad(tf, ((0, 0), (0, p.TOK_FEATS - tf.shape[1])))
    cf = np.pad(cf, ((0, 0), (0, p.CAND_FEATS - cf.shape[1])))
    results = []
    for k, i in enumerate(ids):
        t = slice(tok[k], tok[k + 1])
        c = slice(cand[k], cand[k + 1])
        # 각 궤적에 해당 슬롯만 보관한다. 긴 런 하나가 배치 전체를 붙잡지 않게 한다.
        obs = p.Obs(headers[k].copy(), ti[t].copy(), tf[t].copy(),
                    tp[t].copy(), ci[c].copy(), cf[c].copy(),
                    extra=json.loads(extras[i]) if i in extras else None)
        results.append((int(i), obs))
    return results


class RustCollector:
    def __init__(self, cfg, log):
        binary = find_rust_envd(cfg.rust_bin or None)
        self.process = subprocess.Popen([binary, "multi"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        self.pending = {}
        self.seq = [0] * cfg.envs_per_actor
        try:
            config = cfg.to_dict()
            config["expected"] = {"protocol": 2, "format": 27, "game_version": "v0.114.0"}
            self.write(dict(op="configure", envs=len(self.seq), threads=cfg.rust_env_threads, config=config))
            if json.loads(self.read()) != {}:
                raise EngineError("unexpected Rust configure reply")
        except BaseException:
            self.close()
            raise

    def write(self, req):
        self.process.stdin.write((json.dumps(req) + "\n").encode())
        self.process.stdin.flush()

    def read(self):
        head = self.process.stdout.read(4)
        if len(head) != 4:
            raise EngineError("Rust collector closed its output")
        size, = struct.unpack("<I", head)
        body = self.process.stdout.read(size)
        if len(body) != size:
            raise EngineError("incomplete Rust response")
        if body.startswith(b"\xff\xff\xff\xff"):
            raise EngineError(body[4:].decode())
        return body

    def send(self, i, req):
        if i in self.pending or req["op"] != "reset":
            raise EngineError(f"unexpected request for Rust slot {i}: {req['op']}")
        self.pending[i] = dict(req, env=i)
        self.seq[i] = 0

    def send_step(self, i, action):
        if i in self.pending:
            raise EngineError(f"Rust slot {i} already pending")
        self.seq[i] += 1
        self.pending[i] = dict(env=i, seq=self.seq[i], action=int(action))

    def recv_ready(self, timeout):
        steps = []
        for req in self.pending.values():
            if "action" in req:
                steps.append(req)
            else:
                self.write(req)
        if steps:
            self.write(dict(op="step", steps=steps))
        self.write(dict(op="poll"))
        results = decode_batch(self.read(), set(self.pending))
        self.pending.clear()
        return results

    def close(self):
        # EOF도 close로 처리되므로 actor가 SIGTERM으로 죽어도 엔진은 종료된다.
        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
