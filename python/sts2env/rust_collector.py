"""Pillar 1 프로토콜 2 다중 환경 수집기."""
import json
import os
import struct
import subprocess

import numpy as np

from . import protocol as p
from .env import EngineError
from .runtime import RUST_TARGET, find_rust_envd

DEFAULT_BIN = RUST_TARGET / "release" / "fool-envd"      # 테스트가 참조. 실행 파일은 find_rust_envd가 찾는다


def read_tac_section(body, offset, n_slots, n_cands, ver=p.TAC_VER):
    """전술 확장 구획(설계서 3.3절) 해석. offset 은 "확장 구획 수" u32(= 1) 바로 뒤. 구획 = u32 태그 "TAC1", u32 바이트 수(이 필드 다음부터 구획 끝까지),
    u32 24, u32 W, f32[n_slots × 24], f32[n_cands × W](W 는 스키마 ver 의 후보 폭: v1·v2 16, v3 19). (전역 블록, 후보 블록, 구획 끝 offset)을 돌려준다. 어긋나면 EngineError."""
    def take(dtype, rows, cols=1):
        nonlocal offset
        if offset + rows * cols * np.dtype(dtype).itemsize > len(body):
            raise EngineError("truncated tactical block")
        arr = np.frombuffer(body, dtype, rows * cols, offset)
        offset += arr.nbytes
        return arr.reshape(rows, cols) if cols != 1 else arr
    if int(take("<u4", 1)[0]) != int.from_bytes(p.TAC_TAG, "little"):
        raise EngineError("unexpected Rust extension tag (want TAC1)")
    nbytes = int(take("<u4", 1)[0])
    start = offset
    wg, wc = (int(x) for x in take("<u4", 2))
    if (wg, wc) != (p.TAC_GLOB, p.tac_cand_width(ver)):
        raise EngineError(f"tactical block width mismatch: ({wg}, {wc}) != ({p.TAC_GLOB}, {p.tac_cand_width(ver)})")
    if nbytes != 8 + 4 * (n_slots * wg + n_cands * wc):
        raise EngineError("tactical block byte count mismatch")
    tac_g = take("<f4", n_slots, wg)
    tac_c = take("<f4", n_cands, wc)
    if offset - start != nbytes or not (np.isfinite(tac_g).all() and np.isfinite(tac_c).all()):
        raise EngineError("invalid tactical block payload")
    return tac_g, tac_c, offset


def supports_obs_format(character, obs_format):
    """Rust 수집기가 받는 obs_format. 27과 28은 6개 캐릭터 모두 명시해서 고를 수 있다(0은 지정하지 않음)."""
    return obs_format in (0, p.FORMAT_FOOL4, p.FORMAT_IRON2)


def decode_batch(body, expected, tactical_calc=False, obs_format=p.FORMAT_FOOL4):
    """poll 응답 본문 해석. 끝의 u32 는 "확장 구획 수"(설계서 3.3절): 꺼짐 = 0(형식 27 본문과 바이트 동일, 예전과 같은 검사), 켜짐 = 1이고
    뒤에 u32 태그 "TAC1", u32 바이트 수(이 필드 다음부터 구획 끝까지), u32 24, u32 16, f32[n × 24], f32[ΣC × 16](슬롯 순서 = ids 순서)이 온다. tactical_calc 는 스키마 판(True 는 1)이고 3이면 16 대신 19다.
    켰는데 구획이 없거나 폭·태그·바이트 수가 다르면, False 인데 구획이 있으면 즉시 EngineError."""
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
    n_ext = int(take("<u4", 1)[0])
    tac_g = tac_c = None
    if tactical_calc:
        if n_ext != 1:
            raise EngineError(f"Rust poll has {n_ext} extension sections, expected the tactical block (old fool-envd without tactical_calc?)")
        tac_g, tac_c, offset = read_tac_section(body, offset, n, nc, int(tactical_calc))
    elif n_ext:
        raise EngineError(f"invalid Rust format {obs_format} batch")
    if offset != len(body) or np.any(headers[:, 0] != obs_format):
        raise EngineError(f"invalid Rust format {obs_format} batch")
    tf = np.pad(tf, ((0, 0), (0, p.TOK_FEATS - tf.shape[1])))
    cf = np.pad(cf, ((0, 0), (0, p.CAND_FEATS - cf.shape[1])))
    results = []
    for k, i in enumerate(ids):
        t = slice(tok[k], tok[k + 1])
        c = slice(cand[k], cand[k + 1])
        # 각 궤적에 해당 슬롯만 보관한다. 긴 런 하나가 배치 전체를 붙잡지 않게 한다.
        obs = p.Obs(headers[k].copy(), ti[t].copy(), tf[t].copy(),
                    tp[t].copy(), ci[c].copy(), cf[c].copy(),
                    extra=json.loads(extras[i]) if i in extras else None,
                    tac_glob=None if tac_g is None else tac_g[k].copy(), tac_cand=None if tac_c is None else tac_c[c].copy())
        results.append((int(i), obs))
    return results


class RustCollector:
    def __init__(self, cfg, log):
        self.obs_format = getattr(cfg, "obs_format", 0)
        if not supports_obs_format(getattr(cfg, "character", None), self.obs_format):
            raise EngineError(f"unsupported Rust observation format {self.obs_format} for this character")
        binary = find_rust_envd(cfg.rust_bin or None)
        self.process = subprocess.Popen([binary, "multi"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        self.pending = {}
        self.seq = [0] * cfg.envs_per_actor
        self.tactical_calc = int(getattr(getattr(cfg, "model", None), "tactical_calc", 0))
        # v3 의 턴 탐색 노드 상한. v1·v2 요청에는 아예 싣지 않는다(예전과 바이트 동일)
        self.tac_cap = p.check_tac_cap(getattr(cfg, "tactical_calc_cap", p.TAC_CAP)) if self.tactical_calc >= p.TAC_VER_TURN else None
        # 학습 수집의 프레임 단위 블록 드롭(TrainConfig.tac_drop_p, 설계서 3.7절). 난수는 이 수집기 전용이라 액터의 다른 난수열을 건드리지 않는다
        self.tac_drop_p = float(getattr(cfg, "tac_drop_p", 0.0)) if self.tactical_calc else 0.0
        self.tac_rng = np.random.default_rng([int(getattr(cfg, "seed", 0)), 0x7AC, os.getpid()]) if self.tac_drop_p > 0 else None
        try:
            config = cfg.to_dict()
            version = config.get("game_version") or os.environ.get("FOOL_GAME_VERSION", "v0.114.0")
            config["expected"] = {"protocol": 2, "format": self.obs_format or 27, "game_version": version}
            if self.tactical_calc:      # 켰을 때만 요구한다: 옛 바이너리는 기동 단계에서 멈춘다(support::validate), 꺼진 요청은 예전과 바이트 동일
                config["expected"]["tactical_calc_ver"] = self.tactical_calc
            req = dict(op="configure", envs=len(self.seq), threads=cfg.rust_env_threads, config=config)
            if self.tactical_calc:
                req["defaults"] = self._tac_req()
            self.write(req)
            if json.loads(self.read()) != {}:
                raise EngineError("unexpected Rust configure reply")
        except BaseException:
            self.close()
            raise

    def _tac_req(self):
        """전술 블록을 켜는 요청 필드(configure 의 defaults 와 모든 reset 에 같다)."""
        return {"tactical_calc": True} | ({} if self.tac_cap is None else {"tactical_calc_cap": self.tac_cap})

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
        if self.obs_format:
            self.pending[i]["obs_format"] = self.obs_format
        if self.tactical_calc:      # 모든 reset(런·전투·하드케이스)에 같은 스위치를 건다. 꺼짐이면 요청이 예전과 같다
            self.pending[i].update(self._tac_req())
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
        results = decode_batch(self.read(), set(self.pending), self.tactical_calc, self.obs_format or p.FORMAT_FOOL4)
        if self.tac_rng is not None:    # v2·v3는 권능·모드 열을 유지한다. 액터 추론과 궤적 저장이 같은 값을 본다
            for _, obs in results:
                if self.tac_rng.random() < self.tac_drop_p:
                    obs.tac_glob[:23 if self.tactical_calc >= 2 else None] = 0
                    obs.tac_cand = np.zeros_like(obs.tac_cand)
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
