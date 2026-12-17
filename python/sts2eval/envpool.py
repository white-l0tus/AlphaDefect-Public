"""두 엔진(C# 게임 본체, Rust `fool-envd`)의 공통 환경 풀과 프레임 불변식 검사(설계서 4.4절, 불변식 I-1·I-3·I-4).

- reset 요청을 만드는 곳은 `contract.reset_request(spec, caps)` 하나다. 풀은 `ResetSpec`(계약 쪽 정의)만 받고 딕셔너리는 거부한다.
- 풀이 내보내는 프레임에는 reset 때 정해진 런 종류(`kind`)가 붙어 있고, 내보내기 전에 `FrameGuard`를 통과한다.
- 엔진 오류는 예외가 아니라 `EnvFault`(그 런만 끝냄)로 돌려준다. `FrameGuard` 위반은 계약 위반이므로 예외로 수집 전체를 멈춘다.
"""
from __future__ import annotations

import json
import os
import selectors
import struct
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from sts2env import protocol as P
from sts2env import env as _env
from sts2env.env import EngineError, VecEnv
from sts2env.gamever import GAME_VERSION
from sts2env.runtime import csharp_fingerprint, find_headless_dll, find_rust_envd

# 백엔드 능력표(설계서 4.4절)는 계약 쪽 정의 하나만 쓴다. `contract.reset_request`가 계약 요구와 대조한다
from .contract import CAPS_CSHARP, CAPS_RUST_ENVD, EpisodeKind, ResetSpec

if TYPE_CHECKING:       # 계약 객체는 필드 몇 개(obs_format·route_summary·reset_request)만 덕 타이핑으로 읽는다
    from .contract import EvalContract

COMBAT, RUN = EpisodeKind.COMBAT, EpisodeKind.RUN       # actor.MODE_COMBAT, MODE_RUN
RUST_FORMAT = 27

# 전투 과제에서 나오면 안 되는 런 전용 결정(설계서 4.4절 표, W1-7)
RUN_ONLY = frozenset(int(P.DecisionKind[d]) for d in ("MAP", "SHOP", "REST_SITE", "EVENT", "TREASURE"))
PRIV_KINDS = (int(P.TokenKind.FUTURE_CONTENT), int(P.TokenKind.ORACLE))


class FrameGuardError(RuntimeError):
    """프레임 수준 불변식 위반. 계약·엔진·호출자 중 하나가 틀렸으므로 수집을 멈춘다."""


class Frame(NamedTuple):
    slot: int
    obs: P.Obs
    kind: "EpisodeKind | int"
    tag: object


class EnvFault(NamedTuple):
    """엔진 오류·무응답 종료로 끝난 런. 드라이버는 `evaluator.play`처럼 정체(stuck)로 기록하고 다음 과제를 연다."""
    slot: int
    reason: str
    kind: "EpisodeKind | int"
    tag: object


class EnvPool(Protocol):
    backend: str
    caps: frozenset[str]
    def __len__(self) -> int: ...
    def reset(self, slot: int, spec: "ResetSpec") -> None: ...
    def step(self, slot: int, action: int) -> None: ...
    def poll(self, timeout: float | None = None) -> list[Frame | EnvFault]: ...
    def kill(self, slot: int, reason: str) -> None: ...
    def last_request(self, slot: int) -> dict | None: ...
    def fingerprint(self) -> dict: ...
    def close(self) -> None: ...


class FrameGuard:
    """풀이 프레임을 내보내기 전의 numpy 수준 검사(설계서 4.4절 표). 비용은 정수 비교 몇 번이다."""

    def __init__(self, contract: "EvalContract", priv_frames: int = 100):
        self.obs_format = int(contract.obs_format)
        self.route_summary = bool(contract.route_summary)
        self.tactical_calc = int(getattr(contract, "tactical_calc", 0))
        self._priv_left = int(priv_frames)

    def check(self, obs: P.Obs, kind: Any) -> None:
        if kind is None or isinstance(kind, bool) or not isinstance(kind, (int, np.integer)) or int(kind) not in (COMBAT, RUN):
            raise FrameGuardError(f"런 종류(EpisodeKind)가 없는 프레임: kind={kind!r}. 모드 없는 프레임은 전투로 오인된다(S1)")
        h = obs.header
        if int(h[0]) != self.obs_format:
            raise FrameGuardError(f"관측 형식 불일치: 프레임 {int(h[0])}, 계약 {self.obs_format}")
        if obs.num_actions != len(obs.cand_ints):
            raise FrameGuardError(f"프레임 파손: num_actions {obs.num_actions} != 후보 {len(obs.cand_ints)}")
        d, done = int(h[1]), bool(h[4])
        if int(kind) == COMBAT and d in RUN_ONLY:
            raise FrameGuardError(f"전투 과제에 런 전용 결정 {P.DecisionKind(d).name}: 런 프레임에 런 종류가 붙지 않았다(S1)")
        if (int(kind) == RUN and self.route_summary and d == int(P.DecisionKind.MAP) and not done and obs.num_actions > 0
                and not bool((obs.tok_ints[:, 0] == int(P.TokenKind.ROUTE_SUMMARY)).any())):
            raise FrameGuardError("경로 요약 토큰이 없는 지도 결정 프레임: reset에 route_summary가 빠졌다(S4)")
        if self.tactical_calc and (obs.tac_glob is None or obs.tac_cand is None or obs.tac_glob.shape != (P.TAC_GLOB,)
                                   or obs.tac_cand.shape != (len(obs.cand_ints), P.tac_cand_width(self.tactical_calc))):
            raise FrameGuardError("tactical_calc 계약인데 프레임의 전술 확장 블록이 없거나 폭·행 수가 다르다")
        if self._priv_left > 0:
            self._priv_left -= 1
            if obs.tok_priv.any() or np.isin(obs.tok_ints[:, 0], PRIV_KINDS).any():
                raise FrameGuardError("평가 프레임에 특권 특징(tok_priv 또는 예지·미래 내용 토큰)이 있다")


def _request(contract: "EvalContract", spec: Any, caps: frozenset[str]) -> dict:
    """I-3: reset 요청은 계약만 만든다. 딕셔너리를 직접 넘기는 경로를 막고, 요청의 mode가 과제 종류와 맞는지 대조한다."""
    if not isinstance(spec, ResetSpec):         # ResetSpec.__post_init__이 kind(EpisodeKind)·seed·combat_spec을 이미 검사했다
        raise TypeError(f"reset에는 ResetSpec만 넘긴다(딕셔너리 리터럴 금지, 설계서 I-3): {type(spec).__name__}")
    req = contract.reset_request(spec, caps)
    want = "run" if int(spec.kind) == RUN else "combat"
    if not isinstance(req, dict) or req.get("mode") != want:
        raise FrameGuardError(f"계약의 reset 요청 mode {req.get('mode') if isinstance(req, dict) else req!r}가 과제 종류 {want}와 다르다")
    # tag는 풀이 슬롯 표(`_tag`)로 기록에 싣는다. 엔진에는 보내지 않는다(C#은 무시, fool-envd는 미지원 옵션으로 거부)
    return {k: v for k, v in req.items() if k not in ("op", "tag")}


class _PoolBase:
    """두 풀의 공통 부분: 계약 경유 reset 요청, 슬롯별 런 종류·태그·요청 원문, 내보내기 전 프레임 검사."""
    caps: frozenset[str]

    def __init__(self, contract: "EvalContract"):
        self.contract, self.guard = contract, FrameGuard(contract)
        self._kind: dict[int, Any] = {}
        self._tag: dict[int, object] = {}
        self._req: dict[int, dict] = {}

    def _begin(self, slot: int, spec: "ResetSpec") -> dict:
        req = _request(self.contract, spec, self.caps)
        self._kind[slot], self._tag[slot], self._req[slot] = spec.kind, spec.tag, req
        return req

    def _fault(self, slot: int, reason: str) -> EnvFault:
        return EnvFault(slot, reason, self._kind.get(slot), self._tag.get(slot))

    def _frame(self, slot: int, o: P.Obs) -> Frame:
        self.guard.check(o, self._kind.get(slot))
        return Frame(slot, o, self._kind[slot], self._tag.get(slot))

    def last_request(self, slot: int) -> dict | None:
        return self._req.get(slot)


class CsEnvPool(_PoolBase):
    """C# 게임 본체 프로세스 N개(`VecEnv`의 비동기 절반). 준비된 프로세스부터 프레임을 돌려준다."""
    backend = "csharp"
    caps = CAPS_CSHARP

    def __init__(self, n: int, contract: "EvalContract", *, log: Any = subprocess.DEVNULL, dll: str | os.PathLike | None = None,
                 vec: Any = None):
        super().__init__(contract)
        if vec is None:     # 탐색은 sts2env.runtime 하나(명시 지정이 틀리면 다른 후보로 넘어가지 않고 실패). 프로세스를 띄우기 전에 확인한다
            self.dotnet, self.dll = _env.dotnet_path(), find_headless_dll(dll)
            vec = VecEnv(n, dll=self.dll, labels=False, log=log, engine="csharp")
        else:               # 단위 테스트의 가짜 VecEnv
            self.dotnet, self.dll = None, Path(dll) if dll is not None else None
        self._vec = vec
        self._killed: dict[int, str] = {}

    def __len__(self) -> int:
        return len(self._vec)

    def reset(self, slot: int, spec: "ResetSpec") -> None:
        req = self._begin(slot, spec)
        self._killed.pop(slot, None)
        self._vec.send(slot, dict(req, op="reset"))

    def step(self, slot: int, action: int) -> None:
        self._vec.send_step(slot, int(action))

    def poll(self, timeout: float | None = None) -> list[Frame | EnvFault]:
        return [self._fault(i, self._killed.pop(i, None) or "엔진 오류: " + str(o)[:300]) if isinstance(o, EngineError)
                else self._frame(i, o) for i, o in self._vec.recv_ready(timeout=timeout)]

    def kill(self, slot: int, reason: str) -> None:
        """무응답 엔진 종료. 다음 poll에서 그 슬롯이 `EnvFault(reason)`로 돌아오고 `VecEnv`가 새 프로세스로 바꾼다."""
        self._killed[slot] = reason
        self._vec.envs[slot]._proc.p.kill()

    def fingerprint(self) -> dict:
        """엔진 지문(정식 출처 `runtime.csharp_fingerprint`: 어댑터 DLL과 그것이 읽는 sts2.dll의 SHA256)."""
        fp = csharp_fingerprint(self.dll) if self.dll is not None else {}
        return {"backend": self.backend, "dotnet": str(self.dotnet), "dll": str(self.dll), **fp}

    def close(self) -> None:
        self._vec.close()


def _decode_envd(body: bytes, expected: set[int], tactical_calc: int = 0) -> list[tuple[int, P.Obs | EngineError]]:
    """`fool-envd` poll 응답(`server.rs` `poll`) 해독. `rust_collector.decode_batch`와 같은 형식이지만 슬롯 오류를
    배치 전체 예외가 아니라 그 슬롯의 `EngineError`로 돌려준다(C# 풀과 같은 의미: 오류 난 런만 끝난다)."""
    off = 0

    def take(dtype, rows, cols=1):
        nonlocal off
        a = np.frombuffer(body, dtype, rows * cols, off)
        off += a.nbytes
        return a.reshape(rows, cols) if cols != 1 else a

    def records() -> dict[int, str]:
        nonlocal off
        res = {}
        for _ in range(int(take("<u4", 1)[0])):
            i, size = map(int, take("<u4", 2))
            if off + size > len(body) or i not in expected or i in res:
                raise EngineError("fool-envd 부가 기록 파손")
            res[i] = body[off:off + size].decode()
            off += size
        return res

    n = int(take("<u4", 1)[0])
    ids = take("<i4", n)
    if n != len(expected) or set(map(int, ids)) != expected:
        raise EngineError("fool-envd poll 슬롯 불일치")
    status, headers = take("u1", n), take("<i4", n, P.HEADER_INTS)
    tok, cand = take("<i8", n + 1), take("<i8", n + 1)
    for offs, col in ((tok, 2), (cand, 3)):
        if offs[0] or np.any(np.diff(offs) < 0) or not np.array_equal(np.diff(offs), headers[:, col]):
            raise EngineError("fool-envd 배치 오프셋 파손")
    nt, nc = int(tok[-1]), int(cand[-1])
    ti, tf, tp = take("<i4", nt, P.TOK_INTS), take("<f4", nt, P.TOK_FEATS_V28), take("<f4", nt, P.TOK_PRIV)
    ci, cf = take("<i4", nc, P.CAND_INTS), take("<f4", nc, P.CAND_FEATS_V28)
    extras, errors = records(), records()
    n_ext = int(take("<u4", 1)[0])
    tac_g = tac_c = None
    if tactical_calc:       # 전술 확장 구획(설계서 3.3절): 켠 계약은 반드시 1개, 끈 계약은 0개(예전 본문과 바이트 동일)
        if n_ext != 1:
            raise EngineError(f"fool-envd 확장 구획 {n_ext}개: 전술 블록이 없다(옛 바이너리?)")
        from sts2env.rust_collector import read_tac_section
        tac_g, tac_c, off = read_tac_section(body, off, n, nc, int(tactical_calc))
    elif n_ext:
        raise EngineError("fool-envd 배치 끝 파손")
    if off != len(body):
        raise EngineError("fool-envd 배치 끝 파손")
    tf = np.pad(tf, ((0, 0), (0, P.TOK_FEATS - tf.shape[1])))
    cf = np.pad(cf, ((0, 0), (0, P.CAND_FEATS - cf.shape[1])))
    out: list[tuple[int, P.Obs | EngineError]] = []
    for k, i in enumerate(map(int, ids)):
        if status[k]:
            out.append((i, EngineError(errors.get(i, "fool-envd 슬롯 오류"))))
            continue
        t, c = slice(tok[k], tok[k + 1]), slice(cand[k], cand[k + 1])
        out.append((i, P.Obs(headers[k].copy(), ti[t].copy(), tf[t].copy(), tp[t].copy(), ci[c].copy(), cf[c].copy(),
                             extra=json.loads(extras[i]) if i in extras else None,
                             tac_glob=None if tac_g is None else tac_g[k].copy(), tac_cand=None if tac_c is None else tac_c[c].copy())))
    return out


class _Envd:
    """`fool-envd` 프로세스 하나(프로세스당 환경 여러 개, 스레드 1)."""

    def __init__(self, binary: str, envs: int, game_version: str, log: Any, tactical_calc: int = 0, tac_request: dict | None = None):
        self.p = subprocess.Popen([binary, "multi"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
        self.tactical_calc = int(tactical_calc)
        self.queue: dict[int, dict] = {}        # 아직 쓰지 않은 요청(로컬 슬롯 → 요청)
        self.inflight: set[int] = set()         # poll을 써 놓고 응답을 기다리는 로컬 슬롯
        self.seq = [0] * envs
        expected = {"protocol": 2, "format": RUST_FORMAT, "game_version": game_version}
        if self.tactical_calc:      # 켰을 때만 요구한다: 옛 바이너리는 기동 단계에서 멈춘다. 꺼짐이면 요청이 예전과 같다
            expected["tactical_calc_ver"] = self.tactical_calc
        self.write({"op": "hello"})
        cfg_req = {"op": "configure", "envs": envs, "threads": 1, "config": {"expected": expected}}
        if self.tactical_calc:
            cfg_req["defaults"] = dict(tac_request or {"tactical_calc": True})
        self.write(cfg_req)
        self.p.stdin.flush()
        self.hello = json.loads(self.read())
        if json.loads(self.read()) != {}:
            raise EngineError("fool-envd configure 응답 이상")

    def write(self, req: dict) -> None:
        self.p.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode())

    def read(self) -> bytes:
        def exact(n: int) -> bytes:
            buf = b""
            while len(buf) < n:
                c = self.p.stdout.read(n - len(buf))
                if not c:
                    raise EngineError(f"fool-envd 프로세스 종료(반환 코드 {self.p.poll()})")
                buf += c
            return buf
        body = exact(struct.unpack("<I", exact(4))[0])
        if body[:4] == b"\xff\xff\xff\xff":
            raise EngineError(body[4:].decode(errors="replace"))
        return body

    def flush(self) -> None:
        steps = [r for r in self.queue.values() if "action" in r]
        for r in self.queue.values():
            if "action" not in r:
                self.write(r)
        if steps:
            self.write({"op": "step", "steps": steps})
        self.write({"op": "poll"})
        self.p.stdin.flush()
        self.inflight, self.queue = set(self.queue), {}

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()
            self.p.wait()


class RustEnvPool(_PoolBase):
    """`fool-envd` 프로세스 여러 개. 모든 프로세스에 요청을 먼저 쓰고 `selectors`로 끝난 프로세스부터 읽는다."""
    backend = "rust-envd"
    caps = CAPS_RUST_ENVD

    def __init__(self, n: int, contract: "EvalContract", *, procs: int = 1, binary: str | os.PathLike | None = None,
                 log: Any = subprocess.DEVNULL):
        if int(contract.obs_format) != RUST_FORMAT:
            raise FrameGuardError(f"rust-envd는 관측 형식 {RUST_FORMAT}만 낸다: 계약 {contract.obs_format}")
        super().__init__(contract)
        self.n, self._log = int(n), log
        self.binary = str(find_rust_envd(binary))     # 인자 > STS2_RUST_BIN > STS2_BIN_DIR·/root/bin·CARGO_TARGET_DIR·저장소
        self.per = -(-self.n // max(1, int(procs)))
        self._procs = [self._spawn(k) for k in range(-(-self.n // self.per))]
        self._faults: list[EnvFault] = []
        self._dead: set[int] = set()            # 프로세스 재시작으로 게임을 잃은 슬롯: 다음 step이 바로 EnvFault가 된다

    def _spawn(self, k: int) -> _Envd:
        # 엔진 악수는 이 작업 공간의 게임 버전(engine/game_version.txt, rust_collector와 같다)을 기대한다.
        # contract.game_version은 체크포인트가 학습된 카탈로그 버전(기록용)이라 이전 버전 체크포인트에서 어긋난다
        return _Envd(self.binary, min(self.per, self.n - k * self.per), GAME_VERSION, self._log,
                     int(getattr(self.contract, "tactical_calc", 0)), self.contract.tactical_request())

    def __len__(self) -> int:
        return self.n

    def reset(self, slot: int, spec: "ResetSpec") -> None:
        req = self._begin(slot, spec)
        self._dead.discard(slot)
        pr, j = self._procs[slot // self.per], slot % self.per
        pr.seq[j] = 0
        pr.queue[j] = dict(req, op="reset", env=j)

    def step(self, slot: int, action: int) -> None:
        if slot in self._dead:
            self._dead.discard(slot)
            self._faults.append(self._fault(slot, "fool-envd 프로세스 재시작으로 게임 유실"))
            return
        pr, j = self._procs[slot // self.per], slot % self.per
        pr.seq[j] += 1
        pr.queue[j] = {"env": j, "seq": pr.seq[j], "action": int(action)}

    def poll(self, timeout: float | None = None) -> list[Frame | EnvFault]:
        out: list[Frame | EnvFault] = self._faults
        self._faults = []
        for pr in self._procs:
            if pr.queue and not pr.inflight:
                pr.flush()
        busy = {pr.p.stdout: k for k, pr in enumerate(self._procs) if pr.inflight}
        if not busy:
            return out
        with selectors.DefaultSelector() as sel:
            for f, k in busy.items():
                sel.register(f, selectors.EVENT_READ, k)
            ready = [key.data for key, _ in sel.select(0 if out else timeout)]
        for k in ready:
            pr, base = self._procs[k], k * self.per
            try:
                got = _decode_envd(pr.read(), pr.inflight, pr.tactical_calc)
            except EngineError as e:          # 프로세스 단위 실패: 재시작하고 그 프로세스의 런을 모두 끝낸다
                out += self._restart(k, {}, "fool-envd 오류: " + str(e)[:300])
                continue
            pr.inflight = set()
            out += [self._fault(base + j, "엔진 오류: " + str(o)[:300]) if isinstance(o, EngineError) else self._frame(base + j, o)
                    for j, o in got]
        return out

    def _restart(self, k: int, reasons: dict[int, str], default: str) -> list[EnvFault]:
        """프로세스 k를 다시 띄운다. 응답을 기다리던 슬롯은 `reasons`의 사유(없으면 `default`)로 끝난다."""
        old, base = self._procs[k], k * self.per
        reasons = {base + j: default for j in old.inflight} | reasons
        old.p.kill()
        old.close()
        new = self._procs[k] = self._spawn(k)
        for j, r in old.queue.items():      # 아직 쓰지 않은 reset은 새 프로세스로 옮기고, 쓰지 않은 step은 그 런을 끝낸다
            if "action" in r:
                reasons.setdefault(base + j, "fool-envd 프로세스 재시작으로 게임 유실")
            else:
                new.queue[j] = r
        # 응답을 기다리지 않던(드라이버가 프레임을 쥐고 있던) 슬롯은 게임을 잃었다: 다음 step이 바로 EnvFault가 된다
        self._dead |= {base + j for j in range(len(old.seq))} - set(reasons) - {base + j for j in new.queue}
        return [self._fault(s, r) for s, r in sorted(reasons.items())]

    def kill(self, slot: int, reason: str) -> None:
        """프로세스 하나에 환경 여럿이 있으므로 프로세스째 재시작한다. 응답 대기 중인 같은 프로세스의 런도 함께 끝난다."""
        self._faults += self._restart(slot // self.per, {slot: reason}, f"동거 슬롯 {slot} 종료로 함께 재시작")

    def fingerprint(self) -> dict:
        return {"backend": self.backend, "binary": self.binary, "hello": self._procs[0].hello}

    def close(self) -> None:
        for pr in self._procs:
            pr.close()


CSharpPool, RustEnvdPool = CsEnvPool, RustEnvPool       # 설계서 4.1절 표의 이름


def open_pool(backend: str, n: int, contract: "EvalContract", *, log_dir: Path | None = None, **opts) -> EnvPool:
    """백엔드 이름으로 풀을 연다. 엔진 표준 오류는 `log_dir/engine.log`로 모은다(`evaluator.play`와 같다)."""
    log: Any = subprocess.DEVNULL
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log = open(Path(log_dir) / "engine.log", "ab")
    if backend == "csharp":
        return CsEnvPool(n, contract, log=log, **opts)
    if backend == "rust-envd":
        return RustEnvPool(n, contract, log=log, **opts)
    raise ValueError(f"알 수 없는 백엔드 {backend!r}(csharp, rust-envd)")
