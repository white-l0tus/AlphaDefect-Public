"""run_eval 청크 발사와 기존 평가 기록의 읽기 전용 변환."""
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from sts2env.runtime import find_rust_bin
from . import adinfer
from .sink import SCHEMA


def _record(row, arm, asc, character, spec, worker, driver):
    key = dict(arm=arm, seed=row["seed"], asc=asc, character=character, parent=None, tag=None, kind="run")
    result = {k: row.get(k) for k in ("floor", "act", "pos", "steps", "secs", "hp_delta", "err")}
    result.update(win=bool(row["win"]), stuck=bool(row["stuck"]))
    prov = dict(spec=spec, worker=worker, driver=driver, backend="rust-eval" if driver == "rust" else "csharp")
    return dict(schema=SCHEMA, key=key, result=result, death=row.get("death"),
                trace=dict(hash=None, n=result["steps"]), prov=prov, hooks={})


def adapt_run_eval(row, *, arm, asc=10, character="FOOL", spec=None, worker=None):
    from sts2rl.evaluator import run_pos
    record = _record(row, arm, asc, character, spec, worker, "rust")
    combats = []
    for fight in row.get("fights", []):
        combat = fight.copy()
        combat["encounter"] = combat.pop("enc", None)
        combat["hp"] = combat.pop("hp0", None)
        combats.append(combat)
    result = record["result"]
    result["secs"] = row.get("s")
    if result["floor"] is not None and result["act"] is not None:
        result["pos"] = run_pos(dict(result, combats=combats))
    record["hooks"]["diagnostics"] = {"combats": combats}
    fields = ("searches", "changed", "search_ms_p50", "search_ms_p90", "search_ms_max", "by_room")
    record["hooks"]["search"] = {k: row[k] for k in fields if k in row}
    return record


def adapt_ability_test(row, *, arm, spec=None, worker=None, backend="csharp"):
    record = _record(row, arm, row["asc"], row["character"], spec, worker, "py")
    record["prov"]["backend"] = backend
    combats = row.get("combats", [])
    if not row["win"] and not row["stuck"] and combats and combats[-1]["floor"] == row["floor"]:
        record["death"] = combats[-1].copy()
    hooks = record["hooks"]
    hooks["diagnostics"] = {"combats": combats}
    for src, dest in (("cards", "card_stats"), ("ancient", "ancient_stats"), ("relic", "relic_stats"),
                      ("route", "route"), ("choices", "choices")):
        if src in row:
            hooks[dest] = row[src]
    return record


def read_records(path, adapter=adapt_run_eval, **context):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield adapter(json.loads(line), **context)


class InferenceUnavailable(RuntimeError):
    """서버 초기 접속 실패(2) 또는 실행 도중 연결 유실(75)."""


class RustEvalDriver:
    def __init__(self, *, model, socket_path, binary=None, arm="greedy", arm_args=(), spec=None, worker=None):
        self.binary = find_rust_bin("run_eval", binary)
        self.model = os.fspath(model)
        self.socket_path = os.fspath(socket_path)
        self.context = dict(arm=arm, spec=spec, worker=worker)
        self.arm_args = tuple(arm_args)
        reserved = {"--seeds", "--start", "--count", "--shard", "--infer", "--model", "--out"}
        if any(arg.split("=")[0] in reserved for arg in self.arm_args):
            raise ValueError("arm 인자가 청크 또는 추론 경로를 덮어씁니다")

    def command(self, seeds, out, *, start, count):
        if start < 0 or count < 1:
            raise ValueError("시작 위치와 시드 수를 확인하세요")
        return [str(self.binary), "--seeds", os.fspath(seeds), "--start", str(start), "--count", str(count),
                "--shard", "0/1", "--infer", "remote:" + self.socket_path, "--model", self.model,
                "--out", os.fspath(out), *self.arm_args]

    def run_chunk(self, seeds, out, *, count, start=0, restart_server=None):
        """재시도는 새 원본에 청크 전체를 실행해 프로세스 안의 인코더 상태도 재현한다."""
        raw = Path(seeds).read_text()
        try:
            items = json.loads(raw)
        except ValueError:
            items = [s.strip() for s in raw.splitlines() if s.strip()]
        if isinstance(items, dict):
            items = items["seeds"]
        if not isinstance(items, list):
            raise ValueError("시드 파일에는 배열 또는 줄 단위 목록이 필요합니다")
        expected = items[start:start+count]
        if len(expected) != count or len(set(expected)) != count:
            raise ValueError("시드 범위가 잘못되었거나 청크에 중복이 있습니다")
        suffix = 0
        for attempt in range(2):
            # 임대 만료·서버 유실 후에도 이전 원본은 보존한다. 동시 시도는 별도 파일을 쓴다.
            while True:
                path = Path(out) if suffix == 0 else Path(f"{out}.retry{suffix}")
                suffix += 1
                try:
                    path.touch(exist_ok=False)
                    break
                except FileExistsError:
                    continue
            cmd = self.command(seeds, path, start=start, count=count)
            proc = subprocess.run(cmd)
            if proc.returncode in (2, 75):
                if attempt == 0 and restart_server is not None:
                    restart_server()
                    continue
                raise InferenceUnavailable(f"run_eval 종료 코드 {proc.returncode}, 원본 {path}")
            proc.check_returncode()
            records = list(read_records(path, **self.context))
            if [r["key"]["seed"] for r in records] != expected:
                raise ValueError(f"청크 시드와 출력이 다릅니다: {path}")
            return records

    @contextmanager
    def inference_server(self, checkpoint, *, device, precision="fp32_strict", value_mode="contract",
                         weights="auto", timeout=180, tc_zero=()):
        """GPU당 서버 하나. 반환된 재시작 함수를 run_chunk에 전달할 수 있다."""
        cmd = [sys.executable, "-m", "sts2eval", "serve", "--ckpt", os.fspath(checkpoint),
               "--device", device, "--socket", self.socket_path, "--precision", precision,
               "--value-mode", value_mode, "--weights", weights]
        if tc_zero:     # 전술 블록 입력 절제(평가 전용, tactical_calc.BLOCKS 이름)
            cmd += ["--tc-zero", ",".join(tc_zero)]
        # 체크포인트가 tactical_calc 를 켰으면 서버는 ADINFER2 로 뜬다(꺼짐·읽을 수 없는 파일은 예전과 같은 ADINFER1)
        expected_hello = adinfer.hello(adinfer.checkpoint_tactical_calc(checkpoint))
        magic = expected_hello[:8].decode()
        process = None
        bound_socket = None
        pid_file = None

        def stop():
            nonlocal bound_socket, pid_file
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            if pid_file is not None:
                pid_file.unlink(missing_ok=True)
                pid_file = None
            if bound_socket is not None:
                try:
                    if os.path.samestat(bound_socket, os.lstat(self.socket_path)):
                        os.unlink(self.socket_path)
                except FileNotFoundError:
                    pass
                bound_socket = None

        def start():
            nonlocal process, bound_socket, pid_file
            stop()
            if os.path.lexists(self.socket_path):
                raise FileExistsError(self.socket_path)
            process = subprocess.Popen(cmd, start_new_session=True)
            pid_file = Path(f"{self.socket_path}.{process.pid}.pid")
            pid_file.write_text(f"{process.pid}\n")
            deadline = time.monotonic() + timeout
            hello = expected_hello
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                        client.settimeout(1)
                        client.connect(self.socket_path)
                        if client.recv(len(hello), socket.MSG_WAITALL) != hello:
                            raise InferenceUnavailable(f"{magic} 버전 불일치")
                        bound_socket = os.lstat(self.socket_path)
                        return
                except (FileNotFoundError, ConnectionRefusedError):
                    time.sleep(0.05)
            raise InferenceUnavailable(f"서버 준비 실패: {self.socket_path}, 종료 코드 {process.poll()}")

        try:
            start()
            yield start
        finally:
            stop()
