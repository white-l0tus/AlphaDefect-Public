"""실행 파일 탐색(dotnet · Sts2Headless.dll · Rust 바이너리)과 환경 점검(doctor).

명시 지정(인자, STS2_DOTNET, env.DOTNET 대입, STS2_HEADLESS_DLL, STS2_RUST_BIN)이 틀리면 다른 후보로 넘어가지 않고 바로 실패한다.
오류에는 시도한 경로가 전부 담긴다. 점검: ``python -m sts2env.runtime``
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from functools import partial
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HEADLESS_DLL = REPO / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"
RUST_TARGET = REPO.parent / "spire-mentor" / "sts2-rs" / "target"
ENVD, ADAPTER = "fool-envd", "fool-alphadefect-adapter"
RUNTIME = "Microsoft.NETCore.App 9."
SYSTEM_DOTNET_DIRS = ("/opt/dotnet", "/usr/share/dotnet", "/usr/lib/dotnet", "/root/.dotnet", "/workspace/alphadefect/dotnet")
RUST_BIN_DIR = "/root/bin"
_verified: set[tuple[str, int, int]] = set()        # 9.x 런타임을 확인한 dotnet (경로, mtime, 크기). 실패는 캐시하지 않는다


class RuntimeNotFound(FileNotFoundError):
    """필요한 실행 파일을 찾지 못했다."""


def _problem(path: Path, executable: bool = True) -> str | None:
    try:                                            # 남의 홈(/root)은 stat에서 PermissionError가 난다
        if not path.is_file():
            return "파일 없음"
    except OSError as e:
        return type(e).__name__
    return None if not executable or os.access(path, os.X_OK) else "실행 권한 없음"


def _dotnet_problem(path: Path) -> str | None:
    if problem := _problem(path):
        return problem
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _verified:
        try:
            r = subprocess.run([str(path.absolute()), "--list-runtimes"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as e:
            return f"--list-runtimes 실패({type(e).__name__})"
        if r.returncode or RUNTIME not in r.stdout:
            return f"{RUNTIME}x 런타임 없음(종료 코드 {r.returncode})"
        _verified.add(key)
    return None


def _search(what: str, forced: list[tuple[str, object]], candidates: list[tuple[str, object]], check, hint: str) -> Path:
    """forced 중 값이 있는 첫 항목은 반드시 통과해야 한다. 하나도 없으면 candidates를 차례로 본다."""
    tried: list[str] = []
    explicit = [(src, p) for src, p in forced if p]
    for src, p in explicit[:1] or [(s, p) for s, p in candidates if p]:
        path = Path(p)
        problem = check(path)
        if problem is None:
            return path.absolute()
        tried.append(f"  [{src}] {path}: {problem}")
    head = f"{what}: 명시 지정한 경로를 쓸 수 없습니다" if explicit else f"{what}을(를) 찾지 못했습니다"
    raise RuntimeNotFound("\n".join([head + ". 시도한 경로:", *tried, hint]))


def find_dotnet(assigned: str | os.PathLike | None = None) -> Path:
    """.NET 9 런타임이 있는 dotnet. assigned는 코드에서 ``env.DOTNET``에 대입한 값."""
    e = os.environ.get
    dirs = [("DOTNET_ROOT", e("DOTNET_ROOT")), ("STS2_DOTNET_HOME", e("STS2_DOTNET_HOME")),
            ("HOME", Path.home() / ".dotnet"), ("HOME", Path.home() / ".dotnet9"), *(("system", d) for d in SYSTEM_DOTNET_DIRS)]
    candidates = [(src, Path(d) / "dotnet") for src, d in dirs if d]
    if on_path := shutil.which("dotnet"):
        candidates.append(("PATH", Path(on_path).resolve()))        # /usr/bin 심볼릭 링크 → 설치 디렉터리
    return _search("dotnet", [("STS2_DOTNET", e("STS2_DOTNET")), ("env.DOTNET", assigned)], candidates, _dotnet_problem,
                   ".NET 9를 설치하거나 STS2_DOTNET=<dotnet 실행 파일>을 지정하세요.")


def dotnet_env(dotnet: Path) -> dict[str, str]:
    """C# 엔진 프로세스에 넘길 환경 변수."""
    return dict(os.environ, DOTNET_ROOT=str(Path(dotnet).resolve().parent), DOTNET_CLI_TELEMETRY_OPTOUT="1",
                DOTNET_TieredPGO="1")


def find_headless_dll(explicit: str | os.PathLike | None = None) -> Path:
    return _search("Sts2Headless.dll", [("인자", explicit), ("STS2_HEADLESS_DLL", os.environ.get("STS2_HEADLESS_DLL"))],
                   [("저장소", HEADLESS_DLL)], lambda p: _problem(p, executable=False),
                   "engine/Sts2Headless를 빌드하거나 STS2_HEADLESS_DLL을 지정하세요.")


def find_rust_bin(name: str, explicit: str | os.PathLike | None = None) -> Path:
    """Rust 바이너리. STS2_RUST_BIN은 fool-envd를 찾을 때(기존 의미), 또는 파일 이름이 name일 때만 쓴다."""
    env_bin = os.environ.get("STS2_RUST_BIN")
    if env_bin and name != ENVD and Path(env_bin).name != name:
        env_bin = None
    forced = [(src, os.path.dirname(p) and p or shutil.which(p) or p)      # 이름만 주면 Popen처럼 PATH에서 찾는다
              for src, p in (("인자", explicit and os.fspath(explicit)), ("STS2_RUST_BIN", env_bin)) if p]
    target = os.environ.get("CARGO_TARGET_DIR")
    dirs = [("STS2_BIN_DIR", os.environ.get("STS2_BIN_DIR")), ("system", RUST_BIN_DIR),
            *((("CARGO_TARGET_DIR", Path(target) / "release"), ("CARGO_TARGET_DIR", Path(target) / "release/examples"))
              if target else ()),
            ("저장소", RUST_TARGET / "release"), ("저장소", RUST_TARGET / "release/examples")]
    return _search(name, forced, [(src, Path(d) / name) for src, d in dirs if d], _problem,
                   f"cargo 릴리스 빌드를 하거나 STS2_BIN_DIR=<{name}이 있는 디렉터리>를 지정하세요.")


find_rust_envd = partial(find_rust_bin, ENVD)             # find_rust_envd(explicit=None)
find_rust_adapter = partial(find_rust_bin, ADAPTER)
RUST_SINGLE_ARGS = ("frames",)            # 단일 게임 파이프(reset/step/snapshot/restore, 요청 한 줄 → 길이 접두 응답). fool-envd는 배치 전용(configure 필수)이라 못 쓴다


def rust_single_cmd(adapter: str | os.PathLike) -> list[str]:
    """단일 게임 파이프 모드로 여는 명령줄: `<fool-alphadefect-adapter> frames`."""
    return [str(adapter), *RUST_SINGLE_ARGS]


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as e:
        return f"없음({type(e).__name__})"


def csharp_fingerprint(dll: Path) -> dict[str, str]:
    """C# 엔진 지문: 어댑터 DLL과 그것이 실행 시 읽는 sts2.dll(GameAssemblies.cs와 같은 순서)."""
    try:
        config = json.loads(dll.with_suffix(".runtimeconfig.json").read_text(encoding="utf-8"))
        configured = config["runtimeOptions"]["configProperties"]["Sts2GameDir"]
    except (OSError, ValueError, KeyError):
        configured = None
    game = os.environ.get("STS2_GAME_DIR") or configured
    return {"headless_sha256": _sha256(dll), "game_dir": str(game),
            "sts2_sha256": _sha256(Path(game) / "sts2.dll") if game else "없음(Sts2GameDir 모름)"}


def rust_fingerprint(envd: Path) -> dict:
    """fool-envd의 hello 응답(프로토콜, 형식, 엔진·어댑터 커밋, 어휘·표 해시)."""
    try:
        out = subprocess.run([str(envd), "multi"], input=b'{"op":"hello"}\n{"op":"close"}\n',
                             capture_output=True, timeout=30).stdout
        return json.loads(out[4:4 + int.from_bytes(out[:4], "little")])
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return {"error": f"hello 실패({type(e).__name__})"}


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cgroup_limits() -> tuple[str, str]:
    """(CPU 코어, 메모리) 한도. nproc는 컨테이너에서 호스트 값을 보이므로 cgroup v2, v1 순으로 읽는다."""
    cpu = (_read("/sys/fs/cgroup/cpu.max") or "").split()
    if not cpu:
        cpu = [_read(f"/sys/fs/cgroup/cpu/cpu.cfs_{k}_us") or "-1" for k in ("quota", "period")]
    cores = f"{int(cpu[0]) / int(cpu[1]):.1f}" if cpu[0] not in ("max", "-1") else f"제한 없음(호스트 {os.cpu_count()})"
    mem = _read("/sys/fs/cgroup/memory.max") or _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    limited = mem and mem.isdigit() and int(mem) < 1 << 60
    return cores, f"{int(mem) / 2**30:.1f} GiB" if limited else "제한 없음"


def gpu_status() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return f"없음({type(e).__name__})"
    return r.stdout.strip() if r.returncode == 0 else f"nvidia-smi 오류(종료 코드 {r.returncode})"


def doctor() -> str:
    """탐색 결과, 엔진 지문, cgroup 한도, GPU 상태를 한 화면에. 찾지 못한 항목도 예외 없이 사유를 싣는다."""
    from . import env                                                # env.DOTNET 대입값을 반영
    lines = ["== sts2env doctor =="]

    def probe(label, find):
        try:
            path = find()
        except RuntimeNotFound as e:
            lines.append(f"[없음] {label}\n{e}")
            return None
        lines.append(f"[정상] {label}: {path}")
        return path

    probe("dotnet", env.dotnet_path)
    if dll := probe("Sts2Headless.dll", find_headless_dll):
        lines.extend(f"       {k}: {v}" for k, v in csharp_fingerprint(dll).items())
    if envd := probe(ENVD, find_rust_envd):
        lines.extend(f"       {k}: {v}" for k, v in rust_fingerprint(envd).items())
    for name in (ADAPTER, "run_eval", "value_audit"):
        probe(name, lambda name=name: find_rust_bin(name))
    cores, memory = cgroup_limits()
    lines += [f"cgroup CPU 코어: {cores}", f"cgroup 메모리: {memory}", f"GPU: {gpu_status()}"]
    return "\n".join(lines)


if __name__ == "__main__":
    from sts2env import runtime       # __main__ 사본의 RuntimeNotFound는 env가 쓰는 것과 다른 클래스라 잡지 못한다
    print(runtime.doctor())
