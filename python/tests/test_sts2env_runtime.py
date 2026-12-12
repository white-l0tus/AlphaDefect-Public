"""G1-f: 실행 파일 탐색, env.DOTNET 대입 호환, doctor 출력. 실제 엔진 없이 임시 홈과 가짜 실행 파일로 돈다."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from sts2env import env, runtime, sim_client
from sts2env.rust_collector import RustCollector

PYTHON_DIR = Path(__file__).resolve().parents[1]
ENV_VARS = ("STS2_DOTNET", "DOTNET_ROOT", "STS2_DOTNET_HOME", "STS2_HEADLESS_DLL", "STS2_RUST_BIN", "STS2_BIN_DIR",
            "CARGO_TARGET_DIR", "STS2_GAME_DIR")


def script(path, body="exit 0"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def fake_dotnet(directory, version="9.0.1"):
    return script(directory / "dotnet", f"echo 'Microsoft.NETCore.App {version} [/x]'")


@pytest.fixture
def box(tmp_path, monkeypatch):
    """호스트의 설치물이 보이지 않는 빈 환경."""
    for k in ENV_VARS:
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "path").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(tmp_path / "path"))
    monkeypatch.setattr(runtime, "SYSTEM_DOTNET_DIRS", (str(tmp_path / "opt"),))
    monkeypatch.setattr(runtime, "RUST_BIN_DIR", str(tmp_path / "rootbin"))
    monkeypatch.setattr(runtime, "RUST_TARGET", tmp_path / "repo_target")
    monkeypatch.setattr(runtime, "HEADLESS_DLL", tmp_path / "repo" / "Sts2Headless.dll")
    saved = env.__dict__.pop("DOTNET", None)
    yield tmp_path
    env.__dict__.pop("DOTNET", None)
    if saved is not None:
        env.DOTNET = saved


@pytest.fixture
def spawned(monkeypatch):
    """Popen을 가로채 (명령, 환경)만 기록한다. --list-runtimes 확인용 subprocess.run은 그대로 둔다."""
    calls, real = [], subprocess.Popen

    class Spy(real):
        def __init__(self, cmd, *args, **kw):
            if "--list-runtimes" in cmd:
                super().__init__(cmd, *args, **kw)
                return
            calls.append((cmd, kw.get("env")))
            raise InterruptedError("spawn")

    monkeypatch.setattr(subprocess, "Popen", Spy)
    return calls


@pytest.mark.integration
def test_dotnet_search_order(box, monkeypatch):
    stages = [("STS2_DOTNET", fake_dotnet(box / "direct")), ("env.DOTNET", fake_dotnet(box / "assigned")),
              ("DOTNET_ROOT", fake_dotnet(box / "root")), ("STS2_DOTNET_HOME", fake_dotnet(box / "sts2home")),
              (None, fake_dotnet(box / "home/.dotnet")), (None, fake_dotnet(box / "home/.dotnet9")),
              (None, fake_dotnet(box / "opt")), (None, fake_dotnet(box / "path"))]
    monkeypatch.setenv("STS2_DOTNET", str(stages[0][1]))
    monkeypatch.setenv("DOTNET_ROOT", str(box / "root"))
    monkeypatch.setenv("STS2_DOTNET_HOME", str(box / "sts2home"))
    env.DOTNET = stages[1][1]
    for source, expected in stages:
        assert env.dotnet_path() == expected
        if source == "STS2_DOTNET":
            monkeypatch.delenv(source)
        elif source == "env.DOTNET":
            del env.DOTNET
        else:
            expected.unlink()
    with pytest.raises(runtime.RuntimeNotFound):
        env.dotnet_path()


@pytest.mark.integration
def test_missing_dotnet(box, monkeypatch):
    monkeypatch.setenv("DOTNET_ROOT", str(box / "nowhere"))
    with pytest.raises(FileNotFoundError) as e:                # RuntimeNotFound는 기존 OSError 처리에 걸린다
        runtime.find_dotnet()
    text = str(e.value)
    for tried in (box / "nowhere", box / "home/.dotnet", box / "home/.dotnet9", box / "opt"):
        assert str(tried / "dotnet") in text
    assert "STS2_DOTNET" in text
    with pytest.raises(runtime.RuntimeNotFound):
        env.DOTNET


@pytest.mark.integration
def test_wrong_runtime_skipped(box):
    fake_dotnet(box / "home/.dotnet", "8.0.1")
    with pytest.raises(runtime.RuntimeNotFound, match="런타임 없음"):
        runtime.find_dotnet()
    good = fake_dotnet(box / "home/.dotnet9")
    assert runtime.find_dotnet() == good


@pytest.mark.integration
@pytest.mark.parametrize("how", ["STS2_DOTNET", "assigned"])
def test_bad_explicit_no_fallback(box, monkeypatch, how):
    fake_dotnet(box / "home/.dotnet")
    if how == "STS2_DOTNET":
        monkeypatch.setenv(how, str(box / "typo"))
    else:
        env.DOTNET = box / "typo"
    with pytest.raises(runtime.RuntimeNotFound, match="명시 지정"):
        env.dotnet_path()


@pytest.mark.integration
def test_unreadable_candidate(box, monkeypatch):
    """일반 사용자에게 /root는 stat 단계에서 PermissionError다. 탐색은 계속돼야 한다."""
    good = fake_dotnet(box / "path")
    real = Path.is_file

    def is_file(path):
        if path.parent == box / "opt":
            raise PermissionError(13, "denied")
        return real(path)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert runtime.find_dotnet() == good


@pytest.mark.integration
def test_path_symlink_resolved(box):
    real = fake_dotnet(box / "install")
    (box / "path/dotnet").symlink_to(real)
    assert runtime.find_dotnet() == real
    assert runtime.dotnet_env(box / "path/dotnet")["DOTNET_ROOT"] == str(box / "install")


@pytest.mark.integration
def test_env_dotnet_compat(box, spawned):
    home = fake_dotnet(box / "home/.dotnet")
    assert env.DOTNET == home and "DOTNET" not in env.__dict__      # 읽기만으로는 고정되지 않는다
    env.DOTNET = fake_dotnet(box / "assigned")                     # 기존 스크립트의 대입
    assert env.DOTNET == box / "assigned/dotnet"
    with pytest.raises(InterruptedError):
        env.Sts2Env(dll=box / "x.dll", engine="csharp")
    cmd, process_env = spawned.pop()
    assert cmd == [str(box / "assigned/dotnet"), str(box / "x.dll"), "serve"]
    assert process_env["DOTNET_ROOT"] == str(box / "assigned")
    (box / "Sts2SimServe.dll").touch()                             # sim_client는 임포트 뒤의 대입도 본다
    with pytest.raises(InterruptedError):
        sim_client.SimClient(box / "Sts2SimServe.dll")
    cmd, process_env = spawned.pop()
    assert cmd == [str(box / "assigned/dotnet"), str(box / "Sts2SimServe.dll"), "serve"]
    assert process_env["DOTNET_ROOT"] == str(box / "assigned")


@pytest.mark.integration
def test_headless_dll(box, monkeypatch, spawned):
    dotnet = fake_dotnet(box / "home/.dotnet")
    with pytest.raises(runtime.RuntimeNotFound, match="Sts2Headless"):
        env.Sts2Env(engine="csharp")
    assert not spawned
    runtime.HEADLESS_DLL.parent.mkdir()
    runtime.HEADLESS_DLL.touch()
    assert runtime.find_headless_dll() == runtime.HEADLESS_DLL
    override = box / "other.dll"
    monkeypatch.setenv("STS2_HEADLESS_DLL", str(override))
    with pytest.raises(runtime.RuntimeNotFound, match="명시 지정"):
        runtime.find_headless_dll()
    override.touch()
    with pytest.raises(InterruptedError):
        env.VecEnv(1, engine="csharp")
    assert spawned.pop()[0] == [str(dotnet), str(override), "serve"]


@pytest.mark.integration
def test_rust_search_order(box, monkeypatch):
    monkeypatch.setenv("STS2_BIN_DIR", str(box / "bindir"))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(box / "cargo"))
    places = [box / d / "fool-envd" for d in ("bindir", "rootbin", "cargo/release", "cargo/release/examples",
                                              "repo_target/release")]
    for p in places:
        script(p)
    for expected in places:
        assert runtime.find_rust_envd() == expected
        expected.unlink()
    with pytest.raises(runtime.RuntimeNotFound) as e:
        runtime.find_rust_envd()
    assert all(str(p) in str(e.value) for p in places)


@pytest.mark.integration
def test_rust_overrides(box, monkeypatch):
    musl = script(box / "custom/envd-musl")
    adapter = script(box / "rootbin/fool-alphadefect-adapter")
    monkeypatch.setenv("STS2_RUST_BIN", str(musl))
    assert runtime.find_rust_envd() == musl
    assert runtime.find_rust_adapter() == adapter          # envd를 가리키는 STS2_RUST_BIN은 어댑터에 쓰지 않는다
    chosen = script(box / "custom/fool-alphadefect-adapter")
    monkeypatch.setenv("STS2_RUST_BIN", str(chosen))
    assert runtime.find_rust_adapter() == chosen
    named = script(box / "path/my-envd")
    assert runtime.find_rust_envd("my-envd") == named      # 이름만 주면 PATH
    for bad in (box / "typo", "no-such-name"):
        with pytest.raises(runtime.RuntimeNotFound, match="명시 지정"):
            runtime.find_rust_envd(bad)


@pytest.mark.integration
def test_rust_collector_lookup(box, spawned):
    cfg = SimpleNamespace(rust_bin="", envs_per_actor=1)
    with pytest.raises(runtime.RuntimeNotFound, match="fool-envd"):
        RustCollector(cfg, subprocess.DEVNULL)
    found = script(box / "rootbin/fool-envd")
    explicit = script(box / "explicit/fool-envd")
    for rust_bin, expected in (("", found), (str(explicit), explicit)):
        cfg.rust_bin = rust_bin
        with pytest.raises(InterruptedError):
            RustCollector(cfg, subprocess.DEVNULL)
        assert spawned.pop()[0] == [expected, "multi"]


@pytest.mark.integration
def test_doctor_all_missing(box):
    report = runtime.doctor()
    for name in ("dotnet", "Sts2Headless.dll", "fool-envd", "fool-alphadefect-adapter", "run_eval", "value_audit"):
        assert f"[없음] {name}" in report
    assert "[정상]" not in report
    assert "cgroup CPU 코어:" in report and "cgroup 메모리:" in report and "GPU: 없음" in report


@pytest.mark.integration
def test_doctor_found(box):
    dotnet = fake_dotnet(box / "home/.dotnet")
    dll = runtime.HEADLESS_DLL
    dll.parent.mkdir()
    dll.write_bytes(b"headless")
    (box / "game").mkdir()
    (box / "game/sts2.dll").write_bytes(b"game")
    dll.with_suffix(".runtimeconfig.json").write_text(json.dumps(
        {"runtimeOptions": {"configProperties": {"Sts2GameDir": str(box / "game")}}}))
    hello = json.dumps({"protocol": 2, "engine_commit": "abc123"}).encode()
    (box / "reply.bin").write_bytes(len(hello).to_bytes(4, "little") + hello)
    envd = script(box / "rootbin/fool-envd", f"/bin/cat '{box / 'reply.bin'}'")
    script(box / "repo_target/release/examples/run_eval")
    report = runtime.doctor()
    assert f"[정상] dotnet: {dotnet}" in report
    assert f"headless_sha256: {hashlib.sha256(b'headless').hexdigest()}" in report
    assert f"sts2_sha256: {hashlib.sha256(b'game').hexdigest()}" in report
    assert f"[정상] fool-envd: {envd}" in report and "engine_commit: abc123" in report
    assert "[정상] run_eval:" in report and "[없음] value_audit" in report


@pytest.mark.integration
def test_doctor_command(box):
    """``python -m``은 모듈이 두 번 적재된다. dotnet이 없어도 보고서가 끝까지 나와야 한다."""
    r = subprocess.run([sys.executable, "-m", "sts2env.runtime"], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONPATH=str(PYTHON_DIR), STS2_DOTNET=str(box / "typo")))
    assert r.returncode == 0, r.stderr
    assert "[없음] dotnet" in r.stdout and "GPU:" in r.stdout
    assert "RuntimeWarning" not in r.stderr
