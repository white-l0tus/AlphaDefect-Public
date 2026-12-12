"""F0-a: sts2rl/model.py 동결 구역(설계서 4.3절 등급 C) 대조.

함수 56개의 바이트코드·AST·기본값·전역 해석 지문, 그 함수들이 읽는 모듈 상수 36개의 값, `__module__ == "sts2rl.model"` 을
tools/refactor_gate/baseline/f0.json 과 맞춰 본다. 지문 계산과 구역 정의는 tools/refactor_gate/fingerprints.py 하나만 쓴다.

여기서 실패하면 컴파일 그래프의 원본이 바뀐 것이다. 의도한 아키텍처 변경일 때만 그 커밋에서 기준선을 다시 찍는다(설계서 8.3절):
  python tools/refactor_gate/fingerprints.py snapshot
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tools" / "refactor_gate" / "baseline" / "f0.json"
N_FUNCS, N_CONSTS = 56, 36

# 새 인터프리터에서 계산한다: 같은 pytest 작업 프로세스의 몽키패치나 실행 중 전역 변경이 섞이지 않게
CHILD = """
import json, sys
from refactor_gate.common import use_root
use_root(sys.argv[1])
from refactor_gate.fingerprints import f0a
print(json.dumps(f0a()))
"""


@pytest.fixture(scope="module")
def baseline() -> dict:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def current() -> dict:
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from refactor_gate.common import child_env
    finally:
        sys.path.remove(str(ROOT / "tools"))
    p = subprocess.run([sys.executable, "-c", CHILD, str(ROOT)], cwd=str(ROOT / "python"), env=child_env(ROOT),
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-4000:]
    return json.loads(p.stdout.splitlines()[-1])


def test_frozen_zone_members(baseline, current):
    base = baseline["F0-a"]
    assert len(base["funcs"]) == N_FUNCS and len(base["consts"]) == N_CONSTS
    assert current["n_funcs"] == N_FUNCS
    assert sorted(current["funcs"]) == sorted(base["funcs"])
    assert current["n_consts"] == N_CONSTS
    # 동결 함수가 읽는 상수 집합 자체도 36개 그대로여야 한다(새 전역을 읽기 시작하면 실패)
    assert current["read_consts"] == sorted(base["consts"])


def test_frozen_zone_module(current):
    wrong = {q: r["module"] for q, r in current["funcs"].items() if r["module"] != "sts2rl.model"}
    wrong.update({c: m for c, m in current["class_modules"].items() if m != "sts2rl.model"})
    assert wrong == {}


def test_frozen_zone_constant_values(baseline, current):
    base = baseline["F0-a"]["consts"]
    diff = {n: (base[n]["repr"], current["consts"][n]["repr"]) for n in base if current["consts"][n] != base[n]}
    assert diff == {}


def test_frozen_zone_function_fingerprints(baseline, current):
    made_with = baseline["python"].split(".")[:2]
    if made_with != [str(v) for v in sys.version_info[:2]]:
        pytest.skip(f"바이트코드·AST 지문은 Python 부 버전에 묶인다(기준선 {baseline['python']})")
    base = baseline["F0-a"]
    diff = {}
    for group in ("funcs", "extras"):      # extras: _install_ca_eager(56개 밖의 동결 부속)
        assert sorted(current[group]) == sorted(base[group])
        for q, rec in base[group].items():
            fields = [k for k, v in rec.items() if current[group][q].get(k) != v]
            if fields:
                diff[q] = fields
    assert diff == {}
