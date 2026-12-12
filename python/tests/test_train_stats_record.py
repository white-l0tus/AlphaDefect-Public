"""Wave 2C(설계서 4.2절·5.3절): main() 의 기록 조립(M14)을 train_stats.build_record 로, 보조 단계 호출부(M12)를
aux_phases.aux_steps 로 옮긴 뒤의 호출 계약.

두 함수의 본문은 옛 main() 구간 그대로이고 인자 이름이 main() 의 지역 이름 그대로다. 그래서 호출부가 모든 키워드 인자를
`이름=이름` 으로 넘겨야 옛 식과 같은 값을 읽는다(`stale=dropped` 같은 엇갈림은 rec 의 값만 조용히 바꾼다).
rec 의 내용·키 순서와 보조 단계의 수치는 Fast Gate F1·F2(실제 main() 의 latest.pt·log.jsonl 비교)가 본다.
"""
from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

import sts2rl.aux_phases as AP  # noqa: E402
import sts2rl.train as T  # noqa: E402
import sts2rl.train_stats as TS  # noqa: E402

pytestmark = pytest.mark.integration


def _calls(fn, name: str) -> list[ast.Call]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name]


def test_facade_reexports():
    assert T.build_record is TS.build_record
    assert T.aux_steps is AP.aux_steps


@pytest.mark.parametrize("name,fn", [("build_record", TS.build_record), ("aux_steps", AP.aux_steps)])
def test_main_passes_args_by_same_name(name, fn):
    """main() 이 함수를 한 번 부르고, cfg 는 위치 인자로, 나머지 키워드 전부를 같은 이름의 지역으로 넘긴다."""
    hits = _calls(T.main, name)
    assert len(hits) == 1
    call = hits[0]
    assert [a.id for a in call.args] == ["cfg"]
    assert all(isinstance(k.value, ast.Name) and k.value.id == k.arg for k in call.keywords), \
        [(k.arg, ast.unparse(k.value)) for k in call.keywords if not (isinstance(k.value, ast.Name) and k.value.id == k.arg)]
    sig = inspect.signature(fn)
    kwonly = [n for n, p in sig.parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY]
    assert [k.arg for k in call.keywords] == kwonly
    assert all(sig.parameters[n].default is inspect.Parameter.empty for n in kwonly)     # 빠뜨리면 TypeError(기본값으로 조용히 넘어가지 않는다)


def test_main_unpacks_record_and_flush_flag():
    """`rec, flush_cards = build_record(…)`: main() 이 뒤에서 ppo_profile·parent_profile 을 덧붙이고 flush_cards 로 card_acc 를 비운다."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(T.main)))
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id == "build_record"]
    assert len(hits) == 1
    assert [e.id for e in hits[0].targets[0].elts] == ["rec", "flush_cards"]


def test_main_unpacks_aux_result_in_field_order():
    """`(ppg_stats, ppg_buf, …) = aux_steps(…)` 대상 이름 = AuxResult 필드(main() 이 다시 대입하는 지역 이름 그대로)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(T.main)))
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id == "aux_steps"]
    assert len(hits) == 1
    assert [e.id for e in hits[0].targets[0].elts] == list(AP.AuxResult._fields)
