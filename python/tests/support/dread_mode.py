"""dread_mode 공용 테스트 도구."""
from __future__ import annotations


# ---------------------------------------------------------------- 커리큘럼

def _banes(spec: dict) -> int:
    return sum(d["id"] == "ASCENDERS_BANE" for d in spec["deck"])
