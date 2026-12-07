#!/usr/bin/env python3
"""공포 모드(Dread) 파인튜닝의 초기 체크포인트를 만든다.

    python tools/prep_dread_init.py <표준 모드 풀 체크포인트> <출력 경로>

입력 파일은 읽기만 하고, 새 파일에 다음을 적용해 저장한다.

1. `state`를 평균점 `sf_x`로 바꾼다(없으면 `ema`, 그것도 없으면 `state` 그대로). `ema`에 없는 항목(hl_beta 등)은 `state` 값을 쓴다.
2. 공포 모드에서만 나오는 어휘 8개(`DREAD_ONLY_KEYS`)의 임베딩 행을 `state`와 `ema`에서 0으로 만든다. 표준 모드에서 쓴 적이 없어
   초기 난수 그대로인 행이라, 0으로 만들어도 표준 모드 출력은 같다.
3. `opt`·`opt_sf`·`muon`·`sf_x`를 뺀다. 학습을 이어 받으면 옵티마이저를 새로 만들고 학습률 웜업(`opt_warmup`)이 걸린다.

`value_warmup_until`과 `total_steps`는 체크포인트의 version·total_steps에서 이어 세는 절대값이므로, 출력에 찍히는 값을 기준으로
config에 적는다. 출력은 학습 `run_dir/latest.pt`로 쓴다.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

import torch  # noqa: E402

from sts2rl.model_state import _VOCAB_TABLES  # noqa: E402

DREAD_ONLY_KEYS = (
    "POWER.AEONGLASS_DOMINION_POWER",
    "POWER.INSATIABLE_DOMINION_POWER",
    "POWER.LAGAVULIN_MATRIARCH_DOMINION_POWER",
    "POWER.YOU_ARE_MINE_POWER",
    "POWER.EXPLOSIVE_POWER",
    "POWER.AMNESIA_POWER",
    "CARD.AMNESIA",
    "MOVE:QUEEN.DREAD_INITIAL_MOVE",
)
DROP_KEYS = ("opt", "opt_sf", "muon", "sf_x")


def vocab_ids(vocab_path: Path, keys=DREAD_ONLY_KEYS) -> dict[str, int]:
    """vocab.txt의 줄 번호(0부터)가 어휘 ID다. 하나라도 없으면 실패한다."""
    index = {k: i for i, k in enumerate(Path(vocab_path).read_text(encoding="utf-8").split("\n"))}
    missing = [k for k in keys if k not in index]
    if missing:
        raise SystemExit(f"{vocab_path}에 없는 키: {missing}")
    return {k: index[k] for k in keys}


def prepare(blob: dict, ids: list[int]) -> tuple[dict, str]:
    """(새 체크포인트 딕셔너리, state를 가져온 키). blob과 그 텐서는 바꾸지 않는다."""
    if (blob.get("config") or {}).get("game_mode") == "dread":
        raise SystemExit("공포 모드로 학습한 체크포인트다: 배운 임베딩 행을 지우게 되므로 처리하지 않는다")
    src = next((k for k in ("sf_x", "ema") if blob.get(k)), "state")
    out = {k: v for k, v in blob.items() if k not in DROP_KEYS}
    # state의 항목 순서(등록 순서)를 지킨다
    out["state"] = {k: v.detach().clone() for k, v in {**blob["state"], **blob[src]}.items()}
    if blob.get("ema"):
        out["ema"] = {k: v.detach().clone() for k, v in blob["ema"].items()}
    if not any(t in out["state"] for t in _VOCAB_TABLES):
        raise SystemExit(f"state에 어휘 임베딩 표가 없다: {_VOCAB_TABLES}")
    for sd in (out["state"], out.get("ema") or {}):
        for table in _VOCAB_TABLES:
            if table in sd:         # 공유 ID 표(sid_emb)는 vocab_size보다 행이 적을 수 있다
                sd[table][[i for i in ids if i < sd[table].shape[0]]] = 0
    return out, src


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="표준 모드 풀 체크포인트(state가 있는 .pt)")
    ap.add_argument("out", help="새로 쓸 경로(이미 있으면 거부)")
    ap.add_argument("--vocab", default=str(REPO / "engine" / "catalog" / "vocab.txt"))
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    tmp = out.with_name(out.name + ".tmp")
    for p in (out, tmp):
        if p.exists():
            raise SystemExit(f"이미 있는 파일은 덮어쓰지 않는다: {p}")
    ids = vocab_ids(Path(a.vocab))
    blob = torch.load(src, map_location="cpu", weights_only=False)
    new, weights_from = prepare(blob, list(ids.values()))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, tmp)
    os.replace(tmp, out)
    print(f"저장: {out}")
    print(f"state ← {weights_from}, 뺀 항목: {[k for k in DROP_KEYS if k in blob]}")
    print("0으로 만든 어휘 행: " + ", ".join(f"{k}={i}" for k, i in ids.items()))
    print(f"version={new.get('version')} total_steps={new.get('total_steps')} "
          "(value_warmup_until·total_steps는 이 값에 더해서 적는다)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
