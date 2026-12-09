#!/usr/bin/env python3
"""Gate 0 v2 결과 디렉터리에서 품질 Q1–Q7, 수율 Y, 판정 트리를 다시 계산한다(재실행 없이 --gpu-share·--n-boot를 바꿔 볼 때).

  python tools/exit_gate0_report.py --out runs/gate0v2 [--gpu-share 0.4] [--n-gpus 1] [--n-boot 10000]

입력: records.jsonl, truth.jsonl(있으면), gate0_summary.json(counts·유효성·경과 시간). 출력: gate0_report.json과 한 줄 판정.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

import dread_exit_gate0 as g0  # noqa: E402


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--gpu-share", type=float, default=None, help="기본: 요약에 기록된 값")
    p.add_argument("--n-gpus", type=int, default=1)
    p.add_argument("--n-boot", type=int, default=10000)
    a = p.parse_args(argv)
    out = Path(a.out)
    summary = json.loads((out / "gate0_summary.json").read_text(encoding="utf-8"))
    if summary.get("protocol") != 2:
        raise SystemExit("프로토콜 2 결과만 다시 계산할 수 있다")
    records, truth = _jsonl(out / "records.jsonl"), _jsonl(out / "truth.jsonl")
    share = a.gpu_share if a.gpu_share is not None else summary["gpu_share"]
    rep = g0.summarize(records, summary["counts"], truth=truth, elapsed_s=summary["elapsed_audit_s"], n_gpus=a.n_gpus, gpu_share=share,
                       validity_=summary["validity"], n_boot=a.n_boot)
    (out / "gate0_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    q = rep["quality"]
    print(json.dumps({"verdict": rep["verdict"], "reason": rep["decision"]["reason"], "n_records": rep["n_records"], "runs": q["runs"],
                      "mean_holdout_gain": q["mean"], "z_cl": q["z_cl"], "Y": rep["Y"], "checks": rep["decision"]["checks"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
