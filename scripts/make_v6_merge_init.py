"""Gate 1 U0의 가중치 전용 초기 체크포인트 생성."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2rl.transfer import build_merged_init_checkpoint  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", dest="base_ckpt", required=True)
    parser.add_argument("--other", dest="other_ckpt", required=True)
    parser.add_argument("--base-char", default="FOOL")
    parser.add_argument("--other-char", default="SILENT")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--base-weights", default="auto")
    parser.add_argument("--other-weights", default="sf_x")
    parser.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    path = args.pop("out")
    checkpoint = build_merged_init_checkpoint(**args)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(checkpoint, output)


if __name__ == "__main__":
    main()
