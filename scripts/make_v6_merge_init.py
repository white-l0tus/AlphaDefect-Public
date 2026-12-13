"""Gate 1·2의 가중치 전용 초기 체크포인트 생성."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2rl.transfer import build_merged_init_checkpoint, build_multi_expert_init_checkpoint  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    legacy = parser.add_argument_group("Gate 1")
    legacy.add_argument("--base", dest="base_ckpt")
    legacy.add_argument("--other", dest="other_ckpt")
    legacy.add_argument("--base-char", default="FOOL")
    legacy.add_argument("--other-char", default="SILENT")
    legacy.add_argument("--alpha", type=float, default=0.5)
    legacy.add_argument("--base-weights", default="auto")
    legacy.add_argument("--other-weights", default="sf_x")
    parser.add_argument("--expert", action="append", nargs=4, metavar=("CHAR", "WEIGHT", "KEY", "PATH"),
                        help="캐릭터마다 반복 지정. 예시 --expert FOOL 0.4 state fool_full.pt")
    parser.add_argument("--zero-chars", default="", help="0으로 초기화할 캐릭터 이름을 쉼표로 구분")
    parser.add_argument("--target-obs-format", type=int, default=28)
    parser.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    path = args.pop("out")
    experts = args.pop("expert")
    zero = [c.strip() for c in args.pop("zero_chars").split(",") if c.strip()]
    fmt = args.pop("target_obs_format")
    if experts:
        if args["base_ckpt"] or args["other_ckpt"]:
            parser.error("--expert와 --base/--other를 함께 사용할 수 없습니다")
        paths, weights, keys = {}, {}, {}
        for char, weight, key, ckpt in experts:
            if char in paths:
                parser.error(f"중복 전문가 {char}")
            paths[char], weights[char], keys[char] = ckpt, float(weight), key
        checkpoint = build_multi_expert_init_checkpoint(paths, weights, weight_keys=keys,
                                                        zero_chars=zero, target_obs_format=fmt)
    else:
        if not args["base_ckpt"] or not args["other_ckpt"] or zero:
            parser.error("--base와 --other를 지정하거나 --expert를 반복 지정하세요")
        checkpoint = build_merged_init_checkpoint(**args)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(checkpoint, output)


if __name__ == "__main__":
    main()
