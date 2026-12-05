"""run8 체크포인트에서 새 run9 학습 디렉터리를 만든다."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .model import ModelConfig, PolicyValueNet


def convert(blob):
    cfg = ModelConfig(**blob["config"]["model"])
    if cfg.layers != 6 or cfg.public_value_head:
        raise ValueError("공개 헤드가 없는 6층 체크포인트가 필요합니다.")
    cfg.layers = 8
    cfg.public_value_head = True
    net = PolicyValueNet(cfg)
    with torch.no_grad():
        for layer in net.encoder.layers[6:]:
            for projection in (layer.self_attn.out_proj, layer.linear2):
                projection.weight.zero_()
                projection.bias.zero_()
    state = dict(blob["state"])
    for name, tensor in net.state_dict().items():
        if name.startswith(("encoder.layers.6.", "encoder.layers.7.", "value_pub.")):
            if name in state:
                raise ValueError(f"예상하지 않은 원본 파라미터 {name}")
            state[name] = tensor
        elif name not in state:
            raise ValueError(f"원본 파라미터 누락 {name}")
    # 원본 content_proj는 원본 열 순서 그대로 저장한다. 학습기가 이름으로 정렬한다.
    config = dict(blob["config"], model=asdict(cfg))
    metadata = {k: blob[k] for k in ("content_names", "vocab_n", "obs_format", "catalog_version", "character", "fh_sd", "co") if k in blob}
    return dict(metadata, config=config, state=state, version=0, total_steps=0,
                progress=blob.get("progress", 0), phi_steps=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, default=9)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    result = convert(torch.load(args.source, map_location="cpu", weights_only=False))
    dest = args.run_dir.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        parser.error("새 학습 디렉터리를 지정하세요.")
    result["config"]["run_dir"] = str(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        torch.save(result, stage / "latest.pt")
        (stage / "config.json").write_text(json.dumps(result["config"], indent=2), encoding="utf-8")
        stage.rename(dest)


if __name__ == "__main__":
    main()
