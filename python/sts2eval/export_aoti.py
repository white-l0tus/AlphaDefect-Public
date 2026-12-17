"""공개 추론 전용 AOTInductor 패키지. S는 배치 전체 토큰 수, K/W/M은 프레임별 폭."""
import argparse
from contextlib import contextmanager
import json
import struct
from pathlib import Path

import numpy as np
import torch

from sts2env import protocol as p
from sts2rl.actor_cg import StaticBatch
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import PolicyValueNet
from .export_onnx import PublicExport
from .policy import Precision, load_policy

DEFAULT = "1:48:96:160:32,1:128:192:320:256,1:160:1024:1280:512,8:64:160:2048:48,32:80:256:10240:64,128:80:256:40960:64"
DTYPES = {torch.float32: "f32", torch.int64: "i64", torch.int32: "i32", torch.bool: "bool", torch.bfloat16: "bf16"}


def parse_buckets(value):
    rows = [tuple(map(int, item.split(":"))) for item in value.split(",")]
    if any(len(row) != 5 or min(row) < 1 for row in rows) or len(set(rows)) != len(rows):
        raise ValueError("버킷마다 양의 정수 B:K:W:S:M이 필요하며 중복은 허용하지 않습니다")
    return rows


class _MixedNet(PolicyValueNet):
    """동결된 forward_all은 유지하고 인코더와 후보 임베딩에만 autocast를 적용한다."""

    def _cand_act(self, b, cand_add=None):
        with torch.autocast(b["tok_feats"].device.type, torch.bfloat16, cache_enabled=False):
            return super()._cand_act(b, cand_add).float()

    def _encode(self, b, rec=None, act=None):
        with torch.autocast(b["tok_feats"].device.type, torch.bfloat16, cache_enabled=False):
            return tuple(x.float() for x in super()._encode(b, rec, act))


@contextmanager
def _precision(device, mixed):
    # CPU의 fused TransformerEncoderLayer는 export 중에는 비활성화된다.
    # BF16 기준값도 동일한 연산 순서로 계산하고 프로세스 전역 설정은 돌려놓는다.
    mha = torch.backends.mha.get_fastpath_enabled()
    mm = torch.backends.cuda.matmul.allow_tf32
    cd = torch.backends.cudnn.allow_tf32
    try:
        if mixed:
            torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device, enabled=False):
            yield
    finally:
        torch.backends.mha.set_fastpath_enabled(mha)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = mm, cd


def frame_bytes(contract, *, macro=False, minimal=False):
    """protocol.parse가 읽는 단일 관측. 중복 후보, 메모리, 전술 확장을 포함한다."""
    ver = contract.obs_format
    t, z, a = p.TokenKind, p.Zone, p.ActionKind
    zone = z.OFFER if macro else z.HAND
    tokens = [(t.GLOBAL, 0, 0, -1, 0), (t.CREATURE, 7, z.ALLY, -1, 0),
              (t.CREATURE, 300, z.ENEMY, -1, 0), (t.CARD, 101, zone, -1, 0),
              (t.CARD, 101, z.DECK if macro else z.DRAW, -1, 0), (t.CARD, 102, z.DECK if macro else z.DISCARD, -1, 0)]
    play = (a.PICK_CARD_REWARD, 3, -1, 101, 0) if macro else (a.PLAY_CARD, 3, 2, 101, 0)
    candidates = [play, play, (a.LEAVE if macro else a.END_TURN, -1, -1, 0, 0)]
    if minimal:
        tokens, candidates = tokens[:1], candidates[-1:]
    n, m = len(tokens), len(candidates)
    h = np.zeros(p.HEADER_INTS, "<i4")
    h[:4] = ver, p.DecisionKind.CARD_REWARD if macro else p.DecisionKind.COMBAT, n, m
    h[6:12] = 1, 12, 55, 80, 120, int(not macro)
    tf = np.zeros((n, p.tok_feats_n(ver)), "<f4")
    tf[0, :8] = 1, 12, 0, 120, 55, 80, 3, 3
    if not minimal:
        tf[1, :3], tf[2, :3], tf[2, 8] = (55, 80, 5), (40, 60, 0), 9
        tf[3:, 0], tf[3:, 5] = [1, 1, 2], [6, 6, 8]
    cf = np.zeros((m, p.CAND_FEATS if ver >= 29 else p.CAND_FEATS_V28), "<f4")
    cf[:-1, 4] = 6
    buf = b"".join(x.tobytes() for x in (h, np.array(tokens, "<i4"), tf, np.zeros((n, 2), "<f4"),
                                         np.array(candidates, "<i4"), cf)) + struct.pack("<I", 0)
    if contract.tactical_calc:
        tac = dict(ver=contract.tactical_calc, g=(np.arange(p.TAC_GLOB)/32).tolist(), c=[(np.arange(p.tac_cand_width(contract.tactical_calc))/16).tolist()]*m)
        extra = json.dumps({"tac": tac}).encode()
        buf += struct.pack("<I", len(extra)) + extra
    return buf


def example(contract, dims, device):
    for count, minimal in ((min(dims[0], 2), False), (1, False), (1, True)):
        frames = [frame_bytes(contract, macro=bool(i), minimal=minimal) for i in range(count)]
        r = Ragged.from_obs([p.parse(f, contract.tactical_calc) for f in frames], np.ones(count, np.int64))
        batch = collate_ragged(r, **({"tactical_calc": False} | contract.collate_kwargs())).to("cpu")
        need = (count, batch["core_idx"].shape[1], batch["mem_W"] or 0, len(r.tok_ints), batch["width"])
        if all(x <= y for x, y in zip(need, dims)):
            stage = StaticBatch(batch, dims, torch.device(device))
            stage.copy(batch)
            return frames, batch, stage
    raise ValueError(f"최소 관측을 담을 수 없는 버킷 {dims}")


def dump_fixture(path, frames, batch, inputs, outputs, dims, contract):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta = dict(dims=dims, contract=contract, frames=[], mode=[1]*len(frames))
    for i, frame in enumerate(frames):
        name = f"obs_{i}.bin"
        (path / name).write_bytes(frame)
        meta["frames"].append(name)
    for group, data in (("collated", batch), ("inputs", inputs), ("outputs", outputs)):
        meta[group] = {}
        for name, x in data.items():
            if torch.is_tensor(x):
                file = f"{group}_{name}.bin"
                (path / file).write_bytes(x.cpu().contiguous().numpy().tobytes())
                meta[group][name] = dict(file=file, dtype=DTYPES[x.dtype], shape=list(x.shape))
    (path / "fixture.json").write_text(json.dumps(meta, indent=2))


def specs(data):
    return [dict(name=k, dtype=DTYPES[v.dtype], rank=v.ndim) for k, v in data.items()]


def signature(data):
    # 로더가 첫 실행 전에 입력 개수와 버퍼 크기를 검증할 수 있게 패키지에도 기록한다.
    return " ".join(f"{list(DTYPES).index(x.dtype)} {x.ndim} " + " ".join(map(str, x.shape)) for x in data.values())


@torch.no_grad()
def export(policy, out_dir, buckets, *, precision="fp32_strict", skip_aux=True, fixture=None):
    device = next(policy.net.parameters()).device
    precision = Precision(precision)
    with _precision(device.type, precision == Precision.BF16_TRUNK):
        return _export(policy, out_dir, buckets, precision, skip_aux, fixture, device)


def _export(policy, out_dir, buckets, precision, skip_aux, fixture, device):
    from torch._inductor import aoti_compile_and_package, config

    net = policy.net
    mixed = precision == Precision.BF16_TRUNK
    if mixed:
        from sts2rl.content import with_catalog
        net = with_catalog(_MixedNet(net.cfg), policy.contract.game_version)
        net.load_state_dict(policy.net.state_dict(), assign=True)
        net.to(device).infer_ready().eval()
    # 액터와 같이 고정 가중치의 내용 사영은 한 번만 계산한다.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
        content = net.content_proj(net.content_table.to(net.content_proj.weight.dtype))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = {"tactical_calc": False} | policy.contract.collate_kwargs()
    manifest = dict(schema_version=1, obs_format=int(policy.contract.obs_format), tactical_calc=policy.contract.tactical_calc, checkpoint_sha256=policy.provenance["sha256"], device=device.type,
                    precision=precision, skip_aux=skip_aux, contract=contract, buckets=[])
    if policy.contract.tactical_calc_cap:        # 스키마 v3 만: run_eval 이 이 노드 상한으로 탐색한다
        manifest["tactical_calc_cap"] = policy.contract.tactical_calc_cap
    for i, dims in enumerate(buckets):
        frames, batch, stage = example(policy.contract, dims, device)
        wrapper = PublicExport(net, stage.inputs, skip_aux=skip_aux).eval()
        wrapper.register_buffer("folded_content", content)
        wrapper.constants["actor_content"] = wrapper.folded_content
        inputs = {k: stage.inputs[k].clone() for k in wrapper.inputs}
        args = tuple(inputs.values())
        outputs = dict(zip(wrapper.outputs, wrapper(*args), strict=True))
        if i == 0 and fixture:
            dump_fixture(fixture, frames, batch, inputs, outputs, dims, contract)
        for key, data in (("input_specs", inputs), ("output_specs", outputs)):
            if manifest.setdefault(key, specs(data)) != specs(data):
                raise ValueError(f"버킷 간 {key} 불일치")
        file = f"bucket_b{i}.pt2"
        ep = torch.export.export(wrapper, args)
        metadata = {"STS2_INPUTS": signature(inputs), "STS2_OUTPUTS": signature(outputs), "STS2_DEVICE": device.type}
        options = {"aot_inductor.metadata": metadata}
        if mixed and hasattr(config, "emulate_precision_casts"):
            options["emulate_precision_casts"] = True
        aoti_compile_and_package(ep, package_path=str(out_dir / file), inductor_configs=options)
        manifest["buckets"].append(dict(id=f"b{i}", file=file, dims=dims,
                                        input_shapes={k: list(x.shape) for k, x in inputs.items()},
                                        output_shapes={k: list(x.shape) for k, x in outputs.items()}))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("out_dir")
    parser.add_argument("--weights", choices=("auto", "ema", "sf_x", "state"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=[x.value for x in Precision], default="fp32_strict")
    parser.add_argument("--skip-aux", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--buckets", type=parse_buckets, default=DEFAULT)
    parser.add_argument("--dump-parity-fixture")
    args = parser.parse_args()
    policy = load_policy(args.checkpoint, weights=args.weights, device=args.device)
    export(policy, args.out_dir, args.buckets, precision=args.precision, skip_aux=args.skip_aux,
           fixture=args.dump_parity_fixture)


if __name__ == "__main__":
    main()
