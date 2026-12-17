"""v3·v4 고정 버킷 추론과 ADINFER1/ADINFER2 서버. 소켓 형식과 이벤트 루프는 Rust 배포본을 공유한다(ADINFER2 = 전술 확장 블록, adinfer.py)."""
import argparse
import importlib.util
import os
import subprocess
from copy import copy
from math import prod
from pathlib import Path

import numpy as np
import torch

from sts2env import protocol as p
from sts2rl.actor_cg import BUCKETS, CUDAGraphActorRunner
from sts2rl.features import Ragged, collate_ragged

from .contract import EpisodeKind
from .policy import PolicyRunner, Precision, PrecisionError, assert_not_bf16_grid

VALUE_MODES = ("contract", "v_pub", "v_pub_hl", "v_pub_blend", "v_pub_lcb")
_GRID_MIN_N = 32                # 격자 검사에 필요한 최소 표본 수
_HOST_MIN_NUMEL = 1 << 16       # 출력 호스트 버퍼 하한(float32 256 KiB): 보통 배치에서는 다시 키우지 않는다


class _FP32Head(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.head(x.float())


class BucketNet(CUDAGraphActorRunner):
    """고정 버킷 CUDA Graph 추론. 출력은 (logits, value, aux, fh, v_pub)이고, surv가 켜져 있으면 끝에 surv 로짓을 하나 더 붙인다.

    surv=None(기본)은 net.cfg.survival_head를 따른다: 생존 헤드가 있으면 6-튜플, 없으면 기존 5-튜플 그대로.
    surv=False면 생존 헤드가 있어도 5-튜플(ADINFER1 서버처럼 5개를 풀어 받는 호출자용), surv=True는 생존 헤드를 요구한다.
    surv 로짓은 [N, SURV_MILESTONES + SURV_BINS] float32다. 마일스톤 열 3이 최종 클리어, 4열부터가 사망 층 분포다.
    앞 5개는 surv와 무관하게 바이트 동일하므로 `bnet(batch)[:2]`·`[:5]` 호출자는 영향이 없다.
    """

    def __init__(self, policy, buckets=BUCKETS, *, value_mode="contract", lcb_beta=0.25, surv=None):
        net = policy.net
        has_surv = bool(getattr(net.cfg, "survival_head", False))
        if surv and not has_surv:
            raise ValueError("surv=True: 이 체크포인트에는 생존 헤드(model.survival_head)가 없습니다")
        self.skip_v5 = any(getattr(net.cfg, k, False) for k in ("combat_aux_v5", "cand_room_head", "combat_hp_dist"))
        self.surv = has_surv if surv is None else bool(surv)
        self.bf16 = policy.precision == Precision.BF16_TRUNK
        self.value_mode = policy.contract.value_head if value_mode == "contract" else value_mode
        if value_mode not in VALUE_MODES or (self.value_mode != "v" and not net.cfg.public_value_head):
            raise ValueError(f"지원하지 않는 가치 모드 {value_mode}")
        if self.value_mode not in ("v", "v_pub") and "v_pub_hl" not in policy.contract.heads:
            raise ValueError("공개 분포 가치 헤드가 필요합니다")
        self.lcb_beta = lcb_beta
        if self.bf16:
            net = copy(net)
            net._modules = net._modules.copy()
            for name in ("value_mlp", "value_mlp_m", "value_pub", "value_pub_hl",
                         "value_hl", "value_hl_m", "value_aux", "surv_head", "surv_head_m"):
                if name in net._modules:
                    setattr(net, name, _FP32Head(getattr(net, name)))
        super().__init__(net, buckets)

    def forward(self, b):
        logits, value, _, extra = self.net.forward_all(b, private_value=self.value_mode == "v", **({"skip_aux": True} if self.skip_v5 else {}))
        with torch.autocast(self.device.type, enabled=False):
            if self.value_mode in ("v_pub_hl", "v_pub_blend", "v_pub_lcb"):
                prob = extra["v_pub_hl_logits"].float().softmax(-1)
                centers = self.net.hl_centers.float()
                mean = prob @ centers
                if self.value_mode == "v_pub_blend":
                    value = (mean + value.float()) * 0.5
                elif self.value_mode == "v_pub_lcb":
                    var = (prob * (centers - mean[:, None]).square()).sum(-1)
                    value = mean - self.lcb_beta * var.sqrt()
                else:
                    value = mean
        aux = extra.get("aux")
        fh = extra.get("fh")
        out = (logits.float(), value.float(),
               aux.float() if aux is not None else value.new_zeros((len(value), 2)),
               fh.float() if fh is not None else value.new_zeros((len(b["cand_step"]), 5)),
               extra.get("v_pub", value).float())
        return out + (extra["surv"].float(),) if self.surv else out

    def trim(self, out, b):
        n = len(b["mode"])
        head = out[0][:n, :b["width"]], out[1][:n], out[2][:n], out[3][:len(b["cand_step"])], out[4][:n]
        return head + (out[5][:n],) if len(out) > 5 else head


def _pad(array, width):
    if array.shape[1] == width:
        return array
    return np.pad(array, ((0, 0), (0, width - array.shape[1])))


class _HostPool:
    """출력 수신용 호스트 버퍼 풀. 고정 메모리 할당(cudaHostAlloc)은 비싸므로 collect가 돌려준 버퍼를 다음 submit이 다시 쓰고, 모자랄 때만 키운다.
    버퍼는 collect가 내용을 복사한 뒤에만 돌아오므로 진행 중인 작업끼리는 겹치지 않고, 버퍼 수는 동시 진행 작업 수를 넘지 않는다."""
    def __init__(self, pin):
        self.pin = pin
        self.free = []

    def take(self, numel):
        buf = self.free.pop() if self.free else None
        if buf is None or buf.numel() < numel:
            size = max(_HOST_MIN_NUMEL, 1 << (numel - 1).bit_length())
            buf = torch.empty(size, dtype=torch.float32, pin_memory=self.pin)
        return buf


class _Job:
    __slots__ = ("event", "offsets", "steps", "slots", "pool", "buf", "shapes", "result")

    def __init__(self, event, offsets, steps, slots, pool, buf, shapes):
        self.event, self.offsets, self.steps, self.slots = event, offsets, steps, slots
        self.pool, self.buf, self.shapes = pool, buf, shapes
        self.result = None


class BatchPolicy:
    """submit/ready/collect는 기존 서버의 비동기 배치 인터페이스다."""
    def __init__(self, policy, *, buckets=BUCKETS, value_mode="contract", lcb_beta=0.25):
        self.policy = policy
        self.runner = BucketNet(policy, buckets, value_mode=value_mode, lcb_beta=lcb_beta, surv=False)
        self.graphs = self.runner.stages
        self.host = _HostPool(self.runner.device.type == "cuda")
        self.batches = self.next_check = 0

    @property
    def capture_s(self):
        return self.runner.capture_s

    def warmup(self):
        rng = np.random.default_rng(0)
        frames = []
        for _ in range(32):
            header = np.zeros(p.HEADER_INTS, np.int32)
            header[:4] = (self.policy.contract.obs_format, int(p.DecisionKind.COMBAT), 1, 1)
            token = np.array([[p.TokenKind.GLOBAL, 0, 0, -1, 0]], np.int32)
            features = rng.normal(size=(1, p.TOK_FEATS)).astype(np.float32)
            frame = (header, token, features, None, np.array([[0, -1, -1, 0, 0]], np.int32), np.zeros((1, p.CAND_FEATS), np.float32))
            if self.policy.contract.tactical_calc:      # 영 블록(valid=0): 기동 표본은 블록 값을 요구하지 않는다
                frame += (np.zeros(p.TAC_GLOB, np.float32), np.zeros((1, p.tac_cand_width(self.policy.contract.tactical_calc)), np.float32))
            frames.append(frame)
        self.collect(self.submit(frames))
        if self.runner.bf16 and self.next_check <= self.batches:
            raise PrecisionError("기동 표본에 격자 검사용 유한·비영 공개 가치가 부족합니다")

    def submit(self, frames):
        # 프레임 튜플: 6개(ADINFER1) 또는 8개(ADINFER2: 끝에 전역 블록 f32[24], 후보 블록 f32[C, 16 또는 19]). 섞이면 오류
        if len({len(fr) for fr in frames}) != 1 or len(frames[0]) not in (6, 8):
            raise ValueError("프레임 튜플은 모두 6개(ADINFER1) 또는 모두 8개(ADINFER2) 요소여야 합니다")
        obs, width = [], p.tac_cand_width(self.policy.contract.tactical_calc or p.TAC_VER)
        for fr in frames:
            h, t, f, priv, c, a = fr[:6]
            tac = {} if len(fr) == 6 else dict(tac_glob=np.asarray(fr[6], np.float32), tac_cand=np.asarray(fr[7], np.float32).reshape(-1, width))
            obs.append(p.Obs(h, t, _pad(f, p.TOK_FEATS), priv if priv is not None else np.zeros((len(t), 2), np.float32),
                             c, _pad(a, p.CAND_FEATS), **tac))
        self.policy._check_frames(obs, [EpisodeKind.RUN] * len(obs))
        ragged = Ragged.from_obs(obs, np.full(len(obs), int(EpisodeKind.RUN)))
        batch = collate_ragged(ragged, **self.policy.contract.collate_kwargs())
        device = self.runner.device
        with self.policy._ctx(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.runner.bf16):
            logits, value, aux, fh, public = self.runner(batch.to("cpu"))
            if self.batches >= self.next_check:
                # 표본이 모자라면 검사는 아무것도 하지 않는데, 안의 불리언 색인은 장치를 동기화한다. 그런 배치에서는 부르지 않는다
                checked = public.numel() >= _GRID_MIN_N and assert_not_bf16_grid(public, "공개 가치", _GRID_MIN_N)
                if self.policy.net.cfg.combat_aux and aux.numel() >= _GRID_MIN_N:
                    assert_not_bf16_grid(aux, "aux", _GRID_MIN_N)
                self.next_check = self.batches + (1000 if checked else 1)
            self.batches += 1
            if aux.shape[1] != 2 or fh.shape[1] != 5:
                raise ValueError("ADINFER1은 aux 2열과 fh 5열을 요구합니다")
            outputs = (logits, value, aux, fh)          # 모두 float32(BucketNet.forward)
            buf = self.host.take(sum(o.numel() for o in outputs))
            pos = 0
            for output in outputs:
                buf[pos:pos + output.numel()].view(output.shape).copy_(output, non_blocking=True)
                pos += output.numel()
            event = torch.cuda.current_stream(device).record_event() if device.type == "cuda" else None
        return _Job(event, ragged.cand_off, batch.cand_step, batch.cand_slot, self.host, buf, [o.shape for o in outputs])

    @staticmethod
    def ready(job):
        return job.result is not None or job.event is None or job.event.query()

    @staticmethod
    def collect(job):
        if job.result is not None:
            return job.result
        if job.event is not None:
            job.event.synchronize()
        sizes = [prod(shape) for shape in job.shapes]
        # 반환 배열은 풀 버퍼와 분리된 사본이다: 버퍼를 돌려준 뒤의 submit이 덮어써도 바뀌지 않는다
        flat = job.buf[:sum(sizes)].numpy().copy()
        job.pool.free.append(job.buf)
        job.buf = None
        logits, value, aux, fh = (part.reshape(shape) for part, shape in zip(np.split(flat, np.cumsum(sizes[:-1])), job.shapes))
        offsets = job.offsets
        if len(fh) != offsets[-1]:
            dense = np.zeros((offsets[-1], 5), np.float32)
            dense[offsets[job.steps] + job.slots] = fh
            fh = dense
        job.result = [(logits[i, :e-s], float(value[i]), aux[i], fh[s:e])
                      for i, (s, e) in enumerate(zip(offsets, offsets[1:]))]
        return job.result


def _transport_path():
    if configured := os.getenv("STS2_ADINFER_SERVER"):
        return Path(configured)
    checkout = Path(__file__).resolve().parents[2]
    relative = Path("spire-mentor/sts2-rs/crates/sts2-alphadefect/gpu/infer_server.py")
    path = checkout.parent / relative
    if not path.is_file() and (checkout / ".git").is_file():
        # 독립 worktree도 원 체크아웃 옆의 Rust 배포본을 사용한다.
        base = subprocess.check_output(["git", "-C", str(checkout), "worktree", "list", "--porcelain", "-z"])
        main_checkout = Path(os.fsdecode(base.split(b"\0", 1)[0].removeprefix(b"worktree ")))
        path = main_checkout.parent / relative
    if not path.is_file():
        raise FileNotFoundError(f"{path}: Rust 배포본의 infer_server.py를 STS2_ADINFER_SERVER로 지정하세요")
    return path


def serve(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--weights", default="auto")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=[p.value for p in Precision], default="fp32_strict")
    parser.add_argument("--value-mode", choices=VALUE_MODES, default="contract")
    parser.add_argument("--lcb-beta", type=float, default=0.25)
    parser.add_argument("--tc-zero", default="", help="전술 블록 입력 절제(쉼표 구분 블록 이름, tactical_calc.BLOCKS). 평가 전용")
    parser.add_argument("--max-batch", type=int, default=128)
    parser.add_argument("--deadline-ms", type=float, default=2)
    parser.add_argument("--inflight", type=int, default=2)
    parser.add_argument("--log-every", type=float, default=30)
    args = parser.parse_args(argv)
    if min(args.max_batch, args.inflight) < 1 or args.deadline_ms < 0:
        parser.error("배치·동시 요청 수는 양수이고 대기 시간은 음수가 아니어야 합니다")
    if os.path.lexists(args.socket):
        raise FileExistsError(args.socket)
    spec = importlib.util.spec_from_file_location("sts2_adinfer_transport", _transport_path())
    wire = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wire)
    if torch.device(args.device).type == "cuda":
        torch.cuda.set_device(torch.device(args.device).index or 0)
    policy = PolicyRunner.from_checkpoint(args.ckpt, weights=args.weights, device=args.device, precision=args.precision)
    if args.tc_zero:
        policy.contract = policy.contract.with_override(reason="tc 입력 절제(--tc-zero)", tc_zero=tuple(x for x in args.tc_zero.split(",") if x))
    server = BatchPolicy(policy, value_mode=args.value_mode, lcb_beta=args.lcb_beta)
    server.warmup()
    args.dtype = args.precision
    args.tactical_calc = policy.contract.tactical_calc
    wire.serve(args, server)


if __name__ == "__main__":
    serve()
