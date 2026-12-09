"""수집·평가용 정적 추론. 배치 메타데이터는 CPU에서 패딩하고 dtype별로 한 번씩 전송한다."""
from collections import defaultdict
from math import prod
from time import perf_counter

import torch

from .features import N_POOLS

# (실제 프레임, 핵심 토큰 폭, 메모리 폭, 전체 토큰 수, 후보 폭)
BUCKETS = tuple((b, k, m, b * s, c) for b in (1, 4, 8, 16, 32, 64, 128)
                for k, m, s, c in ((16, 32, 64, 16), (48, 96, 160, 32), (128, 192, 320, 64)))
FRAME = set("pool_cnt has_cand draw_wsum decision mode macro".split())
CAND = set("cand_ints cand_feats cand_step cand_slot cand_a cand_b cand_mult ca_dense_flat cand_dc cand_tc".split())
# glob_tc(Rust 전술 계산기)도 glob_dc 와 같다: 기본(기록 수 S) 버퍼, 패딩 행 0, 권능 색인은 그래프 안에서 round → clamp → long(데이터 의존 분기 없음)
# glob_dc(도메인 계산기)는 glob_tok 과 같은 행 수여야 해서(전역 기록에 index_add) FRAME 이 아니라 기본(기록 수 S) 버퍼에 둔다:
# glob_tok 의 패딩 행은 S(더미 기록)를 가리키고 glob_dc 의 패딩 행은 0 이다


class StaticBatch:
    def __init__(self, batch, bucket, device):
        B, K, W, S, M = bucket
        self.bucket = bucket
        self.fields = defaultdict(list)
        self.device = device
        self.inputs = dict(width=M, ca_dense_W=M, mem_W=W, attend=batch["attend"],
                           dense_width_ref=torch.empty(M, 0, device=device), identity_group_idx=True)
        # 마지막 프레임과 토큰은 패딩 행의 index_add/index_copy 목적지다.
        fill = dict(pw_dst=S, mv_dst=S, enc_dst=S, gain_tok=S, glob_tok=S, pool_dst=B*N_POOLS,
                    cand_step=B, ca_dense_flat=B*M, mem_flat=B*W, draw_wsum=1, cand_mult=1,
                    priv_enc_step=B, roll_step=B, cand_a=-1, cand_b=-1)
        for key, val in batch.items():
            if key == "cand_mult" and val is None:
                val = batch["cand_feats"][:, 0]
            if not isinstance(val, torch.Tensor) or key == "identity_group_idx":
                continue
            if key in ("core_idx", "core_mask"):
                shape = (B+1, K)
            else:
                if key in FRAME:
                    n = B + 1
                elif key in CAND:
                    n = B * M
                else:
                    n = S + int(key in ("tok_ints", "tok_feats"))
                shape = (n, *val.shape[1:])
            self.fields[val.dtype].append((key, shape, fill.get(key, 0)))
        self.storage = {}
        # 고정 메모리 할당(cudaHostAlloc)은 비싸므로 dtype별 호스트 버퍼를 한 번만 만든다.
        self.host = {}
        self.copy_done = None
        for dtype, fields in self.fields.items():
            buf = torch.empty(sum(prod(shape) for _, shape, _ in fields), device=device, dtype=dtype)
            self.storage[dtype] = buf
            self.host[dtype] = torch.empty_like(buf, device="cpu", pin_memory=True) if buf.is_cuda else buf
            if buf.is_cuda and self.copy_done is None:
                self.copy_done = torch.cuda.Event()
            self.inputs.update(self.views(buf, fields))
        self.graph = None

    @staticmethod
    def views(buf, fields):
        pos = 0
        for key, shape, _ in fields:
            size = prod(shape)
            yield key, buf[pos:pos+size].view(shape)
            pos += size

    def copy(self, batch):
        _, _, W, S, M = self.bucket
        n = len(batch["tok_ints"])
        if self.copy_done is not None:  # 이전 비동기 전송이 호스트 버퍼를 다 읽은 뒤에 덮어쓴다.
            self.copy_done.synchronize()
        for dtype, fields in self.fields.items():
            buf = self.storage[dtype]
            host = self.host[dtype]
            for (key, dst), (_, _, fill) in zip(self.views(host, fields), fields):
                dst.fill_(fill)
                src = batch[key]
                if src is None:  # 중복 제거가 없는 cand_mult
                    continue
                if key in ("cand_a", "cand_b"):
                    src = torch.where(src >= n, src + S + 1 - n, src)
                elif key == "mem_flat":
                    src = (src // batch["mem_W"]) * W + src % batch["mem_W"]
                elif key == "ca_dense_flat":
                    src = batch["cand_step"] * M + src % batch["ca_dense_W"]
                dst[tuple(slice(dim) for dim in src.shape)].copy_(src)
            if buf.is_cuda:
                buf.copy_(host, non_blocking=True)
        if self.copy_done is not None:
            self.copy_done.record(torch.cuda.current_stream(self.device))


class CUDAGraphActorRunner:
    """단일 추론 스트림에서 사용한다. 같은 버킷은 가중치 버전이 바뀌어도 그래프 하나를 사용한다."""
    def __init__(self, net, buckets=BUCKETS):
        self.net = net
        self.device = next(net.parameters()).device
        self.buckets = buckets
        self.stages = {}
        self.fallbacks = 0
        self.capture_s = 0.0
        self.folded = {}
        self.pool = torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None

    def forward(self, b):
        return self.net.forward_actor(b)

    def trim(self, out, b):
        n = len(b["mode"])
        return out[0][:n, :b["width"]], out[1][:n], out[2][:n]

    @torch.no_grad()
    def __call__(self, b):
        B, K = b["core_idx"].shape
        dims = (B, K, b["mem_W"] or 0, len(b["tok_ints"]), b["width"])
        bucket = next((row for row in self.buckets if all(x <= y for x, y in zip(dims, row))), None)
        weight = self.net.content_proj.weight
        amp = torch.is_autocast_enabled(self.device.type)
        cached = self.folded.get(amp)
        if cached is None or cached[0] != weight._version:
            folded = self.net._content()
            if cached is not None:
                cached[1].copy_(folded)
                folded = cached[1]
            self.folded[amp] = (weight._version, folded)
        if bucket is None or not self.net.cfg.unified_cand or self.net.fast:
            self.fallbacks += 1
            eager = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in b.items()}
            eager["groups"] = [(i.to(self.device), k) for i, k in b["groups"]]
            return self.forward(eager)
        if b["mode"].is_cuda:
            raise ValueError("그래프 입력은 CPU에서 조립한 배치여야 합니다")
        key = (bucket, amp, b["tok_feats"].shape[1], b["cand_feats"].shape[1])
        stage = self.stages.get(key)
        if stage is None:
            stage = StaticBatch(b, bucket, self.device)
            stage.inputs["actor_content"] = self.folded[amp][1]
            self.stages[key] = stage
        stage.copy(b)
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                if stage.graph is None:
                    started = perf_counter()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    # autocast가 캡처 밖에서 만든 가중치 사본을 재사용하지 않도록 한다.
                    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16, cache_enabled=False):
                        with torch.cuda.stream(stream):
                            self.forward(stage.inputs)
                        torch.cuda.current_stream().wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                            stage.outputs = self.forward(stage.inputs)
                        stage.graph = graph
                        self.capture_s += perf_counter() - started
                stage.graph.replay()
            return tuple(x.clone() for x in self.trim(stage.outputs, b))
        return self.trim(self.forward(stage.inputs), b)
