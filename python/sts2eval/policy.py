"""단일 로더와 단일 추론 진입점(설계서 §4.3).

`load_policy`: 체크포인트 파일 → (망, 계약, 출처). 가중치 변형은 명시하고 파일에 없으면 예외다(I-6, S7 차단).
  `ModelConfig` 복원 → `load_state(net, state, content_names)` → 어휘가 늘었으면 `zero_new_vocab` → `infer_ready()` → `eval()`을
  항상 같은 순서로 하고(I-7, S8 차단) 파일 SHA256과 선택한 텐서 묶음의 다이제스트를 남긴다.

  | 파일 종류 | 판별 | 허용 `weights` | 쓰는 텐서 |
  | 추론용(`v<ver>_ema.pt`, 증류 산출물) | `opt`·`ema_state` 키 없음 | `auto`, `state` | `state` |
  | 전체 체크포인트(`latest.pt`) | `opt` 키 있음 | `ema`, `sf_x`, `state` 중 명시 | `ema`는 `state` 위에 덮어씀(train.ema_state 규칙) |
  | 액터 가중치 파일 | `ema_state` 키 있음 | `ema_state`, `state` 중 명시 | 지정한 키 |
  | 경량 추론 형식 | `format == "infer_only_v1"` | 미지원(로더가 저장소에 없다) | 예외 |

`PolicyRunner.forward(frames, kinds)`: `Ragged.from_obs(frames, kinds)` → `collate_ragged(r, **contract.collate_kwargs())` → 전방
  → float32 numpy. 호출자는 `Ragged`·`Batch`·모드 배열을 만지지 않는다(I-1, I-2; S1·S2·S3 차단).
  정밀도는 `fp32_strict`(autocast·TF32 끔)와 `bf16_trunk`(트렁크만 bf16, 스칼라 헤드는 `g.float()`에서 fp32로 재계산) 두 가지뿐이고,
  스칼라 출력에는 `bf16` 격자 가드가 걸린다(I-8, S9 차단).
"""
from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from sts2env.protocol import TAC_GLOB, DecisionKind, Obs, TokenKind, tac_cand_width
from sts2rl.features import Ragged, collate_ragged

from .contract import ContractError, EvalContract, EpisodeKind


class LoadError(RuntimeError):
    """요청한 가중치 변형이 없거나, 파일 종류와 맞지 않거나, 지원하지 않는 형식."""


class PrecisionError(RuntimeError):
    """정밀도 규약 위반(bf16 격자 위의 스칼라 출력, 허용되지 않는 정밀도·출력 조합)."""


class FrameError(ValueError):
    """계약과 맞지 않는 프레임(관측 형식 불일치, 경로 요약 없는 지도 결정)."""


class Precision(str, Enum):
    FP32_STRICT = "fp32_strict"     # autocast 끔, TF32 끔
    BF16_TRUNK = "bf16_trunk"       # 트렁크만 bf16, 스칼라 헤드는 fp32 재계산


# ---------------------------------------------------------------- 로더

_WEIGHTS = {"full": ("ema", "sf_x", "state"), "actor": ("ema_state", "state"), "infer": ("auto", "state")}


@dataclass(frozen=True)
class LoadedPolicy:
    net: torch.nn.Module
    contract: EvalContract
    provenance: dict


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_digest(state: dict) -> str:
    """텐서 묶음의 다이제스트(이름·자료형·형상·바이트, 이름순 blake2b 16바이트)."""
    h = hashlib.blake2b(digest_size=16)
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def file_kind(blob: dict) -> str:
    if blob.get("format") == "infer_only_v1":
        return "infer_only_v1"
    if "opt" in blob:
        return "full"
    if "ema_state" in blob:
        return "actor"
    return "infer"


def select_weights(blob: dict, weights: str) -> tuple[str, dict]:
    """(파일 종류, 쓸 state_dict). 요청한 변형이 없으면 예외 — 다른 변형으로 넘어가지 않는다."""
    kind = file_kind(blob)
    if kind == "infer_only_v1":
        raise LoadError("infer_only_v1 경량 형식은 지원하지 않는다: 로더(export_infer_v3.load_compact)가 저장소에 없다(포드 전용, W0-1 회수 대상)")
    allowed = _WEIGHTS[kind]
    if weights not in allowed:
        hint = "전체 체크포인트는 raw·sf_x·EMA가 갈리므로(G0-A) 변형을 명시해야 한다" if weights == "auto" else ""
        raise LoadError(f"{kind} 파일에서 weights={weights!r}는 허용되지 않는다(허용: {allowed}). {hint}".strip())
    key = "state" if weights == "auto" else weights
    if not isinstance(blob.get(key), dict) or not blob[key]:
        raise LoadError(f"체크포인트에 가중치 변형 {key!r}가 없다(있는 키: {sorted(blob)})")
    if key != "ema":
        return kind, blob[key]
    base, ema = blob["state"], blob["ema"]
    extra = sorted(set(ema) - set(base))
    if extra:
        raise LoadError(f"ema에 state에 없는 텐서가 있다: {extra[:5]}")
    # train.py의 ema_state(): 滑动平均에 없는 텐서(hl_beta 등)는 state의 것, 있는 것은 state의 자료형으로
    return kind, {k: (ema[k].to(v.dtype) if k in ema else v) for k, v in base.items()}


def load_policy(path, *, weights: str = "auto", device: str = "cpu") -> LoadedPolicy:
    """체크포인트 → LoadedPolicy(net, contract, provenance). net에는 `action_dedup`(계약의 조립 모드)이 붙는다(W1-7 가드)."""
    from sts2rl.catalog import Catalog
    from sts2rl.content import with_catalog
    from sts2rl.model import ModelConfig, PolicyValueNet, load_state, zero_new_vocab
    path = Path(path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    kind, state = select_weights(blob, weights)
    contract = EvalContract.from_checkpoint(blob)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
    cat_ver = blob.get("catalog_version") or blob.get("config", {}).get("game_version")
    if cat_ver:
        with_catalog(net, cat_ver)
    load_state(net, state, blob.get("content_names"))
    old_n, vocab_n = contract.vocab_n, (Catalog(cat_ver) if cat_ver else Catalog()).vocab_size
    n_unk = 0
    if old_n < vocab_n:
        with torch.no_grad():
            n_unk = zero_new_vocab(net, old_n, vocab_n)
    net.infer_ready()
    net.eval()
    net.action_dedup = contract.dedup
    prov = {"path": str(path), "sha256": _file_sha256(path), "file_kind": kind, "weights": "state" if weights == "auto" else weights,
            "tensor_digest": tensor_digest(state), "version": blob.get("version"), "vocab_n_ckpt": old_n, "vocab_n_catalog": vocab_n,
            "vocab_unk_rows": n_unk, "catalog_version": cat_ver, "content_cols": len(net.content_names),
            "torch": torch.__version__, "contract": contract.fingerprint()}
    return LoadedPolicy(net.to(device), contract, prov)


# ---------------------------------------------------------------- 격자 가드

def assert_not_bf16_grid(x: torch.Tensor, what: str, min_n: int = 32) -> bool:
    """fp32 값이 bf16으로 정확히 표현될 확률은 2^-16 수준이다. 표본 절반 이상이 bf16 왕복에도 그대로면 bf16에서 계산된 값이다.
    검사를 실제로 했으면 True(표본이 min_n보다 적으면 False)."""
    v = x.detach().float().flatten()
    v = v[(v != 0) & torch.isfinite(v)]
    if v.numel() < min_n:
        return False
    if (v.bfloat16().float() == v).float().mean().item() > 0.5:
        raise PrecisionError(f"{what}: bf16 격자 위의 값이다. 스칼라 헤드를 fp32로 계산해야 한다")
    return True


# ---------------------------------------------------------------- 러너

@dataclass(frozen=True)
class PolicyOut:
    logits: np.ndarray              # float32 [N, W]. 무효·중복 후보는 -inf
    value: np.ndarray               # float32 [N]. 계약의 value_head
    extras: dict = field(default_factory=dict)      # 요청한 것만: "v", "v_pub", "v_pub_hl", "surv", "aux", "probs", "g", "aux_v5", "cand_room", "hp_dist"(로짓 [N, 칸 수])


class Greedy:
    """현행 `logits.argmax`."""


class Merged:
    """`greedy.merged_argmax`(등가 동작 합산)."""


@dataclass(frozen=True)
class Sample:
    temp: float
    rng: np.random.Generator


GREEDY, MERGED = Greedy(), Merged()

WANTS = ("v", "v_pub", "v_pub_hl", "surv", "aux", "probs", "g", "aux_v5", "cand_room", "hp_dist")
_SCALARS = ("v", "v_pub", "v_pub_hl", "surv", "aux")
_HEAD_OF = {name: name for name in (*_SCALARS, "aux_v5", "cand_room", "hp_dist")}
GRID_EVERY = 1000       # 첫 검사 뒤 이 배치마다 한 번 격자 검사


class PolicyRunner:
    """하나의 망과 계약에 묶인 추론 진입점(impl="ref"). 망은 감쌀 뿐 고치지 않는다(§6.5)."""

    def __init__(self, net, contract: EvalContract, *, device: str = "cpu", precision=Precision.FP32_STRICT,
                 provenance: dict | None = None, impl: str = "ref", graph: str = "eager"):
        if not isinstance(contract, EvalContract):
            raise TypeError("contract는 EvalContract여야 한다")
        precision = Precision(precision)
        if impl != "ref" or graph != "eager":
            raise NotImplementedError("Wave 1은 impl='ref', graph='eager'만 제공한다(버킷·CUDA Graph 구현은 Wave 2)")
        cfg = net.cfg
        if bool(cfg.macro_attend) != contract.attend or bool(cfg.xmem_attn) != contract.xmem:
            raise ContractError(f"계약의 attend={contract.attend}·xmem={contract.xmem}가 망 구조"
                                f"(macro_attend={cfg.macro_attend}, xmem_attn={cfg.xmem_attn})와 다르다")
        if int(getattr(cfg, "tactical_calc", 0)) != contract.tactical_calc:
            raise ContractError(f"계약의 tactical_calc={contract.tactical_calc}가 망 구조(tactical_calc={getattr(cfg, 'tactical_calc', 0)})와 다르다")
        if bool(getattr(cfg, "domain_calc", False)) != contract.domain_calc:
            raise ContractError(f"계약의 domain_calc={contract.domain_calc}가 망 구조(domain_calc={cfg.domain_calc})와 다르다")
        if precision == Precision.BF16_TRUNK and contract.value_head != "v_pub":
            raise PrecisionError("bf16_trunk는 public_value_head 체크포인트에서만 허용한다(비공개 가치 헤드는 밖에서 fp32로 재계산할 수 없다)")
        self.net, self.contract, self.precision = net.eval(), contract, precision
        self.device = str(device)
        self.dev_type = "cuda" if self.device.startswith("cuda") else "cpu"
        self.provenance = {**(provenance or {}), "precision": precision.value, "impl": impl, "graph": graph, "device": self.device,
                           "contract": contract.fingerprint()}
        self.n_batches = 0
        self._grid_next = 0         # 다음 격자 검사를 할 배치 번호(표본이 모자라면 다음 배치로 미룬다)

    @classmethod
    def from_checkpoint(cls, path, *, weights: str = "auto", device: str = "cpu", precision=Precision.FP32_STRICT,
                        impl: str = "ref", graph: str = "eager") -> "PolicyRunner":
        lp = load_policy(path, weights=weights, device=device)
        return cls(lp.net, lp.contract, device=device, precision=precision, provenance=lp.provenance, impl=impl, graph=graph)

    @contextlib.contextmanager
    def _ctx(self):
        """정밀도 프로파일의 전역 설정(TF32)을 전방 동안만 바꾸고 되돌린다."""
        mm, cd = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        bf16 = self.precision == Precision.BF16_TRUNK
        try:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = bf16
            with torch.inference_mode():
                yield
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = mm, cd

    def _check_frames(self, frames: Sequence[Obs], kinds: Sequence[EpisodeKind]) -> None:
        c = self.contract
        for o, k in zip(frames, kinds):
            if int(o.header[0]) != c.obs_format:
                raise FrameError(f"프레임 관측 형식 {int(o.header[0])} ≠ 계약 obs_format {c.obs_format}")
            if (c.route_summary and k == EpisodeKind.RUN and int(o.header[1]) == DecisionKind.MAP
                    and not (o.tok_ints[:, 0] == TokenKind.ROUTE_SUMMARY).any()):
                raise FrameError("지도 결정 프레임에 경로 요약(ROUTE_SUMMARY) 토큰이 없다: reset에 route_summary가 빠졌다(S4)")
            if c.tactical_calc:     # 전술 확장 블록: 유무·폭·행 수를 본다(tac_ver 는 수집·소켓 계층이 이미 대조했다). 없으면 reset 에 tactical_calc 가 빠진 것이다
                if o.tac_glob is None or o.tac_cand is None:
                    raise FrameError("tactical_calc 계약인데 프레임에 전술 확장 블록(tac_glob·tac_cand)이 없다: reset 의 tactical_calc 또는 백엔드를 확인한다")
                if o.tac_glob.shape != (TAC_GLOB,) or o.tac_cand.shape != (len(o.cand_ints), tac_cand_width(c.tactical_calc)):
                    raise FrameError(f"전술 확장 블록 폭·행 수가 다르다: tac_glob {o.tac_glob.shape}, tac_cand {o.tac_cand.shape}(후보 {len(o.cand_ints)}개, 기대 폭 ({TAC_GLOB}, {tac_cand_width(c.tactical_calc)}))")

    def forward(self, frames: Sequence[Obs], kinds: Sequence[EpisodeKind], want: tuple = ()) -> PolicyOut:
        frames, kinds, want = list(frames), list(kinds), tuple(want)
        if len(frames) != len(kinds) or not frames:
            raise ValueError(f"frames({len(frames)})와 kinds({len(kinds)})의 길이가 같고 0보다 커야 한다")
        if not all(isinstance(k, EpisodeKind) for k in kinds):
            raise TypeError("kinds는 EpisodeKind여야 한다(EnvPool.poll이 프레임에 붙여 준 값). 정수 리터럴은 받지 않는다")
        bad = [w for w in want if w not in WANTS]
        if bad:
            raise ValueError(f"알 수 없는 출력 {bad}(가능: {WANTS})")
        missing = [w for w in want if w in _HEAD_OF and _HEAD_OF[w] not in self.contract.heads]
        if missing:
            raise ContractError(f"이 체크포인트에 없는 헤드를 요청했다: {missing}(있는 헤드: {sorted(self.contract.heads)})")
        bf16 = self.precision == Precision.BF16_TRUNK
        if bf16 and any(w in ("v", "aux") for w in want):
            raise PrecisionError("bf16_trunk에서는 비공개 가치 입력을 쓰는 'v'·'aux'를 fp32로 재계산할 수 없다: fp32_strict를 쓴다")
        self._check_frames(frames, kinds)
        r = Ragged.from_obs(frames, np.fromiter((int(k) for k in kinds), np.int64, len(kinds)))
        b = collate_ragged(r, **self.contract.collate_kwargs())
        net = self.net
        with self._ctx():
            bd = b.to(self.device)
            with torch.autocast(self.dev_type, dtype=torch.bfloat16, enabled=bf16):
                need_risk = "aux_v5" in want or "cand_room" in want
                logits, v_priv, _, extra = net.forward_all(bd, private_value=True, skip_aux=not need_risk)
            out = {}
            if bf16:        # 스칼라 헤드는 autocast 밖에서 g.float()로 다시 계산한다
                with torch.autocast(self.dev_type, enabled=False):
                    g = extra["g"].float()
                    out["v_pub"] = net.value_pub(g).squeeze(-1)
                    if "v_pub_hl" in want:
                        out["v_pub_hl"] = net.value_pub_hl(g).float().softmax(-1) @ net.hl_centers.float()
                    if "surv" in want:
                        out["surv"] = net.surv_logits(g, bd["macro"])
            else:
                out = {k: extra[k] for k in ("v_pub", "v_pub_hl", "surv", "aux") if k in extra}
                out["v"] = v_priv
            if need_risk:
                out.update({k: extra[k] for k in ("aux_v5", "cand_room") if k in want})
            if "hp_dist" in want:       # 분포 로짓은 정밀도와 관계없이 공개 표현 g에서 fp32로 계산한다
                with torch.autocast(self.dev_type, enabled=False):
                    out["hp_dist"] = net.hp_dist_head(extra["g"].float())
            value = out["v_pub"] if self.contract.value_head == "v_pub" else out["v"]
            self._grid_guard(value, {w: out[w] for w in want if w in _SCALARS})
            lg = logits.float()
            res = {}
            for w in want:
                if w == "probs":
                    res[w] = torch.softmax(lg, -1).cpu().numpy()
                elif w == "g":
                    res[w] = extra["g"].float().cpu().numpy()
                else:
                    res[w] = out[w].float().cpu().numpy()
            po = PolicyOut(lg.cpu().numpy(), value.float().cpu().numpy(), res)
        self.n_batches += 1
        return po

    def _grid_guard(self, value: torch.Tensor, scalars: dict) -> None:
        if self.n_batches < self._grid_next:
            return
        done = assert_not_bf16_grid(value, f"value({self.contract.value_head})")
        for k, x in scalars.items():
            done = assert_not_bf16_grid(x, k) or done
        self._grid_next = self.n_batches + (GRID_EVERY if done else 1)

    def act(self, frames: Sequence[Obs], kinds: Sequence[EpisodeKind], select=GREEDY, want: tuple = ()) -> tuple[np.ndarray, PolicyOut]:
        """(행동 int64[N], PolicyOut). 개입(강제 탐색·편향)은 러너가 아니라 훅이 맡는다."""
        frames = list(frames)
        po = self.forward(frames, kinds, want)
        if isinstance(select, Greedy):
            acts = po.logits.argmax(-1).astype(np.int64)
        elif isinstance(select, Merged):
            from sts2rl.greedy import merged_argmax
            pm = torch.softmax(torch.from_numpy(po.logits), -1).numpy()
            acts = np.array([merged_argmax(o, pm[k]) for k, o in enumerate(frames)], np.int64)
        elif isinstance(select, Sample):
            if not select.temp > 0:
                raise ValueError("Sample.temp는 0보다 커야 한다")
            pr = torch.softmax(torch.from_numpy(po.logits) / float(select.temp), -1).numpy().astype(np.float64)
            acts = np.array([select.rng.choice(len(p), p=p / p.sum()) for p in pr], np.int64)
        else:
            raise TypeError(f"알 수 없는 select {select!r}(GREEDY, MERGED, Sample)")
        return acts, po
