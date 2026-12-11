"""게임 버전을 넘는 어휘 호환: vocab.txt Append-Only 검사와 vocab_size 확장.

vocab.txt 는 ID = 줄 번호이므로 기존 줄은 절대 바뀌면 안 되고 새 항목은 끝에만 붙는다(sts2-research docs/version_pipeline.md §1).
모델의 어휘 표는 보통 여유를 두고 만들어(ModelConfig.vocab_size = 4096) 새 ID 가 그 안에 들면 모양이 바뀌지 않는다
(새 행 처리는 model_state.zero_new_vocab). 표보다 어휘가 커질 때만 여기의 확장 함수가 쓰인다.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import torch

# 동결한 버전의 어휘: 버전 → (항목 수, 앞 N 줄을 "\n" 로 끝맺어 이은 바이트의 SHA-256). 버전을 동결할 때마다 한 줄 추가하고 기존 줄은 고치지 않는다.
FROZEN_VOCAB = {
    "v0.114.0": (2559, "a6fa3596e6e4e570f3bd00ab596fcc6e5dd595d472a3ec08f9bc24aba8079c8b"),
}

# vocab_size 행을 갖는 state_dict 항목 전부(model.PolicyValueNet). 새 어휘 표를 만들면 여기에 넣는다
# (tests/test_vocab_expand.py 가 모델을 만들어 대조한다). sid_emb 는 shared_id_rows 행이라 해당하지 않고,
# content_table 은 저장하지 않는 버퍼라 망을 만들 때 새 크기로 다시 계산된다.
VOCAB_PARAM_NAMES = tuple(f"{n}.weight" for n in (
    "id_emb", "aux_emb", "cand_id_emb", "boss_emb", "boss2_emb", "hist_n_emb", "hist_e_emb",
    "enc_next", "enc_bag", "enc_seen", "fut_emb", "orc_emb"))

# 파라미터와 같은 모양을 갖는 옵티마이저 상태(Adam/AdamW, 그리고 SF-Adam 의 z)
MOMENT_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "z")

VOCAB_BLOCK = 256       # 자동 확장 때 올림 단위(매 패치마다 모양이 바뀌지 않게 여유를 둔다)


# ---------------------------------------------------------------- Append-Only 검사

class VocabError(ValueError):
    pass


def read_vocab(path: str | Path) -> list[str]:
    """파일의 줄 목록. 마지막 줄바꿈 하나만 떼고, 그 밖의 빈 줄은 남겨 검사에 걸리게 한다."""
    lines = Path(path).read_bytes().decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def vocab_digest(tokens: list[str]) -> str:
    return hashlib.sha256("".join(t + "\n" for t in tokens).encode("utf-8")).hexdigest()


def vocab_defects(tokens: list[str]) -> list[str]:
    """한 어휘 안의 결함: 빈 줄, 앞뒤 공백(CRLF 포함), 중복."""
    out = [f"{i}번: 빈 줄" for i, t in enumerate(tokens) if not t.strip()]
    out += [f"{i}번: 앞뒤 공백이 있는 항목 {t!r}" for i, t in enumerate(tokens) if t.strip() and t != t.strip()]
    out += [f"중복 항목 {t!r} ({n}회)" for t, n in Counter(tokens).items() if n > 1 and t.strip()]
    return out


def append_only_violations(base: list[str], new: list[str]) -> list[str]:
    """new 가 base 뒤에 덧붙이기만 한 것이 아니면 그 이유. 한 줄이 밀리면 뒤가 전부 어긋나므로 첫 위치만 설명한다."""
    out = vocab_defects(new)
    for i, old in enumerate(base):
        if i >= len(new):
            out.append(f"{i}번부터 {len(base) - i}개 삭제됨 (첫 항목 {old!r})")
            break
        if new[i] != old:
            if old in new[i + 1:]:
                kind = "앞에 삽입했거나 순서를 바꿈"
            elif new[i] in base[i + 1:]:
                kind = "삭제했거나 순서를 바꿈"
            else:
                kind = "이름을 바꿈"
            out.append(f"{i}번: {old!r} → {new[i]!r} ({kind})")
            break
    return out


def validate_append_only(base: list[str], new: list[str]) -> list[str]:
    """위반이 있으면 VocabError, 없으면 새로 덧붙은 항목."""
    bad = append_only_violations(base, new)
    if bad:
        raise VocabError("vocab Append-Only 위반:\n" + "\n".join(bad[:20]))
    return new[len(base):]


def validate_frozen(new: list[str], version: str) -> list[str]:
    """동결 해시와 대조(옛 파일 없이). 위반이면 VocabError, 없으면 그 버전 이후에 덧붙은 항목."""
    n, digest = FROZEN_VOCAB[version]
    bad = vocab_defects(new)
    if len(new) < n:
        bad.append(f"항목이 {len(new)}개로 {version} 의 {n}개보다 적다")
    elif vocab_digest(new[:n]) != digest:
        bad.append(f"앞 {n}줄이 {version} 동결본과 다르다(git diff game-{version} -- engine/catalog/vocab.txt 로 확인)")
    if bad:
        raise VocabError("vocab Append-Only 위반:\n" + "\n".join(bad[:20]))
    return new[n:]


# ---------------------------------------------------------------- vocab_size 확장

def vocab_target_size(current: int, needed: int, block: int = VOCAB_BLOCK) -> int:
    """어휘가 needed 개일 때 쓸 표 크기. 지금 크기로 충분하면 그대로, 아니면 block 단위 올림."""
    return current if needed <= current else (needed + block - 1) // block * block


def _check_sizes(old_vocab: int, new_vocab: int) -> None:
    if new_vocab < old_vocab:
        raise ValueError(f"vocab_size 는 줄일 수 없습니다: {old_vocab} → {new_vocab}")


def _grow_rows(t: torch.Tensor, new_rows: int) -> torch.Tensor:
    """앞 행을 그대로 복사하고 뒤에 0 행을 덧붙인 새 텐서."""
    out = t.new_zeros((new_rows, *t.shape[1:]))
    out[: t.shape[0]] = t
    return out


def expand_vocab_state_dict(state_dict: dict, old_vocab: int, new_vocab: int, *, opt_state_dict: dict | None = None,
                            opt_param_names: list[str] | None = None, init_std: float = 0.0, seed: int = 0) -> tuple[dict, dict | None]:
    """어휘 표를 old_vocab 행에서 new_vocab 행으로 늘린 (state_dict, opt_state_dict). 입력은 고치지 않는다.

    [:old_vocab] 은 비트 그대로 복사한다. 새 행은 기본 0(model_state.zero_new_vocab 과 같은 규칙: 새 ID 는 유형·수치
    특징으로만 표현되고 기존 내용의 출력은 그대로)이고, init_std > 0 이면 seed 로 고정한 정규분포다.
    옵티마이저 모멘트는 새 행이 0 이다. 크기가 같으면 받은 객체를 그대로 돌려주고, 줄이면 ValueError.

    opt_param_names: 옵티마이저 상태 번호 순서의 파라미터 이름. 주면 어휘 표의 상태만 늘린다. 없으면 모양으로 고르는데
    (행 수 old_vocab 이고 2차원), 폭이 old_vocab 인 다른 층이 있는 구성이면 이름을 줘야 한다."""
    _check_sizes(old_vocab, new_vocab)
    if old_vocab == new_vocab:
        return state_dict, opt_state_dict
    gen = torch.Generator().manual_seed(seed)
    out = state_dict.copy()
    for name in VOCAB_PARAM_NAMES:
        w = state_dict.get(name)
        if w is None:
            continue
        if w.shape[0] != old_vocab:
            raise ValueError(f"{name} 의 행 수 {w.shape[0]} 이 old_vocab {old_vocab} 과 다릅니다")
        out[name] = _grow_rows(w, new_vocab)
        if init_std > 0:
            noise = torch.randn((new_vocab - old_vocab, *w.shape[1:]), generator=gen) * init_std
            out[name][old_vocab:] = noise.to(out[name])
    if opt_state_dict is None:
        return out, None
    widths = {tuple(state_dict[n].shape[1:]) for n in VOCAB_PARAM_NAMES if n in state_dict}
    states = {}
    for i, st in opt_state_dict["state"].items():
        if opt_param_names is not None and opt_param_names[i] not in VOCAB_PARAM_NAMES:
            states[i] = st
            continue
        states[i] = {k: _grow_rows(v, new_vocab) if k in MOMENT_KEYS and torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == old_vocab
                     and (opt_param_names is not None or not widths or tuple(v.shape[1:]) in widths) else v
                     for k, v in st.items()}
    return out, {**opt_state_dict, "state": states}


def checkpoint_vocab_size(blob: dict, default: int) -> int:
    """체크포인트의 어휘 표 행 수: 저장된 표의 모양, 표가 없으면(공유 ID 표) config.model.vocab_size."""
    state = blob.get("state") or {}
    for name in VOCAB_PARAM_NAMES:
        if name in state:
            return int(state[name].shape[0])
    return int(((blob.get("config") or {}).get("model") or {}).get("vocab_size", default))


def expand_checkpoint(blob: dict, new_vocab: int, default: int = 4096) -> dict:
    """체크포인트의 가중치 사전(state, 滑动平均 ema / ema_state, SF 평균점 sf_x)과 config.model.vocab_size 를 new_vocab 으로 맞춘 사본.
    옵티마이저 상태는 파라미터 객체로 대조할 수 있게 적재한 뒤 pad_optimizer_rows 로 늘린다."""
    old = checkpoint_vocab_size(blob, default)
    _check_sizes(old, new_vocab)
    if old == new_vocab:
        return blob
    out = dict(blob)
    for key in ("state", "ema", "ema_state", "sf_x"):
        if out.get(key):
            out[key] = expand_vocab_state_dict(out[key], old, new_vocab)[0]
    cfg = out.get("config")
    if cfg and "model" in cfg:
        out["config"] = {**cfg, "model": {**cfg["model"], "vocab_size": new_vocab}}
    return out


@torch.no_grad()
def pad_optimizer_rows(opt: torch.optim.Optimizer, net: torch.nn.Module) -> int:
    """작은 표의 상태를 적재한 옵티마이저에서 어휘 표의 모멘트를 파라미터 행 수에 맞춘다. 모멘트 새 행은 0,
    SF-Adam 의 z 는 파라미터의 새 행(갱신 전에는 z = 파라미터). 늘린 텐서 수."""
    params = dict(net.named_parameters())
    n = 0
    for name in VOCAB_PARAM_NAMES:
        p = params.get(name)
        st = opt.state.get(p) if p is not None else None
        if not st:
            continue
        for k in MOMENT_KEYS:
            v = st.get(k)
            if torch.is_tensor(v) and v.dim() == p.dim() and v.shape[0] < p.shape[0] and v.shape[1:] == p.shape[1:]:
                grown = _grow_rows(v, p.shape[0])
                if k == "z":
                    grown[v.shape[0]:] = p[v.shape[0]:]
                st[k] = grown
                n += 1
    return n
