"""게임 버전을 넘는 어휘 호환: vocab.txt Append-Only 검사.

vocab.txt 는 ID = 줄 번호이므로 기존 줄은 절대 바뀌면 안 되고 새 항목은 끝에만 붙는다(sts2-research docs/version_pipeline.md §1).
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

# 동결한 버전의 어휘: 버전 → (항목 수, 앞 N 줄을 "\n" 로 끝맺어 이은 바이트의 SHA-256). 버전을 동결할 때마다 한 줄 추가하고 기존 줄은 고치지 않는다.
FROZEN_VOCAB = {
    "v0.114.0": (2559, "a6fa3596e6e4e570f3bd00ab596fcc6e5dd595d472a3ec08f9bc24aba8079c8b"),
}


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
