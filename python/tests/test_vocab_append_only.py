"""engine/catalog/vocab.txt 는 Append-Only: 동결한 버전의 줄이 하나라도 바뀌면 실패한다(검사기: sts2rl/vocab_compat.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.vocab_compat import (FROZEN_VOCAB, VocabError, append_only_violations, read_vocab, validate_append_only,  # noqa: E402
                                 validate_frozen, vocab_defects, vocab_digest)

VOCAB = ROOT / "engine" / "catalog" / "vocab.txt"
BASE = ["<pad>", "<unk>", "CARD.A", "CARD.B", "RELIC.C"]


@pytest.mark.integration
@pytest.mark.parametrize("version", sorted(FROZEN_VOCAB))
def test_current_vocab_keeps_frozen_prefix(version):
    validate_frozen(read_vocab(VOCAB), version)


@pytest.mark.integration
def test_current_vocab_matches_catalog():
    tokens = read_vocab(VOCAB)
    assert vocab_defects(tokens) == []
    assert tokens[:2] == ["<pad>", "<unk>"]
    assert len(tokens) == Catalog().vocab_size


@pytest.mark.unit
def test_frozen_guard_rejects_edits(monkeypatch):
    monkeypatch.setitem(FROZEN_VOCAB, "v-test", (len(BASE), vocab_digest(BASE)))
    assert validate_frozen(BASE + ["CARD.NEW"], "v-test") == ["CARD.NEW"]
    for bad in (BASE[:-1], BASE[:2] + ["CARD.NEW"] + BASE[2:], BASE[:3] + ["CARD.RENAMED"] + BASE[4:]):
        with pytest.raises(VocabError):
            validate_frozen(bad, "v-test")


@pytest.mark.unit
def test_append_only_accepts_unchanged_and_appends():
    assert validate_append_only(BASE, list(BASE)) == []
    assert validate_append_only(BASE, BASE + ["CARD.NEW", "RELIC.NEW"]) == ["CARD.NEW", "RELIC.NEW"]


@pytest.mark.unit
@pytest.mark.parametrize("new, where", [
    (BASE[:3] + ["CARD.NEW"] + BASE[3:], "3번"),                    # 중간 삽입
    (BASE[:3] + BASE[4:], "3번"),                                    # 중간 삭제
    (BASE[:-1], "삭제"),                                             # 끝 삭제
    (BASE[:2] + [BASE[3], BASE[2]] + BASE[4:], "2번"),              # 순서 바꿈
    (BASE[:2] + ["CARD.A2"] + BASE[3:], "이름을 바꿈"),              # 이름 바꿈
    (BASE + ["CARD.A"], "중복"),
    (BASE + [""], "빈 줄"),
    (BASE + ["  "], "빈 줄"),
    (BASE + ["CARD.NEW\r"], "공백"),
])
def test_append_only_rejects(new, where):
    found = append_only_violations(BASE, new)
    assert found and any(where in v for v in found), found
    with pytest.raises(VocabError):
        validate_append_only(BASE, new)


@pytest.mark.integration
def test_read_vocab_keeps_blank_lines(tmp_path):
    p = tmp_path / "vocab.txt"
    p.write_bytes(b"<pad>\n<unk>\n\nCARD.A\n")
    assert read_vocab(p) == ["<pad>", "<unk>", "", "CARD.A"]
    p.write_bytes(b"<pad>\n<unk>")
    assert read_vocab(p) == ["<pad>", "<unk>"]
