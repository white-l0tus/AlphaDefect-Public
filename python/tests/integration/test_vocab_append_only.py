"""engine/catalog/vocab.txt 는 Append-Only: 동결한 버전의 줄이 하나라도 바뀌면 실패한다(검사기: sts2rl/vocab_compat.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.vocab_compat import (FROZEN_VOCAB, read_vocab, validate_frozen, vocab_defects)

VOCAB = ROOT / "engine" / "catalog" / "vocab.txt"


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


@pytest.mark.integration
def test_read_vocab_keeps_blank_lines(tmp_path):
    p = tmp_path / "vocab.txt"
    p.write_bytes(b"<pad>\n<unk>\n\nCARD.A\n")
    assert read_vocab(p) == ["<pad>", "<unk>", "", "CARD.A"]
    p.write_bytes(b"<pad>\n<unk>")
    assert read_vocab(p) == ["<pad>", "<unk>"]
