"""평가 시드 가드의 닫힘 실패(설계서 5.5절)와 학습 경로 차단."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sts2trace as st  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2trace import exporter, importer, seedguard  # noqa: E402

pytestmark = pytest.mark.integration

KEY = {"arm": "g", "asc": 10, "character": "FOOL"}


@pytest.fixture
def pool(tmp_path):
    d = tmp_path / "seeds"
    d.mkdir()
    (d / "A.json").write_text(json.dumps({"name": "A", "seeds": ["POOLSEED01", "poolseed02"]}))
    (d / "B.txt").write_text("POOLSEED03\nPOOLSEED04\n")
    return d


def bad_pools(tmp_path):
    missing = tmp_path / "nope"
    empty = tmp_path / "empty"
    empty.mkdir()
    readme = tmp_path / "readme_only"
    readme.mkdir()
    (readme / "README.md").write_text("# Seed pools")
    hollow = tmp_path / "hollow"
    hollow.mkdir()
    (hollow / "A.json").write_text('{"seeds": []}')
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "A.json").write_text('{"seeds": [')
    no_list = tmp_path / "no_list"
    no_list.mkdir()
    (no_list / "A.json").write_text('{"name": "A"}')
    return [missing, empty, readme, hollow, broken, no_list]


def test_unreadable_pool_raises_instead_of_passing(tmp_path):
    for d in bad_pools(tmp_path):
        with pytest.raises(st.SeedPoolUnavailable):
            st.SeedGuard(d)
        for purpose in ("train", "scout", "parity", "label", "live"):
            with pytest.raises(st.SeedPoolUnavailable):
                st.Writer(tmp_path / "ds", purpose=purpose, seed_pool_dir=d)
    assert not (tmp_path / "ds").exists()
    # 평가 목적만 풀 없이 열리고, 모든 런이 평가 시드로 표시된다
    with st.Writer(tmp_path / "ev", purpose="eval", seed_pool_dir=tmp_path / "nope") as w:
        w.add(key=dict(KEY, seed="ANYSEED"), actions=[0])
    rec = next(iter(st.open(tmp_path / "ev")))
    assert rec.core.seed_class == st.SeedClass.EVAL and rec.core.flags & 8
    assert st.open(tmp_path / "ev").manifest["seed_policy"]["evalpool_sha256"] is None


def test_env_variable_selects_pool(tmp_path, monkeypatch, pool):
    monkeypatch.setenv(seedguard.ENV_POOL_DIR, str(tmp_path / "nope"))
    with pytest.raises(st.SeedPoolUnavailable):
        st.SeedGuard()
    monkeypatch.setenv(seedguard.ENV_POOL_DIR, str(pool))
    assert st.SeedGuard().is_eval("PoolSeed02")


def test_default_pool_is_the_repository_one():
    g = st.SeedGuard()
    assert len(g.pool) > 10_000 and len(g.pool_sha256) == 64
    assert g.pool == {s.upper() for s in H.eval_pool_seeds()}       # 현행 판정과 같은 풀
    assert seedguard.EVAL_SEED_PREFIXES == H.EVAL_SEED_PREFIXES


@pytest.mark.parametrize("seed", ["W1_0001", "rv1abc", "VAL7", "canary_3", "EVAL12", "POOLSEED01", "poolseed02", "POOLSEED04"])
@pytest.mark.parametrize("purpose", ["train", "scout"])
def test_eval_seed_cannot_enter_training_datasets(tmp_path, pool, seed, purpose):
    w = st.Writer(tmp_path / "ds", purpose=purpose, seed_pool_dir=pool)
    with pytest.raises(st.EvalSeedError):
        w.add(key=dict(KEY, seed=seed), actions=[0])
    w.add(key=dict(KEY, seed="R0_17"), actions=[0])
    w.close()
    assert [r.core.seed for r in st.open(tmp_path / "ds")] == ["R0_17"]


def test_seed_class_per_purpose(tmp_path, pool):
    for purpose, ok in (("train", st.SeedClass.TRAIN), ("scout", st.SeedClass.SCOUT), ("parity", st.SeedClass.PARITY),
                        ("label", st.SeedClass.LABEL), ("live", st.SeedClass.LIVE)):
        with st.Writer(tmp_path / purpose, purpose=purpose, seed_pool_dir=pool) as w:
            w.add(key=dict(KEY, seed="R0_1"), actions=[0])
            if purpose not in seedguard.GUARDED_PURPOSES:
                w.add(key=dict(KEY, seed="POOLSEED01"), actions=[0])
        recs = list(st.open(tmp_path / purpose))
        assert recs[0].core.seed_class == ok and not recs[0].core.flags
        if len(recs) > 1:
            assert recs[1].core.seed_class == st.SeedClass.EVAL and recs[1].core.flags & 8
    with pytest.raises(ValueError):
        st.Writer(tmp_path / "x", purpose="whatever", seed_pool_dir=pool)


def test_taint_is_inherited_and_blocks_training(tmp_path, pool):
    lineage = [{"fingerprint": "0123456789abcdef", "tainted": True}]
    with pytest.raises(st.EvalSeedError):
        st.Writer(tmp_path / "t", purpose="train", lineage=lineage, seed_pool_dir=pool)
    with st.Writer(tmp_path / "p", purpose="label", lineage=lineage, seed_pool_dir=pool) as w:
        w.add(key=dict(KEY, seed="R0_1"), actions=[0])
    assert next(iter(st.open(tmp_path / "p"))).core.flags & 16
    with pytest.raises(st.EvalSeedError):                          # 오염 표시가 있는 코어를 그대로 옮겨도 막는다
        with st.Writer(tmp_path / "u", purpose="train", seed_pool_dir=pool) as w:
            w.add(key=dict(KEY, seed="R0_1"), actions=[0], core=st.RunCore(flags=16))


# ------------------------------------------------------------------ 은행 ----

HEADER = ('{"type": "header", "version": 1, "engine_commit": "e", "adapter_source_sha256": "a", "game_mode": "standard", '
          '"ascension": 10, "character": "FOOL", "route_summary": true, "cut_flags": {"loop_cut": true, "stall_turns": 8}}')


def bank_file(path, seed: str):
    path.write_text(HEADER + "\n" + exporter.bank_line(seed, [0, 1], 6, 0, 9) + "\n", encoding="utf-8")
    return path


def test_bank_import_is_fail_closed(tmp_path, pool):
    src = bank_file(tmp_path / "bank.jsonl", "HC1")
    with pytest.raises(st.SeedPoolUnavailable):
        importer.import_bank(src, tmp_path / "a", seed_pool_dir=tmp_path / "nope")
    for seed in ("POOLSEED03", "W1X"):
        with pytest.raises(st.EvalSeedError):
            importer.import_bank(bank_file(tmp_path / "bad.jsonl", seed), tmp_path / seed, seed_pool_dir=pool)
    # 거부된 가져오기는 반쪽 데이터셋도 임시 디렉터리도 남기지 않는다
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad.jsonl", "bank.jsonl", "seeds"]


def test_bank_export_refuses_eval_rows_unless_reason_given(tmp_path, pool):
    importer.import_bank(bank_file(tmp_path / "bank.jsonl", "NEWSEED001"), tmp_path / "ds", seed_pool_dir=pool)
    ds = st.open(tmp_path / "ds")
    out = tmp_path / "out.jsonl"
    with pytest.raises(st.SeedPoolUnavailable):
        exporter.export_bank(ds, out, seed_pool_dir=tmp_path / "nope")
    (pool / "C.txt").write_text("NEWSEED001\n")                    # 가져온 뒤에 풀에 들어간 시드
    with pytest.raises(st.EvalSeedError):
        exporter.export_bank(ds, out, seed_pool_dir=pool)
    assert not out.exists()
    with pytest.raises(exporter.ExportError):
        exporter.export_bank(ds, out, override_reason="  ", seed_pool_dir=pool)
    exporter.export_bank(ds, out, override_reason="가드 시험", seed_pool_dir=pool)
    assert out.read_bytes() == (tmp_path / "bank.jsonl").read_bytes()
    manifest = json.loads((tmp_path / "out.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert manifest["override"]["reason"] == "가드 시험" and manifest["tainted"]
