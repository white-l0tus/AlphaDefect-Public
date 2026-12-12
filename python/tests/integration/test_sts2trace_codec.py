"""sts2trace 코덱: 와이어·레코드·세그먼트 왕복, 끝 블록 절단·변조 복구(G1-2), 이어 쓰기."""
from __future__ import annotations

import random
import shutil
import subprocess

import pytest


import sts2trace as st  # noqa: E402
from sts2eval import sink  # noqa: E402
from sts2trace import codec, schema  # noqa: E402


# ------------------------------------------------------------------ 세그먼트 ----

def make_segment(path, *, blocks=3, per_block=2, seal=True) -> list[list[int]]:
    """작은 세그먼트. 블록마다의 행동 열 해시 목록을 돌려준다."""
    w = codec.SegmentWriter(path, dataset_fp=7, writer=1, seq=0, meta={"purpose": "eval", "producers": [{"id": 0, "arm": "a"}]},
                            created_ms=1000)
    hashes = []
    rng = random.Random(1)
    for b in range(blocks):
        rows = []
        for i in range(per_block):
            actions = [rng.randrange(5) for _ in range(30 + i)]
            core = st.RunCore(seed=f"S{b}_{i}", key_hash=100 * b + i + 1, steps=len(actions), tape_hash=st.tape_hash(actions),
                              character="FOOL", enc_floor=[2], enc_id=[f"ENCOUNTER.E{b}"])
            rows.append((core, actions, (), {"human.note/1": st.ExtValue.of({"b": b})} if i == 0 else {}))
        w.write_runs(rows)
        hashes.append([r[0].tape_hash for r in rows])
    w.seal(sealed_ms=2000) if seal else w.close()
    return hashes


def read_tapes(path) -> list[int]:
    with codec.SegmentReader(path) as r:
        r.verify()
        return [schema.decode_core(core, r.strings).tape_hash for _, _, core, _, _ in r.records()]


@pytest.mark.integration
def test_segment_roundtrip_and_is_a_zstd_stream(tmp_path):
    p = tmp_path / "a.s2t"
    hashes = make_segment(p)
    with codec.SegmentReader(p) as r:
        assert r.sealed and r.tail_error is None and r.n_runs == 6
        assert r.head.dataset_fp == 7 and r.meta["purpose"] == "eval"
        assert [b.head.kind for b in r.blocks] == [codec.META, codec.RUNS] * 3     # 새 문자열의 META가 앞선다
        assert r.verify() == 6
    assert read_tapes(p) == [h for block in hashes for h in block]
    if shutil.which("zstd"):
        subprocess.run(["zstd", "-tq", str(p)], check=True)


@pytest.mark.integration
def test_side_and_blob_blocks(tmp_path):
    p = tmp_path / "a.s2t"
    with codec.SegmentWriter(p, dataset_fp=1) as w:
        key, = w.write_blobs([b"spec"])
        assert w.write_blobs([b"spec"]) == [key]                                   # 중복 제거
        w.write_side([(5, 0, "chk.pub/1", st.ExtValue(0, b"12345678")), (5, 200, "chk.pub/1", st.ExtValue(0, b"x"))])
    with codec.SegmentReader(p) as r:
        assert r.blobs() == {key: b"spec"}
        assert [(k, s, ns, v.data) for k, s, ns, v in r.side()] == [(5, 0, "chk.pub/1", b"12345678"), (5, 200, "chk.pub/1", b"x")]
        assert [b.head.kind for b in r.blocks].count(codec.BLOB) == 1


@pytest.mark.integration
@pytest.mark.parametrize("seal", [True, False])
def test_truncation_at_every_byte_keeps_complete_blocks(tmp_path, seal):
    p, cut = tmp_path / "a.s2t", tmp_path / "cut.s2t"
    hashes = make_segment(p, seal=seal)
    data = p.read_bytes()
    with codec.SegmentReader(p) as r:
        ends = [b.end for b in r.blocks if b.head.kind == codec.RUNS]
        boundaries = {codec.HEAD_SIZE, *(b.end for b in r.blocks), len(data)}
    for n in range(len(data) + 1):
        cut.write_bytes(data[:n])
        want = [h for end, block in zip(ends, hashes) if end <= n for h in block]
        with codec.SegmentReader(cut) as r:
            assert (r.tail_error is None) == (n in boundaries), n
        assert read_tapes(cut) == want, n


@pytest.mark.integration
@pytest.mark.parametrize("seal", [True, False])
def test_every_single_byte_mutation_is_detected(tmp_path, seal):
    p, bad = tmp_path / "a.s2t", tmp_path / "bad.s2t"
    hashes = make_segment(p, seal=seal)
    data = bytearray(p.read_bytes())
    everything = [h for block in hashes for h in block]
    rng = random.Random(5)
    for n in range(len(data)):
        mutated = bytearray(data)
        mutated[n] ^= 1 << rng.randrange(8)
        bad.write_bytes(mutated)
        try:
            with codec.SegmentReader(bad) as r:
                tail = r.tail_error
            got = read_tapes(bad)
        except codec.CorruptSegment:
            continue                                        # 검출
        assert tail is not None, f"offset {n}의 변조를 놓쳤다"
        assert got == everything[:len(got)], n              # 살린 것은 온전한 앞부분이다


@pytest.mark.integration
def test_random_multi_byte_damage_never_returns_wrong_records(tmp_path):
    p, bad = tmp_path / "a.s2t", tmp_path / "bad.s2t"
    hashes = make_segment(p)
    data = p.read_bytes()
    everything = [h for block in hashes for h in block]
    rng = random.Random(11)
    for _ in range(300):
        a = rng.randrange(len(data))
        n = rng.randrange(1, 64)
        mutated = data[:a] + rng.randbytes(n) + data[a + n:]
        if mutated == data:
            continue
        bad.write_bytes(mutated)
        try:
            got = read_tapes(bad)
        except codec.CorruptSegment:
            continue
        assert got == everything[:len(got)]


@pytest.mark.integration
def test_middle_block_damage_is_an_error_not_a_truncation(tmp_path):
    p = tmp_path / "a.s2t"
    make_segment(p, seal=False)
    data = bytearray(p.read_bytes())
    with codec.SegmentReader(p) as r:
        first = next(b for b in r.blocks if b.head.kind == codec.RUNS)
    data[first.offset + 20] ^= 1                           # 첫 RUNS 블록의 헤더
    p.write_bytes(data)
    with pytest.raises(codec.CorruptSegment):
        codec.SegmentReader(p)
    with pytest.raises(codec.CorruptSegment):
        codec.repair_and_seal(p)                           # 중간 파손 파일은 건드리지 않는다
    assert p.read_bytes() == data


# ------------------------------------------------------------------ Writer ----

def add_run(w, i: int, **kw):
    actions = [i % 5, 1, 2]
    return w.add(key={"arm": "g", "seed": f"HC{i:05d}", "asc": 10, "character": "FOOL"}, actions=actions,
                 core=st.RunCore(result=st.Result.LOSS, floor=i), **kw)


@pytest.mark.integration
def test_writer_resume_reruns_only_the_lost_tail(tmp_path):
    w = st.Writer(tmp_path, purpose="eval", block_runs=4, flush_s=1e9)
    for i in range(10):
        add_run(w, i)
    w.flush()                                              # 4 + 4 + 2, 그리고 작성자가 죽는다
    seg = next((tmp_path / "seg").glob("*.s2t"))
    seg.write_bytes(seg.read_bytes()[:-7])
    assert len(list(st.open(tmp_path))) == 8

    w = st.Writer(tmp_path, purpose="eval", block_runs=4, flush_s=1e9)
    assert w.resumed == 8 and w.repaired > 0
    with pytest.raises(st.DuplicateRecord):
        add_run(w, 0)
    with w:
        for i in range(10):
            if not w.has({"arm": "g", "seed": f"HC{i:05d}", "asc": 10, "character": "FOOL"}):
                add_run(w, i)
    ds = st.open(tmp_path)
    assert sorted(r.core.floor for r in ds) == list(range(10))
    report = ds.check()
    assert report == {"segments": 2, "runs": 10, "truncated_tails": [], "unsealed": []}


@pytest.mark.integration
def test_writer_refuses_other_identity(tmp_path):
    with st.Writer(tmp_path, purpose="eval", producers=[{"arm": "g"}]) as w:
        add_run(w, 0)
    with pytest.raises(st.ResumeMismatch):
        st.Writer(tmp_path, purpose="eval", producers=[{"arm": "other"}])


@pytest.mark.integration
def test_writer_rotates_segments_and_random_access(tmp_path):
    with st.Writer(tmp_path, purpose="eval", block_runs=2, seal_runs=4, flush_s=1e9) as w:
        for i in range(11):
            add_run(w, i)
    ds = st.open(tmp_path)
    assert len(ds.segments()) == 3
    rec = list(ds)[7]
    again = ds.at(rec.locator)
    assert again.core == rec.core and list(again.actions) == list(rec.actions)
    assert again.digest() == rec.digest()
    assert ds.get(seed="HC00007", producer="g").core.floor == 7
    # 데이터셋에서 떨어져 나온 세그먼트 하나도 스스로를 설명한다
    alone = st.open(ds.segments()[0])
    assert alone.fingerprint == ds.fingerprint and next(iter(alone)).arm == "g"


@pytest.mark.integration
def test_writer_time_flush_and_blob_origin(tmp_path):
    with st.Writer(tmp_path, purpose="eval", flush_s=0.0) as w:
        w.add(key={"arm": "g", "seed": "COMBAT", "asc": 10, "character": "FOOL", "kind": "combat"}, actions=[0],
              origin=st.Origin(kind=st.OriginKind.COMBAT_SPEC), blob=b'{"encounter":"ENCOUNTER.QUEEN_BOSS"}')
        assert len(list(st.open(tmp_path))) == 1           # 봉인 전에도 읽힌다
    rec = next(iter(st.open(tmp_path)))
    with codec.SegmentReader(st.open(tmp_path).segments()[0]) as r:
        assert r.blobs()[rec.core.origin.blob].startswith(b'{"encounter"')
    assert rec.core.kind == st.Kind.COMBAT


@pytest.mark.integration
def test_producer_registered_after_first_block_is_named(tmp_path):
    with st.Writer(tmp_path, purpose="eval", block_runs=1) as w:
        for arm in ("a", "b", "c"):
            w.add(key={"arm": arm, "seed": "S", "asc": 10, "character": "FOOL"}, actions=[0])
    assert [r.arm for r in st.open(tmp_path)] == ["a", "b", "c"]


@pytest.mark.integration
def test_block_without_acts_frame_is_accepted(tmp_path):
    p = tmp_path / "a.s2t"
    with codec.SegmentWriter(p, dataset_fp=1) as w:
        core = schema.encode_core(st.RunCore(seed="S", flags=4, steps=9), w.intern)
        w._emit(w._meta_block() + [(codec.RUNS, 1, codec.build_block(codec.RUNS, [core], first_ordinal=0)[1])])
        w.n_runs = 1
    with codec.SegmentReader(p) as r:
        assert r.verify() == 1
    ds = st.open(p)
    rec = next(iter(ds))
    assert rec.actions is None and ds.at(rec.locator).actions is None


@pytest.mark.integration
def test_origin_set_on_core_is_kept(tmp_path):
    origin = st.Origin.prefix([1, 2])
    with st.Writer(tmp_path, purpose="eval") as w:
        w.add(key={"arm": "a", "seed": "S", "asc": 10, "character": "FOOL"}, actions=[1, 2, 3], core=st.RunCore(origin=origin))
    assert next(iter(st.open(tmp_path))).core.origin == origin


@pytest.mark.integration
def test_writer_links_parent_key(tmp_path):
    key = {"arm": "g", "seed": "HC1", "asc": 10, "character": "FOOL", "parent": None, "tag": None, "kind": "run"}
    with st.Writer(tmp_path, purpose="eval") as w:
        parent = w.add(key=key, actions=[0])
        w.add(key=dict(key, parent=sink._dumps(key), tag="child"), actions=[1])
    child = [r for r in st.open(tmp_path) if r.core.tag]
    assert child[0].core.parent_key == parent
