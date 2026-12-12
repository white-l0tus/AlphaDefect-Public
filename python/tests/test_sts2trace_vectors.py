"""Rust `sts2-trace`가 쓴 고정 세그먼트를 Python이 읽는다(G1-1, 교차 언어 벡터).

아래 사본은 `sts2-rs/crates/sts2-trace/tests/vectors/`의 `full_run.s2t`·`ctl_ext.s2t`다. 크레이트 체크아웃이 있으면
(`STS2TRACE_VECTORS` 또는 형제 `spire-mentor/`) 그쪽의 현재 벡터와 JSON 설명 전체도 대조한다.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

import pytest
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sts2trace as st  # noqa: E402
from sts2trace import codec, schema  # noqa: E402

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[2]
VECTOR_DIR = next((p for p in (Path(os.environ.get("STS2TRACE_VECTORS") or "/nonexistent"),
                               REPO.parent / "spire-mentor/sts2-rs/crates/sts2-trace/tests/vectors")
                   if (p / "full_run.s2t").is_file()), None)

FULL_RUN = base64.b64decode(
    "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")
FULL_RUN_RUNS = [
    ('JL5YZ9VYSL', '34a6cd9055119186', '52687b9a74dad00f', 644, 0),
    ('VECTORLOSS', '3b9b9a17c99c8867', '8d54279ce651742b', 231, 0),
]

CTL_EXT = base64.b64decode(
    "UCpNGCQAAABTMlQxAQAAAMSN0Yo47A+ZAAAAAAEAAAAANPNSogEAAPApKv1RKk0YNAAAAAIBAAABAAAAAAAAAAAAAAAAAAAAgQIAAJEEAAAAAAAAAAAAAAAA"
    "AAAAAAAACQpmz0yHrPEotS/9ZJEDnRMANid0MHCnaQ78/////x8bAoj9ixG/u9QmIorYv7WQXZaqjn+g3FzW/v//b62R9XlJVVkibGUAZgBlAJOfs/TpdNa+"
    "+ouge1rUm3v6glAwDGKJXD1KN5sji+FCT29JGUcQVDPpVDjiukFXf7gfbszZh6PBWCgSDbNcnToIJVvpzl6dsWgWMhezrnKuZhpt20sMqE+ODop8icEAoIHB"
    "YDAEiufq0bMW9kXctLIVSfme3iDQKSGr7dVbdAlab4tL59W5SVggIYHA1Zsp214IiyBr1iidydzj5tpUvT0JLUnrPi1MZDbZPu7pwOSNOctk5Ok1QsqCGt1T"
    "ogIZE8SqKBiL4VjAUD8c9GlZlojpXLH2JeqTOujegbdVlKcvNOaGnhTlUO+Cvb2aBOxtZrXJjhZ6IaxzMa2yn3i+fdQbQ/xcxHXkLHs0GA4FOxpmwRyNRp0u"
    "bPms6UhHLo36jF3pem/pXLCD8TSWaDCNPQKTyRkFypNReFJGc+5jC8w9Ga3GzCAsZYhgtk2buZAh7G2Er85TRl0nkyahPqGbl7TqrKdDWC9PboUxgmXxYNRp"
    "rJItuL3R0xXlSfk8cRgg4BDgsCwOReTAwMEDuHG6doli6z1NFojF0AU/IBAaghg7Ps1n4AdYNAz0Rrqgn8XItxR/RZvFt8ClW7sRGhPnGriUTbd9129YdYmh"
    "FEMD0AZYECvMGB6/YoQNpk1LhjhpIYIUCNAOYDfyRZQQw90wagjAcJ48CxVxVuHV42YQaoN9jzprA/6V4GNsmaVtUFiF1Tqxy62kpHMo0MjIRJyFxMizb7yN"
    "1S1Yl/jVb8jHHD6bdQaGum6DJYE9djxlUFEqTRg0AAAAAwEAAAEAAAAAAAAAAAAAAAAAAABwAAAAYwAAAAAAAAAAAAAAAAAAAAAAAACHurxGwE5hyyi1L/0k"
    "YxkDAAAAAABbAAAAtWEqz55xl7n0jqQ3TbqckXsiY2hhcmFjdGVyIjoiRk9PTCIsImVuY291bnRlciI6IkVOQ09VTlRFUi5BRU9OR0xBU1NfQk9TUyIsInNl"
    "ZWQiOiJDT01CQVQifcU9mQRRKk0YNAAAAAIBAAABAAAAAAAAAAAAAAAAAAAA0QAAAPUAAAAAAAAAAAAAAAAAAAAAAAAAIuzh201bqRUotS/9JPUlBgAyjCor"
    "kDfp//////8Pk/O/SoNtm61ECLe0mfe7IUICNSDixpP8//9/NKSyyZ3pDpfLIUgZEQQtnINHmwVCmsijoI2ned7ggT18rrc5IMTzBQ2sMi3gZJvkeYKvMwlu"
    "1hxJHlucODfAbScnLa5zzwsgNNRhBHw9aiAPBz76iGjC8wD9WHN7uNLziq87qo7nmVvyzFCZXvPXmQTrRsG27LWCm59nlCYt36KUilBKqQgAcMqKzX2Hds24"
    "1Z7w8YTZC67CWmUGS6j32lEqTRg0AAAAAQcAAAMAAAAAAAAAAAAAAAAAAAAUAQAABgEAAG4AAACVAAAA8wEAABYCAACZgf05lswXEyi1L/1kBgAxCAAAAAAA"
    "TQAAALgAAAD2AAAACd2gaVuo2LXEKAEyCkhBUkRDQVNFMDE4CkABUg8IASgoMbyOeVcu7x+rOChZiHdmVUQzIhFgAoABBIgBBrABWpgCAYEFQwhwPMFyU2kJ"
    "gSGqe3bhywgyBkNPTUJBVDgKQAFKGXsibGFiZWwiOiJib3NzMiIsInJlcCI6MX1SFAgEEhC1YSrPnnGXufSOpDdNupyRYAWAAQGIAQGwAQeqAwEDsgMBCcID"
    "AXjKAwFQgQUfd1gUCW2B4QmzQTEq33z/RigBMgZXMV9PTEQ4CkABUgBgAYABAogBA5gBALAB/APIAQDYAQCAAgGYAgyBBQECAwQFBgcIPdrMLSi1L/0klQ0D"
    "AJIIFRuwJ8MBDMMAFySLNzcloy1JrjsNelsjiEgpZQpfjkmfMDOzYw3RnBBLHLkwGosDE1WrHNCSd2+7Iy8tWpuv911lWR343fYH2s9yU0uwwq/4E7/hPwME"
    "AXrGTSOiOgOaHGXKKLUv/WQWAS0PALQbAAAAACwAAAAGAgIBKXsiYmFuayI6Lmpzb25sIiwicmVzZWVkIjozMzIwNzYyMzY5fQcBSXsiY2FyZHMiOltbIkNB"
    "UkQuU1RSSUtFIiwwXSxERUZFTkQiLDFdXWxpYyJSRUxJQy5BTkNIT1IiXX0GARV7Im4iOjQsIndpbnJhdGUiOjAuNX0FAW9fb2ZmZXJ7Il0sInBpY2tudWxs"
    "fV0sIm5vIu2SgDogXCLtnLTsi51cIlxudF19CACAAgABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4fICEiIyQlJicoKSorLC0uLzAxMjM0NTY3ODk6"
    "Ozw9Pj9AQUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVpbXF1eX2BhYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ent8fX5/gIGCg4SFhoeIiYqLjI2Oj5CRkpOU"
    "lZaXmJmam5ydnp+goaKjpKWmp6ipqqusra6vsLGys7S1tre4ubq7vL2+v8DBwsPExcbHyMnKy8zNzs/Q0dLT1NXW19jZ2tvc3d7f4OHi4+Tl5ufo6err7O3u"
    "7/Dx8vP09fb3+Pn6+/z9/v8PAGAEQWwTtBBdaWB0HIBHA8QYcGnsdZWdAYtUc0mwc2vmVmlzzHUBFtkZ+VEqTRg0AAAAAgEAAAEAAAADAAAAAAAAAAAAAABb"
    "AAAATgAAAAAAAAAAAAAAAAAAAAAAAADg3noNC8KkoCi1L/0kTnECAAAAAABGAAAAeyJzY2hlbWEiOiJzdHMydHJhY2UubWV0YS8xIiwic3RyaW5ncyI6eyIx"
    "MCI6IlBPV0VSLlZFQ1RPUl9ET01JTklPTiJ9fdbLxYZRKk0YNAAAAAEDAAABAAAAAwAAAAAAAAAAAAAAbgAAAGEAAAAaAAAADQAAAAAAAAAAAAAAb9Q0utn9"
    "aWMotS/9JGEJAwAAAAAAWQAAAAkuZNtYnmbs5igBMgpEUkVBRDAwMDAxOApAAVIAYAOAAQOIAQWwAQOIAgGSAgMKAACqAhtlbmdpbmUgc3R1Y2s6IOqysOyg"
    "lSDsl4bsnYyBBRSiUOICxpyM2Sj9mCi1L/0kDWkAAAAAAAAFAAAAAwEAAQDQXbq8USpNGDQAAAACAQAAAQAAAAQAAAAAAAAAAAAAAE8AAABCAAAAAAAAAAAA"
    "AAAAAAAAAAAAAKEoacH/8I/hKLUv/SRCEQIAAAAAADoAAAB7InNjaGVtYSI6InN0czJ0cmFjZS5tZXRhLzEiLCJzdHJpbmdzIjp7IjExIjoiY2hrLnB1Yi8x"
    "In19fL6rXFEqTRg0AAAABAEAAAMAAAAEAAAAAAAAAAAAAABSAAAATAAAAAAAAAAAAAAAAAAAAAAAAAChifCqlXo4YSi1L/0kTC0CAMQDAAAAABQAAAAoAAAA"
    "PAAAAC5k21ieZuzmAAsACE6ELy9QzAieAQsACEdOt1zaRjmHAgsACBcWeBkpQE7LAgCAJB4xn/DydWJSKk0YnAAAAFMyVEYIAAAALAAAAAAAAAABAAAAAgAA"
    "AOkCAAAAAAAAAQAAAAMAAACVAwAAAAAAAAEAAAACAAAAogQAAAAAAAADAAAAAQAAAFMIAAAAAAAAAQAAAAIAAADqCAAAAAAAAAEAAAABAAAArgkAAAAAAAAB"
    "AAAAAgAAADkKAAAAAAAAAwAAAAQAAAAEAAAAAAAAANRk81KiAQAASn5oBw==")
CTL_EXT_RUNS = [
    ('HARDCASE01', 'dda0695ba8d8b5c4', '4308703cc1725369', 90, 1),
    ('COMBAT', '8121aa7b76e1cb08', '1f775814096d81e1', 7, 3),
    ('W1_OLD', 'b341312adf7cff46', '0102030405060708', 0, 0),
    ('DREAD00001', '2e64db589e66ece6', '14a250e202c69c8c', 3, 0),
]


def check_reencode(r: codec.SegmentReader) -> list[tuple]:
    """모든 레코드를 풀었다가 같은 사전으로 다시 부호화하면 바이트가 같다. (seed, key, tape, 행동 수, 제어 수) 목록."""
    inverse = {v: k for k, v in r.strings.items()}
    out = []
    for _, _, core, acts, ext in r.records():
        c = schema.decode_core(core, r.strings)
        assert schema.encode_core(c, inverse.__getitem__) == core
        actions, ctl = schema.decode_acts(acts, r.strings)
        assert schema.encode_acts(actions, ctl, inverse.__getitem__) == acts
        if ext:
            assert schema.encode_ext(schema.decode_ext(ext, r.strings), inverse.__getitem__) == ext
        if len(actions):
            assert schema.tape_hash(actions, ctl) == c.tape_hash
        out.append((c.seed, schema.u64_hex(c.key_hash), schema.u64_hex(c.tape_hash), len(actions), len(ctl)))
    return out


def rebuild(r: codec.SegmentReader) -> bytes:
    """해제한 레코드로 파일 전체를 다시 조립한다."""
    out = bytearray(r.head.pack())
    for ref in r.blocks:
        core, acts, ext = r.read_frames(ref)
        out += codec.build_block(ref.head.kind, core, acts, ext, first_ordinal=ref.head.first_ordinal)[1]
    if r.info.footer:
        out += r.info.footer.pack()
    return bytes(out)


@pytest.mark.parametrize("data, runs", [(FULL_RUN, FULL_RUN_RUNS), (CTL_EXT, CTL_EXT_RUNS)], ids=["full_run", "ctl_ext"])
def test_reads_rust_segment(tmp_path, data, runs):
    p = tmp_path / "v.s2t"
    p.write_bytes(data)
    with codec.SegmentReader(p) as r:
        assert r.sealed and r.verify() == len(runs)
        assert check_reencode(r) == runs
        if zstandard.ZSTD_VERSION == (1, 6, 0):          # 압축 바이트는 libzstd 판에 매인다
            assert rebuild(r) == data
        for row in r.meta["ifaces"]:
            engine = next(e for e in r.meta["engines"] if e["id"] == row["engine"])
            assert st.compute_replay_fp(engine, row) == row["replay_fp"]
        for row in r.meta["obs"]:
            assert st.compute_obs_fp(row) == row["obs_fp"]
    assert [x.core.seed for x in st.open(p)] == [x[0] for x in runs]


def test_rust_torn_tail(tmp_path):
    """두 번째 RUNS 블록의 중간에서 잘라도 앞의 런은 남는다."""
    p = tmp_path / "v.s2t"
    p.write_bytes(CTL_EXT)
    with codec.SegmentReader(p) as r:
        second = [b for b in r.blocks if b.head.kind == codec.RUNS][1]
    p.write_bytes(CTL_EXT[:second.offset + 80])
    with codec.SegmentReader(p) as r:
        assert not r.sealed and r.tail_error and r.info.valid_end == second.offset
        assert check_reencode(r) == CTL_EXT_RUNS[:3]


@pytest.mark.skipif(VECTOR_DIR is None, reason="sts2-trace 벡터 체크아웃이 없다")
@pytest.mark.parametrize("name", ["full_run", "ctl_ext", "torn_tail"])
def test_current_rust_vectors(name):
    doc = json.loads((VECTOR_DIR / f"{name}.json").read_text(encoding="utf-8"))
    with codec.SegmentReader(VECTOR_DIR / f"{name}.s2t") as r:
        assert (r.n_runs, r.sealed, r.info.valid_end) == (doc["runs"], doc["sealed"], doc["valid_len"])
        assert (r.tail_error is None) == (doc["tail_damage_offset"] is None)
        assert r.head.dataset_fp == schema.hex_u64(doc["header"]["dataset_fp"])
        check_reencode(r)
        for ref, block in zip(r.blocks, doc["blocks"], strict=True):
            assert (ref.offset, ref.head.n_records, ref.head.first_ordinal) == (
                block["offset"], block["n_records"], block["first_ordinal"])
            records = r.read_frames(ref)
            for frame, recs in zip(("core", "acts", "ext"), records):
                if recs is not None:
                    assert codec.pack_records(recs) == bytes.fromhex(block["frames"][frame])
            for run, core in zip(block.get("runs", ()), records[0]):
                key = run["key"]
                c = schema.decode_core(core, r.strings)
                assert c.key_hash == st.compute_key_hash(
                    arm=key["arm"], seed=key["seed"], origin=c.origin, asc=key["asc"], character=key["character"],
                    parent=key["parent"], tag=key["tag"], kind=key["kind"])
        if "side" in str([b["kind"] for b in doc["blocks"]]).lower():
            want = [(schema.hex_u64(s["key_hash"]), s["step"], s["ns"], bytes.fromhex(s["bytes"]))
                    for b in doc["blocks"] for s in b.get("side", ())]
            assert [(k, step, ns, v.data) for k, step, ns, v in r.side()] == want
