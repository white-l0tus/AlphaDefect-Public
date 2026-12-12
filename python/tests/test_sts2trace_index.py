"""파생 색인과 집계: Parquet 질의, pyarrow 없는 직접 스캔 폴백(R-8), 중복 키, `stats`."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sts2trace as st  # noqa: E402
from sts2trace import ext, index, stats  # noqa: E402

pytestmark = pytest.mark.integration

WIN, LOSS = st.Result.WIN, st.Result.LOSS


def run_core(i: int) -> st.RunCore:
    """짝수 런은 3막 두 번째 보스까지 이기고, 홀수 런은 거기서 죽는다. 4의 배수는 7층 엘리트를 만난다."""
    win = i % 2 == 0
    elite7 = i % 4 == 0 or i % 4 == 1
    fights = [(7, 0, st.Room.Elite if elite7 else st.Room.Monster, "ENCOUNTER.TERROR_EEL_ELITE", 1),
              (48, 2, st.Room.Boss, "ENCOUNTER.QUEEN_BOSS", 1),
              (49, 2, st.Room.Boss, "ENCOUNTER.AEONGLASS_BOSS", 1 if win else 2)]
    floor, act, room, enc, outcome = map(list, zip(*fights))
    return st.RunCore(result=WIN if win else LOSS, act=2, floor=49, potions_end=0 if win else i % 3, enc_floor=floor,
                      enc_act=act, enc_room=room, enc_id=enc, enc_outcome=outcome, enc_hp0=[60, 50, 40], enc_pots0=[0, 1, 2],
                      enc_pots_used=[0, 0, 0 if i % 3 else 1], map_step=[1, 2], map_floor=[1, 6], map_room=[1, 2],
                      map_hp=[70, 60], map_fork_ok=b"\x02")


def build(path, n: int = 40, *, shard: str = "w000", arm: str = "greedy", start: int = 0, close: bool = True):
    w = st.Writer(path, purpose="eval", shard=shard, block_runs=8, flush_s=1e9)
    for i in range(start, start + n):
        w.add(key={"arm": arm, "seed": f"S{i:04d}", "asc": 10, "character": "FOOL"}, actions=[0, 1, 2], core=run_core(i),
              ext={ext.DECK_FINAL: {"cards": [["CARD.A", 0]], "relics": ["RELIC.R"] if i % 2 == 0 else []},
                   ext.OOC_CHOICES: {"card_offers": [{"offered": ["CARD.A", "CARD.B"], "picked": "CARD.A" if i % 2 == 0 else None}],
                                     "rests": [{"choice": "HEAL"}]}})
    if close:
        w.close()
    return w


def boss_table(ds) -> dict:
    t = ds.encounters(columns=["act", "encounter", "boss_ord", "won"], where=st.col("room") == "Boss")
    out: dict = {}
    for r in t.to_pylist():
        wins, n = out.get((r["act"], r["encounter"], r["boss_ord"]), (0, 0))
        out[r["act"], r["encounter"], r["boss_ord"]] = (wins + r["won"], n + 1)
    return out


BOSSES = {(2, "ENCOUNTER.QUEEN_BOSS", 1): (40, 40), (2, "ENCOUNTER.AEONGLASS_BOSS", 2): (20, 40)}


def test_parquet_index_and_queries(tmp_path):
    pytest.importorskip("pyarrow")
    build(tmp_path)
    ds = st.open(tmp_path)
    assert boss_table(ds) == BOSSES
    parts = sorted(p.name for p in (tmp_path / "idx").iterdir())
    assert parts == ["w000-000000.enc.parquet", "w000-000000.runs.parquet"]
    table = ds.runs(columns=["seed", "result", "map_step", "map_fork_ok"], where=(st.col("result") == "LOSS")
                    & (st.col("potions_end") > 0))
    assert type(table).__module__.startswith("pyarrow") and table.num_rows == 13
    assert table.to_pylist()[0]["map_step"] == [1, 2] and table.to_pylist()[0]["map_fork_ok"] == [False, True]
    assert ds.runs(columns=["seed"], where=st.col("seed").isin(["S0001", "S0002"])).num_rows == 2
    # pyarrow의 group_by도 그대로 쓴다(설계서 5.3의 예)
    grouped = ds.encounters(columns=["encounter", "won"], where=st.col("room") == "Boss").group_by(["encounter"])
    assert sorted(grouped.aggregate([("won", "count")]).column("won_count").to_pylist()) == [40, 40]
    # 색인은 지워도 다시 만든다
    shutil.rmtree(tmp_path / "idx")
    assert boss_table(ds) == BOSSES
    assert index.build(ds) == {"built": 0, "unsealed": []}
    assert index.build(ds, force=True)["built"] == 1
    with pytest.raises(KeyError):
        ds.runs(columns=["nope"])


def test_unsealed_segment_is_scanned_not_indexed(tmp_path):
    pytest.importorskip("pyarrow")
    build(tmp_path, 8)
    w = build(tmp_path, 8, shard="w001", start=8, close=False)
    ds = st.open(tmp_path)
    assert ds.runs(columns=["seed"]).num_rows == 16
    assert not list((tmp_path / "idx").glob("w001*"))
    assert index.build(ds)["unsealed"] == ["w001-000000.s2t"]
    w.close()
    assert ds.runs(columns=["seed"]).num_rows == 16 and list((tmp_path / "idx").glob("w001*"))


@pytest.mark.parametrize("arrow", [True, False], ids=["pyarrow", "scan"])
def test_duplicate_keys_across_shards_count_once(tmp_path, monkeypatch, arrow):
    if arrow:
        pytest.importorskip("pyarrow")
    else:
        monkeypatch.setattr(index, "pa", None)
    first = st.Writer(tmp_path, purpose="eval", shard="w000")
    second = st.Writer(tmp_path, purpose="eval", shard="w001")          # 서로를 보지 못한 두 작성자
    for w in (first, second):
        for i in range(3):
            w.add(key={"arm": "g", "seed": f"S{i}", "asc": 10, "character": "FOOL"}, actions=[0], core=run_core(i))
        w.close()
    ds = st.open(tmp_path)
    assert len(list(ds)) == 3
    assert ds.runs(columns=["seed"]).num_rows == 3
    assert ds.encounters(columns=["seed"]).num_rows == 9


def test_scan_fallback_without_pyarrow(tmp_path, monkeypatch):
    build(tmp_path)
    ds = st.open(tmp_path)
    where = (st.col("result") == "LOSS") & ~(st.col("potions_end") == 0)
    with_arrow = ds.runs(columns=["seed", "potions_end"], where=where).to_pylist() if index.pa else None
    shutil.rmtree(tmp_path / "idx", ignore_errors=True)
    monkeypatch.setattr(index, "pa", None)
    got = ds.runs(columns=["seed", "potions_end"], where=where)
    assert isinstance(got, index.RowTable) and got.num_rows == 13
    assert with_arrow is None or got.to_pylist() == with_arrow
    assert boss_table(ds) == BOSSES and not (tmp_path / "idx").exists()
    with pytest.raises(RuntimeError):
        index.build(ds)
    assert stats.compute(ds)["producers"]["greedy"]["runs"] == 40


def test_stats(tmp_path):
    build(tmp_path)
    report = stats.compute(st.open(tmp_path))["producers"]["greedy"]
    assert report["runs"] == 40 and report["win_rate"] == 0.5
    assert {(b["encounter"], b["boss_ord"]): (b["wins"], b["n"]) for b in report["bosses"]} == {
        ("ENCOUNTER.QUEEN_BOSS", 1): (40, 40), ("ENCOUNTER.AEONGLASS_BOSS", 2): (20, 40)}
    assert report["elite_floor7_death"] == {"n": 20, "hit": 0, "rate": 0.0}
    assert report["loss_with_potions_left"] == {"n": 20, "hit": 13, "rate": 0.65}
    assert report["death_fight_potions_unused"] == {"n": 20, "hit": 13, "rate": 0.65}
    ooc = report["ooc_choices"]
    assert ooc["runs"] == 40 and ooc["card_offers"]["screens"] == 40 and ooc["card_offers"]["skipped"] == 20
    assert ooc["card_offers"]["offered"] == {"CARD.A": 40, "CARD.B": 40} and ooc["card_offers"]["picked"] == {"CARD.A": 20}
    assert ooc["rests"] == {"HEAL": 40}
    assert report["deck_final"]["cards"]["CARD.A"] == {"runs": 40, "win_rate": 0.5}
    assert report["deck_final"]["relics"]["RELIC.R"] == {"runs": 20, "win_rate": 1.0}


def test_stats_per_producer_and_korean_names(tmp_path):
    build(tmp_path, 4)
    build(tmp_path, 4, shard="w001", arm="ad")
    ds = st.open(tmp_path)
    report = stats.compute(ds)
    assert set(report["producers"]) == {"ad", "greedy"}
    assert set(stats.compute(ds, producer="ad")["producers"]) == {"ad"}
    try:
        from sts2eval.report import KorNames
        names = KorNames()
    except (ImportError, OSError):
        pytest.skip("localization_kor가 없다")
    text = stats.render(report, names)
    assert "영겁의 모래시계" in text and "여왕" in text and "~" not in text and "$" not in text
