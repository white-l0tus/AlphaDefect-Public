"""가져오기·내보내기 충실도(G1-3), `ooc.choices/1`·`deck.final/1`·모델 카드 왕복, 명령줄."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sts2trace as st  # noqa: E402
from sts2eval import sink  # noqa: E402
from sts2eval.driver_rust import adapt_ability_test, adapt_run_eval  # noqa: E402
from sts2rl import hard_case as H  # noqa: E402
from sts2trace import exporter, ext, importer  # noqa: E402
from sts2trace.__main__ import main  # noqa: E402

REAL_BANK = Path.home() / "hardcase_v5200/v5200_std_hc0_11000_merged.jsonl"
IDENTITY = {"policy": {"sha256": "p" * 64, "version": 4800, "weights": "state", "precision": "fp32_strict"},
            "contract": "c0ffee", "engine": {"backend": "csharp", "dll": "x.dll", "headless_sha256": "h", "sts2_sha256": "s"},
            "arm": "greedy", "limits": {"run_steps": 6000}, "hooks": {"card_stats": 1, "route": 2}}
CONTRACT = {"character": "FOOL", "obs_format": 27, "route_summary": True, "loop_cut": True, "stall_turns": 20,
            "auto_gold": True}


def py_records() -> list[dict]:
    """`PyDriver`·`RustEvalDriver`·옛 평가 어댑터가 내는 모양들."""
    rng = random.Random(0)
    prov = {"spec": "abc", "worker": "w000", "driver": "py", "backend": "csharp"}
    out = []
    key = lambda seed, **kw: {"arm": "greedy", "seed": seed, "asc": 10, "character": "FOOL", "parent": None, "tag": None,
                              "kind": "run", **kw}
    result = lambda **kw: {"win": False, "floor": 48, "act": 2, "stuck": False, "err": None, "steps": 0, "secs": 12.345,
                           "hp_delta": -0.4857142857142857, **kw}
    for i, (win, stuck, err) in enumerate([(True, False, None), (False, False, None), (False, True, "엔진 정체 판정"),
                                           (False, True, "6000스텝 초과"), (False, True, "600초 초과(55스텝)"),
                                           (False, True, "단일 전투 2000스텝 초과"), (False, True, "env fault: boom")]):
        actions = [rng.randrange(6) for _ in range(700)]
        out.append(sink.make_record(key(f"SEED{i}"), result(win=win, stuck=stuck, err=err, steps=700), actions, prov=prov,
                                    hooks={"card_stats": {"ANGUISH": [1, 0, 0, 1, 0, 0]}, "route": [[0, 1, 2]]},
                                    keep_actions=True))
    out.append(sink.make_record(key("NOTAPE", tag={"branch": 3}, parent=sink._dumps(key("SEED0"))), result(steps=3), [1, 2, 3],
                                prov=prov, hooks={}))
    out[-1]["overrides"] = {"card": 2}
    out.append(sink.make_record(key("FIGHT", kind="combat", tag="t"), result(win=True, secs=0.001, hp_delta=0.0), [], prov=prov,
                                hooks={}, keep_actions=True))
    return out


def rust_rows() -> list[dict]:
    fight = lambda floor, act, room, enc, hp0, hp1, **kw: {
        "room": room, "act": act, "floor": floor, "enc": enc, "hp0": hp0, "hp1": hp1,
        "hp_lost": None if hp1 is None else hp0 - hp1, "decisions": 12, "searches": 3, "changed": 1, "search_ms": 41.5, **kw}
    fights = [fight(7, 0, "Elite", "TERROR_EEL_ELITE", 60, 18), fight(17, 0, "Boss", "WATERFALL_GIANT_BOSS", 18, 0)]
    base = {"win": 0, "stuck": 0, "err": None, "floor": 17, "act": 0, "steps": 150, "s": 3.2, "searches": 6, "changed": 2,
            "search_ms_p50": 1.0, "by_room": {"Boss": {"n": 1}}}
    rows = [
        dict(base, seed="RUSTLOSS", fights=fights,
             death={"room": "Boss", "act": 0, "floor": 17, "enc": "WATERFALL_GIANT_BOSS", "tag": "Boss:0"}),
        dict(base, seed="RUSTEVENT", floor=20, act=1, fights=fights[:1], death={"tag": "non-combat", "floor": 20}),
        dict(base, seed="RUSTWIN", win=1, floor=49, act=2, death=None,
             fights=[fight(48, 2, "Boss", "QUEEN_BOSS", 70, 50), fight(49, 2, "Boss", "AEONGLASS_BOSS", 50, 1)]),
        dict(base, seed="RUSTCAP", stuck=1, err="step cap", fights=[fight(7, 0, "Elite", "TERROR_EEL_ELITE", 60, None)],
             death=None),
    ]
    out = [adapt_run_eval(r, arm="ad", spec="s", worker="w1") for r in rows]
    # C# `extra.combat` 모양(hp1·decisions 없이 max_hp·potions·deck 등)과 문자열 death
    combats = [{"room": "Monster", "encounter": "TOADPOLES_WEAK", "act": 0, "floor": 2, "hp": 45, "max_hp": 70, "deck": 12,
                "relics": 1, "potions": 1, "upgrades": 0}]
    out.append(adapt_ability_test({"seed": "CSROW", "asc": 10, "character": "FOOL", "win": 0, "stuck": 0, "floor": 2, "act": 0,
                                   "steps": 9, "combats": combats, "cards": {"A": [1]}, "choices": {"x": 1}},
                                  arm="ad", spec="s"))
    out.append(dict(out[-1], key=dict(out[-1]["key"], seed="ODD"), death="Boss:2", result={"win": False, "stuck": False}))
    return out


def eval_dir(tmp_path, records, name="src"):
    src = tmp_path / name
    (src / "runs").mkdir(parents=True)
    (src / "runs" / "w000.jsonl").write_text("".join(sink._dumps(r) + "\n" for r in records), encoding="utf-8")
    (src / "manifest.json").write_text(json.dumps({"schema": sink.MANIFEST_SCHEMA, "identity": IDENTITY, "contract": CONTRACT,
                                                   "fingerprint": sink.fingerprint(IDENTITY), "sessions": []}))
    return src


@pytest.mark.unit
def test_diff_apply_is_exact_and_type_strict():
    base = {"a": 1, "b": [1, 2, {"c": None}], "d": 1.0, "e": True, "gone": 3}
    for target in (base, {"a": 1.0, "b": [1, 2, {"c": 0}], "d": 1, "e": 1, "new": {"x": []}}, {"b": []}, [1], None, 7):
        patch = exporter.diff(base, target)
        assert exporter.same(exporter.apply(base, patch), target)
        assert exporter.same(exporter.apply(base, json.loads(json.dumps(patch))), target)


@pytest.mark.integration
@pytest.mark.parametrize("records", [py_records(), rust_rows()], ids=["py_driver", "adapters"])
def test_eval_import_export_is_identical(tmp_path, records):
    src = eval_dir(tmp_path, records)
    before = (src / "runs" / "w000.jsonl").read_bytes()
    stats = importer.import_eval(src, tmp_path / "ds")
    assert stats["verified"] and stats["runs"] == len(records)
    assert exporter.export_eval(st.open(tmp_path / "ds"), tmp_path / "out") == len(records)
    assert (tmp_path / "out/runs/w000.jsonl").read_bytes() == before
    assert json.loads((tmp_path / "out/manifest.json").read_text()) == json.loads((src / "manifest.json").read_text())
    assert (src / "runs" / "w000.jsonl").read_bytes() == before                      # 원본은 그대로
    assert sink.read_runs(tmp_path / "out")[0] == sink.read_runs(src)[0]             # 현행 리더도 같게 읽는다
    with pytest.raises(importer.ImportFailed):
        importer.import_eval(src, tmp_path / "ds")                                   # 이미 있는 데이터셋


@pytest.mark.integration
def test_eval_import_fills_core_summary(tmp_path):
    importer.import_eval(eval_dir(tmp_path, rust_rows()), tmp_path / "ds")
    ds = st.open(tmp_path / "ds")
    loss = ds.get(seed="RUSTLOSS").core
    assert (loss.result, loss.cause, loss.death_enc) == (st.Result.LOSS, st.Cause.DEATH_COMBAT, 2)
    assert loss.enc_id == ["ENCOUNTER.TERROR_EEL_ELITE", "ENCOUNTER.WATERFALL_GIANT_BOSS"]
    assert (loss.enc_room, loss.enc_outcome, loss.enc_hp0, loss.enc_hp1) == ([2, 3], [1, 2], [60, 18], [18, 0])
    event = ds.get(seed="RUSTEVENT").core
    assert (event.cause, event.death_enc, event.enc_outcome) == (st.Cause.DEATH_OTHER, -1, [1])
    win = ds.get(seed="RUSTWIN").core
    assert (win.result, win.death_enc, win.enc_outcome, win.boss_ord) == (st.Result.WIN, 0, [1, 1], 2)
    cap = ds.get(seed="RUSTCAP").core
    assert (cap.result, cap.cause, cap.enc_outcome) == (st.Result.TRUNCATED, st.Cause.STEP_CAP, [st.Outcome.INCOMPLETE])
    assert cap.flags & 4 and cap.tape_hash is None                                   # no_tape
    cs = ds.get(seed="CSROW")
    assert (cs.core.enc_pots0, cs.core.enc_deck, cs.core.enc_max_hp) == ([1], [12], [70])
    assert cs.ext["hook.card_stats/1"] == {"A": [1]}
    assert ds.get(seed="RUSTLOSS").ext["search.ad/1"]["enc"]["searches"] == [3, 3]
    assert ds.manifest["producers"][0]["policy"]["version"] == 4800
    assert ds.manifest["ifaces"][0]["replay_fp"] == st.compute_replay_fp(ds.manifest["engines"][0], ds.manifest["ifaces"][0])
    assert ds.manifest["obs"][0]["obs_format"] == 27
    assert all(r.core.seed_class == st.SeedClass.EVAL for r in ds)


@pytest.mark.integration
def test_eval_tape_is_stored_and_checked(tmp_path):
    records = py_records()
    importer.import_eval(eval_dir(tmp_path, records), tmp_path / "ds")
    rec = st.open(tmp_path / "ds").get(seed="SEED0")
    assert [int(a) for a in rec.actions] == records[0]["trace"]["actions"]
    assert st.tape_hash(rec.actions) == rec.core.tape_hash and rec.core.steps == 700
    records[0]["trace"]["actions"][0] += 1                          # 해시와 어긋난 원본은 거부한다
    with pytest.raises(importer.ImportFailed):
        importer.import_eval(eval_dir(tmp_path, records, "bad"), tmp_path / "ds2")
    assert not (tmp_path / "ds2").exists() and not list(tmp_path.glob(".ds2*"))


@pytest.mark.integration
def test_eval_capacity_with_tape(tmp_path):
    """행동 700개짜리 런의 CORE + ACTS는 G1-5의 상한(0.8 KB)을 넉넉히 밑돈다."""
    rng = random.Random(1)
    records = [sink.make_record({"arm": "g", "seed": f"S{i}", "asc": 10, "character": "FOOL", "kind": "run"},
                                {"win": False, "floor": 20, "act": 1, "stuck": False, "err": None, "steps": 700, "secs": 1.0},
                                rng.choices(range(6), weights=(34, 21, 16, 10, 7, 12), k=700), prov={"spec": "s"}, hooks={},
                                keep_actions=True) for i in range(200)]
    importer.import_eval(eval_dir(tmp_path, records), tmp_path / "ds")
    size = sum(p.stat().st_size for p in st.open(tmp_path / "ds").segments())
    assert size / len(records) < 800


@pytest.mark.integration
def test_native_dataset_exports_as_eval_records(tmp_path):
    with st.Writer(tmp_path / "ds", purpose="eval") as w:
        w.add(key={"arm": "g", "seed": "S1", "asc": 10, "character": "FOOL"}, actions=[0, 1],
              core=st.RunCore(result=st.Result.WIN, act=2, floor=49))
    exporter.export_eval(st.open(tmp_path / "ds"), tmp_path / "out")
    (rec,), dups = sink.read_runs(tmp_path / "out")
    assert not dups and rec["schema"] == sink.SCHEMA and rec["result"]["win"] and rec["key"]["arm"] == "g"
    assert rec["trace"] == {"hash": sink.trace_hash([0, 1]), "n": 2, "actions": [0, 1]}


@pytest.mark.integration
def test_dread_eval_keeps_game_mode(tmp_path):
    src = eval_dir(tmp_path, py_records()[:1])
    manifest = json.loads((src / "manifest.json").read_text())
    (src / "manifest.json").write_text(json.dumps(dict(manifest, spec={"game_mode": "dread"})))
    importer.import_eval(src, tmp_path / "ds")
    ds = st.open(tmp_path / "ds")
    assert next(iter(ds)).core.game_mode == 1 and ds.manifest["ifaces"][0]["game_mode"] == "dread"
    assert ds.manifest["name"] == "ds"


# ------------------------------------------------------------------ 은행 ----

def sample_bank(path, lines: int = 400) -> Path:
    """실제 은행의 앞부분(헤더 원문 그대로)."""
    with open(REAL_BANK, "rb") as f:
        path.write_bytes(b"".join(f.readline() for _ in range(lines + 1)))
    return path


def check_bank_roundtrip(tmp_path, src: Path):
    stats = importer.import_bank(src, tmp_path / "ds")
    assert stats["verified"] and stats["runs"] < stats["entries"]
    ds = st.open(tmp_path / "ds")
    assert exporter.export_bank(ds, tmp_path / "bank.jsonl") == stats["entries"]
    assert (tmp_path / "bank.jsonl").read_bytes() == src.read_bytes()
    header, entries = H.read_bank(src)
    assert H.read_bank(tmp_path / "bank.jsonl") == (header, entries)
    # 접두가 map_step으로 되살아난다
    by_seed = {r.core.seed: r for r in ds}
    for e in entries[:30]:
        rec = by_seed[e["seed"]]
        assert [int(a) for a in rec.prefix(e["floor"])] == e["actions"] and rec.core.floor == e["death_floor"]
    assert sum(p.stat().st_size for p in ds.segments()) < src.stat().st_size / 3
    assert all(r.core.seed_class == st.SeedClass.SCOUT for r in ds)
    assert ds.manifest["ifaces"][0]["stall_turns"] == header["cut_flags"]["stall_turns"]


@pytest.mark.integration
@pytest.mark.skipif(not REAL_BANK.is_file(), reason="실제 은행 파일이 없다")
def test_real_bank_sample_is_byte_identical(tmp_path):
    check_bank_roundtrip(tmp_path, sample_bank(tmp_path / "src.jsonl"))


@pytest.mark.integration
def test_synthetic_bank_odd_order_and_formatting(tmp_path):
    header = ('{"type": "header", "version": 1, "engine_commit": "e", "adapter_source_sha256": "a", "game_mode": "dread", '
              '"ascension": 10, "character": "FOOL", "route_summary": true, "cut_flags": {"loop_cut": true, "stall_turns": 8}}')
    long = [1, 2, 3, 200, 0, 5] * 20
    lines = [
        exporter.bank_line("B", long[:40], 11, 0, 17),
        exporter.bank_line("A", long[:20], 6, 0, 30),
        exporter.bank_line("B", long[:10], 6, 0, 17),                      # 짧은 접두가 뒤에
        '{"seed": "A", "actions": [9, 9], "floor": 6, "act": 0, "death_floor": 30}',      # 갈라진 접두, 다른 서식
        exporter.bank_line("B", long[:40], 11, 0, 17),                     # 같은 항목 두 번
        exporter.bank_line("A", long, 20, 1, 30),
    ]
    src = tmp_path / "src.jsonl"
    src.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    stats = importer.import_bank(src, tmp_path / "ds")
    assert stats == {"entries": 6, "runs": 3, "out": str(tmp_path / "ds"), "verified": True}
    ds = st.open(tmp_path / "ds")
    assert exporter.bank_bytes(ds)[0] == src.read_bytes()
    assert {r.core.game_mode for r in ds} == {1}


@pytest.mark.integration
@pytest.mark.parametrize("text", [
    "", "{}\n", '{"type": "header", "version": 1}\n{"seed": "A", "actions": [-1], "floor": 1, "act": 0, "death_floor": 2}\n',
    '{"type": "header", "version": 1}\n\n'])
def test_malformed_bank_is_rejected(tmp_path, text):
    (tmp_path / "b.jsonl").write_text(text)
    with pytest.raises(importer.ImportFailed):
        importer.import_bank(tmp_path / "b.jsonl", tmp_path / "ds")


# ------------------------------------------------------------------ 확장과 모델 카드 ----

OOC = {
    "card_offers": [{"act": 0, "floor": 2, "offered": ["CARD.A", "CARD.B", "CARD.C"], "picked": "CARD.B"},
                    {"act": 0, "floor": 3, "offered": ["CARD.A"], "picked": None}],
    "relic_offers": [{"act": 0, "floor": 1, "offered": ["RELIC.X", "RELIC.Y"], "picked": "RELIC.Y", "source": "ancient"}],
    "events": [{"act": 0, "floor": 4, "event": "EVENT.TANX", "path": ["INITIAL.A"]}],
    "rests": [{"act": 0, "floor": 6, "choice": "SMITH", "cards": ["CARD.B"]}],
    "shops": [{"act": 1, "floor": 20, "offered": ["CARD.C", "POTION.FIRE_POTION"], "bought": ["POTION.FIRE_POTION"],
               "removed": ["CARD.A"]}],
}
DECK = {"cards": [["CARD.B", 1], ["CARD.STRIKE", 0]], "relics": ["RELIC.Y"]}
CARD = {"model_id": "fool-v4800-ad32", "display_name": "풀 v4800 + AD 32", "project": "sts2-research", "param_count": 19_500_000,
        "active_param_count": 18_000_000, "arch": "transformer", "search_budget": {"sims": 32},
        "source_url": "https://example.invalid/model"}


@pytest.mark.integration
def test_ooc_deck_and_model_card_roundtrip(tmp_path):
    policy = {"pools": ["W1"], "seed_set_id": "W1-10k", "seed_list_sha256": "f" * 64}
    with st.Writer(tmp_path / "ds", purpose="eval", producers=[{"arm": "ad32", "model_card": CARD}], seed_policy=policy) as w:
        w.add(key={"arm": "ad32", "seed": "S1", "asc": 10, "character": "FOOL"}, actions=[0, 1],
              core=st.RunCore(result=st.Result.WIN), ext={ext.OOC_CHOICES: OOC, ext.DECK_FINAL: DECK, "x.me.new/1": b"\x00\xff"})
    ds = st.open(tmp_path / "ds")
    assert ds.manifest["producers"][0]["model_card"] == CARD
    for k, v in policy.items():
        assert ds.manifest["seed_policy"][k] == v
    alone = st.open(ds.segments()[0])                                   # 세그먼트만으로도 남는다
    assert alone.manifest["producers"][0]["model_card"] == CARD
    assert alone.manifest["seed_policy"]["seed_list_sha256"] == "f" * 64
    rec = next(iter(ds))
    assert rec.ext[ext.OOC_CHOICES] == OOC and rec.ext[ext.DECK_FINAL] == DECK and rec.ext["x.me.new/1"] == b"\x00\xff"
    assert rec.producer["model_card"] == CARD
    # 모델 카드의 표시 문구는 이어 쓰기 지문에 넣지 않는다
    st.Writer(tmp_path / "ds", purpose="eval", producers=[{"arm": "ad32", "model_card": dict(CARD, display_name="새 이름")}],
              seed_policy=policy).close()


@pytest.mark.unit
@pytest.mark.parametrize("ns, value", [
    (ext.OOC_CHOICES, {"card_offers": [{"offered": ["ANGUISH"], "picked": None}]}),     # 접두 없는 ID
    (ext.OOC_CHOICES, {"events": [{"event": "탱크스"}]}),
    (ext.OOC_CHOICES, {"cards": []}),
    (ext.DECK_FINAL, {"cards": [["CARD.A", -1]]}),
    (ext.DECK_FINAL, {"relics": ["CARD.A"]}),
])
def test_standard_extensions_require_canonical_ids(tmp_path, ns, value):
    with st.Writer(tmp_path, purpose="eval") as w:
        with pytest.raises(ValueError):
            w.add(key={"arm": "a", "seed": "S", "asc": 10, "character": "FOOL"}, actions=[0], ext={ns: value})


@pytest.mark.unit
@pytest.mark.parametrize("tables", [
    {"ifaces": [{"kind": "ad_host/2"}]},                                    # engine 없음
    {"ifaces": [{"engine": 0}]},
    {"ifaces": [{"engine": 0, "kind": "ad_host/2", "loop_cut": 1}]},
    {"obs": [{"obs_format": "27"}]},
    {"producers": [{"policy": {}}]},
])
def test_tables_the_rust_reader_would_reject_are_refused(tmp_path, tables):
    with pytest.raises(ValueError):
        st.Writer(tmp_path, purpose="eval", **tables)


@pytest.mark.unit
def test_model_card_keys_are_checked(tmp_path):
    with pytest.raises(ValueError):
        st.Writer(tmp_path, purpose="eval", producers=[{"arm": "a", "model_card": {"modelid": "typo"}}])


# ------------------------------------------------------------------ 명령줄 ----

@pytest.mark.integration
def test_cli(tmp_path, capsys):
    src = eval_dir(tmp_path, rust_rows())
    ds = str(tmp_path / "ds")
    (tmp_path / "cards.json").write_text(json.dumps({"ad": CARD}))
    assert main(["import", "eval", str(src), ds, "--model-cards", str(tmp_path / "cards.json"), "--seed-set-id", "W1"]) == 0
    assert main(["check", ds]) == 0 and main(["info", ds]) == 0 and main(["index", ds]) == 0 and main(["doctor"]) == 0
    capsys.readouterr()
    assert main(["dump", ds, "--seed", "RUSTWIN"]) == 0
    dumped = json.loads(capsys.readouterr().out)
    assert dumped["result"] == "WIN" and dumped["enc"]["id"] == ["QUEEN_BOSS", "AEONGLASS_BOSS"]
    assert dumped["enc"]["room"] == ["Boss", "Boss"] and dumped["key"]["producer"] == "ad"
    assert main(["stats", ds, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["producers"]["ad"]["runs"] == 6
    assert main(["stats", ds, "--ids"]) == 0 and "ENCOUNTER.AEONGLASS_BOSS" in capsys.readouterr().out
    assert main(["export", "eval", ds, str(tmp_path / "out")]) == 0
    assert (tmp_path / "out/runs/w000.jsonl").read_bytes() == (src / "runs/w000.jsonl").read_bytes()
    assert main(["export", "bank", ds, str(tmp_path / "b.jsonl")]) == 2            # 은행에서 온 것이 아니다
    assert main(["check", str(tmp_path / "missing")]) == 2
