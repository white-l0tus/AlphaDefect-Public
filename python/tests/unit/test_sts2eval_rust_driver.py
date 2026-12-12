"""2G CPU Fast Gate."""
import pytest

from sts2eval.driver_rust import adapt_ability_test, adapt_run_eval
from sts2eval.policy import PrecisionError
from sts2eval.policy_batch import BatchPolicy, BucketNet
from tests.support.architecture import A1

from tests.support.sts2eval_rust_driver import policy


@pytest.mark.unit
@pytest.mark.parametrize("broken", [False, True])
def test_startup_guard(tmp_path, monkeypatch, broken):
    server = BatchPolicy(policy(tmp_path, A1, "bf16_trunk"), value_mode="v_pub_blend")
    if broken:
        original = BucketNet.forward

        def quantized(self, batch):
            *other, public = original(self, batch)
            return *other, public.bfloat16().float()

        monkeypatch.setattr(BucketNet, "forward", quantized)
        with pytest.raises(PrecisionError, match="bf16"):
            server.warmup()
    else:
        server.warmup()
        assert server.next_check == 1000


@pytest.mark.unit
def test_adapters():
    fight = dict(floor=7, act=0, room="Monster", enc="A", hp0=20)
    raw = dict(seed="W1", win=0, act=0, floor=7, stuck=0, death=fight, fights=[fight], s=1.25,
               searches=2, changed=1, steps=4)
    r = adapt_run_eval(raw, arm="search", worker="w1", spec="hash")
    assert r["schema"] == "sts2eval.run/1"
    assert r["key"] == dict(seed="W1", arm="search", asc=10, character="FOOL", parent=None, tag=None, kind="run")
    assert r["result"]["pos"] == [0, 7, 0] and r["result"]["secs"] == 1.25
    assert r["death"] == fight
    assert r["hooks"]["search"] == dict(searches=2, changed=1)
    combat = r["hooks"]["diagnostics"]["combats"][0]
    assert combat["encounter"] == "A" and combat["hp"] == 20
    assert "enc" in fight
    legacy = dict(seed="W1", asc=9, character="FOOL", win=False, stuck=False, floor=7, act=0,
                  combats=[combat], cards={"A": [2, 1]})
    r = adapt_ability_test(legacy, arm="greedy")
    assert r["death"] == combat and r["hooks"]["card_stats"] == legacy["cards"]
    assert r["key"]["asc"] == 9 and r["result"]["steps"] is None
    assert adapt_ability_test(dict(legacy, stuck=True), arm="a")["death"] is None
    assert adapt_run_eval(dict(seed="W2", win=0, stuck=1, err="panic"), arm="a")["result"]["err"] == "panic"
