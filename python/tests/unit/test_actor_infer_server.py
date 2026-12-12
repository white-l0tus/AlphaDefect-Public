"""추론 요청 형식과 서버 설정을 검증한다."""
from __future__ import annotations
import multiprocessing as mp

import numpy as np
import pytest
import torch

from tests.support.inference import frames

from sts2rl import actor  # noqa: E402
from sts2rl import actor_infer_server as AIS  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.features import Ragged, collate_ragged  # noqa: E402
from tests.support.models import FULL, make_net, mixed_obs  # noqa: E402

NET_KW = dict(FULL, unified_cand=True, cand_attn=True, randomize=True)


# ---------------------------------------------------------------- 编码、配置

@pytest.mark.unit
def test_wire_roundtrip_bit_exact_with_tac_blocks():
    obs, modes = mixed_obs()
    r = Ragged.from_obs(obs, modes)
    for tac in (False, True):
        if tac:
            rng = np.random.default_rng(0)
            r.tac_glob = rng.random((len(r), 24), dtype=np.float32)
            r.tac_cand = rng.random((len(r.cand_ints), 16), dtype=np.float32)
        parts = AIS.encode_request(r)
        buf = bytearray(b"".join(bytes(p) if isinstance(p, (bytes, bytearray)) else np.ascontiguousarray(p).tobytes() for p in parts))
        q = AIS.decode_request(buf)
        for k in ("header", "tok_ints", "tok_feats", "tok_priv", "tok_off", "cand_ints", "cand_feats", "cand_off"):
            a, b = getattr(r, k), getattr(q, k)
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), k
        assert np.array_equal(r.modes(), q.modes()) and q.modes().dtype == np.int64
        if tac:
            assert np.array_equal(q.tac_glob, r.tac_glob) and np.array_equal(q.tac_cand, r.tac_cand)
        else:
            assert q.tac_glob is None and "tac_glob" not in q.__dict__


@pytest.mark.unit
def test_server_devices_and_config_flags():
    assert AIS.server_devices("cpu") == ["cpu"]
    assert AIS.server_devices("cuda") == ["cuda"]
    assert AIS.server_devices("cuda:3") == ["cuda:3"]
    assert AIS.server_devices("cuda:2,3") == ["cuda:2", "cuda:3"]
    assert AIS.server_devices("cuda:2,cuda:3,3") == ["cuda:2", "cuda:3", "cuda:3"]
    assert [AIS.rank_device("cuda:2,3", r) for r in range(3)] == ["cuda:2", "cuda:3", "cuda:2"]
    assert [AIS.rank_device("cuda:2,cuda:3", r) for r in range(2)] == ["cuda:2", "cuda:3"]     # 原来会拼出 "cuda:cuda:3"
    assert AIS.rank_device("cuda:1", 5) == "cuda:1" and AIS.rank_device("cpu", 3) == "cpu"
    d = TrainConfig()
    assert d.actor_infer_pipeline == 0 and TrainConfig.from_args(["--actor-infer-pipeline", "1"]).actor_infer_pipeline == 1
    assert d.actor_infer_server is False and d.actor_infer_wait_ms == 1.5 and d.actor_infer_max_rows == 1024
    c = TrainConfig.from_args(["--actor-infer-server", "true", "--actor-infer-wait-ms", "0.5", "--actor-infer-max-rows", "256"])
    assert c.actor_infer_server is True and c.actor_infer_wait_ms == 0.5 and c.actor_infer_max_rows == 256
    assert TrainConfig.from_args(["--actor-infer-server", "false"]).actor_infer_server is False
    assert d.actor_infer_reader_threads == 0 and d.actor_profile is False
    c = TrainConfig.from_args(["--actor-infer-reader-threads", "4", "--actor-profile", "true"])
    assert c.actor_infer_reader_threads == 4 and c.actor_profile is True
    assert TrainConfig.from_args(["--actor-profile", "false"]).actor_profile is False
    assert AIS.unsupported_reason(d) is None
    for kw in (dict(skip_easy=True), dict(wp_shaping=0.1), dict(search_collect_rooms="Boss")):
        c = TrainConfig(**kw)
        assert AIS.unsupported_reason(c)
        with pytest.raises(ValueError, match="actor_infer_server"):
            AIS.start_servers(c, mp.get_context("spawn"), "/nonexistent/w.pt", None)


@pytest.mark.unit
@torch.no_grad()
@pytest.mark.parametrize("n_roll,n_fut,n_orc", [(0, 0, 0), (1, 1, 1), (0, 1, 3), (1, 3, 1), (3, 3, 3)])
def test_stable_sparse_sizes_keeps_outputs(n_roll, n_fut, n_orc):
    """编译前向用的稀疏下标补行（actor.stable_sparse_sizes）：补完行数都 ≥ 2（0 行的 fut / orc 不补），前向输出与不补逐位相同。"""
    net = make_net(**dict(NET_KW, future_content=True, oracle=True))
    r = frames(7, 24)
    bt = collate_ragged(r, dedup="all")
    S, B = len(bt.tok_ints), len(bt.core_idx)
    rng = np.random.default_rng(n_roll * 9 + n_fut * 3 + n_orc)
    bt.roll_tok, bt.roll_step = rng.integers(0, S, n_roll), rng.integers(0, B, n_roll)
    bt.fut_tok, bt.fut_step, bt.fut_code = rng.integers(0, S, n_fut), rng.integers(0, B, n_fut), rng.integers(0, 50, n_fut)
    bt.fut_w = rng.random(n_fut).astype(np.float32)
    bt.orc_tok, bt.orc_step, bt.orc_slot, bt.orc_sub = (rng.integers(0, S, n_orc), rng.integers(0, B, n_orc), rng.integers(0, 40, n_orc),
                                                         rng.integers(0, 30, n_orc))
    bt.orc_w = rng.random(n_orc).astype(np.float32)
    for m in net.modules():     # 清零初始化的输出层换成随机的，补错了行会体现在输出上
        if isinstance(m, torch.nn.Linear) and float(m.weight.abs().sum()) == 0:
            torch.nn.init.normal_(m.weight, std=0.2); torch.nn.init.normal_(m.bias, std=0.2)
    ref = [x.clone() for x in net.forward_phi(bt.to("cpu"))]
    b = actor.stable_sparse_sizes(bt.to("cpu"), net.cfg)
    assert b["priv_scratch"] is True and b["roll_tok"].shape[0] == b["roll_step"].shape[0] == max(2, n_roll) and b["priv_enc"].shape[0] >= 2
    assert b["fut_tok"].shape[0] == b["fut_w"].shape[0] == b["fut_code"].shape[0] == (2 if n_fut == 1 else n_fut)
    assert b["orc_tok"].shape[0] == b["orc_w"].shape[0] == b["orc_sub"].shape[0] == (2 if n_orc == 1 else n_orc)
    got = net.forward_phi(b)
    for x, y in zip(ref, got):
        assert x.shape == y.shape and torch.equal(x, y)
    # 只有一帧、一条全局记录：priv_enc 也补到 2 行
    one = collate_ragged(r.select(np.array([0])), dedup="all")
    ref1 = [x.clone() for x in net.forward_phi(one.to("cpu"))]
    b1 = actor.stable_sparse_sizes(one.to("cpu"), net.cfg)
    assert b1["priv_enc"].shape[0] == b1["priv_enc_step"].shape[0] == 2 and int(b1["priv_enc_step"][-1]) == 1
    for x, y in zip(ref1, net.forward_phi(b1)):
        assert torch.equal(x, y)


@pytest.mark.unit
def test_tune_malloc_is_safe_to_call():
    assert AIS.tune_malloc() in (True, False)
    assert AIS.tune_malloc() in (True, False)       # 重复调用无害
    x = np.ones((1 << 20,), np.float32)             # 调过之后大块内存照常分配、释放
    assert float(x.sum()) == float(1 << 20)
