"""L3-a（Fable 5.2 训练提速报告 4.3 节，2026-12-07）：Muon 的 (m, n) 与 (n, m) 两组合并正交化的测试。

  python -m pytest -q python/tests/integration/test_muon_merge.py

  - 默认（显卡上自检后合并、CPU 上不合并）与不合并逐位相同，state_dict 键、形状不变（含实物尺寸 (1024, 256) / (256, 512)）
  - 强行合并的接线正确（CPU 上只能比到 bf16 噪声：CPU 的 bf16 矩阵乘按存放不同累加）
  - 显卡上（Vast 4090，有显卡才跑）：强行合并与逐组逐位相同，自检 3 步后开始合并
"""
from __future__ import annotations


import pytest
import torch

from tests.support.muon_merge import (
    _muon_run,
    _same_muon,
)


@pytest.mark.integration
def test_muon_merge_forced_close():
    """强行合并（不自检）的接线正确：切开、转置回去、写回各参数。CPU 的 bf16 矩阵乘按存放不同累加（与数据有关，第一步可能还相同），
    只能比到 bf16 的噪声：这就是 CPU 上不合并的原因。"""
    torch.set_num_threads(1)
    net_a, mu_a = _muon_run(False, True, True, "force")
    net_b, mu_b = _muon_run(False, True, True, False)
    assert not mu_a._merge_ok
    for (n1, p1), (_, p2) in zip(net_a.named_parameters(), net_b.named_parameters()):
        torch.testing.assert_close(p1.detach(), p2.detach(), rtol=0, atol=2e-3, msg=n1)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要显卡：L3-a 合并在显卡上逐位相同（报告 4.3 节的 4090 实测）")
def test_muon_merge_bitwise_cuda():
    """在要上线的显卡上（Vast 4090）强行合并与逐组逐位相同：运行时的自检会让它真正合并（否则只是退回逐组，速度不变）。"""
    net_a, mu_a = _muon_run(True, True, True, "force", dev="cuda")
    net_b, mu_b = _muon_run(True, True, True, False, dev="cuda")
    _same_muon(net_a, mu_a, net_b, mu_b)
    net_c, mu_c = _muon_run(True, True, True, True, steps=6, dev="cuda")
    net_d, mu_d = _muon_run(True, True, True, False, steps=6, dev="cuda")
    assert mu_c._merge_ok and all(v is True for v in mu_c._merge_ok.values())      # 自检 3 步都过、之后合并
    _same_muon(net_c, mu_c, net_d, mu_d)
