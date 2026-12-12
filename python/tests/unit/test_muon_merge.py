"""L3-a（Fable 5.2 训练提速报告 4.3 节，2026-12-07）：Muon 的 (m, n) 与 (n, m) 两组合并正交化的测试。

  python -m pytest -q python/tests/unit/test_muon_merge.py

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


@pytest.mark.unit
@pytest.mark.parametrize("real", [False, pytest.param(True, marks=pytest.mark.slow)])     # real=True: 실물 크기(약 19초)
@pytest.mark.parametrize("sf", [False, True])
@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_merge_bitwise(real, sf, nesterov):
    """默认与不合并逐位相同：CPU 上不合并（bf16 矩阵乘按存放不同累加，见 test_muon_merge_forced_close），显卡上自检通过才合并。"""
    torch.set_num_threads(1)
    if real and not (sf and nesterov):
        pytest.skip("实物尺寸只跑运行配置（sf、Nesterov）")
    net_a, mu_a = _muon_run(real, sf, nesterov, True)
    net_b, mu_b = _muon_run(real, sf, nesterov, False)
    keys = {(m, n) for m, n, _ in mu_a._stk}
    assert any((n, m) in keys for m, n in keys if m != n)       # 确实有可合并的组
    assert not mu_a._merge_ok and not mu_b._merge_ok        # CPU：一对也不合并、不自检
    _same_muon(net_a, mu_a, net_b, mu_b)
