"""주 옵티마이저 스텝·클립·건너뛰기(설계서 4.2절 `optim_step.py`): `train.py`의 `guarded_step`(함수 속성 `last_bad_host` 포함),
`clip_groups_`, `skip_step`을 본문 그대로 옮긴 것이다. eager 핫 경로이므로 한 글자도 바꾸지 않는다(이동 동일성 게이트 `F0-e`).
Wave 1 절편 1C 시점에는 `train.py`의 원본이 그대로 남아 있고, 통합 절편 1Z가 `train.py`에서 이 모듈의 이름을 다시 내보낸다
(그 뒤 `train.guarded_step is optim_step.guarded_step`).
"""
from __future__ import annotations

import torch

from .schedulefree import AdamScheduleFree


def guarded_step(net, opt, max_norm: float, own: list | None = None, *, distributed=False, sync=None) -> torch.Tensor:
    """裁剪梯度后更新一步；梯度范数不是有限值（NaN、inf）时跳过，参数和 Adam 状态都不变（决策记录 173）。
    融合的 Adam 靠 found_inf 跳过（与混合精度 GradScaler 同一机制），主机不用等显卡；不融合的（CPU 上调试）同步判断。
    own：各自单独裁剪的几组参数（分类价值头、战斗辅助头，决策记录 261 补记二），不算进全局范数：它们自身的梯度大，
    算进去会让全局裁剪几乎每个小批都把策略的梯度一起缩小。返回显卡上的 1.0（跳过）或 0.0。
    opt.muon（储君决策记录第 25 条）：有时先由 Muon 更新它管的二维权重（同样按 bad 跳过），再清掉这些参数的梯度，融合 Adam 跳过它们。
    opt.no_step_params（2026-12-07，Fable 5.2 训练提速报告附录 D.1）：裁剪之后、主优化器走之前把这些参数的梯度清成 None。
    生存头（surv_head）由 rank 0 自己的 opt_surv 训练，在 PPO 损失里不出现；编译的反向会给它全 0 的梯度，免调度 Adam 拿到 0 梯度
    仍会 y ← lerp(y, z, c)，把 opt_surv 学到的位移拉回 z。清成 None 后免调度 Adam 跳过它（参数组的个数、顺序与状态格式都不变）。
    sync（分布式、免调度 Adam，L1-c，2026-12-07）：不再 bad.item() 等显卡决定跳不跳，改为 sync.neutralize 把梯度在 bad 时置 0、
    这一步照走（正常步与原来逐位相同；非有限步变成“梯度为 0 的一步”：y 向 z 插值一次、二阶矩衰减、计数前进；Muon 与读数头照旧跳过）。"""
    sep = {id(p) for g in (own or []) for p in g}
    gn = clip_groups_([[p for p in net.parameters() if id(p) not in sep] if sep else list(net.parameters()), *(own or [])], max_norm)
    guarded_step.last_gn = gn.detach()      # 裁剪前的梯度范数（训练健康统计用，决策记录 220）
    bad = (~torch.isfinite(gn)).float()
    if distributed:
        torch.distributed.all_reduce(bad, op=torch.distributed.ReduceOp.MAX)
    muon = getattr(opt, "muon", None)
    if muon is not None:
        muon.step(1.0 - bad)
        for p in muon.params:
            p.grad = None
    for p in getattr(opt, "no_step_params", ()):
        p.grad = None
    if distributed and sync is not None and isinstance(opt, AdamScheduleFree):
        sync.neutralize([p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None], bad)
        opt.step()
        guarded_step.last_bad_host = None
        return bad
    guarded_step.last_bad_host = skip_step(opt, bad)
    return bad


guarded_step.last_bad_host = None      # 上一次 guarded_step 若同步了主机，为那一步的 bad（Python 布尔）；没同步为 None（skip_step 的 bad_host 用）


def clip_groups_(groups: list[list], max_norm: float) -> torch.Tensor:
    """逐组裁剪梯度：与对每组依次调 torch.nn.utils.clip_grad_norm_(组, max_norm) 逐位相同（2026-12-03，Vast 4×4090 吞吐分析）。
    返回第一组（全局）裁剪前的范数 gn0 + Σ 0.0 × gn_i：其余组的范数只为让非有限值也算作跳过（与原来 gn = gn + 0.0 × 各组范数逐位相同）。
    原来每组各走一遍 _foreach_norm、stack、vector_norm、除、加、clamp、_foreach_mul_，另加每组两次求和；这里全部梯度同设备同精度时
    （常见情形）只走一次 _foreach_norm，各组照 clip_grad_norm_ 同序 stack 后求总范数（各自新分配的张量：显卡归约按地址对齐分头尾，
    不在一张大张量的切片上算，免得差 1 ulp），裁剪系数一次对所有组逐元素算，每组仍各一次 _foreach_mul_。不满足（混合精度、设备，或组之间有重叠的参数）时退回逐组 clip_grad_norm_。
    CPU 上 _foreach_* 退回逐张量的同一个算子（与 clip_grad_norm_ 不走多张量时一样）；显卡上 _foreach_norm 每张量的结果与同批其他张量无关。"""
    grads = [[p.grad for p in g if p.grad is not None] for g in groups]
    flat = [t for gs in grads for t in gs]
    ids = {id(t) for t in flat}
    if not flat or len(ids) != len(flat) or any(t.device != flat[0].device or t.dtype != flat[0].dtype for t in flat):
        gn = torch.nn.utils.clip_grad_norm_(groups[0], max_norm)
        for g in groups[1:]:
            gn = gn + 0.0 * torch.nn.utils.clip_grad_norm_(g, max_norm)
        return gn
    norms = torch._foreach_norm(flat, 2.0)
    gns, off = [], 0
    for gs in grads:
        gns.append(torch.linalg.vector_norm(torch.stack(norms[off:off + len(gs)]), 2.0) if gs else flat[0].new_zeros(()))     # 空组：clip_grad_norm_ 给 0
        off += len(gs)
    gnv = torch.stack(gns) if len(gns) > 1 else gns[0]
    coef = torch.clamp(float(max_norm) / (gnv + 1e-6), max=1.0)
    for i, gs in enumerate(grads):
        if gs:
            torch._foreach_mul_(gs, coef[i] if len(gns) > 1 else coef)
    if len(gns) == 1:
        return gnv
    return gnv[0] + (0.0 * gnv[1:]).sum()


def skip_step(opt, bad: torch.Tensor, bad_host: bool | None = None) -> bool | None:
    """bad（显卡上的 1.0 / 0.0）为 1 时跳过这一步：参数、Adam 的矩与步数都不变。
    融合的 Adam 靠 found_inf 跳过（与混合精度 GradScaler 同一机制），主机不用等显卡；不融合的（CPU 上调试）同步判断。
    免调度 Adam（AdamScheduleFree）也走同步判断：它这一步的 lr（预热）、平均系数 ckp1、各参数的偏差修正都由主机上的计数
    （组的 k、weight_sum、lr_max，各参数的 n、sf_steps，均为 Python 数、原样存进检查点）算出，跳过的一步这些计数都不能前进；
    不同步就得把计数搬到显卡上（检查点格式随之变）或按 bad 在显卡上逐张量择值（没有 _foreach_where，逐参数调用又回来了），
    为每小批省一次同步不值得冒计数漂移的风险（2026-12-03）。
    bad_host：调用方已经同步取到的 bad（Python 布尔，guarded_step.last_bad_host），给了就不再 .item()：每小批至多同步一次。
    返回这次用到的主机值（同步判断时），走 found_inf（没同步）时为 None。"""
    if opt.defaults.get("fused") and all(g.get("fused") for g in opt.param_groups):     # 载入的组可能带 fused=None（免调度存的 adam_state_dict）：那时 found_inf 不起作用，改为同步判断
        opt.found_inf = bad
        try: opt.step()
        finally: del opt.found_inf
        return None
    b = bool(bad.item()) if bad_host is None else bool(bad_host)
    if not b:
        opt.step()
    return b
