"""진단 집계: 기울기 분해, 비전투 학습 진단, 건강 그룹. train.py 에서 옮긴 함수(본문 불변)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sts2env.protocol import DecisionKind

# 1Z: DIAG_* 는 prep.py 로 옮겨 갈 이름이다. 전환 때 `from .prep import …` 로 바꾼다.
from .train import DIAG_ANCIENT, DIAG_COMBAT, DIAG_COMBAT_F


# 梯度分解（诊断）：主干 = 编码器与各类嵌入、汇总、绑定网络等策略和价值共用的部分；这些前缀是各个头与只进价值头的特权通道
_HEAD_PREFIX = ("cand_mlp", "value_mlp", "value_hl", "value_aux", "value_pub", "surv_head", "phi_mlp", "fh_", "ca_", "priv_", "fut_", "act_emb", "cand_id_emb", "cand_feat", "none_ref", "cand_v19")


def grad_decomp_step(net, terms: dict, acc: dict) -> None:
    """一个小批：各项损失分别对主干参数求梯度，累加范数、与策略梯度的余弦、与总梯度的余弦（在总梯度方向上的分量占比）。"""
    trunk = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith(_HEAD_PREFIX)]
    g = {}
    for k, t in terms.items():
        gs = torch.autograd.grad(t, trunk, retain_graph=True, allow_unused=True)
        g[k] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1).float() for x, p in zip(gs, trunk)])
    tot = g["total"]; pol = g["policy"]
    for k, v in g.items():
        a = acc.setdefault(k, [0.0, 0.0, 0.0, 0.0])
        a[0] += float(v.norm()); a[1] += float(F.cosine_similarity(v, pol, 0)) if k != "policy" else 1.0
        a[2] += float(F.cosine_similarity(v, tot, 0)); a[3] += float((v @ tot) / (tot @ tot).clamp(min=1e-30))
    acc["n"] += 1


def grad_decomp_report(acc: dict, version: int) -> dict:
    n = acc["n"]
    return {"version": version, "minibatches": n,
            "terms": {k: {"trunk_grad_norm": round(a[0] / n, 5), "cos_with_policy": round(a[1] / n, 4), "cos_with_total": round(a[2] / n, 4),
                          "share_of_total": round(a[3] / n, 4)} for k, a in acc.items() if k != "n"}}


def macro_diag(d: np.ndarray) -> dict:
    """d：[遍数, 组, 列]。返回 {决策类型: {"pi": [...], "forced": [...]}}，战斗步记在 "COMBAT"（战斗定向探索改选的步在 forced 下），古神三选一记在 "ANCIENT"（不再算进 EVENT）。
    每项 [步数, 比率均值, 裁剪比例, 有效样本比例, 比率 < 0.5 或 > 2 的比例, 第一遍平均对数概率, 正优势步对数概率的变化, 负优势步对数概率的变化,
    正优势步里策略梯度真被截掉的比例, 负优势步里的这个比例]。裁剪比例只看比率出不出界；真被截掉要看优势的正负（第十一份外部评审，决策记录 204）：
    正优势且比率 > 1 + ε、负优势且比率 < 1 − ε 时 min(r·A, clip(r)·A) 取到截断的一边，这一步没有梯度。
    比率、裁剪、有效样本取第一遍（参数还接近更新前，比率就是 π/μ 的重要性权重）；有效样本比例 = (Σr)² / Σr² / 步数。
    变化 = 最后一遍减第一遍的平均对数概率（两遍里参数都在动，看方向和大小：正优势的该升、负优势的该降）。"""
    f, l = d[0], d[-1]
    r4 = lambda x: None if x is None else round(float(x), 4)

    def row(g: int) -> list | None:
        n = f[g, 0]
        if n < 1:
            return None
        dp = l[g, 6] / max(l[g, 7], 1) - f[g, 6] / f[g, 7] if f[g, 7] > 0 else None
        dn = l[g, 8] / max(l[g, 9], 1) - f[g, 8] / f[g, 9] if f[g, 9] > 0 else None
        return [int(n), r4(f[g, 1] / n), r4(f[g, 3] / n), r4(f[g, 1] ** 2 / max(f[g, 2], 1e-12) / n), r4(f[g, 4] / n), r4(f[g, 5] / n), r4(dp), r4(dn),
                r4(f[g, 10] / f[g, 7]) if f[g, 7] > 0 else None, r4(f[g, 11] / f[g, 9]) if f[g, 9] > 0 else None]
    out = {}
    for k in range(DIAG_COMBAT // 2):
        e = {lab: x for lab, x in (("pi", row(2 * k)), ("forced", row(2 * k + 1))) if x is not None}
        if e:
            out[DecisionKind(k).name if k in DecisionKind._value2member_map_ else str(k)] = e
    if e := {lab: x for lab, x in (("pi", row(DIAG_ANCIENT)), ("forced", row(DIAG_ANCIENT + 1))) if x is not None}:
        out["ANCIENT"] = e
    if e := {lab: x for lab, x in (("pi", row(DIAG_COMBAT)), ("forced", row(DIAG_COMBAT_F))) if x is not None}:
        out["COMBAT"] = e
    return out


def _health_groups(net) -> dict[str, list[torch.nn.Parameter]]:
    """训练健康统计（决策记录 220）的参数分组：编码器逐层、四个头、编号嵌入，其余合为一组。"""
    g: dict[str, list] = {}
    for name, p in net.named_parameters():
        if name.startswith("encoder.layers."):
            k = "L" + name.split(".")[2]
        elif name.startswith("fut_"):       # 整局预生成内容的小网络（决策记录 259），看板看它有没有在学
            k = "fut"
        else:
            k = next((h for h in ("cand_mlp_m", "cand_mlp", "value_mlp_m", "value_mlp", "value_hl_m", "value_hl", "value_aux", "id_emb", "aux_emb", "cand_id_emb")
                      if name.startswith(h + ".")), "other")
        g.setdefault(k, []).append(p)
    return g
