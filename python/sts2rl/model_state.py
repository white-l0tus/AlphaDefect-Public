"""가중치 사전을 망 구조에 맞추는 규칙: 새 헤드 표, 어휘 행 처리, load_state. model.py 에서 옮긴 이름(본문 불변).

model.py 를 임포트하지 않는다(load_state 는 nn.Module 을 받을 뿐이다). model.py 가 이 모듈을 임포트해 다시 내보내며,
동결 구역의 _vemb 가 읽는 UNK_ID 도 여기서 정의한다(설계서 4.3절).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from sts2env.protocol import TAC_CAND, TAC_CAND_TURN

from .content import legacy_content_names, remap_columns

# 新增的头 → 旧检查点没有它时从哪个头复制（None 为保持随机初始化）
_NEW_HEADS = {"cx.": None, "value_aux_v5.": None, "cand_room.": None, "hp_dist_head.": None, "rcy_": None, "feat_v29.": None, "cand_v29.": None, "phi_mlp.": None, "cand_mlp_m.": "cand_mlp.", "value_mlp_m.": "value_mlp.", "boss_emb.": None, "move_in.": None, "move_out.": None,
              "feat_x.": None, "cand_feat_x.": None, "content_proj.": None, "feat_c.": None, "pool_n": None,
              "priv_enc.": None, "priv_roll.": None, "feat_v11.": None,
              "feat_v13.": None, "bind_pw_in.": None, "bind_pw_out.": None, "bind_pool_in.": None, "bind_pool_out.": None,
              "boss2_emb.": None, "feat_v14.": None, "hist_lin.": None, "hist_n_emb.": None, "hist_e_emb.": None,
              "feat_v15.": None, "stage_lin.": None, "cand_feat_v15.": None,
              "enc_next.": None, "enc_bag.": None, "enc_seen.": None, "draw_lin.": None, "feat_v16.": None, "cand_feat_v16.": None, "gain_gate": None,
              "shop_lin.": None, "pw_order.": None, "ret_gate": None,
              "v18_lin.": None, "map_v18.": None, "bridge_gate": None,
              "cand_v19.": None, "v19_lin.": None, "shop_gate": None, "feat_v19.": None, "cand_v26.": None, "feat_v27.": None,
              "fut_emb.": None, "fut_slot.": None, "fut_in.": None, "fut_out.": None,
              "orc_emb.": None, "orc_slot.": None, "orc_sub.": None, "orc_in.": None, "orc_out.": None,
              "value_hl.": None, "value_hl_m.": None, "hl_beta": None, "value_aux.": None, "kind_x.": None,
              "fh_pred.": None, "fh_res.": None, "ca_": None, "uc_": None, "ca_edge_": None,
              # v4(xmem_attn, typed_stem, survival_head): run9_v3 검사점을 이 플래그만 켠 망에 실을 때 새 층은 초기값 그대로(공유 ID 표는 이식 불가)
              "xm_": None, "ts_": None, "surv_": None,
              # Proposal 3 도메인 계산기(domain_calc): 0 초기화 사영, 꺼진 설정의 검사점을 켠 망에 실으면 초기값(0) 그대로
              "dc.": None,
              # Rust 전술 계산기(tactical_calc): 0 초기화 사영, 꺼진 설정의 검사점을 켠 망에 실으면 초기값(0) 그대로
              "tc.": None}


# 嵌入表里按词表 ID 取行的三张表；游戏更新后词表只追加，新 ID 的行要清零（见 zero_new_vocab）
_VOCAB_TABLES = ("id_emb.weight", "aux_emb.weight", "cand_id_emb.weight", "fut_emb.weight", "orc_emb.weight", "sid_emb.weight")
UNK_ID = 1          # 词表的 <unk>（vocab.txt 第 2 行；引擎 Vocab.Unknown）


# 旧版游戏里就有、只是当时不在词表里（观测记为 <unk>）的键，按前缀列出。后来补进了词表，对老检查点来说它们是新 ID：
# 载入时这些行不清零，而是取 <unk> 那一行，老模型看到的输入与旧版逐位相同，续训时再各自学开。
# - 涅奥开局的 30 个遗物选项（EVENTOPT:NEOW.pages.INITIAL.options.<遗物>）：v0.111.0 及以前本地化里没有逐项的键，一直记 <unk>（遗物本身在附加 ID）；
#   v0.113.0 适配时 Catalog.AllKeys 照 Neow.cs 的 RelicOption<T> 列出，追加在词表末尾（第 2,527–2,556 号）
WAS_UNK_PREFIXES = ("EVENTOPT:NEOW.pages.INITIAL.options.",)


def was_unk_ids(vocab: list[str] | None = None) -> list[int]:
    """词表里 WAS_UNK_PREFIXES 开头的键的 ID；vocab 不给时读 engine/catalog/vocab.txt。"""
    if vocab is None:
        from .catalog import Catalog
        vocab = Catalog().vocab
    return [i for i, k in enumerate(vocab) if k.startswith(WAS_UNK_PREFIXES)]


@torch.no_grad()
def zero_new_vocab(net: nn.Module | dict, lo: int, hi: int, was_unk: list[int] | None = None) -> int:
    """词表从 lo 项追加到 hi 项（游戏更新）：把新 ID 的嵌入行清零（技术路线第八节“新输入对应权重补 0”）。
    这些行从没被用到，梯度一直为 0，Adam 也不会更新它们，一直是建网时的随机值；不清零，新内容在网络看来就是一段噪声。
    清零后新卡牌、遗物只靠类型、区域和数值特征表示，旧内容的输出不变。
    新 ID 里旧版就有、当时记 <unk> 的（was_unk，不给时按 WAS_UNK_PREFIXES 从词表找）改取 <unk> 那一行：老模型在旧版看到的就是 <unk>，
    清零反而让输入变了（2026-11-13，涅奥开局的遗物选项）。net 也可以是 state_dict 形式的字典（滑动平均权重）。返回取 <unk> 的行数。"""
    sd = net.state_dict() if isinstance(net, nn.Module) else net
    ids = [i for i in (was_unk_ids() if was_unk is None else was_unk) if lo <= i < hi]
    for k in _VOCAB_TABLES:
        if k in sd:         # fut_emb 只在 future_content 打开时才有
            sd[k][lo:hi] = 0
            ids_k = [i for i in ids if i < sd[k].shape[0]]      # 공유 ID 표(sid_emb)는 vocab_size보다 행이 적을 수 있다
            if ids_k:
                sd[k][ids_k] = sd[k][UNK_ID].clone()
    return len(ids)


@torch.no_grad()
def zero_new_vocab_state(opt: torch.optim.Optimizer, net: nn.Module, lo: int, hi: int, was_unk: list[int] | None = None) -> int:
    """zero_new_vocab 의 옵티마이저 짝: 그 행들의 z(SF-Adam)·모멘트를 가중치와 같은 규칙으로 맞춘다(새 행 0, was_unk 는 <unk> 행).
    안 맞추면 SF-Adam 의 y ← (1−c)·y + c·z 가 0 으로 만든 행을 몇 걸음 만에 옛 값으로 되돌린다. 행을 고친 텐서 수를 돌려준다."""
    ids = [i for i in (was_unk_ids() if was_unk is None else was_unk) if lo <= i < hi]
    params = dict(net.named_parameters())
    n = 0
    for name in _VOCAB_TABLES:
        p = params.get(name)
        st = opt.state.get(p) if p is not None else None
        if not st:
            continue
        ids_k = [i for i in ids if i < p.shape[0]]
        for k in ("z", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            v = st.get(k)
            if torch.is_tensor(v) and v.shape == p.shape:
                v[lo:hi] = 0
                if ids_k:
                    v[ids_k] = v[UNK_ID].clone()
                n += 1
    return n


_REMAP_SEEN: set = set()


def checkpoint_content_names(net: nn.Module, w, content_names=None) -> tuple[str, ...] | None:
    """检查点里 content_proj 各列的特征名：检查点记着就用它；没记、列数又和现在不同时，在旧版内容目录里按列数算回来
    （content.legacy_content_names）；列数相同且没记时当作同一套特征（同一个内容目录练出来的），返回 None 表示不用对齐。"""
    new = getattr(net, "content_names", None)
    if new is None or w is None:
        return None
    if content_names is not None:
        return tuple(content_names)
    if w.shape[1] == len(new):
        return None
    cfg = getattr(net, "cfg", None)
    return legacy_content_names(w.shape[1], cfg.vocab_size, cfg.content_enchant, cfg.content_upgrade) if cfg is not None else None


def expand_tactical_state(state: dict, target: dict) -> None:
    """낮은 전술 스키마의 가중치를 높은 스키마 망에 이식한다(v1 → v2·v3, v2 → v3). 새 열·행은 0이라 출력이 원본과 비트 단위로 같다.
    나머지 형상 오류(높은 판 → 낮은 판 포함)는 엄격 적재에서 검출한다."""
    name = "tc.dom.weight"
    if name in state and "tc.gm.weight" in target and state[name].shape == (13, target[name].size(1)):
        state[name] = torch.nn.functional.pad(state[name], (0, 0, 0, 1))
        state.setdefault("tc.gm.weight", torch.zeros_like(target["tc.gm.weight"]))
    name = "tc.cand.weight"
    if name in state and name in target and target[name].shape[1] == TAC_CAND_TURN and state[name].shape == (target[name].shape[0], TAC_CAND):
        state[name] = torch.nn.functional.pad(state[name], (0, TAC_CAND_TURN - TAC_CAND))


def load_state(net: nn.Module, state: dict, content_names=None) -> None:
    """加载权重；只允许缺后来新增的头（_NEW_HEADS），局外决策的头从战斗的头复制，其余必须一一对应。
    content_names：检查点里内容先验的特征名（checkpoint 的 content_names）；换了游戏版本时按名字对齐 content_proj 的列，没给时按列数推断。"""
    state = dict(state)
    expand_tactical_state(state, net.state_dict())
    w, cur = state.get("content_proj.weight"), net.state_dict().get("content_proj.weight")
    old_names = checkpoint_content_names(net, w, content_names)
    if old_names is not None and w is not None and cur is not None and w.shape[0] == cur.shape[0] and old_names != net.content_names:
        # 换了内容目录（游戏版本）：按特征名把列搬到新位置，新特征为 0（v0.113.0 升级时加；旧办法只在末尾补 0，列会整体错位）
        state["content_proj.weight"], hit = remap_columns(w, old_names, net.content_names)
        key = (len(old_names), len(net.content_names))
        if key not in _REMAP_SEEN:
            _REMAP_SEEN.add(key)
            print(f"内容先验按特征名对齐：{len(old_names)} 列 → {len(net.content_names)} 列，对上 {hit} 列，新特征 {len(net.content_names) - hit} 列补 0，"
                  f"旧版独有 {len(old_names) - hit} 列丢掉", flush=True)
    # 内容先验在末尾追加了特征列（附魔效果表，决策记录 180）：旧检查点的映射权重列数少，新列补 0，上线时输出不变
    # （推断不出旧特征名时的退路；能推断时上面已经按名字对齐，这里列数已相同）
    elif w is not None and cur is not None and w.shape[1] < cur.shape[1] and w.shape[0] == cur.shape[0]:
        if w.shape[1] != cur.shape[1]:
            print(f"注意：内容先验 {w.shape[1]} 列 → {cur.shape[1]} 列，推断不出检查点的特征名，按旧办法在末尾补 0（列可能错位）", flush=True)
        state["content_proj.weight"] = torch.cat([w, w.new_zeros(w.shape[0], cur.shape[1] - w.shape[1])], 1)
    # 反过来（关掉后来追加的列，如 content_upgrade）：新列都排在最后，截掉即可
    elif w is not None and cur is not None and w.shape[1] > cur.shape[1] and w.shape[0] == cur.shape[0]:
        state["content_proj.weight"] = w[:, :cur.shape[1]]
    # 关掉整局预生成内容（决策记录 259）后载入打开时练出的检查点：这几层只进价值头，网络没有它们时直接丢掉，其余参数照常载入
    if not any(k.startswith("fut_") for k in net.state_dict()):
        state = {k: v for k, v in state.items() if not k.startswith("fut_")}
    if not any(k.startswith("orc_") for k in net.state_dict()):      # 预知记录（决策记录 280）同理
        state = {k: v for k, v in state.items() if not k.startswith("orc_")}
    if not any(k.startswith("fh_") for k in net.state_dict()) and any(k.startswith("fh_") for k in state):
        # 候选未来读数头（愚者决策记录第 25 条）关掉时：丢掉检查点里的读数头（它加在战斗候选打分上的残差随之没有，策略输出会略变）
        state = {k: v for k, v in state.items() if not k.startswith("fh_")}
        print("载入权重：网络没有候选未来读数头，丢掉检查点里的 fh_pred / fh_res（残差随之去掉）", flush=True)
    if not any(k.startswith("ca_") for k in net.state_dict()) and any(k.startswith("ca_") for k in state):
        # 候选之间的注意力头（ModelConfig.cand_attn）关掉时：丢掉检查点里的 ca_ 各层（它加在候选打分上的残差随之没有，策略输出会略变）
        state = {k: v for k, v in state.items() if not k.startswith("ca_")}
        print("载入权重：网络没有候选注意力头，丢掉检查点里的 ca_ 各层（残差随之去掉）", flush=True)
    if not any(k.startswith("ca_edge_") for k in net.state_dict()) and any(k.startswith("ca_edge_") for k in state):
        # 架构 2 的成对关系偏置（ModelConfig.cand_edge_bias）关掉时：丢掉检查点里的 ca_edge_mlp（偏置随之没有）
        state = {k: v for k, v in state.items() if not k.startswith("ca_edge_")}
        print("载入权重：网络没有候选成对关系偏置，丢掉检查点里的 ca_edge_mlp", flush=True)
    if not any(k.startswith("dc.") for k in net.state_dict()) and any(k.startswith("dc.") for k in state):
        # 도메인 계산기(ModelConfig.domain_calc)를 끈 망: 검사점의 dc. 사영을 버린다(학습된 가산이 빠지므로 출력은 조금 달라진다)
        state = {k: v for k, v in state.items() if not k.startswith("dc.")}
        print("가중치 적재: 망에 도메인 계산기(domain_calc)가 없어 검사점의 dc. 층을 버린다", flush=True)
    if not any(k.startswith("tc.") for k in net.state_dict()) and any(k.startswith("tc.") for k in state):
        # 전술 계산기(ModelConfig.tactical_calc)를 끈 망: 검사점의 tc. 사영을 버린다(학습된 가산이 빠지므로 출력은 조금 달라진다)
        state = {k: v for k, v in state.items() if not k.startswith("tc.")}
        print("가중치 적재: 망에 전술 계산기(tactical_calc)가 없어 검사점의 tc. 층을 버린다", flush=True)
    if not any(k.startswith("uc_") for k in net.state_dict()) and any(k.startswith("uc_") for k in state):
        # 架构 1（ModelConfig.unified_cand）关掉时：丢掉检查点里的 uc_ 各层（候选不再进主干编码器，输出会变）
        state = {k: v for k, v in state.items() if not k.startswith("uc_")}
        print("载入权重：网络没有统一候选编码（unified_cand），丢掉检查点里的 uc_ 各层", flush=True)
    # 分类价值头、战斗辅助头（决策记录 261）：关掉后载入打开时练出的检查点，直接丢掉（hl_beta 已升过时价值会变回数值头的）；
    # 刚打开时旧检查点没有分类头，隐层从数值价值头复制，输出层保持清零
    own = net.state_dict()
    for pre in ("value_hl.", "value_hl_m.", "hl_beta", "value_aux.", "kind_x."):
        if not any(k.startswith(pre) for k in own):
            state = {k: v for k, v in state.items() if not k.startswith(pre)}
    for dst, src in (("value_hl.", "value_mlp."), ("value_hl_m.", "value_mlp_m.")):
        if any(k.startswith(dst) for k in own) and not any(k.startswith(dst) for k in state):
            state.update({dst + "0." + k[len(src) + 2:]: v.clone() for k, v in list(state.items()) if k.startswith(src + "0.")})
    for new, src in _NEW_HEADS.items():
        if src and not any(k.startswith(new) for k in state):
            state.update({new + k[len(src):]: v for k, v in list(state.items()) if k.startswith(src)})
    missing, unexpected = net.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(tuple(_NEW_HEADS)) for k in missing):
        raise RuntimeError(f"权重与网络不符：缺 {missing}，多 {unexpected}")
