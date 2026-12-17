"""체크포인트 입출력: 발행, 저장, 재개 가중치 적재, 교사 적재. train.py 에서 옮긴 함수(본문 불변).

스키마(설계서 2.7절). 키 이름·삽입 순서·형식은 옛 코드와의 양방향 핫 리스타트 계약이다.

  키                                          만드는 곳                       읽는 곳
  state                                       net.state_dict() (등록 순서)     재개, 액터, sts2eval, 도구
  opt                                         adam_state_dict()/state_dict()   재개(align_opt_groups)
  opt_sf                                      SF-Adam state_dict()             재개
  muon                                        Muon.state_dict() (이름 색인)     재개
  fh_opt, fh_sd                               융합 Adam, 표준편차 텐서          재개
  ema, sf_x, sf_restart                       지수 평균, 평균점, 재시작 표지     재개, 평가
  winprob, co, co_opt                         부가 모듈(켜졌을 때만)            재개, 액터
  version, progress, total_steps, phi_steps,
  vocab_n, obs_format, content_names,
  catalog_version, config                     스칼라와 cfg.to_dict()           재개, sts2eval, 도구

hazard 모드에서는 opt_surv 도 저장한다. opt_phi, wp_opt 의 상태, PrepState 의 보류분, hl_ratio 는 저장하지 않는다.
발행 파일 sts2rl_<pid>.pt: version, progress, shaping, state 와 조건부 winprob, wp_coef, ema_state, co_state.

재개 수술(`load_resume`, 설계서 4.2절 M4, Wave 2A): train.main() 의 체크포인트 적재 덩이를 본문 순서 그대로 옮긴 것이다.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sts2env.protocol import TokenKind, Zone, format_for

from . import features as _features
from .content import remap_columns
from .model import ModelConfig, PolicyValueNet
from .model_state import checkpoint_content_names, load_state, zero_new_vocab, zero_new_vocab_state
from .optim_setup import align_opt_groups, switch_groups_of
from .vocab_compat import checkpoint_vocab_size, expand_checkpoint, pad_optimizer_rows

# 检查点开始记录词表大小（vocab_n）之前，词表都是 v0.107.1 的 1,873 项
VOCAB_N_LEGACY = 1873


def publish(net, path: Path, version: int, progress: float, shaping: float = 0.0, extra: dict | None = None) -> None:
    """extra：随权重一起发给采集进程的其他内容（胜率势能的模型与系数，决策记录 189）。"""
    tmp = path.with_suffix(".tmp")
    torch.save({"version": version, "progress": progress, "shaping": shaping,
                "state": {k: v.detach().cpu() for k, v in net.state_dict().items()}, **(extra or {})}, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: Path, net, opt, cfg, version: int, progress: float, total_steps: int, phi_steps: int = 0, vocab_n: int = 0,
                    extra: dict | None = None) -> None:
    """先写临时文件再改名：写到一半被终止也不会留下损坏的检查点。vocab_n 为当时的词表大小，游戏更新后据此找出新增的 ID。
    参数里有 NaN、inf 时不存，留着上一份（2026-10-29 第 68,160 版起全成 NaN，崩溃时又把坏模型存了进去，决策记录 173）。"""
    if not params_finite(net):
        print(f"第 {version} 版参数里有非有限值，不保存检查点（保留上一份）", flush=True)
        return
    tmp = path.with_suffix(".tmp")
    torch.save({"version": version, "progress": progress, "total_steps": total_steps, "phi_steps": phi_steps, "vocab_n": vocab_n, "obs_format": cfg.obs_format or format_for(cfg.character), "state": net.state_dict(),
                "content_names": list(getattr(net, "content_names", ())), "catalog_version": cfg.game_version,
                "opt": opt.adam_state_dict() if hasattr(opt, "adam_state_dict") else opt.state_dict(),     # 免调度时存成普通 Adam 也能载入的样子
                "config": cfg.to_dict(), **(extra or {})}, tmp)
    os.replace(tmp, path)


def load_resume_weights(net, blob):
    if hasattr(net, "value_pub_hl"):
        old = blob["config"]["model"]
        expected = set()
        if "pub_hl" not in switch_groups_of(old):
            expected = {"value_pub_hl." + key for key in net.value_pub_hl.state_dict()}
        state = blob["state"]
        # Proposal 3 도메인 계산기: 끈 검사점(v5200_full.pt 등)을 켠 망에 실으면 0 초기화한 dc. 사영만 빠진다(출력 불변)
        if hasattr(net, "dc") and not any(k.startswith("dc.") for k in state):
            expected |= {"dc." + key for key in net.dc.state_dict()}
        elif not hasattr(net, "dc") and any(k.startswith("dc.") for k in state):
            state = {k: v for k, v in state.items() if not k.startswith("dc.")}
            print("재개: 망에 도메인 계산기(domain_calc)가 없어 검사점의 dc. 층을 버린다", flush=True)
        # Rust 전술 계산기: 같은 방식. 켠 망에 tc. 키가 없는 검사점(v8000_dc_full.pt 등)이면 0 초기화한 tc. 사영만 빠지고, 반대 경우(망에 없고 검사점에 있음)는 버린다
        if hasattr(net, "tc") and not any(k.startswith("tc.") for k in state):
            expected |= {"tc." + key for key in net.tc.state_dict()}
        elif not hasattr(net, "tc") and any(k.startswith("tc.") for k in state):
            state = {k: v for k, v in state.items() if not k.startswith("tc.")}
            print("재개: 망에 전술 계산기(tactical_calc)가 없어 검사점의 tc. 층을 버린다", flush=True)
        for name, flag in (("value_aux_v5", "combat_aux_v5"), ("cand_room", "cand_room_head"), ("hp_dist_head", "combat_hp_dist"),
                           ("cx", "char_adapter")):
            if hasattr(net, name) and not old.get(flag):
                expected.update(name + "." + k for k in getattr(net, name).state_dict())
        clone_surv_ooc = False
        if hasattr(net, "surv_head_m") and not any(k.startswith("surv_head_m.") for k in state):
            expected |= {"surv_head_m." + k for k in net.surv_head_m.state_dict()}
            clone_surv_ooc = True
        elif not hasattr(net, "surv_head_m") and any(k.startswith("surv_head_m.") for k in state):
            state = {k: v for k, v in state.items() if not k.startswith("surv_head_m.")}
            print("재개: 망에 비전투 생존 헤드(survival_split_ooc)가 없어 검사점의 surv_head_m. 층을 버린다", flush=True)
        missing, unexpected = net.load_state_dict(state, strict=False)
        if set(missing) != expected or unexpected:
            raise RuntimeError(f"체크포인트 불일치: missing={missing}, unexpected={unexpected}")
        if clone_surv_ooc:
            net.surv_head_m.load_state_dict(net.surv_head.state_dict())
            print("재개: survival_split_ooc 웜스타트 — surv_head 가중치를 surv_head_m으로 복제 초기화", flush=True)
    else:
        load_state(net, blob["state"], blob.get("content_names"))
    if hazard_transition(net, blob):
        from .model import reset_hazard
        reset_hazard(net)
        print("웜스타트 softmax -> hazard: 생존 헤드 4:60행 초기화, opt_surv "
              + ("해당 행만 초기화" if blob.get("opt_surv") else "상태 없음, 새로 시작"), flush=True)


def params_finite(net) -> bool:
    return bool(torch.stack([p.detach().isfinite().all() for p in net.parameters()]).all())


def teacher_model_config(tb: dict, student_mcfg: ModelConfig) -> ModelConfig:
    """老师检查点自己的网络配置（tb["config"]["model"]，只取 ModelConfig 现有的字段）；检查点里没有时退回学生的配置。
    跨架构的老师 KL（架构 1+2 的学生用旧架构的老师热启动）靠它：老师按自己练出来时的结构建网，而不是按学生的。"""
    mc = ((tb.get("config") or {}).get("model")) if isinstance(tb, dict) else None
    if not mc:
        return student_mcfg
    names = {f.name for f in dataclasses.fields(ModelConfig)}
    return ModelConfig(**{k: v for k, v in mc.items() if k in names})


def expand_teacher(tb: dict, t_mcfg: ModelConfig, vocab_size: int) -> tuple[dict, ModelConfig]:
    """교사 검사점의 어휘 표가 학생보다 작으면 학생 크기로 늘린다(안 늘리면 새 ID 가 마지막 행으로 눌린다)."""
    old = checkpoint_vocab_size(tb, t_mcfg.vocab_size)
    if old >= vocab_size:
        return tb, t_mcfg
    return expand_checkpoint(tb, vocab_size, old), dataclasses.replace(t_mcfg, vocab_size=vocab_size)


def build_teacher(tb: dict, student_mcfg: ModelConfig, device) -> PolicyValueNet:
    """战斗锚定 / 跨架构老师 KL 的冻结老师网络：按老师检查点自己的配置建网（teacher_model_config），
    建网前后保存、恢复 features.ATTEND（PolicyValueNet.__init__ 会改这个全局开关，不能让老师改了学生的组批）；
    局外注意力扩展（macro_attend）必须与学生相同（同一批数据喂两个网络，组批的 attend 只有一个）。
    权重取滑动平均（ema / ema_state，盖在 state 上：滑动平均里没有的 hl_beta 等取 state 的），没有滑动平均时取 state。"""
    t_mcfg = teacher_model_config(tb, student_mcfg)
    tb, t_mcfg = expand_teacher(tb, t_mcfg, student_mcfg.vocab_size)
    if bool(t_mcfg.macro_attend) != bool(student_mcfg.macro_attend):
        raise SystemExit(f"老师检查点的 macro_attend={t_mcfg.macro_attend} 与学生的 macro_attend={student_mcfg.macro_attend} 不同："
                         "两者吃同一批数据，组批的局外注意力扩展只能有一种（决策记录 262）")
    if bool(t_mcfg.xmem_attn) and not bool(student_mcfg.xmem_attn):
        raise SystemExit("메모리 읽기(xmem_attn) 교사에 메모리 없는 학생은 지원하지 않는다: 두 망이 한 배치를 읽고 배치의 mem_* 는 학생 설정을 따른다")
    if bool(t_mcfg.domain_calc) and not bool(student_mcfg.domain_calc):
        raise SystemExit("도메인 계산기(domain_calc) 교사에 계산기 없는 학생은 지원하지 않는다: 배치의 glob_dc·cand_dc 는 학생 설정을 따른다")
    if t_mcfg.tactical_calc > student_mcfg.tactical_calc:
        raise SystemExit("전술 계산기(tactical_calc) 교사보다 낮은 스키마의 학생은 지원하지 않는다")
    saved, saved_x, saved_dc, saved_tc = _features.ATTEND, _features.XMEM, _features.DOMAIN_CALC, _features.TACTICAL_CALC
    try:
        from .content import with_catalog
        teacher = with_catalog(PolicyValueNet(t_mcfg), tb.get("catalog_version") or tb.get("config", {}).get("game_version"))
    finally:
        _features.ATTEND, _features.XMEM, _features.DOMAIN_CALC, _features.TACTICAL_CALC = saved, saved_x, saved_dc, saved_tc
    if teacher.cfg.macro_attend != student_mcfg.macro_attend:
        raise SystemExit(f"老师网络 macro_attend={teacher.cfg.macro_attend} 与学生 {student_mcfg.macro_attend} 不一致")
    ema = tb.get("ema") or tb.get("ema_state")
    t_state = {**(tb.get("state") or tb.get("model") or {}), **(ema or {})}
    if not t_state:
        raise ValueError("교사 가중치 누락")
    expected_keys = set(teacher.state_dict().keys())
    t_state = {k: v for k, v in t_state.items() if k in expected_keys or not k.startswith(("surv_head_m.", "hp_dist_head."))}
    load_state(teacher, t_state, tb.get("content_names"))
    return teacher.to(device).eval()


class SlotTeachers(torch.nn.Module):
    """교사를 모두 같은 배치로 호출한다. 슬롯 구성에 따라 텐서 형상이 변하지 않는다."""

    def __init__(self, teachers, indices, compile_each: bool = False):
        super().__init__()
        # -1 슬롯은 첫 번째 교사의 출력을 자리표시자로 두고 손실에서 제외한다.
        self.covered = tuple(i >= 0 for i in indices)
        self.teachers = torch.nn.ModuleList(teachers)
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long), persistent=False)
        self._fwds = [torch.compile(t.forward, dynamic=True) if compile_each else t.forward for t in self.teachers]

    def anchor_mask(self, data, slots, scope):
        """전역 행 순서에서 한 번 계산하고 분산 분할 전 분모와 분할 후 손실에 함께 쓴다."""
        mask = np.asarray(self.covered)[slots]
        if scope != "all":
            macro = _features.macro_rows(_features._pad_header(data.header), data.modes())
            mask &= macro if scope == "macro" else ~macro
        return mask

    @torch.no_grad()
    def forward(self, batch):
        if self.indices.numel() == 1:
            return (self._fwds[0](batch)[0],)
        ids = self.indices.index_select(0, batch["ppo_slot"])
        logits = self._fwds[0](batch)[0]
        for i, fwd in enumerate(self._fwds[1:], 1):
            logits = torch.where((ids == i)[:, None], fwd(batch)[0], logits)
        return (logits,)


def build_slot_teachers(cfg, fast, device):
    paths = [Path(p).expanduser().resolve() if p else None for p in cfg.teacher_paths()]
    indices = {}
    teachers = []
    for path in paths:
        if path is None or path in indices:
            continue
        blob = torch.load(path, map_location="cpu", weights_only=False)
        teacher = build_teacher(blob, cfg.model, device)
        teacher.fast = fast
        teacher.requires_grad_(False)
        indices[path] = len(teachers)
        teachers.append(teacher)
        del blob
    # 6개 다중 교사를 3-GPU DDP에서 개별 torch.compile(dynamic=True)하면 랭크별 비동기 재컴파일 폭풍이 발생하므로,
    # 다중 교사(len > 1)는 eager bf16 + FlashAttention(fast=True) + TeacherLogitCache로 실행한다.
    compile_each = bool(len(teachers) == 1 and getattr(cfg, "learner_compile", False) and torch.device(device).type == "cuda")
    return SlotTeachers(teachers, [indices.get(p, -1) for p in paths], compile_each=compile_each).to(device).eval().requires_grad_(False)


@dataclass
class ResumeState:
    """load_resume 의 결과. 체크포인트가 없으면 기본값(새 학습)이고 blob 은 None 이다.
    blob 은 이후 단계(SF-Adam·Muon·승률 망·결과 헤드·fh_opt 의 상태, sf_restart 표지)가 읽는다. 옵티마이저는 담지 않는다
    (SF-Adam 전환 전의 Adam 이 남으면 verify_ownership 의 표 밖 옵티마이저 검사에 걸린다)."""
    progress: float
    version: int = 0
    total_steps: int = 0
    phi_steps: int = 0
    warmup_left: int = 0        # 重新建立优化器后逐步升学习率还剩几次更新
    blob: dict | None = None
    cn_remap: Callable | None = None        # 换了内容目录时内容先验各列的对齐函数
    ema_loaded: dict | None = None


def load_resume(net, opt, groups: list, cfg, ckpt: Path, device, vocab_n: int) -> ResumeState:
    """재개 수술(설계서 4.2절 M4). ckpt 가 있으면: 가중치 적재 → EMA 정렬 → 어휘·관측 형식 행 0 처리 → align_opt_groups →
    opt.load_state_dict → Adam 모멘트 모양 보정 → 학습률을 설정값으로 재설정 → 진행 스칼라. 없으면 기본값(새 학습).
    opt 는 1단계 주 Adam(build_adam), groups 는 plan.param_groups(net). 본문은 옛 train.main() 그대로다."""
    rs = ResumeState(progress=cfg.progress_init)
    if not ckpt.exists():
        if cfg.init_weights_from:
            from .transfer import init_weights
            init_weights(net, cfg)
            rs.warmup_left = cfg.opt_warmup
            # blob=None 유지. M5는 새 옵티마이저를 만들고 M6은 이 망에서 EMA를 복제한다.
        return rs
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    # 어휘 표를 늘려 이어 학습(웜스타트): 가중치·EMA 는 여기서, 옵티마이저 모멘트는 적재 뒤에 늘린다. 줄이면 ValueError
    old_size = checkpoint_vocab_size(blob, net.cfg.vocab_size)
    if old_size != net.cfg.vocab_size:
        blob = expand_checkpoint(blob, net.cfg.vocab_size, old_size)
        print(f"어휘 표 확장 {old_size} → {net.cfg.vocab_size} 행: 기존 행은 그대로, 새 행은 0", flush=True)
    # 换了游戏版本（内容目录）时，内容先验的列按特征名对齐（content.remap_columns）；权重、Adam 的矩、Muon 的动量、滑动平均都要对齐
    cn_old = checkpoint_content_names(net, blob["state"].get("content_proj.weight"), blob.get("content_names"))
    cn_remap = (lambda t: remap_columns(t, cn_old, net.content_names)[0]) if cn_old is not None and cn_old != net.content_names else None
    load_resume_weights(net, blob)
    ema_loaded = blob.get("ema") or blob.get("ema_state")
    if ema_loaded and hazard_transition(net, blob):
        ema_loaded = dict(ema_loaded)
        for key, p in net.surv_head[-1].named_parameters():
            name = "surv_head.2." + key
            if name in ema_loaded:
                ema_loaded[name] = torch.cat((ema_loaded[name][:4], p.detach()[4:]))
    if ema_loaded and hasattr(net, "surv_head_m") and not any(k.startswith("surv_head_m.") for k in ema_loaded):
        ema_loaded = dict(ema_loaded)
        for k in net.surv_head_m.state_dict():
            src = "surv_head." + k
            if src in ema_loaded:
                ema_loaded["surv_head_m." + k] = ema_loaded[src].clone()
    if cn_remap is not None and ema_loaded is not None and "content_proj.weight" in ema_loaded:
        ema_loaded = {**ema_loaded, "content_proj.weight": cn_remap(ema_loaded["content_proj.weight"])}
        print("滑动平均权重：内容先验的列按特征名对齐", flush=True)
    old_n = blob.get("vocab_n") or VOCAB_N_LEGACY
    if old_n < vocab_n:
        n_unk = zero_new_vocab(net, old_n, vocab_n)
        blob["new_vocab_rows"] = (old_n, vocab_n)     # 옵티마이저 상태의 같은 행은 적재 뒤에(여기와 finish_optimizers)
        # 滑动平均权重同样处理（2026-11-13 补：原来只清了当前参数，滑动平均里这些行还是建网时的随机值，要约 1/(1−衰减) 版才衰减掉）
        if ema_loaded is not None:
            zero_new_vocab(ema_loaded, old_n, vocab_n)
        print(f"词表 {old_n} → {vocab_n} 项：新增 ID 的嵌入行已清零（滑动平均同样处理）"
              + (f"，其中旧版就有、当时记 <unk> 的 {n_unk} 个改取 <unk> 那一行（涅奥开局的遗物选项等，model.WAS_UNK_PREFIXES）" if n_unk else ""), flush=True)
    if cfg.route_summary and not (blob.get("config") or {}).get("route_summary"):
        # 刚打开路线摘要：这种记录类型以前没出现过，类型嵌入那一行清零，减小上线时的扰动
        with torch.no_grad():
            net.kind_emb.weight[int(TokenKind.ROUTE_SUMMARY)].zero_()
        print("打开路线摘要：记录类型 14 的嵌入行已清零", flush=True)
    if blob.get("obs_format", 8) < 9:
        # 观测格式版本 9 新增“升级预览”区域（12），以前没出现过：区域嵌入那一行清零，减小上线时的扰动
        with torch.no_grad():
            net.zone_emb.weight[int(Zone.UPGRADE_PREVIEW)].zero_()
        print("观测格式升到版本 9：区域 12 的嵌入行已清零", flush=True)
    if blob.get("obs_format", 8) < 14:
        # 观测格式升到版本 14：打出牌堆（区域 9）里正在结算的牌以前不输出，区域嵌入那一行从没练过，清零减小上线时的扰动
        with torch.no_grad():
            net.zone_emb.weight[int(Zone.PLAY)].zero_()
        print("观测格式升到版本 14：区域 9（打出牌堆）的嵌入行已清零", flush=True)
    if blob.get("obs_format", 8) < 18:
        # 观测格式升到版本 18（决策记录 210）：奖励分组的区域 13–15 以前没出现过，区域嵌入那几行清零，减小上线时的扰动
        with torch.no_grad():
            for z in (Zone.REWARD_GROUP1, Zone.REWARD_GROUP2, Zone.REWARD_GROUP3):
                net.zone_emb.weight[int(z)].zero_()
        print("观测格式升到版本 18：区域 13–15（奖励分组）的嵌入行已清零", flush=True)
    if blob.get("obs_format", 8) < 11:
        # 观测格式升到版本 11：新记录类型 15（战斗计数）以前没出现过，类型嵌入那一行清零，上线时输出与版本 10 相同
        with torch.no_grad():
            net.kind_emb.weight[int(TokenKind.COMBAT_STAT)].zero_()
        print("观测格式升到版本 11：记录类型 15 的嵌入行已清零", flush=True)
    if "opt" in blob:
        om = (blob.get("config") or {}).get("model") or {}
        old_x = switch_groups_of(om)
        new_x = switch_groups_of(cfg.model.__dict__)
        sd = align_opt_groups(blob["opt"], old_x, new_x, [len(g) for g in groups])
        opt.load_state_dict(sd)
        pad_optimizer_rows(opt, net)
        if "new_vocab_rows" in blob:
            zero_new_vocab_state(opt, net, *blob["new_vocab_rows"])
        # 参数比检查点里的宽（内容先验追加了特征列，决策记录 180）：Adam 的一、二阶矩按新形状补 0；
        # 换了游戏版本时内容先验的列按特征名对齐（cn_remap，v0.113.0 起）
        for p in net.parameters():
            st = opt.state.get(p)
            for k in ("exp_avg", "exp_avg_sq"):
                if st and k in st and st[k].shape != p.shape and st[k].dim() == p.dim() and st[k].shape[0] == p.shape[0]:
                    if cn_remap is not None and p is net.content_proj.weight:
                        st[k] = cn_remap(st[k]).contiguous()
                        print(f"优化器状态 {tuple(st[k].shape)}：{k} 按特征名对齐", flush=True)
                    elif st[k].shape[1] < p.shape[1]:
                        st[k] = torch.cat([st[k], st[k].new_zeros(p.shape[0], p.shape[1] - st[k].shape[1])], 1)
                        print(f"优化器状态 {tuple(st[k].shape)}：{k} 按新形状补 0", flush=True)
                    else:       # 关掉后来追加的内容先验列（决策记录 264）：截掉最后几列
                        st[k] = st[k][:, :p.shape[1]].contiguous()
                        print(f"优化器状态 {tuple(st[k].shape)}：{k} 截掉多出的列", flush=True)
    else:
        # 模型扩容后的检查点（tools/grow_model.py）不带优化器状态：全新的 Adam 头几步步子偏大，先从一成学习率逐步升上去
        rs.warmup_left = cfg.opt_warmup
        print(f"检查点不带优化器状态（模型扩容）：重新建立优化器，前 {rs.warmup_left} 次更新学习率从一成逐步升到 {cfg.lr}", flush=True)
    # 优化器状态里带着上次的学习率，载入后会盖掉配置：按配置重设，改 lr 的分叉才真正生效（2026-10-26 降学习率前发现）
    for g in opt.param_groups:
        if g["lr"] != cfg.lr:
            print(f"学习率 {g['lr']} → {cfg.lr}（按配置）", flush=True)
        g["lr"] = cfg.lr
    rs.version, rs.progress, rs.total_steps = blob["version"], blob["progress"], blob["total_steps"]
    if "transfer_warmup_left" in blob:
        rs.warmup_left = min(cfg.opt_warmup, blob["transfer_warmup_left"])
    rs.phi_steps = blob.get("phi_steps", 0)
    print(f"从检查点继续：版本 {rs.version}，进度 {rs.progress:.2f}，已用 {rs.total_steps} 步，打分头已训练 {rs.phi_steps} 步", flush=True)
    rs.blob, rs.cn_remap, rs.ema_loaded = blob, cn_remap, ema_loaded
    return rs


def hazard_transition(net, blob):
    old = blob.get("config", {}).get("model", {})
    return (net.cfg.survival_head and net.cfg.survival_mode == "hazard"
            and old.get("survival_mode", "softmax") == "softmax")


def restore_surv(net, opt_surv, blob):
    if opt_surv is None or not blob or not blob.get("opt_surv"):
        return
    saved = blob["opt_surv"]
    saved_n = sum(len(g["params"]) for g in saved.get("param_groups", ()))
    cur_n = sum(len(g["params"]) for g in opt_surv.param_groups)
    if saved_n == cur_n:
        opt_surv.load_state_dict(saved)
    elif saved_n > 0 and cur_n > saved_n and len(saved.get("param_groups", ())) == 1 and len(opt_surv.param_groups) == 1:
        # surv_head(4개) → surv_head + surv_head_m(8개) 확장 재개: 앞쪽 surv_head 옵티마이저 상태만 승계하고 새 헤드는 초기화한다.
        params = opt_surv.param_groups[0]["params"]
        for i in range(saved_n):
            if i in saved["state"]:
                opt_surv.state[params[i]] = {
                    k: (v.to(params[i].device).clone() if torch.is_tensor(v) else v)
                    for k, v in saved["state"][i].items()
                }
        print(f"opt_surv 확장 재개: 기존 {saved_n}개 상태 승계, 신규 {cur_n - saved_n}개 초기화", flush=True)
    else:
        print(f"opt_surv 파라미터 수 불일치({saved_n} → {cur_n}): opt_surv 상태를 새로 시작한다", flush=True)
        return
    if hazard_transition(net, blob):
        heads = [net.surv_head] + ([net.surv_head_m] if hasattr(net, "surv_head_m") else [])
        for h in heads:
            for p in h[-1].parameters():
                for v in opt_surv.state.get(p, {}).values():
                    if torch.is_tensor(v) and v.shape == p.shape:
                        v[4:].zero_()


INFER_DROP_KEYS = frozenset({
    "opt", "muon", "fh_opt", "opt_surv", "opt_phi", "opt_co", "opt_bv", "opt_wp",
    "ema", "sf_x", "ema_state",
})


def extract_infer_checkpoint(blob: dict, weights: str = "sf_x", *, validate: bool = True) -> dict:
    """풀 체크포인트(latest.pt / v*_full.pt)에서 추론 전용 체크포인트를 안전하게 추출한다.

    옵티마이저·EMA 버퍼 키(INFER_DROP_KEYS)만 제거하고 config·obs_format·content_names·
    catalog_version 등 평가 계약 메타데이터를 모두 보존하며, validate=True일 때
    EvalContract.from_checkpoint로 즉시 계약 검증을 통과시킨다.
    """
    if "state" not in blob or not isinstance(blob["state"], dict):
        raise KeyError("체크포인트에 state 딕셔너리가 없다")
    if weights not in ("auto", "sf_x", "ema", "state"):
        raise ValueError(f"지원하지 않는 weights={weights!r} (auto|sf_x|ema|state)")
    net_sd = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in blob["state"].items()}
    if weights == "auto":
        src_key = "sf_x" if isinstance(blob.get("sf_x"), dict) else ("ema" if isinstance(blob.get("ema"), dict) else None)
    elif weights in ("sf_x", "ema"):
        if not isinstance(blob.get(weights), dict):
            raise KeyError(f"요청한 weights={weights!r} 가 체크포인트에 없다")
        src_key = weights
    else:
        src_key = None
    if src_key is not None:
        for k, v in blob[src_key].items():
            if k in net_sd:
                net_sd[k] = v.detach().cpu().clone() if torch.is_tensor(v) else v
    out = {k: v for k, v in blob.items() if k not in INFER_DROP_KEYS and k != "state"}
    out["state"] = net_sd
    if validate:
        from sts2eval.contract import EvalContract
        EvalContract.from_checkpoint(out)
    return out
