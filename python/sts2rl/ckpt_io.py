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

opt_surv, opt_phi, wp_opt 의 상태, PrepState 의 보류분, hl_ratio 는 저장하지 않는다.
발행 파일 sts2rl_<pid>.pt: version, progress, shaping, state 와 조건부 winprob, wp_coef, ema_state, co_state.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import torch
from sts2env.protocol import format_for

from . import features as _features
from .content import CATALOG_VERSION
from .model import ModelConfig, PolicyValueNet
from .model_state import load_state
# 1Z: switch_groups_of 는 optim_setup.py(절편 1C)로 옮겨 갈 이름이다. 전환 때 그쪽에서 임포트한다
# (train 이 이 모듈을 임포트하기 시작하면 아래 줄은 순환 임포트가 된다).
from .train import switch_groups_of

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
    torch.save({"version": version, "progress": progress, "total_steps": total_steps, "phi_steps": phi_steps, "vocab_n": vocab_n, "obs_format": format_for(cfg.character), "state": net.state_dict(),
                "content_names": list(getattr(net, "content_names", ())), "catalog_version": CATALOG_VERSION,
                "opt": opt.adam_state_dict() if hasattr(opt, "adam_state_dict") else opt.state_dict(),     # 免调度时存成普通 Adam 也能载入的样子
                "config": cfg.to_dict(), **(extra or {})}, tmp)
    os.replace(tmp, path)


def load_resume_weights(net, blob):
    if hasattr(net, "value_pub_hl"):
        old = blob["config"]["model"]
        expected = set()
        if "pub_hl" not in switch_groups_of(old):
            expected = {"value_pub_hl." + key for key in net.value_pub_hl.state_dict()}
        missing, unexpected = net.load_state_dict(blob["state"], strict=False)
        if set(missing) != expected or unexpected:
            raise RuntimeError(f"체크포인트 불일치: missing={missing}, unexpected={unexpected}")
    else:
        load_state(net, blob["state"], blob.get("content_names"))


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


def build_teacher(tb: dict, student_mcfg: ModelConfig, device) -> PolicyValueNet:
    """战斗锚定 / 跨架构老师 KL 的冻结老师网络：按老师检查点自己的配置建网（teacher_model_config），
    建网前后保存、恢复 features.ATTEND（PolicyValueNet.__init__ 会改这个全局开关，不能让老师改了学生的组批）；
    局外注意力扩展（macro_attend）必须与学生相同（同一批数据喂两个网络，组批的 attend 只有一个）。
    权重取滑动平均（ema / ema_state，盖在 state 上：滑动平均里没有的 hl_beta 等取 state 的），没有滑动平均时取 state。"""
    t_mcfg = teacher_model_config(tb, student_mcfg)
    if bool(t_mcfg.macro_attend) != bool(student_mcfg.macro_attend):
        raise SystemExit(f"老师检查点的 macro_attend={t_mcfg.macro_attend} 与学生的 macro_attend={student_mcfg.macro_attend} 不同："
                         "两者吃同一批数据，组批的局外注意力扩展只能有一种（决策记录 262）")
    if bool(t_mcfg.xmem_attn) and not bool(student_mcfg.xmem_attn):
        raise SystemExit("메모리 읽기(xmem_attn) 교사에 메모리 없는 학생은 지원하지 않는다: 두 망이 한 배치를 읽고 배치의 mem_* 는 학생 설정을 따른다")
    saved, saved_x = _features.ATTEND, _features.XMEM
    try:
        teacher = PolicyValueNet(t_mcfg)
    finally:
        _features.ATTEND, _features.XMEM = saved, saved_x
    if teacher.cfg.macro_attend != student_mcfg.macro_attend:
        raise SystemExit(f"老师网络 macro_attend={teacher.cfg.macro_attend} 与学生 {student_mcfg.macro_attend} 不一致")
    ema = tb.get("ema") or tb.get("ema_state")
    t_state = {**tb["state"], **ema} if ema else tb["state"]
    load_state(teacher, t_state, tb.get("content_names"))
    return teacher.to(device).eval()
