"""学习主循环：启动采集进程，收集轨迹，做 PPO 更新，发布权重，记录指标，存检查点。

  ../.venv/bin/python -I -m sts2rl.train --actors 2 --envs-per-actor 6 --total-steps 2000000
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import multiprocessing as mp
import os
import queue
import shutil
import signal
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from sts2env.protocol import FORMAT_VERSION, DecisionKind, TokenKind, Zone, format_for

import gc
import gc as _gc_mod
import threading

from .actor import DECK_BINS, MODE_COMBAT, MODE_RUN, deck_bin, merge_counts, run_actor
from .evaluator import run_evaluator
from .resources import cpu_thread_budget, start_sampler
from .solver_pool import LabelStats
from .config import TrainConfig
from .distill import DistillBuffer
from .features import Ragged, collate_ragged, dedup_mode, dedup_rows, set_dedup
from .vocab_compat import vocab_target_size
from .greedy import rep_actions
from .catalog import Catalog
from . import features as _features
from . import confident_keep
from .model import CO_POT_SLOTS, SURV_BINS, SURV_MILESTONES, CombatOutcomeHeads, ModelConfig, PolicyValueNet, batch_tensors, batch_to, cand_attn_meta, checkpoint_content_names, load_state, packed_learner_layout, packed_meta, unified_packed_meta, use_tf32, zero_new_vocab
from .ddp_learner import public_hl_loss
from .content import CATALOG_VERSION, remap_columns
from .muon import Muon, select as muon_select
from .search_kl import kl_loss as search_kl_loss
from .schedulefree import AdamScheduleFree
from . import winprob_online as wpo
from .advantage import (  # noqa: F401  (설계서 4.2절: 옮긴 이름의 다시 내보내기)
    explained_variance, fight_cuts, fight_end_center, fight_spans, gae, gae_macro, group_release, macro_defer, survival_label,
)
from .optim_step import clip_groups_, guarded_step, skip_step  # noqa: F401
from .shm_batch import (  # noqa: F401
    SHM_ALIGN, SHM_MIN_BYTES, SHM_PREFIX, _aligned, _BatchArena, _copy_jobs, _shm_collect, _shm_release, _shm_restore, _shm_unlink_name,
    _ShmRef, _write_columns, pack_fields,
)
from .minibatch import HOST_ONLY_KEYS, batch_needs, minibatches  # noqa: F401
from .stats_fuse import make_stats_fns
from .prep import (  # noqa: F401
    DIAG_ANCIENT, DIAG_COLS, DIAG_COMBAT, DIAG_COMBAT_F, DIAG_N, DIAG_SINGLE, LAG_BINS, REMOTE_RANK0, Feeder, PrepCancelled, PrepPipeline,
    PreparedBatch, PrepState, _get_item, collect_and_prep, cur_key, dedup_fix_actions, intake_stats,
)
from .traj_transport import TrajSock
from .prep_worker import (  # noqa: F401
    TRAJ_FLAG_KEYS, TRAJ_STEP_KEYS, PrepProcessPipeline, TrajSummaries, _encode_trajs, _prep_proc_main, pack_batch, slim_summary, slim_traj,
    unpack_batch,
)
from .ppo_step import (  # noqa: F401
    TeacherLogitCache, anchor_loss, chosen_cand_rows, future_label_stats, hl_consts, hl_target, hp_dist_loss, hp_dist_stats,
    risk_loss, room_predictions, update_future_scale,
)
from .train_stats import _HEAD_PREFIX, _health_groups, grad_decomp_report, grad_decomp_step, macro_diag  # noqa: F401
from .train_stats import build_record
from .aux_phases import PHI_BINS, phi_holdout, phi_update, ppg_aux_phase, surv_update  # noqa: F401
from .aux_phases import AuxResult, aux_steps, distributed_hazard_features  # noqa: F401
from .optim_setup import SWITCH_GROUPS, align_opt_groups, switch_groups_of  # noqa: F401
from .optim_setup import (
    FH, audit_first_version, build_adam, build_fh_opt, build_muon, build_opt_surv, build_sf_adam, finish_optimizers, plan_ownership, restore_fh_opt, warmup_v5,
    snapshot_steps, value_side_params, verify_ownership,
)
from .ckpt_io import (  # noqa: F401
    VOCAB_N_LEGACY, build_teacher, load_resume, load_resume_weights, params_finite, publish, save_checkpoint, teacher_model_config,
)


class _Releaser:
    """L2-b（2026-12-07，Fable 5.2 训练提速报告 4.2 节）：上一批大数组的最后引用交给这个后台线程放。
    组批进程送来的批是 /dev/shm 上的视图，最后一个引用放掉时 munmap 约 160 万页（6.5 GB）；在主线程里这一下就卡在版本之间。
    mmap 对象释放时 munmap 不占 GIL，放在这里与下一批的准备、PPO 重叠。drop(bag)：bag 是一个列表，调用方先把自己的名字都清掉再交来，
    这里 clear() 时就是最后的引用。只影响内存什么时候还回去，不影响任何数值。守护线程；close() 把剩下的放完再退出。"""

    def __init__(self):
        self.q = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, daemon=True, name="releaser")
        self.thread.start()

    def _run(self) -> None:
        while True:
            bag = self.q.get()
            if bag is None:
                return
            bag.clear()
            del bag

    def drop(self, bag: list) -> None:
        self.q.put(bag)

    def close(self, timeout: float = 30.0) -> None:
        if self.thread.is_alive():
            self.q.put(None)
            self.thread.join(timeout)


_GC2 = [0, 0.0]         # gen-2 回收的次数与累计秒数（L2-c / P-4，只记录）
_gc2_start = [0.0]


def _gc_watch(phase: str, info: dict) -> None:
    if info.get("generation") == 2:
        if phase == "start":
            _gc2_start[0] = time.perf_counter()
        else:
            _GC2[0] += 1; _GC2[1] += time.perf_counter() - _gc2_start[0]


gc.callbacks.append(_gc_watch)


# F0-d 자리표시자(설계서 4.7절): 다시 대입되는 정수 전역은 쓰는 모듈(prep_worker.py)에만 둔다. 기준선 이름공간 호환용이고 읽는 곳이 없다.
_pipe_seq = 0


# ---------------------------------------------------------------- main() 준비 구간(설계서 4.2절 Wave 2A)
# main() 의 M1–M7 을 "입력을 인자로 받고 결과를 돌려주는 함수"로 뺐다. 본문과 문장 순서는 옛 main() 그대로다. 지켜야 하는 순서(부록 D):
#   torch 난수  manual_seed → 학생 망(build_net) → 교사 망(load_teacher) → 승률 망 → 결과 헤드(build_side_models, rank 0)
#   DDP 집합   (교사가 있으면 barrier, load_teacher) → check_layout → broadcast_module(net) → broadcast_module(teacher)  (main)
#   옵티마이저 Adam·opt_phi(build_adam) → SF-Adam·Muon(finish_optimizers) → wp_opt·co_opt(build_side_models) → fh_opt(restore_fh_opt)
#             → opt_surv(rank 0, start_runtime 안의 옛 자리: 생존 버퍼 뒤, t_last·조립 파이프라인 앞) → 시작 단언(verify_ownership)
# 학습 루프가 다시 대입하는 스칼라·버퍼와 클로저(shaping, wp_coef, wp_state, pub_extra, ck_extra, terminate)는 main() 의 지역에 남는다.
# start_runtime 과 build_side_models 는 이 모듈에 둔다: 테스트·게이트가 sts2rl.train 의 run_actor / collect_and_prep / start_sampler 를
# 바꿔 끼우고(이 모듈 전역으로 해석돼야 한다), wp_opt·co_opt 생성 위치는 test_optim_ownership 의 정적 허용 목록(train.py)이다.


def parse_entry(argv):
    """M1 진입(cfg 를 받지 않은 CLI 경로): (cfg, device, launch). launch 가 None 이 아니면 main 이 곧바로 return launch(cfg) 한다
    (여러 학습 장치: ddp.launch 가 랭크 프로세스를 띄우고 각 랭크가 main(cfg=…, rank=…, pipe=…) 로 다시 들어온다)."""
    cfg = TrainConfig.from_args(argv)
    if "," in cfg.learner_device:
        from .ddp import launch, learner_devices
        if not (cfg.grad_decomp or cfg.search_kl_coef):
            return cfg, None, launch
        cfg.learner_device = str(learner_devices(cfg.learner_device)[0])
        print(f"grad_decomp/search_kl uses one learner on {cfg.learner_device}", flush=True)
    return cfg, torch.device(cfg.learner_device), None


def check_entry(cfg) -> str:
    """M1 검증과 동작 중복 제거 모드 설정. 돌려주는 dd 는 set_dedup 의 결과(수집·조립 쪽에 넘긴다)."""
    try:
        cfg.check_slots()
        cfg.check_confident()       # 제안 5 K 암: confident_keep은 1.0 또는 1/k(k >= 2 정수), 범위 밖 손실과 동시 사용 금지(코드에서 직접 만든 cfg도 시작 시 한 번 검증)
    except ValueError as e:
        raise SystemExit(str(e))
    if cfg.traj_transport not in ("queue", "sock"):
        raise SystemExit(f"traj_transport 는 queue / sock 중 하나여야 한다(지금 {cfg.traj_transport!r})")
    if cfg.traj_transport == "sock" and not sys.platform.startswith("linux"):
        raise SystemExit("traj_transport=sock 은 리눅스에서만 쓴다(Unix 소켓의 추상 이름공간)")
    if cfg.value_probe and (cfg.value_probe_every < 1 or cfg.value_probe_grad_every < 1 or cfg.value_probe_samples < 1
                            or not 0 <= cfg.value_probe_episode_frac <= 1 or cfg.value_probe_max_gb <= 0):
        raise SystemExit("价值诊断的频率、样本数、空间上限须为正，整局抽样比例须在 [0,1]")
    if any(any(float(x) > 0 for x in (v or {}).values()) for v in (cfg.combat_explore or {}).values()) and not cfg.explore_offpolicy:
        raise SystemExit("combat_explore 要求 explore_offpolicy 为开（改选的步要按行为分布 μ 算比率，决策记录 238）")
    if (cfg.obs_format or format_for(cfg.character)) >= 20 and cfg.model.n_zones < 19:
        raise SystemExit(f"{cfg.character} 的帧是观测格式 {(cfg.obs_format or format_for(cfg.character))}，已知牌堆顶在区域 16–18：model.n_zones 要不小于 19（现在 {cfg.model.n_zones}）")
    # 动作去重（config.action_dedup）：本进程（PPO、PPG、搜索 KL、蒸馏、价值诊断）的组批都按这个模式；采集进程、评测进程各自按同一份配置设
    dd = set_dedup(dedup_mode(cfg.action_dedup, cfg.action_dedup_scope))
    if dd != "off":
        print(f"动作去重：打开（范围 {dd}），重复候选不进候选打分、概率为 0", flush=True)
    return dd


def build_net(cfg, device):
    """M2 학생 망(torch 난수 ①: 호출 전에 main 이 manual_seed 를 건다)과 미니배치 전방(fwd). (net, fwd)."""
    from .content import with_catalog
    net = with_catalog(PolicyValueNet(cfg.model), cfg.game_version).to(device)
    net.fast = cfg.learner_fast and device.type == "cuda"
    # PPO 小批循环里的前向（learner_compile 时编译；参数与 net 共用，存检查点、牌组打分仍走 net）
    # forward_all 多给分类价值头、辅助头的输出（决策记录 261）
    if cfg.learner_compile and device.type == "cuda":
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = 8       # 32 在 torch 2.11+ 上会连环重编译（每次新形状都编），8 足够覆盖实际的形状种类
        torch.fx.experimental._config.use_duck_shape = False
        if hasattr(torch._inductor.config.triton, "mix_order_reduction"):
            torch._inductor.config.triton.mix_order_reduction = False
    fwd = torch.compile(net.forward_all, dynamic=True) if cfg.learner_compile and device.type == "cuda" else net.forward_all
    return net, fwd


def load_teacher(cfg, net, run_dir: Path, device, rank: int, distributed: bool):
    """M2 전투 고정(决策记录 267)의 동결 교사 망(torch 난수 ②). combat_anchor_coef ≤ 0 이면 None.
    순서: (rank 0) latest.pt → 교사 파일 복사 → (DDP) barrier → 존재 확인 → 생성. 교사 방송은 main 이 check_layout·학생 방송 뒤에 한다."""
    teacher = None      # 战斗锚定（决策记录 267）：冻结的老师网络，只做前向
    if cfg.combat_anchor_coef > 0:
        if cfg.anchor_ckpts:
            from .ckpt_io import build_slot_teachers
            return build_slot_teachers(cfg, net.fast, device)
        if not cfg.combat_anchor_ckpt:
            raise SystemExit("combat_anchor_coef > 0 要给 combat_anchor_ckpt")
        if rank == 0 and not Path(cfg.combat_anchor_ckpt).exists() and (run_dir / "latest.pt").exists():
            # 第一次打开时把续训的检查点存成老师（就是上线那一刻的网络）；之后重启沿用这份，不再覆盖
            shutil.copyfile(run_dir / "latest.pt", cfg.combat_anchor_ckpt)
            print(f"战斗锚定：老师文件不存在，已把 {run_dir / 'latest.pt'} 存成 {cfg.combat_anchor_ckpt}", flush=True)
        if distributed:
            from . import ddp
            ddp.dist.barrier()
        if not Path(cfg.combat_anchor_ckpt).exists():
            raise SystemExit(f"combat_anchor_ckpt 不存在：{cfg.combat_anchor_ckpt}")
        tb = torch.load(cfg.combat_anchor_ckpt, map_location="cpu", weights_only=False)
        teacher = build_teacher(tb, cfg.model, device)
        teacher.fast = net.fast
        for q in teacher.parameters():
            q.requires_grad_(False)
        print(f"战斗锚定：老师为 {cfg.combat_anchor_ckpt}（第 {tb.get('version')} 版），系数 {cfg.combat_anchor_coef}"
              f"（老师架构 unified_cand={teacher.cfg.unified_cand}、cand_attn={teacher.cfg.cand_attn}；学生 unified_cand={cfg.model.unified_cand}、cand_attn={cfg.model.cand_attn}）", flush=True)
        del tb
    return teacher


def build_search_kl(cfg, net, device):
    """M2 搜索标签的 KL 辅助损失（2026-11-17 训练中用搜索的试点，sts2rl/search_kl.py）；默认关. (skl, skl_compiled)."""
    skl = None
    skl_compiled = [cfg.search_kl_compiled]     # 标签批的前向走编译的 fwd（出错时改成 False，退回 net.forward_all）
    if cfg.search_kl_coef > 0:
        if not cfg.search_kl_dir:
            raise SystemExit("search_kl_coef > 0 要给 search_kl_dir")
        from .search_kl import SearchKL
        skl = SearchKL(cfg.search_kl_dir, cfg.search_kl_batch, cfg.search_kl_buffer, cfg.search_kl_max_age, cfg.search_kl_min,
                       packed=net.fast, device=device, seed=cfg.seed, cand_attn=cfg.model.cand_attn,
                       unified_cand=cfg.model.unified_cand, **batch_needs(cfg.model))     # 标签批只有学生读
        print(f"搜索 KL：标签目录 {cfg.search_kl_dir}，系数 {cfg.search_kl_coef}，每小批 {cfg.search_kl_batch} 个，缓冲 {cfg.search_kl_buffer}，"
              f"最长 {cfg.search_kl_max_age} 版，至少 {cfg.search_kl_min} 个才加", flush=True)
    return skl, skl_compiled


@dataclass
class SideModels:
    """build_side_models 의 결과. 학습 루프가 다시 대입하는 wp_steps·wp_rounds 는 main 이 지역으로 받는다."""
    wp_net: object = None
    wp_opt: object = None
    wp_steps: int = 0
    wp_rounds: int = 0
    ema: dict | None = None
    co: object = None
    co_opt: object = None


def build_side_models(cfg, net, blob, ema_loaded, device, rank: int) -> SideModels:
    """M6 부가 모델(finish_optimizers 뒤): 승률 망(rank 0, torch 난수 ③) → EMA(sf_restart 뒤의 net 에서) → 결과 헤드(rank 0, torch 난수 ④).
    blob 은 재개 체크포인트(없으면 None), ema_loaded 는 load_resume 이 정렬한 체크포인트의 ema. 본문은 옛 main() 그대로다."""
    sm = SideModels()
    # 胜率势能（决策记录 189）：胜率小模型在学习进程里与主模型一起在线训练（只训通关头，标签为训练整局最后是否通关），
    # 随权重发给采集进程；采集进程按 Φ = wp_coef × 预测通关概率 给整局做势能塑形。检查点里有就接着练，否则从离线模型（wp_init）开始
    if rank == 0 and cfg.wp_shaping > 0:
        wb = blob.get("winprob") if blob is not None else None
        init = wb or (torch.load(os.path.expanduser(cfg.wp_init), map_location="cpu") if cfg.wp_init and os.path.exists(os.path.expanduser(cfg.wp_init)) else None)
        wp_net = wpo.build((init or {}).get("args")).to(device)
        if init:
            wp_net.load_state_dict(init["model"])
        wp_steps = (wb or {}).get("steps", 0)
        wp_rounds = (wb or {}).get("rounds", wp_steps)      # 训练过的更新次数（升系数按它算）；旧检查点每次更新只训一步，同步数
        wp_opt = torch.optim.AdamW(wp_net.parameters(), lr=cfg.wp_lr, weight_decay=0.01)
        print(f"胜率势能：模型{'接着检查点' if wb else ('从离线模型 ' + cfg.wp_init) if init else '从头'}，已在线训练 {wp_steps} 步", flush=True)
        sm.wp_net, sm.wp_opt, sm.wp_steps, sm.wp_rounds = wp_net, wp_opt, wp_steps, wp_rounds
    # 参数的指数滑动平均（决策记录 223）：续训时接着检查点里的 ema，形状对不上的（模型改过）从当前参数起
    if cfg.ema_decay > 0:
        sm.ema = {k: (ema_loaded[k].to(device=v.device, dtype=torch.float32) if ema_loaded is not None and k in ema_loaded and ema_loaded[k].shape == v.shape
                      else v.detach().float().clone()) for k, v in net.state_dict().items() if torch.is_floating_point(v) and k != "hl_beta"}
        print(f"滑动平均权重：衰减 {cfg.ema_decay}，{'接着检查点里的' if ema_loaded is not None else '从当前参数起'}", flush=True)
    # 跳过稳赢战斗的结果头（config.co_heads，model.CombatOutcomeHeads）：单独的模块与 Adam，读主干的 detach 副本，不影响策略与价值的学习；
    # 随检查点保存（co、co_opt）、随权重文件发给采集进程（co_state）。检查点里没有时用 co_init 的头作初值（tools/combat_model.py 训好的冻结主干模型）
    if cfg.co_heads and cfg.model.shared_id_emb:
        raise SystemExit("co_heads는 net.id_emb를 직접 읽는다: 공유 ID 표(shared_id_emb)와 함께 쓸 수 없다")
    if cfg.survival_coef > 0 and not cfg.model.survival_head:
        raise SystemExit("survival_coef > 0에는 model.survival_head=True가 필요하다")
    try:
        cfg.check_surv_det()
    except ValueError as e:
        raise SystemExit(str(e))
    if rank == 0 and cfg.co_heads:
        co = CombatOutcomeHeads(cfg.model.d).to(device)
        co_opt = torch.optim.Adam(co.parameters(), lr=cfg.co_lr)
        if blob is not None and blob.get("co"):
            co.load_state_dict(blob["co"])
            if blob.get("co_opt"):
                co_opt.load_state_dict(blob["co_opt"])
            print("结果头：接着检查点里的", flush=True)
        elif cfg.co_init:
            init = torch.load(cfg.co_init, map_location="cpu", weights_only=False)["state"]
            co.load_state_dict({k: v for k, v in init.items() if k.startswith(("hp.", "pot."))})
            print(f"结果头：初值取自 {cfg.co_init}", flush=True)
        else:
            print("结果头：从随机初值起", flush=True)
        sm.co, sm.co_opt = co, co_opt
    return sm


class Runtime(NamedTuple):
    """start_runtime 의 결과(rank 0). 필드 이름은 main() 이 받아 쓰는 지역 이름 그대로이고, main 은 이 순서대로 풀어 받는다."""
    stop: object
    actors: list
    feeder: object
    bridge: object
    sampler_stop: object
    value_probe: object
    started_at: float
    log: object
    recent: deque
    label_stats: object
    distill: object
    phi_buf: deque
    surv_buf: deque
    opt_surv: object
    ppg_buf: list
    t_last: float
    steps_since: int
    card_acc: dict
    collect_and_prep: object
    prep_pipe: object


def start_runtime(cfg, run_dir: Path, weights_path: Path, version: int, dd: str, *, net, plan, want_wp: bool, want_fh: bool,
                  want_co: bool) -> Runtime:
    """M7 rank 0 런타임(첫 발행 뒤): 수집 큐와 액터·평가 프로세스, 취수 스레드, 두 기계 협동 브리지, 자원 표본기, 가치 진단,
    기록 파일, 학습 쪽 버퍼, 생존 헤드 옵티마이저(opt_surv), 수집·조립 파이프라인. 본문은 옛 main() 그대로다(run_actor·collect_and_prep
    등은 이 모듈 전역으로 해석). opt_surv 도 옛 자리(생존 버퍼 바로 뒤, t_last 와 조립 파이프라인 앞)에서 만든다."""
    if cfg.async_prep_proc and cfg.bridge_port:
        raise SystemExit("async_prep_proc 不能与 bridge_port（双机协同）同时用：远程轨迹进的是主进程里的取数缓冲，组批进程拿不到；"
                         "请改用 async_prep（线程版）或关掉 async_prep_proc")
    ctx = mp.get_context("spawn")
    # 反压：队列按“约 1.5 批”的轨迹数设上限（战斗平均约 16 步）；学习跟不上时采集进程阻塞，而不是产生过旧的数据
    # 双机协同时本机轨迹要过两级队列（这里与取数线程的缓冲），远程的只过缓冲一级，本机的因此排得更久、更容易过旧（决策记录 196、197）：
    # local_queue_items 给出时这一级只留这么多条，本机轨迹基本只在缓冲里排队
    q_items = max(64, int(cfg.queue_steps * cfg.batch_steps / cfg.queue_item_steps))
    q_cap = cfg.local_queue_items if cfg.bridge_port and cfg.local_queue_items else q_items
    # traj_transport = "sock": 큐 대신 수집 프로세스마다의 Unix 소켓(sts2rl/traj_transport.py). 받는 쪽은 취수 스레드(Feeder)가 연다
    out_q = TrajSock() if cfg.traj_transport == "sock" else ctx.Queue(maxsize=q_cap); stop = ctx.Event()
    # 采集进程共用的推理进程（config.actor_infer_server）：先开、等都在监听，采集进程 rank 连第 rank % 个数 个；不开时采集进程的参数与原来相同
    infer_procs, infer_socks = [], []
    if cfg.actor_infer_server and cfg.actors > 0:
        from .actor_infer_server import start_servers
        infer_procs, infer_socks = start_servers(cfg, ctx, weights_path, stop, reader_threads=cfg.actor_infer_reader_threads)
    if cfg.actor_profile and not cfg.async_prep_proc:
        print("actor_profile：分段计时只在 async_prep_proc 打开时记进 log.jsonl（prep_profile.actor），现在没开，不会记录", flush=True)
    actors = [ctx.Process(target=run_actor, args=(r, cfg, str(weights_path), out_q, stop) + ((infer_socks[r % len(infer_socks)],) if infer_socks else ()),
                          daemon=True) for r in range(cfg.actors)]
    if cfg.eval_runs > 0 and cfg.eval_envs > 0:
        # 评测进程要开自己的工作进程，所以不能是守护进程；它在本进程退出后自行退出（退出时也会被强制结束）
        actors.append(ctx.Process(target=run_evaluator, args=(cfg, str(weights_path), str(run_dir), stop), daemon=False))
    for p in actors:
        p.start()
    actors += infer_procs       # 推理进程排在最后：收尾时先等采集进程退出（它们可能还在等最后一批推理），再等推理进程
    prefetch_items = int(cfg.prefetch_steps * cfg.batch_steps / cfg.queue_item_steps) if cfg.prefetch_steps > 0 else 0
    if cfg.traj_transport == "sock":
        prefetch_items += q_cap     # 소켓에는 큐 단계가 없다: 두 단계의 건수 상한을 취수 버퍼 하나에 합친다(취수 스레드는 항상 있다)
    # 组批进程（async_prep_proc）直接读采集队列；prefetch_steps 时取数线程开在组批进程里，主进程这边不开
    feeder = Feeder(out_q, prefetch_items) if prefetch_items > 0 and not cfg.async_prep_proc else None
    bridge = None
    if cfg.bridge_port:
        # 双机协同：远程采集机的轨迹直接放进取数线程的本地缓冲（与本机采集进程的轨迹同等对待；缓冲满了就阻塞，对端被 TCP 反压挡住）
        from .bridge import BridgeServer, load_token
        if feeder is None:
            feeder = Feeder(out_q, q_items)
        bridge = BridgeServer(cfg.bridge_bind, cfg.bridge_port, load_token(cfg.bridge_token_file), feeder.buf.put, weights_path)
        bridge.set_version(version)
        print(f"双机协同：在 {cfg.bridge_bind}:{cfg.bridge_port} 等远程采集机", flush=True)
    sampler_stop = threading.Event(); start_sampler(run_dir, sampler_stop)
    from .value_probe import LearnerProbe
    value_probe = LearnerProbe(cfg) if cfg.value_probe else None
    started_at = time.time()
    try:   # 续训时沿用第一次开训的时间，看板上的“已训练时长”不因重启归零
        started_at = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["started_at"]
    except Exception:
        pass
    log = open(run_dir / "log.jsonl", "a", encoding="utf-8")
    recent = deque(maxlen=400)
    label_stats = LabelStats(cfg.run_dir)
    distill = DistillBuffer(cfg) if cfg.distill_on else None
    phi_buf: deque = deque(maxlen=cfg.phi_buffer)      # 牌组打分的标签：(局面视图, 幕, 成绩)
    surv_buf: deque = deque(maxlen=512)  # softmax 전용. hazard는 현재 배치만 사용한다.
    opt_surv = build_opt_surv(net, plan)               # 생존 헤드 전용 AdamW(소유자 opt_surv: survival_coef > 0, rank 0)
    ppg_buf: list = []              # 阶段式策略梯度（决策记录 266）存下的最近几版局面
    # 收集 + 组批独占的跨批状态（macro_pending、group_pending、group_c、got_any，见 PrepState）：async_prep 时只有组批线程碰它
    prep_state = PrepState()
    if cfg.combat_anchor_rows not in ("combat", "macro", "all"):
        raise SystemExit(f"combat_anchor_rows 只能是 combat / macro / all（现在是 {cfg.combat_anchor_rows!r}）")
    if cfg.macro_seg_adv and not cfg.macro_cross_segment:
        raise SystemExit("macro_seg_adv 要求 macro_cross_segment（局外步仍要等整局、按组放行，决策记录 269）")
    if cfg.run_group > 1 and not cfg.macro_cross_segment:
        raise SystemExit("run_group > 1 要求 macro_cross_segment（同组的局要按整局算局外优势，决策记录 267）")
    t_last = time.time(); steps_since = 0
    card_acc = {"cards": [], "ancient": []}
    _collect_and_prep = lambda version_ref, stop_ev=None: collect_and_prep(
        prep_state, feeder or out_q, version_ref, cfg, dd=dd, run_dir=run_dir, want_wp=want_wp,
        want_fh=want_fh, want_co=want_co, stop=stop_ev)
    # 1 深的收集 + 组批流水线（config.async_prep）：第 k 批的 PPO 一开始就提交第 k+1 批（按 version + 1 判过旧），下一轮开头取走
    # async_prep_proc：组批放进单独的进程（PrepProcessPipeline），大数组经 /dev/shm 共享内存零拷贝送回，不与 PPO 争 GIL；跨批状态（PrepState）在组批进程里
    if cfg.async_prep_proc:
        prep_pipe = PrepProcessPipeline(out_q, cfg, dd=dd, run_dir=run_dir, want_wp=want_wp, want_fh=want_fh,
                                        want_co=want_co, prefetch_items=prefetch_items, ctx=ctx)
        print("收集与组批：单独的组批进程与 PPO 重叠（async_prep_proc，1 深，共享内存零拷贝；各步的落后版本数比同步时多 1）", flush=True)
    elif cfg.async_prep:
        prep_pipe = PrepPipeline(_collect_and_prep)
        print("收集与组批：后台线程与 PPO 重叠（async_prep，1 深；各步的落后版本数比同步时多 1）", flush=True)
    else:
        prep_pipe = None
    return Runtime(stop, actors, feeder, bridge, sampler_stop, value_probe, started_at, log, recent, label_stats, distill, phi_buf, surv_buf,
                   opt_surv, ppg_buf, t_last, steps_since, card_acc, _collect_and_prep, prep_pipe)


def main(argv=None, *, cfg=None, device=None, rank=0, pipe=None):
    if cfg is None:
        cfg, device, launch = parse_entry(argv)        # M1 진입(여러 학습 장치면 ddp.launch 로 넘기고 끝난다)
        if launch is not None:
            return launch(cfg)
    distributed = pipe is not None
    if distributed:
        from . import ddp
    world_size = ddp.dist.get_world_size() if distributed else 1
    inv = 1 / world_size
    dd = check_entry(cfg)
    # kill（SIGTERM）时走 finally：通知采集进程退出并保存检查点
    complete_version = False
    terminate_pending = False

    def terminate(*_):
        nonlocal terminate_pending
        if complete_version:
            raise SystemExit(0)
        terminate_pending = True

    if distributed:
        signal.signal(signal.SIGTERM, signal.SIG_IGN if rank else terminate)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    run_dir = Path(cfg.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    vocab_n = Catalog(cfg.game_version).vocab_size
    if vocab_n > cfg.model.vocab_size:      # 어휘가 표보다 커졌다: config.json·망·액터를 만들기 전에 늘린다(가중치는 load_resume 이 맞춘다)
        old_size, cfg.model.vocab_size = cfg.model.vocab_size, vocab_target_size(cfg.model.vocab_size, vocab_n)
        print(f"어휘 {vocab_n} 항목이 vocab_size {old_size} 를 넘어 {cfg.model.vocab_size} 로 늘립니다", flush=True)
    if rank == 0:
        (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    torch.manual_seed(cfg.seed); torch.set_num_threads(cfg.learner_threads); use_tf32()
    net, fwd = build_net(cfg, device)                                           # M2 (torch 난수 ①)
    core_stats_fn, pub_stats_fn, aux_hl_stats_fn = make_stats_fns(cfg.learner_compile and device.type == "cuda")
    teacher = load_teacher(cfg, net, run_dir, device, rank, distributed)       # M2 (torch 난수 ②, DDP barrier)
    skl, skl_compiled = build_search_kl(cfg, net, device)
    # 后来新增的头各自一个参数组，按新增顺序排在后面：旧检查点的优化器状态只有前几组，缺的组从零开始
    # 파라미터 소유권의 단일 원천(설계서 4.5절, optim_setup.py): 주 그룹 배열(LAYOUT + SWITCH_GROUPS + pub_hl), 따로 클립하는 그룹,
    # 소유 규칙(fh_ → fh_opt, surv_head. → opt_surv)과 Muon 대상을 표 하나에서 계획으로 만들고, 아래 옵티마이저들은 전부 이 계획에서 만든다
    plan = plan_ownership(net, cfg, rank)                                       # M3
    groups = plan.param_groups(net)
    own_clip = plan.clip_groups(net)
    ca_params = plan.group(net, "ca")       # 候选之间的注意力头（model.cand_attn）：ca_lr_mult 要找它的参数组
    opt, opt_phi = build_adam(net, cfg, plan, device)       # 1단계: 재개 적재가 읽을 주 Adam(SF-Adam 전환은 finish_optimizers)
    value_params, nonvalue_params, decay_params, decay_value = value_side_params(net)     # 专项日程（决策记录 287）
    lr_now, anc_coef, teacher_on, value_only = cfg.lr, cfg.combat_anchor_coef, teacher is not None, False
    ckpt = run_dir / "latest.pt"
    rs = load_resume(net, opt, groups, cfg, ckpt, device, vocab_n)             # M4 재개 수술(체크포인트가 없으면 기본값)
    blob, cn_remap, ema_loaded = rs.blob, rs.cn_remap, rs.ema_loaded
    version, progress, total_steps, phi_steps, warmup_left = rs.version, rs.progress, rs.total_steps, rs.phi_steps, rs.warmup_left
    transfer_warmup = bool(cfg.init_weights_from) if blob is None else "transfer_warmup_left" in blob
    del rs
    if distributed:                                                             # M5 (집합 연산 순서 고정: 부록 D.2)
        ddp.check_layout(net, own_clip)
        ddp.broadcast_module(net)
        if teacher is not None:
            ddp.broadcast_module(teacher)
    opt, muon, ca_group, sf_restart_tag = finish_optimizers(net, opt, cfg, plan, groups, ca_params, blob, cn_remap)    # 2단계: SF-Adam, Muon, sf_restart
    shaping = lambda: cfg.deck_shaping if phi_steps >= cfg.phi_warmup else 0.0
    side = build_side_models(cfg, net, blob, ema_loaded, device, rank)         # M6 (torch 난수 ③ 승률 망, ④ 결과 헤드: rank 0)
    wp_net, wp_opt, wp_steps, wp_rounds = side.wp_net, side.wp_opt, side.wp_steps, side.wp_rounds
    ema, co, co_opt = side.ema, side.co, side.co_opt
    del side
    # 样本缓冲用定长的环形列表：随机抽样要按下标取，双端队列按下标取是线性的（30 万条时一次更新多花约 0.3 秒）
    wp_buf, wp_pos, wp_loss = [], 0, None
    wp_coef = lambda: cfg.wp_shaping * float(np.clip((wp_rounds - cfg.wp_warmup) / max(1, cfg.wp_ramp), 0, 1)) if wp_net is not None else 0.0
    wp_state = lambda: {"model": {k: v.detach().cpu() for k, v in wp_net.state_dict().items()}, "args": dict(wp_net_args), "steps": wp_steps,
                        "rounds": wp_rounds}
    wp_net_args = ({"vocab_size": wp_net.emb.num_embeddings, "d": wp_net.emb.embedding_dim, "hidden": wp_net.mlp[0].out_features,
                    "dropout": wp_net.drop.p} if wp_net is not None else {})
    wp_extra = lambda: {"winprob": wp_state(), "wp_coef": wp_coef()} if wp_net is not None else {}
    ema_state = lambda: {k: (ema[k].to(v.dtype) if k in ema else v).detach().cpu() for k, v in net.state_dict().items()}

    def sf_x_state() -> dict:
        """免调度的平均点 x（整个网络，CPU）：Adam 部分取 opt.x_state，Muon 管的二维权重取 muon.x_of；没开的部分就是当前参数。"""
        st = opt.x_state(net) if cfg.sf_adam else {k: v.detach().cpu() for k, v in net.state_dict().items()}
        if muon is not None and getattr(muon, "sf", False):
            for n, p, _ in muon.items:
                st[n] = muon.x_of(n, p).detach().cpu()
        return st
    co_extra = lambda: {"co_state": {k: v.detach().cpu() for k, v in co.state_dict().items()}} if co is not None else {}
    # 候选未来读数头（愚者决策记录第 25 条）：单独的 Adam；读数各维的滑动标准差（归一化损失用）随检查点保存
    fh_opt, fh_sd = restore_fh_opt(net, cfg, plan, blob, device)
    # 免调度（sf_adam / sf_muon）时发给评测的“ema_state”换成平均点 x：常规评测带 --ema 就评 x（采集端仍用 state，即 y）
    start_version = version
    temp_extra = lambda: ({"combat_temp": cfg.current_combat_temp(version, start_version)} if cfg.combat_temperature != 1.0 else {})
    pub_extra = lambda: {**wp_extra(), **({"ema_state": sf_x_state()} if cfg.sf_adam or cfg.sf_muon else {"ema_state": ema_state()} if ema is not None else {}),
                         **co_extra(), **temp_extra()}
    ck_extra = lambda: {**({"winprob": wp_state()} if wp_net is not None else {}), **({"ema": {k: v.detach().cpu() for k, v in ema.items()}} if ema is not None else {}),
                        **({"transfer_warmup_left": warmup_left} if transfer_warmup and warmup_left else {}),
                        **({"opt_surv": opt_surv.state_dict()} if cfg.model.survival_mode == "hazard" and opt_surv is not None else {}),
                        **({"muon": muon.state_dict()} if muon is not None else {}),
                        **({"opt_sf": opt.state_dict()} if cfg.sf_adam else {}),     # 免调度 Adam 自己的状态（Muon 的在 muon 里）
                        **({"sf_x": sf_x_state()} if cfg.sf_adam or cfg.sf_muon else {}),     # 免调度的平均点 x（整个网络）
                        **({"sf_restart": sf_restart_tag} if sf_restart_tag else {}),     # 做过的“重新开始平均”标记（config.sf_restart）
                        **({"co": {k: v.detach().cpu() for k, v in co.state_dict().items()}, "co_opt": co_opt.state_dict()} if co is not None else {}),
                        **({"fh_opt": fh_opt.state_dict(), "fh_sd": fh_sd.detach().cpu()} if fh_opt is not None else {})} or None
    shm = Path("/dev/shm") if Path("/dev/shm").exists() else run_dir
    weights_path = shm / f"sts2rl_{os.getpid()}.pt"
    # 分类价值头的换用比例（决策记录 261）：写在网络的缓冲里（随权重发给采集进程、存进检查点），每版按门槛决定升不升，见 config.hl_gate
    hl_ratio = None
    if cfg.model.value_hl:
        print(f"分类价值头：第 {version} 版换用比例 {float(net.hl_beta):.3f}（第 {cfg.hl_start} 版起，均方误差之比不超过 {cfg.hl_gate} 时每版加 1/{cfg.hl_ramp}）", flush=True)
    if distributed:
        grad_dtype = {"auto": None if world_size == 2 else torch.float32,
                      "fp32": torch.float32, "bf16": torch.bfloat16}[cfg.ddp_grad_dtype]
        # hazard는 PPO 손실과 무관하다. None 기울기 때문에 매번 flags.tolist()로 동기화하지 않는다.
        params = (p for name, p in net.named_parameters()
                  if not (cfg.model.survival_mode == "hazard" and name.startswith(("surv_head.", "surv_head_m."))))
        sync = ddp.FlatGradSync(params, grad_dtype)
    if rank == 0:
        publish(net, weights_path, version, progress, shaping(), pub_extra())
        (stop, actors, feeder, bridge, sampler_stop, value_probe, started_at, log, recent, label_stats, distill, phi_buf, surv_buf,
         opt_surv, ppg_buf, t_last, steps_since, card_acc, _collect_and_prep, prep_pipe) = start_runtime(        # M7
            cfg, run_dir, weights_path, version, dd, net=net, plan=plan,
            want_wp=wp_net is not None, want_fh=fh_opt is not None, want_co=co is not None)
        if cfg.model.survival_mode == "hazard":
            from .ckpt_io import restore_surv
            restore_surv(net, opt_surv, blob)
    if rank:
        prep_pipe = value_probe = None
    # 2026-12-07 Fable 5.2 训练提速报告 Wave 1：L1-a 的 HL 常数（只在这里等一次显卡）、附录 D.1 的生存头（主优化器走之前清梯度）、
    # L1-d 的 gain_gate（有没有它的梯度由输入数据在主机上判定）、L2-b 的后台释放线程、L2-a 的 gc.freeze（初始化留下的对象不再参与回收）
    hl_c = hl_consts(net.hl_edges) if cfg.model.value_hl else None
    opt.no_step_params = plan.no_step(net)      # 주 그룹에 있으나 주 옵티마이저가 밟지 않는 것(생존 헤드, 부록 D.1)
    # 소유권 시작 단언(설계서 4.5절 ④): 만들어진 옵티마이저를 다시 읽어 겹침 0·누락 0·계획과 일치. 위반이면 학습을 시작하지 않는다
    verify_ownership(plan, net, opt, muon=muon, fh_opt=fh_opt, opt_surv=opt_surv if rank == 0 else None, opt_phi=opt_phi, own_clip=own_clip)
    if rank == 0:
        print(plan.summary(), flush=True)
    own_steps0 = snapshot_steps(opt) if rank == 0 else None     # 첫 버전 증분 감사(⑤)의 시작점(재개한 과거 스텝 수는 증분으로 뺀다)
    gain_gate = getattr(net, "gain_gate", None)
    if distributed and (gain_gate is None or not any(q is gain_gate for q in sync.params)):
        gain_gate = None
    releaser = _Releaser()
    _gc_mod.collect()       # main 里另有局部变量 gc（梯度裁剪统计），这里用模块别名
    _gc_mod.freeze()
    parent_prof, gc2_seen = {}, list(_GC2)
    B = None
    perm_owner = None
    try:
        complete_version = True
        if terminate_pending:
            return
        while rank or total_steps < cfg.total_steps:
            if rank == 0:
                # ---- 收集 + 优势与目标（collect_and_prep）
                t_prep_wait = None
                if prep_pipe is None:
                    B = _collect_and_prep(version)
                else:
                    t_prep_wait = time.time()
                    if not prep_pipe.pending:       # 第一批（以及上一轮没提交的情况）：现在提交
                        prep_pipe.submit(version)
                    B = prep_pipe.result()
                    t_prep_wait = time.time() - t_prep_wait
                    if B.version_ref != version:
                        raise RuntimeError(f"组批流水线版本错位：这一批按第 {B.version_ref} 版组的，当前第 {version} 版")
                parent_t0 = time.perf_counter()
                # 共享缓冲只在主线程改（组批线程把新样本放在 PreparedBatch 里交回），顺序与原来逐条追加相同
                recent.extend(B.ended)
                if wp_net is not None:
                    for r in B.new_wp:
                        if len(wp_buf) < cfg.wp_buffer:
                            wp_buf.append(r)
                        else:
                            wp_buf[wp_pos] = r; wp_pos = (wp_pos + 1) % cfg.wp_buffer
                phi_buf.extend(B.phi_fresh)
                if cfg.model.survival_mode == "hazard":
                    surv_buf = B.new_surv
                elif B.new_surv:
                    surv_buf.extend(B.new_surv)
                trajs, ended, run_items, dropped, stale, n_deferred, long_kept = B.trajs, B.ended, B.run_items, B.dropped, B.stale, B.n_deferred, B.long_kept
                grp_acc, lag_split, rank_lag, cur, phi_fresh, luck, fight_end = B.grp_acc, B.lag_split, B.rank_lag, B.cur, B.phi_fresh, B.luck, B.fight_end
                data, actions, beh_logp, adv, ret = B.data, B.actions, B.beh_logp, B.adv, B.ret
                macro, fresh, forced, legacy, use, adv_n, w_pi = B.macro, B.fresh, B.forced, B.legacy, B.use, B.adv_n, B.w_pi
                det_used, N, macro_eff, per_step = B.det_used, B.N, B.macro_eff, B.per_step
                t_collect, t_prep = B.t_collect, B.t_prep
                # 专项日程（决策记录 287）：学习率线性衰减、锚定系数线性降到 0、开头只训价值一侧
                lr_now = cfg.scheduled_lr(version)
                anc_coef = (cfg.combat_anchor_floor + (cfg.combat_anchor_coef - cfg.combat_anchor_floor) * max(0.0, 1.0 - version / cfg.combat_anchor_until)) if cfg.combat_anchor_until else cfg.combat_anchor_coef
                teacher_on = teacher is not None and anc_coef > 0
                value_only = version < cfg.value_warmup_until
                # 제안 5 K 암(설계 2.6): 솎은 만큼 미니배치를 줄여 버전당 옵티마이저 스텝 수를 대조군과 같게 둔다(꺼짐이면 cfg.minibatch 그대로)
                mb_size = (confident_keep.scaled_minibatch(cfg.minibatch, B.ck["ck_n_total"], B.ck["ck_n_kept"], world_size) if B.ck is not None else cfg.minibatch)
                if warmup_left > 0:
                    lr_now = lr_now * (0.1 + 0.9 * (cfg.opt_warmup - warmup_left + 1) / cfg.opt_warmup)
                    warmup_left -= 1
                if distributed:
                    complete_version = False
                    manifest = ddp.share_batch(B)
                    mapped = ddp.read_fields(manifest)
                    data, per_step, use = mapped["data"], mapped["per_step"], mapped["use"]
                    # One index area per update, overwritten after both ranks finish each epoch.
                    from multiprocessing.shared_memory import SharedMemory
                    perm_owner = SharedMemory(name=f"sts2ddp_{os.getpid()}_{version}_perm", create=True, size=max(1, len(use) * 8))
                    perm = np.ndarray(len(use), np.int64, buffer=perm_owner.buf)
                    controls = lr_now, anc_coef, teacher_on, value_only, warmup_left, mb_size
                    pipe.send((manifest, perm_owner.name, version, N, controls))
            else:
                msg = pipe.recv()
                if msg is None:
                    break
                manifest, perm_name, update_version, N, controls = msg
                lr_now, anc_coef, teacher_on, value_only, warmup_left, mb_size = controls
                if update_version != version:
                    raise RuntimeError(f"expected learner version {version}, received {update_version}")
                fields = ddp.read_fields(manifest)
                data, per_step, use = fields["data"], fields["per_step"], fields["use"]
                perm = np.memmap(Path("/dev/shm") / perm_name, mode="r", dtype=np.int64, shape=(len(use),)) if len(use) else use
            complete_version = False
            if rank == 0:
                parent_prof["setup"] = time.perf_counter() - parent_t0
            # ---- PPO 更新
            if warmup_left > 0 or cfg.lr_decay_until or lr_now != cfg.lr:
                for g in opt.param_groups:
                    mult = cfg.ca_lr_mult if (ca_group is not None and g is ca_group) else 1.0
                    g["lr"] = lr_now * ((cfg.sf_lr or cfg.lr) / cfg.lr if cfg.sf_adam else 1.0) * mult     # 免调度的学习率按同样比例
                if muon is not None:
                    muon.lr = (cfg.muon_lr or cfg.lr) * lr_now / cfg.lr
            if cfg.model.combat_aux_v5 or cfg.model.cand_room_head or cfg.model.combat_hp_dist or cfg.model.char_adapter:
                warmup_v5(opt, cfg, version, lr_now)
            t_learn = time.time()
            if prep_pipe is not None and total_steps + N < cfg.total_steps:      # 还有下一轮：下一批在这一批的 PPO 期间组好，按它实际入训的版本判过旧
                prep_pipe.submit(version + 1)
            stats = {"loss_pi": 0.0, "loss_v": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0,
                     "entropy_macro": 0.0, "loss_v_macro": 0.0, "entropy_map": 0.0}; nb = 0; nb_macro = 0; nb_map = 0
            map_coef = (cfg.ent_coef_map if cfg.ent_coef_map is not None and (cfg.ent_map_until is None or version < cfg.ent_map_until)
                        else cfg.ent_coef_macro)
            net.train()
            epochs_done = 0; timing = {}
            co_acc = torch.zeros(4, device=device)    # 结果头：血量交叉熵之和、药水交叉熵之和、训了的小批数、药水标签数
            fh_acc = torch.zeros(2, device=device)    # 未来读数头：归一化均方误差之和、有标签的小批数
            hp_acc = torch.zeros(6, device=device) if cfg.model.combat_hp_dist else None     # 전투 종료 HP 분포(ppo_step.hp_dist_stats)
            rcy_acc = torch.zeros(3, device=device)   # 回灌（第 26 条）：第二遍对第一遍的 KL 之和、首选相同的比例之和、小批数
            hl_beta_cur = float(net.hl_beta) if cfg.model.value_hl else 0.0
            # 分类头交叉熵的系数（决策记录 261 补记四）：hl_coef_from 给出时从那一版起用 hl_coef_ramp 版从 0 线性升到 hl_coef；
            # 数值头的均方误差在只读主干或 hl_scalar_full 时一直按全权重，否则按 1 − β
            hl_coef_cur = (cfg.hl_coef * float(np.clip((version - cfg.hl_coef_from) / max(1, cfg.hl_coef_ramp), 0.0, 1.0))
                           if cfg.hl_coef_from is not None else cfg.hl_coef)
            w_scalar = 1.0 if (cfg.model.hl_detach or cfg.hl_scalar_full) else 1.0 - hl_beta_cur
            # 统计量留在显卡上累加，每遍末尾才取回一次（KL 提前停要用）；原来每个小批约 10 次 .item() / .any()，每次都让主机等显卡
            if cfg.model.public_value_head:
                pub_metrics = torch.zeros((5 if hasattr(net, "value_pub_hl") else 3) + (2 if "ppo_vw" in per_step else 0), device=device)
            hc_pub_metrics = torch.zeros(4, device=device) if (cfg.model.public_value_head and "is_hc" in per_step) else None
            mb_kl_buf: list[torch.Tensor] = []
            acc = torch.zeros(10, device=device)      # loss_pi, loss_v, entropy, kl, clip_frac, ent_macro, v_macro, n_macro, ent_map, n_map
            # 决策记录 261：交叉熵、分类头期望的均方误差、数值头的均方误差（全部与局外各一份）；辅助头输赢交叉熵、掉血均方误差、平均标签、平均预测、有标签的小批数
            acc2 = torch.zeros(11, device=device)
            acc3 = torch.zeros(3, device=device)      # 战斗锚定（决策记录 267）：KL 之和、战斗步首选与老师一致的比例之和、计入的小批数
            acc_skl = torch.zeros(4, device=device)   # 搜索 KL：KL 之和、首选与搜索目标首选一致的比例之和、计入的小批数、标签年龄（版）之和
            if skl is not None:
                skl.version = version
            # 训练健康统计（决策记录 220，只统计）：这一批开始时的价值对回报的解释方差（分战斗、局外）；裁剪前梯度范数；各组参数这一版的更新量占权重的比例
            health = {"ev": B.health_ev} if not rank else {}
            if value_probe:
                health["value_probe"] = value_probe.observe(net, data, trajs, ret, fresh & ~legacy, macro, version,
                    actions=actions, behavior_logp=beh_logp, advantages=adv_n, policy_weights=w_pi)
            hgroups = _health_groups(net) if not rank else {}
            with torch.no_grad():
                h_before = {k: [p.detach().clone() for p in ps] for k, ps in hgroups.items()}
            gn_acc = torch.zeros(3, device=device)    # 裁剪前梯度范数之和、超过 max_grad_norm 的小批数、计入的小批数
            skipped = torch.zeros((), device=device)  # 梯度不是有限值、跳过的小批数（这些小批也不计入上面的统计）
            diag = torch.zeros(cfg.epochs, DIAG_N, len(DIAG_COLS), device=device)     # 每遍、每组的诊断累加量（列见 DIAG_COLS）
            acc_n = max(1, int(cfg.grad_accum))
            gd_acc = {"n": 0}
            n_mb_ep = -(-len(use) // mb_size)    # 每遍的小批数（最后一组可能不满 acc_n 个）
            # 这一版小批的读者：学生，锚定系数 > 0 时还有冻结的老师（内部 version ≥ combat_anchor_until 后老师不再前向，旧架构老师要的 pk_* 也就不附）
            if teacher_on and cfg.anchor_ckpts:
                needs = [batch_needs(cfg.model, t.cfg) for t in teacher.teachers]
                mb_needs = {k: any(n[k] for n in needs) for k in needs[0]}
            else:
                mb_needs = batch_needs(cfg.model, teacher.cfg if teacher_on else None)
            # L1-e：batch_counts 的计数在主机上按全局下标求和（各进程用同一份数据，判定一致：要么都走主机、要么都 all_reduce）
            v5_counts = cfg.model.combat_aux_v5 or cfg.model.cand_room_head
            if distributed:
                count_layout = (ddp.HpDistBatchCounts if cfg.model.combat_hp_dist else
                                ddp.V5BatchCounts if v5_counts else ddp.BatchCounts)
            host_cols = ddp.host_count_columns(data, per_step) if distributed else None
            # L1-d：只训价值、搜索 KL（另一批也过 gain_gate）时不用主机判定，照原来读 flags；梯度累积时按微批按位 OR 合并掩码
            gain_any = (per_step.get("gain_any") if distributed and gain_gate is not None and not value_only and skl is None
                        else None)
            mb_host = {"gain": None}
            prof = {"fwd": 0.0, "loss_head": 0.0, "backward": 0.0, "sync": 0.0, "step": 0.0, "stats": 0.0}     # L2-c / P-1：小批各段的主机时间（只记录）
            n_tolist0 = sync.n_tolist if distributed else 0
            def finish_minibatch(k_mb):
                nonlocal skipped, gn_acc
                if k_mb % acc_n == 0 or k_mb >= n_mb_ep:
                    if value_only:          # 只训价值一侧（决策记录 287）：其余参数没有梯度，融合 Adam 不更新它们
                        for q in nonvalue_params:
                            q.grad = None
                    if distributed:
                        t0 = time.perf_counter()
                        gm = mb_host["gain"]
                        sync.sync(host_counts={gain_gate: bin(gm).count("1")} if gm is not None else None)
                        prof["sync"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    bad = guarded_step(net, opt, cfg.max_grad_norm, own_clip, distributed=distributed, sync=sync if distributed else None); skipped += bad
                    if fh_opt is not None:      # 读数头：梯度已在 guarded_step 里单独裁剪；非有限时跳过（主机已同步过就用那个值，不再同步）
                        skip_step(fh_opt, bad, guarded_step.last_bad_host)
                    if cfg.weight_decay > 0:    # 解耦权重衰减（决策记录 287）：只训价值时只衰减价值一侧
                        with torch.no_grad():
                            torch._foreach_mul_(decay_value if value_only else decay_params, 1.0 - lr_now * cfg.weight_decay)
                    with torch.no_grad():
                        gn_ok = 1.0 - bad      # bad 就是 ~isfinite(last_gn)：原来的 (1 − bad)·isfinite(last_gn) 与它逐位相同，省一次扫描
                        gn_acc += torch.stack([torch.nan_to_num(guarded_step.last_gn.float(), nan=0.0, posinf=0.0) * gn_ok,
                                               (guarded_step.last_gn > cfg.max_grad_norm).float() * gn_ok, gn_ok])
                    prof["step"] += time.perf_counter() - t0
                else:
                    bad = torch.zeros((), device=device)
                return bad

            anchor_cols = {}
            cache = None
            if teacher_on and cfg.anchor_ckpts and not all(teacher.covered):
                anchor_cols["_anchor_mask"] = teacher.anchor_mask(data, per_step["ppo_slot"], cfg.combat_anchor_rows)
            if teacher_on and cfg.epochs > 1 and cfg.anchor_cache_epochs:
                cache = TeacherLogitCache(data.cand_off, use, device)
                anchor_cols["_anchor_offset"] = cache.offsets
            for epoch in range(cfg.epochs):
                ep = torch.zeros(2, device=device)      # 本遍 KL 之和、小批数
                k_mb = 0
                if distributed:
                    if rank == 0:
                        perm[:] = np.random.permutation(use)
                    ddp.dist.barrier()
                else:
                    perm = np.random.permutation(use)
                for idx, b in minibatches(data, perm, mb_size, device, timing, per_step | anchor_cols, packed=net.fast,
                                workers=cfg.collate_workers, cand_attn=cfg.model.cand_attn, unified_cand=cfg.model.unified_cand, shard_rank=rank if distributed else None, world_size=world_size,
                                host_cols=host_cols, gain_any=gain_any, **mb_needs):
                    # 梯度累积（决策记录 225）：一组 acc_n 个小批的损失按组内小批数平均后累积，组末走一步；acc_n 为 1 时与原来逐小批更新相同
                    if k_mb % acc_n == 0:
                        opt.zero_grad(set_to_none=True)
                        if fh_opt is not None:
                            fh_opt.zero_grad(set_to_none=True)
                        mb_host["gain"] = 0 if gain_any is not None else None
                        g_size = min(acc_n, n_mb_ep - k_mb)
                    row_scale = sample_count = 1
                    if distributed:
                        global_idx = perm[k_mb * mb_size:(k_mb + 1) * mb_size]
                        sample_count = world_size / min(world_size, len(global_idx))
                        row_scale = world_size * len(idx) / len(global_idx)
                        if host_cols is not None:       # L1-e：主机算好、随批拷上来的计数（空分片不需要：下面直接跳过）
                            counts = count_layout(*b.pop("_counts").unbind()) if b is not None else None
                        else:
                            counts = ddp.batch_counts(b, device, v5=v5_counts, hp_dist=cfg.model.combat_hp_dist)
                        if gain_any is not None:
                            gm_mb = b.pop("_gain_mask", None) if b is not None else ddp.gain_rank_mask(gain_any, global_idx, world_size)
                            mb_host["gain"] = (mb_host["gain"] | gm_mb) if (mb_host["gain"] is not None and gm_mb is not None) else None
                        else:
                            mb_host["gain"] = None
                    if b is None:
                        if fh_sd is not None:
                            update_future_scale(fh_sd, fh_sd.new_empty((0, len(fh_sd))), fh_sd.new_empty(0), True)
                        if cfg.co_heads:
                            ddp.co_inputs(None, per_step, global_idx, rank)
                        k_mb += 1
                        bad = finish_minibatch(k_mb)
                        mb_kl_buf.append(torch.where(bad > 0, torch.full((), -1.0, device=device), torch.zeros((), device=device)))
                        continue
                    anchor_mask = b.pop("_anchor_mask", None)
                    anchor_count = b.pop("_anchor_n", None)
                    anchor_offset = b.pop("_anchor_offset", None)
                    a, olp, A, R, W = b["ppo_a"], b["ppo_olp"], b["ppo_adv"], b["ppo_ret"], b["ppo_w"]
                    klp, keep = b["ppo_klp"], b["ppo_klw"]
                    t0 = time.perf_counter()
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                        rows = None
                        if cfg.model.cand_room_head or fh_opt is not None:
                            rows = (chosen_cand_rows(b["cand_step"], a, len(a)) if b.get("dedup", "off") == "off"
                                    else chosen_cand_rows(b["cand_step"], a, len(a), b["cand_slot"], b["width"]))
                        logits, v, _phi, ex = fwd(b, ppo=True, room_rows=rows if cfg.model.cand_room_head else None)
                    t1 = time.perf_counter(); prof["fwd"] += t1 - t0
                    logits, v = logits.float(), v.float()
                    dist = torch.distributions.Categorical(logits=logits, validate_args=False)     # 参数校验会同步
                    if "ppo_it" in b:
                        lp = F.log_softmax(logits * b["ppo_it"][:, None], -1).gather(1, a[:, None]).squeeze(1)
                    else:
                        lp = dist.log_prob(a)
                    ratio = torch.exp(lp - olp)
                    l_pi = -(W * torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A)).sum() / ((counts.weight.clamp_min(1e-8) * inv) if distributed else W.sum().clamp_min(1e-8))
                    # 제안 5 K 암(ipw_all, 설계 2.4): ppo_vw(역확률 가중)가 있으면 정책·KL·보조·fh·co는 prep에서 이미 가중이 곱해진 열을 그대로 쓰고,
                    # 나머지 행별 손실(V·V_pub·HL·엔트로피)은 Σ(ipw·x)/Σipw 로 계산한다(분산 학습은 전역 Σipw = counts.vw). 이 식은 이미 전역 정규화돼 있어 row_scale 을 곱하지 않는다(vrs = 1)
                    ipw = b.get("ppo_vw")
                    if ipw is None:
                        vrs = row_scale
                    else:
                        vrs = 1.0
                        ipw_den = (counts.vw.clamp_min(1e-8) * inv) if distributed else ipw.sum().clamp_min(1e-8)
                        vmean = lambda x: (ipw * x).sum() / ipw_den
                    l_v = F.mse_loss(v, R) if ipw is None else vmean((v - R).square())
                    l_vt = l_v      # 进损失的价值项；分类价值头打开时换成 (1 − β) × 数值头均方误差 + hl_coef × 交叉熵
                    if cfg.model.value_hl:
                        z = ex["hl_logits"].float(); vs = ex["v_scalar"].float()
                        logq = F.log_softmax(z, -1)
                        target_hl = hl_target(R, net.hl_edges, cfg.hl_sigma, hl_c)
                        l_hl = -(target_hl * logq).sum(-1).mean() if ipw is None else vmean(-(target_hl * logq).sum(-1))
                        l_vs = F.mse_loss(vs, R) if ipw is None else vmean((vs - R).square())
                        # 只读主干时数值头一直按全权重训练主干（交叉熵传不回主干，再按 1 − β 降数值头，主干就没有价值方面的梯度了）
                        l_vt = w_scalar * l_vs + hl_coef_cur * l_hl
                    ent_all = dist.entropy(); ent = ent_all.mean() if ipw is None else vmean(ent_all)
                    # 熵奖励按行取系数：局外决策用 ent_coef_macro（其中地图决策用 map_coef），其余用 ent_coef
                    is_map = b["decision"] == int(DecisionKind.MAP)
                    ent_w = torch.where(is_map, map_coef, torch.where(b["macro"], cfg.ent_coef_macro, 0.0 if cfg.macro_only_pi else cfg.ent_coef))
                    if cfg.combat_only_pi:      # 战斗阶段（决策记录 270）：局外步不要熵奖励
                        ent_w = torch.where(b["macro"], 0.0, ent_w)
                    ent_term = (ent_w * ent_all).mean() if ipw is None else vmean(ent_w * ent_all)
                    loss = cfg.ppo_pi_coef * l_pi + (cfg.vf_coef * (cfg.ppg_pi_vf if cfg.ppg_every > 0 else 1.0) * l_vt) * vrs - ent_term * vrs
                    if cfg.model.public_value_head:
                        public = ex["v_pub"].float()
                        loss = loss + cfg.pub_val_coef * (F.mse_loss(public, R) if ipw is None else vmean((public - R).square())) * vrs
                    if "v_pub_hl_logits" in ex:
                        pub_ce = public_hl_loss(ex["v_pub_hl_logits"], target_hl)
                        loss = loss + cfg.pub_val_hl_coef * (pub_ce.mean() if ipw is None else vmean(pub_ce)) * vrs
                    if cfg.model.combat_aux:
                        am = b["aux_m"]
                        aux_n = counts.aux if distributed else am.sum()
                        na = aux_n.clamp_min(1) * inv
                        ao = ex["aux"].float()
                        l_aw = (F.binary_cross_entropy_with_logits(ao[:, 0], b["aux_win"], reduction="none") * am).sum() / na
                        l_ah = (((ao[:, 1] - b["aux_hp"]) ** 2) * am).sum() / na
                        loss = loss + cfg.aux_coef * (l_aw + cfg.aux_hp_w * l_ah)
                    if cfg.model.combat_aux_v5:
                        den = counts.risk.clamp_min(1) / world_size if distributed else None
                        loss = loss + cfg.combat_aux_v5_coef * risk_loss(ex["aux_v5"].float(), b["risk_y"], den)
                    if cfg.model.cand_room_head:
                        pred, labels = room_predictions(ex["cand_room"].float(), b, a, selected_rows=rows)
                        den = counts.room.clamp_min(1) / world_size if distributed else None
                        loss = loss + cfg.cand_room_coef * risk_loss(pred, labels, den)
                    if cfg.model.combat_hp_dist:
                        hp_z, hp_y = ex["hp_dist"].float(), b["hp_end_y"]
                        hp_den = (counts.hp_dist if distributed else (hp_y >= 0).sum()).clamp_min(1) * inv
                        l_hp = hp_dist_loss(hp_z, hp_y, hp_den, cfg.combat_hp_dist_sigma)
                        loss = loss + cfg.combat_hp_dist_coef * l_hp
                    if fh_opt is not None:
                        fm_ = b["fh_m"]
                        fm_ = fm_ * (rows >= 0).float()
                        yf = b["fh_y"]
                        nf_actual = update_future_scale(fh_sd, yf, fm_, distributed)
                        nf = nf_actual.clamp_min(1) * inv
                        predictions = ex["fh"].float()
                        # Empty candidate lists can occupy an entire shard.
                        pf = (predictions[rows.clamp(min=0)] if len(predictions)
                              else predictions.sum(0).expand(len(rows), -1))
                        l_fh = ((((pf - yf) / fh_sd) ** 2).mean(1) * fm_).sum() / nf
                        loss = loss + cfg.fh_coef * l_fh
                        fh_acc += torch.stack([l_fh.detach() * (nf_actual > 0).float(), (nf_actual > 0).float() * sample_count])
                    if "rcy_l1" in ex:      # 回灌改了多少：KL(第二遍 ‖ 第一遍) 按行平均，首选相同的比例（只读，不进损失）
                        with torch.no_grad():
                            lp2 = torch.log_softmax(logits, -1); lp1 = torch.log_softmax(ex["rcy_l1"].float(), -1)
                            p2 = lp2.exp()
                            kl_r = torch.where(p2 > 0, p2 * (lp2 - lp1), torch.zeros_like(p2)).sum(-1).mean()
                            agree = (logits.argmax(-1) == ex["rcy_l1"].argmax(-1)).float().mean()
                            rcy_acc += torch.stack([kl_r * row_scale, agree * row_scale, torch.full_like(agree, sample_count)])
                    if distributed and cfg.co_heads:
                        co_g, co_batch = ddp.co_inputs(ex["g"], per_step, global_idx, rank)
                    elif co is not None:
                        co_g, co_batch = ex["g"], b
                    if co is not None:      # 结果头：单独的损失与 Adam 步，只读主干的 detach 副本（不进 loss，不影响策略与价值的梯度）
                        cm = co_batch["co_m"]
                        if bool(cm.sum() > 0):
                            co_hl, pl_c = co(co_g, net.id_emb, co_batch["co_vid"])      # hl_c(HL 상수)를 덮어쓰지 않게 다른 이름
                            l_ch = ((-(hl_target(co_batch["co_hp"], co.edges, 0.75) * F.log_softmax(co_hl, -1)).sum(-1)) * cm).sum() / cm.sum()
                            pm_ = ((co_batch["co_y"] >= 0) & (co_batch["co_vid"] > 0)).float() * cm[:, None]
                            l_cp = (F.binary_cross_entropy_with_logits(pl_c, co_batch["co_y"].clamp(min=0), reduction="none") * pm_).sum() / pm_.sum().clamp(min=1)
                            co_opt.zero_grad(set_to_none=True)
                            (l_ch + 0.5 * l_cp).backward()
                            co_opt.step()
                            co_acc += torch.stack([l_ch.detach(), l_cp.detach(), torch.ones((), device=device), pm_.sum().detach()])
                    if teacher_on:     # 战斗锚定（决策记录 267）：战斗步上 KL(老师 ‖ 当前)，按战斗步平均
                        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                            t_lg = (teacher(b)[0] if cache is None else
                                    cache.logits(teacher, b, anchor_offset, epoch, logits))
                        if anchor_mask is None:
                            scope = cfg.combat_anchor_rows
                            anchor_mask = (torch.ones_like(b["macro"]) if scope == "all" else
                                           b["macro"] if scope == "macro" else ~b["macro"])
                            anchor_n = counts.anchor(scope) if distributed else None
                        else:
                            anchor_n = anchor_count[0] if distributed else None
                        l_anc, agree, anchor_n = anchor_loss(logits, t_lg, anchor_mask, inv, anchor_n)
                        loss = loss + anc_coef * l_anc
                    skl_on = False
                    if skl is not None:     # 搜索 KL（试点）：另一批搜索过的局面上 KL(搜索改进后的分布 ‖ 当前策略)；这个小批没有现成的标签批就不加
                        sb = skl.next_batch()
                        if sb is not None:
                            d_s, t_s, age_s = sb
                            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.learner_bf16 and device.type == "cuda"):
                                # 用学习端已编译的前向（形状本来就是动态的）：不编译时每版多约 5.5 秒（每次调用的固定开销）；编译出错就退回不编译的
                                try:
                                    lg_s = (fwd if skl_compiled[0] else net.forward_all)(d_s)[0]
                                except Exception as e:
                                    if not skl_compiled[0]:
                                        raise
                                    skl_compiled[0] = False
                                    print(f"搜索 KL：编译的前向出错（{str(e)[:200]}），改用不编译的", flush=True)
                                    lg_s = net.forward_all(d_s)[0]
                            l_skl, agree_s = search_kl_loss(lg_s, t_s)
                            loss = loss + cfg.search_kl_coef * l_skl
                            skl_on = True
                    if cfg.grad_decomp:      # 梯度分解（诊断，决策记录 261 补记）：各项损失（乘好系数）对主干的梯度，不更新参数，做完就退出
                        terms = {"policy": l_pi, "entropy": -(ent_w * ent_all).mean(),
                                 "value_scalar": cfg.vf_coef * ((w_scalar * l_vs) if cfg.model.value_hl else l_v)}
                        if cfg.model.value_hl:
                            terms["hl_ce"] = cfg.vf_coef * hl_coef_cur * l_hl
                        if cfg.model.combat_aux:
                            terms["aux_win"] = cfg.aux_coef * l_aw; terms["aux_hp"] = cfg.aux_coef * cfg.aux_hp_w * l_ah
                        if teacher_on:
                            terms["anchor"] = anc_coef * l_anc
                        terms["total"] = loss
                        grad_decomp_step(net, terms, gd_acc)
                        if gd_acc["n"] >= cfg.grad_decomp_mb:
                            out = grad_decomp_report(gd_acc, version)
                            (run_dir / "grad_decomp.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
                            print("梯度分解：" + json.dumps(out, ensure_ascii=False), flush=True)
                            raise SystemExit(0)
                        k_mb += 1; nb += 1
                        continue
                    t0 = time.perf_counter()
                    prof["loss_head"] += t0 - t1
                    (loss / g_size).backward()
                    prof["backward"] += time.perf_counter() - t0
                    k_mb += 1
                    bad = finish_minibatch(k_mb)
                    t_stats = time.perf_counter()
                    with torch.no_grad():
                        # ipw_all: l_v·ent·HL 손실은 이미 전역 가중 평균이라 통계 쪽의 row_scale 곱(분산 학습의 행 비중 보정)과 겹치지 않게 미리 나눠 넘긴다(통계 누적 식은 그대로)
                        sv = (lambda x: x.detach()) if ipw is None else (lambda x: x.detach() / float(row_scale))
                        keep_den = (counts.keep.clamp_min(1) * inv) if distributed else keep.sum().clamp(min=1)
                        n_mb = counts.macro if distributed else b["macro"].float().sum()
                        n_mm = counts.map_rows if distributed else is_map.float().sum()
                        kl, kl_buf_val, row_masked, ep_masked, cols_masked, macro_den = core_stats_fn(
                            lp.detach(), klp, keep, ratio, A, R, v, l_pi.detach(), sv(l_v), sv(ent), ent_all,
                            b["macro"], is_map, bad, keep_den, n_mb, n_mm, inv, float(row_scale), float(sample_count), cfg.clip)
                        if cfg.model.public_value_head:
                            pub_metrics += pub_stats_fn(
                                public, R, v, bad,
                                pub_ce if "v_pub_hl" in ex else None,
                                ex["v_pub_hl"] if "v_pub_hl" in ex else None,
                                ipw)
                            if hc_pub_metrics is not None:
                                hc_m = b["is_hc"]
                                reg_m = 1.0 - hc_m
                                sq = (public - R).square()
                                hc_pub_metrics += torch.where(bad > 0, 0.0, torch.stack(((sq * reg_m).sum(), reg_m.sum(), (sq * hc_m).sum(), hc_m.sum())))
                        mb_kl_buf.append(kl_buf_val)
                        acc += row_masked
                        if hp_acc is not None:
                            hp_acc += torch.where(bad > 0, 0.0, hp_dist_stats(hp_z.detach(), hp_y, l_hp.detach() * hp_den))
                        if cfg.model.value_hl or cfg.model.combat_aux:
                            acc2 += aux_hl_stats_fn(
                                bad, R, b["macro"].float(), macro_den, float(row_scale), float(sample_count),
                                logq if cfg.model.value_hl else None,
                                net.hl_centers if cfg.model.value_hl else None,
                                target_hl if cfg.model.value_hl else None,
                                vs if cfg.model.value_hl else None,
                                sv(l_hl) if cfg.model.value_hl else None,
                                sv(l_vs) if cfg.model.value_hl else None,
                                aux_n if cfg.model.combat_aux else None,
                                l_aw.detach() if cfg.model.combat_aux else None,
                                l_ah.detach() if cfg.model.combat_aux else None,
                                b["aux_win"] if cfg.model.combat_aux else None,
                                ao[:, 0] if cfg.model.combat_aux else None,
                                am if cfg.model.combat_aux else None,
                                na if cfg.model.combat_aux else None)
                        if teacher_on:
                            acc3 += torch.where(bad > 0, 0.0, torch.stack([l_anc.detach(), agree, (anchor_n > 0).float() * sample_count]))
                        if skl_on:
                            acc_skl += torch.where(bad > 0, 0.0, torch.stack([l_skl.detach(), agree_s, torch.ones((), device=device),
                                                                              torch.full((), age_s, device=device)]))
                        ep += ep_masked
                        diag[epochs_done].index_add_(0, b["ppo_g"], cols_masked)
                    prof["stats"] += time.perf_counter() - t_stats
                    nb += 1
                epochs_done += 1
                if distributed:
                    ep = ddp.total(ep) / world_size
                epoch_kl, epoch_nb = ep.tolist()
                if epoch_kl / max(epoch_nb, 1) > 1.5 * cfg.target_kl:
                    break
                if epoch == 0 and cache is not None and distributed:
                    # 다음 셔플에서 행 소유 랭크가 바뀐다. 각 후보는 한 랭크만 기록했다.
                    ddp.dist.all_reduce(cache.values)
            cache = None
            anchor_cols.clear()
            mb_kls = torch.stack(mb_kl_buf) if mb_kl_buf else None
            if distributed:
                for metric in (acc, acc2, acc3, fh_acc, rcy_acc):
                    ddp.dist.all_reduce(metric)
                    metric.mul_(inv)
                if cfg.model.public_value_head:
                    ddp.dist.all_reduce(pub_metrics)
                if hc_pub_metrics is not None:
                    ddp.dist.all_reduce(hc_pub_metrics)
                if hp_acc is not None:
                    ddp.dist.all_reduce(hp_acc)
                if mb_kls is not None:
                    ddp.dist.all_reduce(mb_kls)
                    mb_kls.mul_(inv)
                ddp.dist.all_reduce(diag)
                ddp.dist.barrier()
                if rank:
                    distributed_hazard_features(net, fields.get("new_surv"), cfg, device, rank, world_size)
                    ddp.side_updates(pipe, rank, net, opt, muon, device)
                    if ema is not None:
                        for key, val in net.state_dict().items():
                            if key in ema:
                                ema[key].lerp_(val.detach().float(), 1.0 - cfg.ema_decay)
                    if ca_params:
                        ca_group = next(g for g in opt.param_groups if any(p is ca_params[0] for p in g["params"]))
                    total_steps += N
                    version += 1
                    # L2-b：这一批共享内存视图的最后引用交给后台线程放（munmap 不占主线程）
                    bag = [fields, data, per_step, use, perm, host_cols, gain_any]
                    fields = data = per_step = use = perm = host_cols = gain_any = None
                    releaser.drop(bag)
                    del bag
                    continue
                _shm_release(perm_owner)
                perm_owner = None
            acc = acc.tolist(); nb_macro, nb_map = acc[7], acc[9]
            n_skip = int(skipped.item()); nb -= n_skip
            if n_skip:
                # 留档这一批学习数据，离线查非有限值从哪来；最多留 5 份（每份约 200 MB）
                nan_dir = run_dir / "nan_batches"; nan_dir.mkdir(exist_ok=True)
                if len(list(nan_dir.glob("v*.pkl"))) < 5:
                    import pickle
                    with open(nan_dir / f"v{version + 1}.pkl", "wb") as f:
                        pickle.dump({"version": version + 1, "skipped": n_skip, "data": data.select(use),
                                     **{k: v[use] for k, v in per_step.items()}, "adv_raw": adv[use], "forced": forced[use], "macro": macro[use]}, f)
                print(f"第 {version + 1} 版：{n_skip} 个小批梯度不是有限值，已跳过", flush=True)
            for i, k in enumerate(("loss_pi", "loss_v", "entropy", "approx_kl", "clip_frac")):
                stats[k] = acc[i]
            stats["entropy_macro"], stats["loss_v_macro"], stats["entropy_map"] = acc[5], acc[6], acc[8]
            for k in stats: stats[k] /= max(nb_macro if k.endswith("_macro") else nb_map if k.endswith("_map") else nb, 1)
            if cfg.model.public_value_head:
                pub_vals = pub_metrics.tolist()
                if "ppo_vw" in per_step:      # ipw_all: 끝의 두 칸이 가중 합(Σipw·(V_pub − R)², Σipw): loss_v_pub 은 남은 행의 단순 평균, loss_v_pub_ipw 가 대조군과 비교할 가중 평균
                    stats["loss_v_pub_ipw"] = pub_vals[-2] / max(pub_vals[-1], 1e-8)
                    pub_vals = pub_vals[:-2]
                mse, gap, rows, *hl_metrics = pub_vals
                if hl_metrics:
                    stats.update(loss_v_pub_hl=hl_metrics[0] / max(rows, 1), v_pub_hl_gap=hl_metrics[1] / max(rows, 1))
                stats.update(loss_v_pub=mse / max(rows, 1), v_pub_gap=gap / max(rows, 1))
                if hc_pub_metrics is not None:
                    r_mse, r_n, h_mse, h_n = hc_pub_metrics.tolist()
                    if r_n > 0:
                        stats["loss_v_pub_reg"] = r_mse / r_n
                    if h_n > 0:
                        stats["loss_v_pub_hc"] = h_mse / h_n
            if mb_kls is not None:
                valid_kls = mb_kls[mb_kls >= 0]
                if valid_kls.numel() > 0:
                    stats["kl_mb_max"] = round(float(valid_kls.max()), 6)
                    stats["kl_mb_p95"] = round(float(torch.quantile(valid_kls, 0.95)), 6)
            if cfg.combat_temperature != 1.0:
                stats["combat_temp"] = round(cfg.current_combat_temp(version, start_version), 4)
            stats["ent_coef_map"] = map_coef
            a2 = acc2.tolist()
            if cfg.model.value_hl:      # 分类价值头（决策记录 261）：全部步与局外步各自的交叉熵、分类头期望与数值头的均方误差（loss_v 是实际用的价值的）
                stats |= {"hl_beta": round(hl_beta_cur, 4), "hl_coef": round(hl_coef_cur, 4), "loss_hl": a2[0] / max(nb, 1), "loss_v_hl": a2[1] / max(nb, 1), "loss_v_scalar": a2[2] / max(nb, 1),
                          "loss_hl_macro": a2[3] / max(nb_macro, 1), "loss_v_hl_macro": a2[4] / max(nb_macro, 1), "loss_v_scalar_macro": a2[5] / max(nb_macro, 1)}
            if cfg.model.cand_room_head:
                stats["cand_room_n"] = int((per_step["room_y"][use, 0] > 0).sum())
            if cfg.model.combat_aux_v5:
                stats["aux_v5_n"] = int((per_step["risk_y"][use, 0] > 0).sum())
            if hp_acc is not None:      # 전투 종료 HP 분포: 라벨 행 평균 교차 엔트로피, 생존 행의 기대 HP 절대 오차(HP), 예측·실제 사망률
                n_, ce_, alive_, err_, p_, d_ = hp_acc.tolist()
                stats |= {"hp_dist_n": int((per_step["hp_end_y"][use] >= 0).sum()), "loss_hp_dist": ce_ / max(n_, 1),
                          "hp_dist_mae": err_ / max(alive_, 1), "hp_dist_die_p": p_ / max(n_, 1), "hp_dist_die_y": d_ / max(n_, 1)}
            if cfg.model.combat_aux:    # 战斗辅助头：输赢交叉熵、剩余掉血均方误差、平均标签（打赢比例）与平均预测，按有标签的小批平均
                na_ = max(a2[10], 1)
                stats |= {"aux_win_loss": a2[6] / na_, "aux_hp_loss": a2[7] / na_, "aux_win_y": a2[8] / na_, "aux_win_p": a2[9] / na_,
                          "aux_n": int(per_step["aux_m"][use].sum())}
            if cfg.model.recycle:       # 回灌（第 26 条）：第二遍对第一遍的 KL、首选相同的比例、rcy_ 各层权重的范数（离 0 多远）
                r_ = rcy_acc.tolist()
                stats |= {"rcy_kl": r_[0] / max(r_[2], 1), "rcy_agree": r_[1] / max(r_[2], 1),
                          "rcy_w": round(float(sum(m.weight.detach().norm() ** 2 for m in (net.rcy_a, net.rcy_b, net.rcy_c, net.rcy_p)) ** 0.5), 5)}
            if fh_opt is not None:      # 未来读数头：归一化均方误差（1 约等于只猜平均数）、标签数、各维滑动标准差、残差输出层权重的范数（离 0 多远）
                f_ = fh_acc.tolist()
                stats |= {"fh_loss": f_[0] / max(f_[1], 1), "fh_n": int(per_step["fh_m"][use].sum()), **{f"fh_sd_{n_}": x for n_, x in zip(("adv", "hp", "left", "win", "lose"), fh_sd.tolist())},
                          "fh_res_w": round(float(net.fh_res[2].weight.detach().norm()), 5), "fh_res_b": round(float(net.fh_res[2].bias.detach().abs().sum()), 5)}
            if co is not None:
                c_ = co_acc.tolist()
                stats |= {"co_hp_loss": c_[0] / max(c_[2], 1), "co_pot_loss": c_[1] / max(c_[2], 1), "co_n": int(per_step["co_m"][use].sum()),
                          "co_pot_n": int(c_[3])}
            stats["nan_skipped"] = n_skip
            if det_used:
                stats["det_steps"] = det_used       # search_collect：这一版里照部署方式出手的步数（不进策略梯度）
            if teacher_on:
                a3 = acc3.tolist()
                stats |= {"anchor_kl": a3[0] / max(a3[2], 1), "anchor_agree": a3[1] / max(a3[2], 1), "anchor_coef": anc_coef}
            if skl is not None:
                s_ = acc_skl.tolist()
                stats |= {"skl_kl": s_[0] / max(s_[2], 1), "skl_agree": s_[1] / max(s_[2], 1), "skl_n": int(s_[2]), "skl_age": s_[3] / max(s_[2], 1),
                          "skl_buf": skl.size(), "skl_read": skl.stat["read"], "skl_empty": skl.stat["empty"], "skl_coef": cfg.search_kl_coef}
                if skl.stat["err"]:
                    stats["skl_err"] = skl.stat["err"]
            stats["lr_now"] = lr_now
            if muon is not None:
                stats["muon_lr"] = muon.lr
            if value_only:
                stats["value_only"] = True
            mdiag = macro_diag(diag[:max(epochs_done, 1)].cpu().numpy())
            with torch.no_grad():
                gs, gc, gnn = gn_acc.tolist()
                health["grad_norm"] = round(gs / max(gnn, 1), 4); health["grad_clip_frac"] = round(gc / max(gnn, 1), 4)
                health["upd"] = {k: round(float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(ps, h_before[k])))
                                                  / torch.sqrt(sum((q ** 2).sum() for q in h_before[k])).clamp(min=1e-12)), 6)
                                 for k, ps in hgroups.items()}
            del h_before
            t_ppo = time.time() - t_learn
            post_t0 = time.perf_counter()
            if distributed:
                cached = distributed_hazard_features(net, mapped.get("new_surv"), cfg, device, rank, world_size)
                if cached is not None:      # surv_det_coef > 0이고 쌍이 있으면 {"features", "det_features"}
                    surv_buf = dict(surv_buf, **(cached if isinstance(cached, dict) else {"features": cached}))
                del cached
            (ppg_stats, ppg_buf, phi_stats, phi_steps, wp_steps, wp_loss, wp_rounds, surv_stats, distill_stats) = aux_steps(   # M12(aux_phases.py)
                cfg,
                net=net, fwd=fwd, opt=opt, opt_phi=opt_phi, opt_surv=opt_surv, own_clip=own_clip, device=device, version=version, data=data, ret=ret,
                per_step=per_step, use=use, ppg_buf=ppg_buf, hl_coef_cur=hl_coef_cur, w_scalar=w_scalar, phi_fresh=phi_fresh, phi_buf=phi_buf,
                phi_steps=phi_steps, wp_net=wp_net, wp_opt=wp_opt, wp_buf=wp_buf, wp_steps=wp_steps, wp_loss=wp_loss, wp_rounds=wp_rounds,
                surv_buf=surv_buf, stats=stats, distill=distill)
            if cfg.model.survival_mode == "hazard":
                surv_buf = []
            net.eval()
            t_learn = time.time() - t_learn
            if not params_finite(net):
                # 跳过非有限梯度之后仍出现：不发布、不保存，放 STOP 让看门狗不再拉起，等人决定（不自动回退）
                (run_dir / "STOP").write_text(f"第 {version + 1} 版参数出现非有限值，训练自行停下（决策记录 173）\n", encoding="utf-8")
                raise RuntimeError(f"第 {version + 1} 版参数出现非有限值，已停下")

            # ---- 课程进度（只看战斗课程）
            # 固定的 Boss 名额、第二幕真实快照练习不随进度变，不参与进度调节，单独统计
            boss = [t for t in ended if t["mode"] == MODE_COMBAT and t.get("slot") == "boss"]
            fights = {k: [t for t in ended if t["mode"] == MODE_COMBAT and t.get("slot") == k] for k in ("act1", "act2", "act3", "mix")}
            combat = [t for t in ended if t["mode"] == MODE_COMBAT and t.get("slot") is None]
            # 整局的统计（层数、通关率、死因、Boss 过关率）只算从第一层开的局；中途开局的另记 mid_runs（2026-10-26）
            runs = [t for t in ended if t["mode"] == MODE_RUN and not t.get("start_act")]
            mids = [t for t in ended if t["mode"] == MODE_RUN and t.get("start_act")]
            win_rate = float(np.mean([t["win"] for t in combat])) if combat else 0.5
            if not combat:
                pass
            elif win_rate > cfg.progress_up_winrate: progress = min(1.0, progress + cfg.progress_step)
            elif win_rate < cfg.progress_down_winrate: progress = max(0.0, progress - cfg.progress_step)
            version += 1; total_steps += N; steps_since += N
            if own_steps0 is not None:      # 첫 버전 증분 감사(설계서 4.5절 ⑤): 주 옵티마이저가 MAIN 밖의 파라미터를 밟았으면 멈춘다
                audit_first_version(plan, net, opt, own_steps0); own_steps0 = None
            if cfg.model.value_hl and stats.get("loss_v_scalar"):
                r = stats["loss_v_hl"] / max(stats["loss_v_scalar"], 1e-8)
                hl_ratio = r if hl_ratio is None else 0.9 * hl_ratio + 0.1 * r
                if cfg.hl_start is not None and version >= cfg.hl_start and hl_ratio <= cfg.hl_gate:
                    net.hl_beta.fill_(min(1.0, float(net.hl_beta) + 1.0 / max(1, cfg.hl_ramp)))
                stats["hl_ratio"] = hl_ratio
            sync_start = time.perf_counter()
            if distributed:
                phi_changed = "phi_skipped" in phi_stats
                surv_changed = bool(surv_stats)
                full = bool(ppg_stats or distill is not None or (phi_changed and opt_phi is None))
                ddp.side_updates(pipe, rank, net, opt, muon, device, full, phi_changed, surv_changed)
            sync_seconds = time.perf_counter() - sync_start
            if ema is not None:
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if k in ema:
                            ema[k].lerp_(v.detach().float(), 1.0 - cfg.ema_decay)
            publish_start = time.perf_counter()
            publish(net, weights_path, version, progress, shaping(), pub_extra())
            publish_seconds = time.perf_counter() - publish_start
            if bridge is not None:
                bridge.set_version(version)
            parent_prof["post"] = time.perf_counter() - post_t0
            record_t0 = time.perf_counter()

            # ---- 记录
            now = time.time(); sps = steps_since / (now - t_last); t_last, steps_since = now, 0
            rec, flush_cards = build_record(                                    # M14 기록 조립(train_stats.py)
                cfg,
                now=now, version=version, total_steps=total_steps, sps=sps, ended=ended, dropped=dropped, stale=stale, long_kept=long_kept,
                n_deferred=n_deferred, B=B, grp_acc=grp_acc, combat=combat, win_rate=win_rate, boss=boss, fights=fights, runs=runs, mids=mids,
                fresh=fresh, macro=macro, forced=forced, N=N, card_acc=card_acc, run_items=run_items, lag_split=lag_split, rank_lag=rank_lag,
                shaping=shaping, phi_steps=phi_steps, phi_buf=phi_buf, wp_coef=wp_coef, wp_steps=wp_steps, wp_rounds=wp_rounds, wp_loss=wp_loss,
                wp_buf=wp_buf, label_stats=label_stats, phi_stats=phi_stats, distill_stats=distill_stats, ppg_stats=ppg_stats, cur=cur,
                macro_eff=macro_eff, mdiag=mdiag, health=health, fight_end=fight_end, luck=luck, trajs=trajs, bridge=bridge, progress=progress,
                t_collect=t_collect, t_learn=t_learn, t_prep=t_prep, t_ppo=t_ppo, timing=timing, prep_pipe=prep_pipe, sync_seconds=sync_seconds,
                publish_seconds=publish_seconds, t_prep_wait=t_prep_wait, epochs_done=epochs_done, stats=stats)
            # L2-c / P-1（只记录）：小批各段的主机时间合计（fwd 为编译前向的发起、loss_head 含 HL 标签、step 含 Muon 与免调度 Adam），
            # flags.tolist() 发动次数；父路径：结果取回后的准备、PPO 后的统计·EMA·发布，以及上一版的记录、存档、释放；gen-2 回收的次数与秒数
            rec["ppo_profile"] = {**{k: round(v, 4) for k, v in prof.items()}, "mb_wait": round(timing.get("wait", 0.0), 4),
                                  "n_tolist": (sync.n_tolist - n_tolist0) if distributed else 0}
            rec["parent_profile"] = {**{k: round(v, 4) for k, v in parent_prof.items()}, "gc2_n": _GC2[0] - gc2_seen[0], "gc2_s": round(_GC2[1] - gc2_seen[1], 4)}
            gc2_seen = list(_GC2)
            if B.ck is not None:      # 제안 5 K 암: 서브샘플링 통계(실제 유지 비율 κ 등)와 이 버전 미니배치 크기·수집 스텝 기준 sps
                rec.update(B.ck)
                rec["ck_minibatch"] = mb_size; rec["ck_n_mb_ep"] = n_mb_ep
                rec["sps_collect"] = round(sps * B.ck["ck_n_total"] / max(N, 1))      # sps 는 입훈한(솎고 남은) 행 기준이라 κ배로 찍힌다
            if B.slot_stats is not None:
                rec["slot_stats"] = B.slot_stats
                # 일반 실행은 표준 출력을 train.log로 리다이렉트한다. 직접 실행 시에도 슬롯 기록을 남긴다.
                train_log = run_dir / "train.log"
                if version % cfg.log_every == 0 and not (train_log.exists() and os.path.samefile(train_log, 1)):
                    with train_log.open("a", encoding="utf-8") as slot_log:
                        print(f"version={version} slot_stats={json.dumps(B.slot_stats, ensure_ascii=False)}", file=slot_log)
            if B.stage0 is not None:      # 제안 5 0단계 계측(config.stage0_telemetry): 읽기 전용, 학습 수치 불변
                rec["stage0"] = B.stage0
            if flush_cards:
                card_acc = {"cards": [], "ancient": []}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n"); log.flush()
            (run_dir / "status.json").write_text(json.dumps({
                "time": now, "started_at": started_at, "version": version, "total_steps": total_steps, "sps": round(sps),
                "progress": progress, "pid": os.getpid(), "actors": cfg.actors, "envs_per_actor": cfg.envs_per_actor,
                "learner_device": cfg.learner_device, "actor_device": cfg.actor_device, "model": cfg.to_dict()["model"]}, ensure_ascii=False), encoding="utf-8")
            if version % cfg.log_every == 0:
                print(" ".join(f"{k}={v}" for k, v in rec.items() if k not in ("run_floors", "run_choices", "run_deaths", "run_bosses", "phi_fresh", "run_ancient", "run_cards", "run_fresh_kind",
                                                                            "explore_td", "explore_runs", "lag_split", "rank_lag", "cur", "macro_eff", "macro_diag", "boss_deck", "health", "stage0")), flush=True)
            save_t0 = time.perf_counter()
            parent_prof = {"record_prev": save_t0 - record_t0}
            if version % cfg.save_every == 0:
                save_checkpoint(ckpt, net, opt, cfg, version, progress, total_steps, phi_steps, vocab_n, ck_extra())
            release_t0 = time.perf_counter()
            parent_prof["save_prev"] = release_t0 - save_t0
            # 这一批用完（PPO 的组批线程在小批循环结束时已全部取完）：组批进程的批解除共享内存块，换下一批之前
            B.release()
            # L2-b（2026-12-07）：这一批大数组（共享内存视图）的最后引用交给后台线程放，munmap 160 万页不再卡主线程。
            # 先把这里的名字全部清掉再交出去（后台线程 clear() 时它们就是最后的引用）；下一轮开头这些名字都会重新赋值
            bag = [B, data, per_step, use, perm, host_cols, gain_any, trajs, ended, run_items, actions, beh_logp, adv, ret, macro, fresh, forced,
                   legacy, adv_n, w_pi]
            B = data = per_step = use = perm = host_cols = gain_any = trajs = ended = run_items = None
            actions = beh_logp = adv = ret = macro = fresh = forced = legacy = adv_n = w_pi = None
            if distributed:
                bag += [mapped, manifest]
                mapped = manifest = None
            releaser.drop(bag)
            del bag
            parent_prof["release_prev"] = time.perf_counter() - release_t0
            complete_version = True
            if terminate_pending:
                break
    finally:
        releaser.close()
        if rank == 0:
            if distributed and complete_version:
                with contextlib.suppress(BrokenPipeError, OSError):
                    pipe.send(None)
            stop.set()
            if perm_owner is not None:
                _shm_release(perm_owner)
            if B is not None:
                B.release()
            if prep_pipe is not None and not prep_pipe.close(timeout=30):
                print("组批线程 / 进程 30 秒内没有退出，不再等它（线程随进程退出，进程已强行结束）", flush=True)
            if value_probe:
                value_probe.writer.close()
            sampler_stop.set()
            if feeder:
                feeder.stop.set()
            if not distributed or (complete_version and sys.exc_info()[0] in (None, SystemExit)):
                save_checkpoint(ckpt, net, opt, cfg, version, progress, total_steps, phi_steps, vocab_n, ck_extra())
            for p in actors:
                p.join(timeout=10)
                if p.is_alive(): p.kill()
            try: weights_path.unlink()
            except OSError: pass
            for s in weights_path.parent.glob(weights_path.stem + "_ais*.sock"):     # 推理进程被强行结束时留下的套接字文件
                with contextlib.suppress(OSError):
                    s.unlink()


if __name__ == "__main__":
    main()
