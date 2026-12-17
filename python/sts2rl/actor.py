"""采集进程：管理一组引擎进程，用本地策略副本批量推理，把完整的对局轨迹送给学习进程。

两种对局：
- 战斗课程（mode 0）：按课程进度直接开一场战斗；终局奖励 = 胜负 + 血量变化 − 药水消耗，Boss 名额打赢再 +boss_win_bonus。
- 整局（mode 1）：A10 Defect 从 Neow 打到通关或死亡；每多到一层 +floor_reward，打过第一、二幕 Boss 各 +act1/act2_boss_reward，
  通关再 +victory_reward；血量势能（hp_potential，血量越低每点血越值钱）的变化记在导致变化的那一步（死时血量为 0，
  整局合计约为固定的 −run_hp_shaping，只是把“掉血不好、回血好”提前到发生的那一步）；
  非 Boss 战结束时按这场的净掉血再扣 combat_dmg_coef × 掉血 / 开打时最大生命，非 Boss 战里每用一瓶药水扣 run_potion_coef，
  遗物势能（每件 relic_coef）、牌组势能里的稀有卡（每张 rare_coef）的变化记在拿到（失去）遗物的那一步；
  deck_shaping > 0 时，同一幕内相邻两个非战斗决策之间牌组打分的变化 × deck_shaping 记在前一个决策上（现已关闭）。
每个采集进程中前 round(envs × run_fraction) 个引擎固定打整局，其余打战斗课程。
整局的引擎附带玩家快照（选路线时）和战斗信息（战斗开始时），攒进 SnapshotPools，战斗课程用来在真实牌组上练 Boss 和第二幕。
用真实快照练 Boss 的结果连同快照那一刻的局面视图一起送给学习进程，训练牌组打分头。
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import queue
import signal
import time
import traceback
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sts2env import EngineError, VecEnv
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

from .catalog import Catalog
from .config import deck_size_ref
from .curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools
from .features import Ragged, collate_ragged, deck_view, dedup_mode, dedup_rep, dedup_valid, set_dedup
from .model import CO_POT_SLOTS, CombatOutcomeHeads, PolicyValueNet, held_potion_ids, load_state, unified_packed_meta, use_tf32
from .replay import describe
from .room_log import RoomLog
from .solver_pool import SolverPool
from . import winprob_online
from .value_probe import ActorProbe, reward_event
# 관측·선택지 도우미, 탐색, 보상 도우미, 라벨 생성은 잎 모듈에 있고 여기서 다시 내보낸다(설계서 4.4절, 4.7절).
# _actor_loop·_steps·_finish 가 읽고 쓰는 전역 셀(_STOP, _DEDUP_MODE, _cur_version, _FH_LABELS, _CO_LABELS, _BF16_DEVICES)은 이 모듈에 남는다.
from .actor_obs import (  # noqa: F401
    DECK_BINS, NO_DOWNSIDE_RELICS, _enemy_hp, _enemy_left, ancient_offer, cand_name, card_offer, choice_key, deck_bin, frame_sig, is_macro,
    merge_counts, offer_counts, potions_held, relic_offer, relic_skip_detail, relics_held, skipped_free,
)
from .actor_explore import (  # noqa: F401
    EXPLORE_KINDS, _with_valid, combat_explore_choice, combat_explore_logmu, combat_explore_q, combat_explore_spec, combat_explore_valid,
    explore_choice, explore_logmu, explore_spec, swap_dist,
)
from .actor_rewards import boss_score, deck_potential, hp_potential, milestone_scale, ramp, rare_mask, settle_discards  # noqa: F401
from .actor_rewards import boss3_first_reward, milestone_rewards, settle_terminal, shape_deck, shape_hp_relic
from .actor_labels import co_labels, combat_aux_labels, future_labels  # noqa: F401

# F0-d 자리표시자(설계서 4.7절): 다시 대입되는 전역은 쓰는 모듈(actor_rewards.py 의 rare_mask)에만 둔다. 기준선 이름공간 호환용이고 읽는 곳이 없다.
_RARE = None

MODE_COMBAT, MODE_RUN = 0, 1


class Trajectory:
    __slots__ = ("slot_tags", "mode", "obs", "actions", "logp", "logp_mu", "values", "rewards", "version", "vers", "hp_start", "max_hp", "potions", "spec", "floor", "act", "t0",
                 "snap", "snap_n", "view", "label_view", "phi", "phi_prev", "shaped", "hp_last", "hp_shaped", "choices", "pot_held", "pot_pending", "pot_wasted", "deck_phi", "deck_shaped",
                 "room", "cb_hp", "cb_max", "dmg_shaped", "pot_cost", "skip_cost", "relic_phi", "relic_shaped", "cb_key", "cb_floor", "bosses",
                 "elite_fights", "elite_pots", "boss_pots", "ancient", "cards", "req", "cb_log", "forced", "anc", "seg0", "stage2",
                 "wp_last", "wp_shaped", "wp_rows", "wp_deck", "wp_up", "wp_key",
                 "pg_last", "pg_shaped", "bv_last", "bv_shaped", "pq_v", "pq_entry", "tape", "cx_key", "probe", "gid", "sig", "ms_full",
                 "co_real", "cb_first", "co_pred", "seg_fill", "det", "srch_ctx", "srch_b3", "fight0", "nv",
                 "is_hard_case", "hc_fell_back", "hc_entry", "hc_mismatch", "temp", "pmax")

    def __init__(self, mode: int, version: int, spec: dict, slot_tags=None):
        self.slot_tags = slot_tags or {}
        self.mode, self.version, self.spec = mode, version, spec
        self.req = None     # 这一局的 reset 请求（卡住时记进 stuck.jsonl，照着重放可复现）
        self.cb_log = None  # 整局：当前战斗抽中要记房间结果时，开打时的那一半记录（room_log.py）
        self.obs, self.actions, self.logp, self.values, self.rewards = [], [], [], [], []
        self.logp_mu = []   # 每一步实际出手的概率（含强制探索，explore_logmu）的对数；logp 为策略自己的概率，只用来算 KL
        self.temp = []      # 每一步采样温度（combat_temperature；局外始终 1.0，全为 1.0 时队列不附键）
        self.pmax = []      # 제안 5 0단계 계측(config.stage0_telemetry) 또는 K 암(config.confident_keep < 1): 매 스텝 max_a softmax(원 로짓)(T=1, 행동 무관). 꺼져 있으면 비어 있고 큐에 키가 붙지 않는다
        self.forced = []    # 每一步是否被强制探索改过（explore_probs）：这些步是离策略的，学习端特殊处理
        self.nv = []        # 运气校正（config.luck_cv）：这一步之后“平均运气下”的下一步价值 V̄，没算的为 nan；学习端算 δ 时代替真实下一步的价值
        self.det = []       # 每一步是不是照部署方式确定性出手的（search_collect_rooms 的战斗：不犹豫取最大、犹豫时搜索；学习端不进策略梯度）
        self.srch_ctx = None    # search_collect：当前战斗的上下文（第三幕第一个 Boss、开打层数），整局搜索的路上奖励要用
        self.srch_b3 = 0        # search_collect：这一局已开打的第三幕 Boss 场数
        self.anc = []       # 每一步是不是古神三选一的界面（只用于统计，决策记录 202）
        self.vers = []      # 每一步实际用的权重版本：长局跨好几个版本，学习端按步判断是否过旧
        self.tape = None    # 抽中另存回放的整局：每步的 replay.describe（config.run_replay_frac，决策记录 236）
        self.probe = None   # 只读价值诊断的整局标识与分段边界，不进动作或目标计算
        self.cx_key = None  # 战斗定向探索（决策记录 238）上一次抽签的（层数, 第几场, 回合）：每个回合只抽一次
        self.wp_last = None     # 胜率势能（决策记录 189）：上一步的势能 Φ；wp_shaped 为这一局势能塑形的合计
        self.wp_shaped = 0.0
        self.wp_rows = {}       # 胜率模型的训练样本：{层: [(数值特征, 袋子), ...]}，每层最多 wp_per_floor 步（蓄水池抽样）
        self.wp_deck, self.wp_up = [], 0    # 最近一次战斗外的牌组与升级张数（战斗中沿用）
        self.wp_key = None      # 上一次算势能的时刻（winprob_online.checkpoint）
        self.pg_last = None     # 进度势能（决策记录 191）：上一次的势能与这一局的塑形合计
        self.pg_shaped = 0.0
        self.gid = os.urandom(8).hex()     # 局编号：整局分段送出时学习端靠它把同一局的各段接起来（局外优势跨段计算，决策记录 255）
        self.ms_full = 0.0  # 里程碑奖励逐步撤掉（决策记录 271）：这一局按原系数本该拿到的里程碑合计（层数、各幕 Boss），通关时补回撤掉的部分
        self.sig = []       # 同种子成组采集（决策记录 267）：整局里局外决策那一帧的签名（frame_sig），其余步为 0；学习端据此找同组里走到同一局面的局
        self.bv_last = None     # 构筑价值势能（决策记录 252）：上一个战斗外决策的势能与这一局的塑形合计
        self.bv_shaped = 0.0
        self.pq_v = None        # 按学习潜力选题（决策记录 226）：练习用的快照入池时的价值估计
        self.pq_entry = None    # 整局里第三幕第一个 Boss 开打这一步：算完价值后记到池里的这一条上
        self.stage2 = None  # 连打练习（spec 带 next_encounter）：第二场开打后的第一步下标，没打到为 None
        self.seg0 = 0       # 整局分段提交（run_segment_steps）：还没送出的部分从这一步起；各列表仍存整局，下标不变
        self.hp_start = self.max_hp = None
        self.potions = 0
        self.floor = self.act = 0
        self.t0 = time.time()
        self.snap = None    # 整局：最近一次选路线时的玩家快照
        self.snap_n = -10   # 拿到这份快照时已有的步数（只收选路之后紧接着开打的战斗入练习池，决策记录 206）
        self.view = None    # 及那一刻的局面视图
        self.label_view = None   # 战斗课程：用真实快照练 Boss 时，快照那一刻的局面视图（结果是它的打分标签）
        self.phi = []       # 整局：每一步的牌组打分（战斗中的步为 nan）
        self.phi_prev = None     # 上一个非战斗决策的 (步下标, 幕, 打分)
        self.shaped = 0.0   # 牌组打分带来的奖励合计
        self.hp_last = None       # 整局：上一步的血量势能（hp_potential）
        self.hp_shaped = 0.0     # 血量塑形的奖励合计
        self.choices = Counter()  # 整局：局外决策选了什么（choice_key）
        self.pot_held = None      # 整局：上一步手上的药水瓶数
        self.pot_pending = []     # 丢了药水、还没领到新药水的那几步（步下标）
        self.pot_wasted = 0       # 白丢的药水瓶数（受了惩罚的）
        self.deck_phi = None      # 整局：上一个战斗外决策时的牌组势能（deck_potential）
        self.deck_shaped = 0.0    # 牌组规模与升级塑形的奖励合计
        self.room = None          # 整局：当前战斗的房间类型（Monster、Elite、Boss），战斗外为 None
        self.fight0 = 0           # 整局：当前战斗开打时已有的步数（单场战斗步数上限 max_steps_fight 用）
        self.cb_hp = self.cb_max = 0   # 整局：当前战斗开打时的血量、最大生命
        self.dmg_shaped = 0.0     # 非 Boss 战掉血扣分合计
        self.pot_cost = 0.0       # 非 Boss 战用药水扣分合计
        self.skip_cost = 0.0      # 放弃无负面遗物、金币的扣分合计（决策记录 160）
        self.elite_fights = 0     # 整局：打了几场精英战
        self.elite_pots = 0       # 整局：精英战里用了几瓶药水
        self.boss_pots = []       # 整局：每场 Boss 战开打时 (幕, 手上的药水瓶数)
        self.ancient = {}           # 古神三选一遗物：{(层数, 提供的遗物): (幕, 选中的遗物或 None)}
        self.cards = {}             # 选牌奖励：{(层数, 提供的牌): (幕, 选中的牌或 None)}，同评测的 card_offer
        self.relic_phi = None     # 整局：上一步的遗物势能
        self.relic_shaped = 0.0   # 遗物塑形的奖励合计
        self.cb_key = None        # 整局：最近一场战斗（"幕:房间类型:遭遇"，幕从 0 起）及其所在层，用来记死因
        self.cb_floor = -1
        self.bosses = []          # 整局：打过的每场 Boss ["幕:遭遇", 是否打赢]；卡住时正在打的那场不计
        # 跳过稳赢战斗（config.skip_easy，reports/跳过稳赢战斗方案.md）
        self.co_real = False      # 这一局完全真打（开局时以 skip_real_runs 的概率指定），不跳过任何战斗
        self.cb_first = False     # 整局：下一次推理的这一帧是一场战斗的第一帧
        self.co_pred = None       # 整局：这场战斗够条件但真打了（或在完全真打的局里），开战时的预测，打完算校准残差
        self.seg_fill = 0         # 整局分段：这一段里跳过的战斗折合的步数（按这类战斗的平均步数补上，分段长度与原来一样）
        self.is_hard_case = False   # 어려운 사례 재시작 런(hard_case.py): 정규 런 통계·생존 라벨·전투 연습 풀에서 뺀다
        self.hc_fell_back = False   # 은행 재생을 요청했지만 엔진이 새 런으로 대체했다
        self.hc_entry = None        # 첫 프레임 (MAP, floor, act) 일치 검증용 은행 항목
        self.hc_mismatch = False    # 엔진 ok=True였으나 첫 프레임 (MAP, floor, act)이 은행 항목과 불일치

    @property
    def start_act(self) -> int:
        """중간 시작한 런의 시작 막 표지(0이면 1층부터). spec["start_act"]가 저장 위치다."""
        return int(self.spec.get("start_act", 0))

    @start_act.setter
    def start_act(self, act: int) -> None:
        if act:
            self.spec["start_act"] = int(act)
        else:
            self.spec.pop("start_act", None)


_STOP = None


def allocate_slots(n_actors: int, slots: list[dict]) -> list[int]:
    """최대 잔여법으로 순서대로 배정하고 빈 슬롯은 가장 과다 배정된 슬롯에서 채운다."""
    weights = np.array([s["weight"] for s in slots], dtype=np.float64)
    quotas = n_actors * (weights / weights.sum())
    counts = quotas.astype(int)
    order = np.argsort(counts - quotas, kind="stable")
    counts[order[:n_actors - counts.sum()]] += 1
    if n_actors >= len(slots):
        for empty in np.flatnonzero(counts == 0):
            donor = np.argmax(np.where(counts > 1, counts - quotas, -np.inf))
            counts[donor] -= 1
            counts[empty] += 1
    return np.repeat(np.arange(len(slots)), counts).tolist()


def run_actor(rank: int, cfg, weights_path: str, out_queue, stop_event, infer_sock: str | None = None) -> None:
    """infer_sock：config.actor_infer_server 时推理进程的套接字（sts2rl/actor_infer_server.py）；这时采集进程不建网络、不读权重文件、
    不碰显卡，整批帧发给推理进程。None（默认）时与原来相同，本进程自己持有网络推理。"""
    global _STOP
    _STOP = stop_event
    if cfg.slot_mix:
        cfg = cfg.for_slot(allocate_slots(cfg.actors, cfg.slot_mix)[rank])
    # 采集进程（连同之后创建的线程和引擎子进程，nice 按线程继承）让学习进程优先用 CPU：
    # 4090 机上 CPU 被 256 个引擎占满时，学习一次从 3.05 秒降到 2.89 秒，训练吞吐 +6.5%（2026-10-26 实测）
    if cfg.actor_nice:
        try:
            os.nice(cfg.actor_nice)
        except OSError:
            pass
    try:
        if cfg.env_backend == "rust":
            from sts2env.rust_collector import RustCollector

            def terminate(signum, frame):
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, terminate)
            with open(os.path.join(cfg.run_dir, "engine.log"), "ab") as log:
                with contextlib.closing(RustCollector(cfg, log)) as env:
                    _actor_loop(rank, cfg, weights_path, out_queue, stop_event, env, infer_sock=infer_sock)
        else:
            _actor_loop(rank, cfg, weights_path, out_queue, stop_event, infer_sock=infer_sock)
    except Exception:
        out_queue.put(("error", rank, traceback.format_exc()))
    finally:
        # 退出时不等待队列把剩余数据写完：学习进程可能已经不在，等待会让本进程永远挂住
        out_queue.cancel_join_thread()


def ancient_rows(obs, modes, vocab: list[str]) -> np.ndarray:
    """先古界面是观测属性：无论强制探索关闭、过期或未配置先古概率，都要记录。"""
    return np.array([mode == MODE_RUN and is_macro(o) and ancient_offer(o, 0, vocab) is not None
                     for o, mode in zip(obs, modes)], dtype=bool)


_weights_mtime: dict[str, int] = {}
_DEDUP_MODE = ["off"]   # 这个采集进程采样动作时用的去重模式（dd，采集进程开头设置）：随轨迹送出（dedup_mode），学习端据此跳过 rep_actions 的重算
_PROF: list = [None]    # 这个采集进程的分段计时（config.actor_profile，ActorProf）：_finish、send_segment 取走随轨迹送出；关时为 None，轨迹不多任何键
_cur_version = [-1]     # 这个采集进程当前用的权重版本：随轨迹送出（v_send），学习端把落后版本数拆成“采集时已落后”和“排队等待”两段（决策记录 196）


class ActorProf:
    """采集主循环的分段计时（config.actor_profile，只统计）。lap(k) 把上一个记号到现在的时间记到第 k 段（None：不记进任何一段），
    take() 先把当前这段记到 t_post（轨迹只在逐行处理里送出），再交出自上次 take 以来的各段与墙钟秒数并清零：各条轨迹的 prof 直接相加不会重复计。
    t_env 等引擎（recv_ready），t_feat 组帧（from_obs；本地推理时另含 collate_ragged 与搬到设备），t_infer 前向（本地 infer_phi，或 client.infer
    的编码、排队、往返），t_post 抽样、逐行处理与送队列（含队列满时的阻塞；阻塞发生在取走之后，记到下一条）。每秒一次的查权重等只进 t_wall。"""
    STAGES = ("t_env", "t_feat", "t_infer", "t_post")
    __slots__ = ("acc", "mark", "t0")

    def __init__(self):
        self.acc = dict.fromkeys(self.STAGES, 0.0)
        self.mark = self.t0 = time.perf_counter()

    def lap(self, stage: str | None) -> None:
        now = time.perf_counter()
        if stage is not None:
            self.acc[stage] += now - self.mark
        self.mark = now

    def take(self) -> dict:
        self.lap("t_post")
        out = {**self.acc, "t_wall": self.mark - self.t0}
        self.acc = dict.fromkeys(self.STAGES, 0.0)
        self.t0 = self.mark
        return out


def _prof_key() -> dict:
    """轨迹里的 "prof" 键；actor_profile 关时为空字典（键集合与原来相同）。"""
    return {"prof": _PROF[0].take()} if _PROF[0] is not None else {}


def infer_autocast(cfg, device: torch.device):
    """采集进程网络前向的自动混合精度（config.actor_bf16，2026-12-03）：开了且在显卡上时为 bf16 autocast，否则什么都不做（与原来逐位相同）。
    只包网络（及跳过稳赢战斗的结果头）的前向；取回的对数几率、价值要 .float()，抽样、log_softmax、logp 都在 fp32 上做。"""
    if getattr(cfg, "actor_bf16", False) and device.type in _BF16_DEVICES:
        return torch.amp.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


_BF16_DEVICES = ("cuda",)       # actor_bf16 生效的设备（测试里加上 "cpu" 在 CPU 上对照 bf16 路径）


def policy_pmax(logits: torch.Tensor) -> np.ndarray:
    """제안 5 0단계: 행마다 max_a softmax(logits)[a] (float32, 행 수). logits는 온도 적용 전의 원 로짓(중복 행동·패딩은 이미 -inf 마스크).
    뽑힌 행동·강제 탐색·온도와 무관하고 난수를 쓰지 않는다(표본화 이전·이후 어느 쪽에서 불러도 RNG 불변)."""
    return torch.softmax(logits.float(), -1).max(-1).values.cpu().numpy().astype(np.float32)


def stable_sparse_sizes(batch: dict, cfg_model) -> dict:
    """编译前向（actor_compile）用：把行数常在 0、1、≥ 2 之间变的稀疏下标数组补到 ≥ 2 行（原地改 batch，返回它），输出不变（2026-12-12）。
    Dynamo 即使 dynamic=True 也把大小 0 和 1 各特化成一张图：招式推演记录 roll_tok（0 / 1 / ≥ 2）单独就要三张图，再乘上 _encode 里
    gain_tok、enc_src、fut_tok 的 numel() 分支，很快超过 recompile_limit（8），之后没命中缓存的批整批不编译、即时执行。
      - priv_enc / roll_tok：同学习端 model.packed_learner_layout 的做法——补的行指向多出来的一行价值（priv_scratch，前向里算完丢掉）；
      - fut_tok / orc_tok 只有 1 行时补 1 行权重为 0 的（加的是 0）；0 行不补（那条分支整个不走，补了会多加输出层的偏置）。
    gain_tok、enc_src 的 numel() 分支在冻结区（model.py）里，加的量不是 0，这里不动：各自最多再分出 0 / 1 / ≥ 2 三种。"""
    n_tok, B = batch["tok_ints"].shape[0], batch["core_idx"].shape[0]
    if batch.get("priv_enc") is not None and n_tok:
        batch["priv_scratch"] = True
        for name, steps in (("priv_enc", "priv_enc_step"), ("roll_tok", "roll_step")):
            missing = 2 - batch[name].shape[0]
            if missing > 0:
                for key, fill in ((name, 0), (steps, B)):
                    a = batch[key]
                    batch[key] = torch.cat((a, a.new_full((missing, *a.shape[1:]), fill)))
    for on, keys in ((cfg_model.future_content, ("fut_tok", "fut_step", "fut_code", "fut_w")),
                     (cfg_model.oracle, ("orc_tok", "orc_step", "orc_slot", "orc_sub", "orc_w"))):
        if on and n_tok and batch.get(keys[0]) is not None and batch[keys[0]].shape[0] == 1:
            for key in keys:        # 下标都补 0（第 0 条记录、第 0 步、第 0 个编号），权重补 0.0：这一行加的是 0
                a = batch[key]
                batch[key] = torch.cat((a, a.new_zeros((1, *a.shape[1:]))))
    return batch


def infer_phi(net, batch: dict, cfg, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """采集进程主循环的一遍前向：(对数几率, 价值, 牌组打分对数几率)，都为 fp32。actor_bf16 关时 .float() 是空操作（返回原张量）。"""
    if getattr(cfg, "actor_cudagraph", False):
        runner = getattr(net, "_actor_runner", None)
        if runner is None:
            from .actor_cg import CUDAGraphActorRunner
            runner = CUDAGraphActorRunner(net)
            net._actor_runner = runner
        with infer_autocast(cfg, device):
            logits, values, z = runner(batch)
        return logits.float(), values.float(), z.float()
    forward = net.forward_phi
    if getattr(cfg, "actor_compile", False):
        forward = getattr(net, "_compiled_actor_phi", None)
        if forward is None:
            torch.fx.experimental._config.use_duck_shape = False
            if hasattr(torch._inductor.config.triton, "mix_order_reduction"):
                torch._inductor.config.triton.mix_order_reduction = False
            # 원본 모듈에 가중치를 적재하므로 버전이 바뀌어도 같은 함수를 사용한다.
            forward = torch.compile(net.forward_phi, mode="default", dynamic=True)
            net._compiled_actor_phi = forward
        batch = batch.copy()
        for key, ref in (("width", "width_ref"), ("ca_dense_W", "dense_width_ref"), ("mem_W", "mem_width_ref"), ("upk_max", "upk_max_ref")):
            size = batch.pop(key, None) if key != "width" else batch.get(key)
            if size is None:
                continue
            shape = batch["core_idx"].new_empty((size, 0), dtype=torch.uint8)
            torch._dynamo.maybe_mark_dynamic(shape, 0)
            batch[ref] = shape
        if batch["cand_mult"] is None:
            batch["cand_mult"] = torch.ones_like(batch["cand_step"], dtype=torch.float32)
        stable_sparse_sizes(batch, net.cfg)       # 稀疏下标补到 ≥ 2 行：少几种要重新编译的形状，输出不变
    with infer_autocast(cfg, device):
        logits, values, z = forward(batch)
    return logits.float(), values.float(), z.float()


def load_weights(net: PolicyValueNet, path: str, current: int, wp: dict | None = None, use_ema: bool = False,
                 co: dict | None = None, extra_out: dict | None = None) -> tuple[int, float, float]:
    """权重文件 = {"version", "progress", "shaping", "state"}；版本没变就不加载。shaping 为牌组打分奖励的系数（打分头还没训练好时为 0）。
    采集进程每秒查一次：文件修改时间没变就直接返回，不再每次整个读进来（原来这一项占采集进程约 13% 的 CPU）。"""
    try:
        mtime = os.stat(path).st_mtime_ns
        if current >= 0 and _weights_mtime.get(path) == mtime:
            return current, -1.0, -1.0
        blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        _weights_mtime[path] = mtime
    except Exception:
        return current, -1.0, -1.0    # 还没有或正在被替换，下次再试
    if blob["version"] != current:
        # use_ema：评测用学习端的滑动平均权重（决策记录 223），文件里没有就用当前参数
        load_state(net, blob["ema_state"] if use_ema and blob.get("ema_state") else blob["state"])
        # 胜率势能的模型与系数（决策记录 189）：wp 为 {"net", "coef", "device"}，随权重一起换
        if wp is not None and blob.get("winprob"):
            if wp.get("net") is None:
                wp["net"] = winprob_online.build(blob["winprob"]["args"]).to(wp["device"]).eval()
            wp["net"].load_state_dict(blob["winprob"]["model"])
            wp["coef"] = float(blob.get("wp_coef", 0.0))
        # 跳过稳赢战斗的结果头（model.CombatOutcomeHeads）：co 为 {"mod", "ok"}，随权重一起换；文件里没有时 ok 为假，不跳过
        if co is not None and blob.get("co_state"):
            co["mod"].load_state_dict(blob["co_state"]); co["ok"] = True
        if extra_out is not None:
            if "combat_temp" in blob:
                extra_out["combat_temp"] = float(blob["combat_temp"])
            else:
                extra_out.pop("combat_temp", None)
    return blob["version"], blob["progress"], blob.get("shaping", 0.0)


def luck_room(cfg, t: "Trajectory") -> bool:
    """运气校正（config.luck_cv）要不要管这一场战斗。luck_cv_rooms 为逗号分隔的房间类型（boss、elite、monster），或 "all" 为全部战斗。
    整局按当前战斗的房间类型；战斗练习按 spec：Boss 为 Boss 名额、Boss 房间、随机牌组的 boss 遭遇与连打（与结算时 is_boss 的判断相同），
    精英为精英房间与随机牌组的 elite 遭遇（同结算时的 is_elite），其余算普通战。"""
    kinds = {x.strip().lower() for x in str(cfg.luck_cv_rooms).split(",") if x.strip()}
    if "all" in kinds:
        return True
    if t.mode == MODE_RUN:
        return t.room is not None and t.room.lower() in kinds
    s = t.spec
    enc = str(s.get("encounter", "")).lower()
    if s.get("slot") == "boss" or s.get("room") == "Boss" or enc == "boss" or bool(s.get("next_encounter")):
        return "boss" in kinds
    if s.get("room") == "Elite" or enc == "elite":
        return "elite" in kinds
    return "monster" in kinds


def luck_ended(o) -> bool:
    """这一帧是不是已经打完了这场战斗（局结束、卡住、离开战斗或没有可选动作）：这样的推演或真实那一步不做运气校正。"""
    return bool(o.done or o.stuck or o.num_actions == 0 or not o.in_combat)


def _actor_loop(rank: int, cfg, weights_path: str, out_queue, stop_event, env=None, infer_sock: str | None = None) -> None:
    torch.set_num_threads(cfg.actor_threads)
    client = None
    if infer_sock is not None:
        # 共用推理进程（config.actor_infer_server）：本进程只在 CPU 上抽样，不建网络、不读权重文件、不碰显卡（不 use_tf32，免得碰 CUDA）
        from .actor_infer_server import ActorInferClient, unsupported_reason
        if (why := unsupported_reason(cfg)) is not None:
            raise ValueError(f"actor_infer_server 还不支持：{why}")
        dev = "cpu"
    else:
        use_tf32()
        # actor_device "cuda:1,2,3" spreads actor processes over several GPUs round-robin by rank (multi-GPU rental hosts, 2026-11-25)
        dev = cfg.actor_device
        if dev.startswith("cuda:") and "," in dev:
            # 与推理进程同一个解析（"cuda:2,3" 与 "cuda:2,cuda:3" 两种写法都认；原来后一种会拼出 "cuda:cuda:3"）
            from .actor_infer_server import rank_device
            dev = rank_device(dev, rank)
    parent = os.getppid()
    device = torch.device(dev)
    wp = {"net": None, "coef": 0.0, "device": device}     # 胜率势能的模型与系数（随权重换，决策记录 189）
    prog_on = cfg.prog_floor > 0 or any(float(x) > 0 for x in cfg.prog_boss)     # 进度势能（决策记录 191）
    bv_est = None       # 构筑价值势能（决策记录 252）：冻结的模型，采集进程各自在 CPU 上算
    if cfg.bv_shaping > 0 and cfg.bv_model:
        from .buildvalue_model import Estimator, obs_row as bv_row
        bv_est = Estimator(cfg.bv_model)
    rng = np.random.default_rng(cfg.seed * 1000 + rank)
    slot_tags = {}
    if cfg.slot_mix:
        if not hasattr(cfg, "slot_id"):
            cfg = cfg.for_slot(allocate_slots(cfg.actors, cfg.slot_mix)[rank])
        slot_tags = dict(slot_id=cfg.slot_id, game_mode_id=int(cfg.game_mode == "dread"))
    cat = Catalog(cfg.game_version)
    vocab = cat.vocab
    free_pots = {i for i, k in enumerate(vocab) if k.startswith("POTION.") and k[len("POTION."):] in set(cfg.potion_free)}
    explore = {k: float(v) for k, v in (cfg.explore_probs or {}).items() if float(v) > 0}
    cexp = {k: dict(v) for k, v in (cfg.combat_explore or {}).items() if any(float(x) > 0 for x in (v or {}).values())}
    if cexp and not cfg.explore_offpolicy:
        raise ValueError("combat_explore 要求 explore_offpolicy 为开（改选的步要按行为分布 μ 记概率，决策记录 238）")
    cgate = dict(cfg.combat_explore_gate or {})
    temper = dict(cfg.explore_temper or {})
    cur = CombatCurriculum(cat, CurriculumConfig.for_character(cfg.character, game_mode=cfg.game_mode), seed=cfg.seed * 1000 + rank)
    w = np.asarray(cfg.boss_act_probs, dtype=float); cur.boss_act_probs = tuple(w / w.sum())
    cur.loss_power = cfg.boss_loss_power
    cur.elite_loss_power = cfg.elite_loss_power
    cur.pq_weight, cur.pq_power, cur.pq_drop, cur.pq_mix = cfg.boss_pq_weight, cfg.boss_pq_power, cfg.boss_pq_drop, cfg.boss_pq_mix
    pools = SnapshotPools(cfg.snapshot_pool)
    act_pools = {1: deque(maxlen=cfg.act_start_pool), 2: deque(maxlen=cfg.act_start_pool)}   # 开幕快照（中途开局用）
    start_p = np.asarray(cfg.run_start_probs, dtype=float); start_p = start_p / start_p.sum()
    solver = SolverPool(cfg, rank)
    # 房间结果记录（room_log.py）：单独的随机数，不改变课程抽样的随机数序列
    room_log = RoomLog(cfg.run_dir, rank, cfg.room_log, np.random.default_rng(cfg.seed * 1000 + rank + 7777))
    tape_rng = np.random.default_rng(cfg.seed * 1000 + rank + 9999)     # 整局回放的抽样，同样单独用一份随机数
    tape_dir = os.path.join(cfg.run_dir, "run_replays")
    value_probe = ActorProbe(cfg, rank) if cfg.value_probe else None
    from .content import with_catalog
    net = with_catalog(PolicyValueNet(cfg.model), cfg.game_version).eval() if infer_sock is None else None
    # 动作去重（config.action_dedup）：本进程的组批默认值与学习端同一个设置；采集推理的组批另外显式传
    dd = set_dedup(dedup_mode(cfg.action_dedup, cfg.action_dedup_scope))
    _DEDUP_MODE[0] = dd     # 本进程所有动作（采样、取最大、强制探索、搜索出手）都只落在 dd 下的代表候选上，随轨迹标注
    # 跳过稳赢战斗（config.skip_easy，reports/跳过稳赢战斗方案.md）：结果头随权重换；判定、抽结果用单独的随机数，不改变课程抽样的随机数序列
    co = {"mod": CombatOutcomeHeads(cfg.model.d).eval(), "ok": False} if cfg.skip_easy else None
    skip_rng = np.random.default_rng(cfg.seed * 1000 + rank + 5555)
    skip_black = tuple(cfg.skip_blacklist or ())
    skip_off: dict = {}         # （幕, 房间）→ 掉血校准偏差：真打的够条件战斗里，实际战后血量比例减预测期望，按 skip_hp_ema 滚动
    skip_steps: dict = {}       # （幕, 房间）→ 真打这类战斗的平均步数（跳过时给整局分段补步），滚动估计；没数据时用下表（第 24,020 版实测）
    SKIP_STEPS0 = {(0, "Monster"): 26, (0, "Elite"): 34, (1, "Monster"): 34, (1, "Elite"): 37, (2, "Monster"): 36, (2, "Elite"): 49}
    _CO_LABELS[0] = bool(cfg.co_heads)
    _FH_LABELS[0] = int(cfg.fh_h) if cfg.model.future_head else 0
    version, progress, shaping = -1, cfg.progress_init, 0.0
    use_ema_act = getattr(cfg, "acting_weights", "y") == "sf_x"
    w_extra: dict = {}
    combat_temp = float(getattr(cfg, "combat_temperature", 1.0)) if getattr(cfg, "combat_temp_ramp", 0) <= 0 else 1.0
    if infer_sock is not None:
        client = ActorInferClient(infer_sock, stop_event=stop_event)
    while version < 0 and not stop_event.is_set():
        if client is not None:      # 权重版本、progress、shaping、combat_temp 都问推理进程
            client.meta()
            version, p, sh = client.apply_meta(w_extra)
        else:
            version, p, sh = load_weights(net, weights_path, version, wp, use_ema=use_ema_act, co=co, extra_out=w_extra)
        _cur_version[0] = version
        if p >= 0:
            progress, shaping = p, sh
        if "combat_temp" in w_extra:
            combat_temp = float(w_extra["combat_temp"])
        if version < 0:
            time.sleep(0.2)
    if net is not None:
        net.to(device)
        net.fast = bool(getattr(cfg, "actor_fast", False)) and not bool(getattr(cfg, "actor_cudagraph", False)) and device.type == "cuda"
    if co is not None:
        co["mod"].to(device)
    det_rooms = {r for r in cfg.det_greedy_rooms.split(",") if r}     # 整局里按贪心确定性出手的房间（det），默认空
    srch = None     # 采集端用搜索出手（2026-11-17，局外适应搜索战斗，sts2rl/actor_search.py）；默认关
    if cfg.search_collect_rooms:
        from .actor_search import ActorSearch
        srch = ActorSearch(cfg, net, device, rank, version)
        print(f"采集进程 {rank}：{cfg.search_collect_rooms} 的战斗照部署方式出手（犹豫时 {cfg.search_collect_sims} 次模拟的树搜索）", flush=True)

    n = cfg.envs_per_actor
    n_run = int(round(n * cfg.run_fraction))
    # 第三幕双 Boss 专项（决策记录 287）：题目文件按修改时间重读
    chain = {"path": (cfg.chain_problems if os.path.isabs(cfg.chain_problems) else os.path.join(cfg.run_dir, cfg.chain_problems)) if cfg.chain_problems else "",
             "mtime": None, "items": [], "w": None}

    def chain_reload() -> None:
        try:
            mt = os.path.getmtime(chain["path"])
        except OSError:
            return
        if mt == chain["mtime"]:
            return
        items = [json.loads(l) for l in open(chain["path"], encoding="utf-8") if l.strip()]
        items = [x for x in items if x.get("next") and x.get("snap") and float(x.get("w", 1.0)) > 0]
        if items:
            w = np.array([float(x.get("w", 1.0)) for x in items])
            chain.update(mtime=mt, items=items, w=w / w.sum())
            print(f"采集进程 {rank} 读入专项题目 {len(items)} 道", flush=True)
    # 引擎的标准错误（卡住原因、异常堆栈）写到运行目录，便于事后查
    if env is None:
        env = VecEnv(n, log=open(os.path.join(cfg.run_dir, "engine.log"), "ab"), engine=cfg.engine)
    trajs: list[Trajectory | None] = [None] * n
    ready_obs: dict[int, object] = {}
    # 运气校正（config.luck_cv）：在途的推演 {引擎下标: 状态}；推演都回来、真实那一步也回来的，等下一次凑批时一起算价值
    cv: dict[int, dict] = {}
    cv_ready: list[tuple] = []
    luck_rng = np.random.default_rng(cfg.seed * 1000 + rank + 7_000_003)      # 单独的随机数，不改变其余抽样的序列
    grp = {"seed": None, "left": 0}     # 同种子成组采集（决策记录 267）：当前在发的种子与还要发几局
    # 训练加血（config.train_bonus_hp，铁甲战士决策记录第 24 条）：只加在训练采集的 reset 上（整局与战斗练习），评测等别处不带
    bonus_flags = {"bonus_hp": int(cfg.train_bonus_hp)} if cfg.train_bonus_hp else {}
    mode_flags = cfg.mode_flags()      # 게임 모드와 관측 형식: 전체 런과 전투 연습의 모든 reset에 싣는다
    # 어려운 사례 재시작(config.hard_case_frac): 전용 난수를 쓴다. 0이면 임포트도 난수 소비도 없다
    hc_bank = hc_rng = None
    hc_fallbacks = Counter()
    hc_mismatches = Counter()
    if cfg.hard_case_frac > 0:
        from . import hard_case
        if cfg.env_backend != "rust":
            raise ValueError("hard_case_frac > 0 은 env_backend=rust에서만 쓴다")
        hc_rng = np.random.default_rng(cfg.seed * 1000 + rank + 3_000_017)
        hc_bank = hard_case.HardCaseBank.for_config(cfg)
        print(f"采集进程 {rank}：hard-case 은행 {len(hc_bank)}건, 비율 {cfg.hard_case_frac}", flush=True)
    pkg_rng = None
    pkg_inject_fn = None
    if getattr(cfg, "combat_pkg_frac", 0.0) > 0:
        from .pkg_inject import maybe_inject_combat_package
        pkg_rng = np.random.default_rng(cfg.seed * 1000 + rank + 5_000_029)
        pkg_inject_fn = maybe_inject_combat_package
        if rank == 0:
            print(f"采集进程 {rank}：Layer-1 combat package injection ON ({cfg.combat_pkg_set}, frac={cfg.combat_pkg_frac})", flush=True)

    def start(i: int):
        if i < n_run:
            spec = {"character": cfg.character, "ascension": 10, "seed": f"R{rank}_{int(rng.integers(1 << 40))}"}
            hc = None       # (은행 항목, reseed_ooc 시드)
            if hc_bank is not None and hc_rng.random() < cfg.hard_case_frac:
                hc_bank.reload()
                hc = hc_bank.sample(hc_rng)
            if cfg.run_group > 1 and hc is None:       # 同一个种子连续发给 run_group 局（接着空出来的引擎），学习端按种子成组
                if grp["left"] <= 0:
                    grp["seed"], grp["left"] = spec["seed"], cfg.run_group
                spec["seed"] = grp["seed"]; spec["grp"] = cfg.run_group; grp["left"] -= 1
            a = int(rng.choice(len(start_p), p=start_p)) if start_p[0] < 1 else 0
            # privileged：只有训练采集要特权特征（抽牌顺序、预抽的遭遇、怪物抽签推演），只给价值网络；评测、实机、搜索都不要（决策记录 161）
            req = {"op": "reset", "mode": "run", "snapshots": True, "route_summary": cfg.route_summary, "privileged": True,
                   **{k: v for k, v in spec.items() if k != "grp"}}
            req.update(cfg.cut_flags())         # 局面重复截断、跨回合无进展判输（引擎 RunSession.LoopCut、StallTurns）
            req.update(bonus_flags)             # 训练加血（铁甲战士决策记录第 24 条），关闭时为空
            req.update(mode_flags)
            if cfg.model.future_content:
                req["future_content"] = True    # 整局预生成内容（决策记录 259）：战斗外的帧多出类型 17 的记录，只进价值头
            if cfg.model.oracle:
                req["oracle"] = True            # 预知记录（决策记录 280）：战斗外的帧多出类型 20 的记录，只进价值头
            if cfg.manual_gold_start is not None and rng.random() < ramp(cfg.manual_gold_start, cfg.manual_gold_span, version):
                req["auto_gold"] = False        # 金币改由策略领（决策记录 160），按版本逐步提高这样开局的比例
            if a and act_pools.get(a):       # 中途开局：从这一幕的开幕快照里随机取一份；池子还空就从第一层开
                pool = act_pools[a]
                req["act_start"] = pool[int(rng.integers(len(pool)))]
                spec["start_act"] = a
            if hc is not None:      # 은행의 패배 런을 지도 결정까지 재생하고 숨은 정보만 다시 뽑는다. 재생에 실패하면 엔진이 fallback_seed로 새 런을 연다
                entry, reseed = hc
                req.update(seed=entry["seed"], replay=entry["actions"], reseed_ooc=int(reseed), fallback_seed=spec["seed"])
                spec["seed"] = entry["seed"]
            trajs[i] = Trajectory(MODE_RUN, version, spec, slot_tags)
            trajs[i].req = req
            if hc is not None:
                trajs[i].start_act = int(entry["act"]) + 1     # 0이 아니어야 정규 런 통계·생존 라벨과 분리된다
                trajs[i].is_hard_case = True
                trajs[i].hc_entry = entry
            if cfg.skip_easy and skip_rng.random() < cfg.skip_real_runs:
                trajs[i].co_real = True; trajs[i].choices["SKIP_REAL_RUN"] += 1    # 完全真打的局：不跳过任何战斗（对照与校准）
            if value_probe and hc is None:
                value_probe.begin(trajs[i])
            if cfg.run_replay_frac > 0 and "start_act" not in spec and tape_rng.random() < cfg.run_replay_frac:
                trajs[i].tape = []
            env.send(i, req)
        elif chain["path"] and (chain_reload() or chain["items"]):
            spec = cur.chain_problem(chain["items"], chain["w"])
            spec.pop("_pid", None)
            trajs[i] = Trajectory(MODE_COMBAT, version, spec, slot_tags)
            trajs[i].label_view = None
            trajs[i].pq_v = None
            trajs[i].req = {"op": "reset", "mode": "combat", "spec": spec, "privileged": True, **cfg.cut_flags(), **bonus_flags, **mode_flags}
            if value_probe:
                value_probe.begin(trajs[i])
            env.send(i, trajs[i].req)
        else:
            spec = cur.sample(progress, cfg.boss_fraction, pools, cfg.boss_real_share, (cfg.act1_fraction, cfg.act2_fraction, cfg.act3_fraction),
                              cfg.probe_share, (cfg.act1_elite_share, cfg.act2_elite_share, cfg.act3_elite_share),
                              solver, cfg.solver_share, cfg.mix_fraction, cfg.mix_elite_share,
                              cfg.second_boss_share, cfg.boss_chain_share)
            view = spec.pop("_view", None)
            pv = spec.pop("_pv", None)
            pkg_name = None
            if (pkg_rng is not None and spec.get("player_snapshot")
                    and not spec.get("probe") and not spec.get("cert")
                    and pkg_rng.random() < cfg.combat_pkg_frac):
                pkg_name = pkg_inject_fn(spec, cfg.combat_pkg_set, cfg.character, pkg_rng)
            trajs[i] = Trajectory(MODE_COMBAT, version, spec, slot_tags)
            trajs[i].label_view = None if pkg_name else view
            trajs[i].pq_v = None if pkg_name else pv
            if pkg_name:
                trajs[i].choices[f"PKG_{pkg_name}"] += 1
            trajs[i].req = {"op": "reset", "mode": "combat", "spec": spec, "privileged": True, **cfg.cut_flags(), **bonus_flags, **mode_flags}
            if value_probe:
                value_probe.begin(trajs[i])
            env.send(i, trajs[i].req)

    def log_stuck(t: Trajectory, reason: str, detail: str = "") -> None:
        """卡住的局记一行到 run_dir/stuck.jsonl（2026-10-27 起）：原因、哪一版、开局请求原文、依次走过的动作、最后几步的决策类型，
        照着重放（reset 请求带 "replay": actions）就能复现。引擎判卡住、引擎报错的，引擎日志里另有带游戏报错全文的 [stuck-detail] / [error-detail]。"""
        try:
            with open(os.path.join(cfg.run_dir, "stuck.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": round(time.time(), 1), "rank": rank, "version": t.version, "reason": reason, "detail": detail[:500],
                                    "mode": "run" if t.mode == MODE_RUN else "combat", "act": int(t.act), "floor": int(t.floor), "steps": len(t.actions),
                                    "recent": [o.decision.name for o in t.obs[-30:]], "req": t.req, "actions": [int(a) for a in t.actions]},
                                   ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as e:      # 记不下来不影响采集
            print(f"采集进程 {rank} 卡住记录写入失败：{e}", flush=True)

    def end(t: Trajectory, final) -> None:
        win = _finish(cfg, t, final, out_queue, rank)
        if value_probe:
            value_probe.finish(t, final)
        if t.tape and not final.stuck:
            save_run_replay(tape_dir, cfg.run_replay_keep, t, win, final, tape_rng)
        is_pkg = any(k.startswith("PKG_") for k in t.choices)
        if t.mode == MODE_COMBAT and t.spec.get("player_snapshot") and not is_pkg and not final.stuck and t.hp_start is not None and room_log.sample():
            room_log.write({"src": "practice", "v": t.version, "slot": t.spec.get("slot"), "act": t.spec.get("act"), "room": t.spec.get("room"),
                            "enc": t.spec.get("encounter"), "probe": bool(t.spec.get("probe")), "snap": t.spec["player_snapshot"],
                            "hp0": int(t.hp_start), "max0": int(t.max_hp), "hp1": int(final.hp), "win": bool(win), "pots_used": int(t.potions),
                            "steps": len(t.obs)})
        if t.spec.get("cert"):
            solver.record(t.spec["cert"], win)
        if t.mode == MODE_COMBAT and not final.stuck and not is_pkg:      # 各幕 Boss 真实快照按输率加权（决策记录 187；扩展至 1/2 幕及第 3 幕单打）
            if t.spec.get("next_encounter"):
                cur.record(("chain", t.spec["encounter"], t.spec["next_encounter"]), win)
                if cfg.boss_pq_weight and getattr(t, "pq_v", None) is not None:     # 按学习潜力选题的校准数据（决策记录 226）
                    try:
                        with open(os.path.join(cfg.run_dir, "boss_pq.jsonl"), "a", encoding="utf-8") as f:
                            f.write(json.dumps({"v": round(t.pq_v, 4), "win": bool(win), "ver": t.version}) + "\n")
                    except OSError:
                        pass
            elif t.spec.get("second"):
                cur.record(("b2", t.spec["encounter"]), win)
            elif (t.spec.get("slot") == "boss" and t.spec.get("player_snapshot")
                  and not t.spec.get("probe") and not t.spec.get("cert")
                  and t.spec.get("act") is not None and t.spec.get("encounter")):
                cur.record(("boss", int(t.spec["act"]), t.spec["encounter"]), win)
            elif (t.spec.get("room") == "Elite" and t.spec.get("player_snapshot")
                  and not t.spec.get("probe") and not t.spec.get("cert")
                  and t.spec.get("act") is not None and t.spec.get("encounter")):
                cur.record_elite(int(t.spec["act"]), t.spec["encounter"], win)

    def receive(i: int, o) -> None:
        t = trajs[i]
        if isinstance(o, EngineError):
            # 引擎报错：这一局按卡住结束（记为失败），开下一局；不让整个采集进程退出
            print(f"采集进程 {rank} 引擎 {i} 报错，本局按卡住结束：{str(o).splitlines()[0][:200]}", flush=True)
            log_stuck(t, "引擎报错", str(o))
            hp = t.hp_start if t.hp_start is not None else 0
            end(t, SimpleNamespace(victory=False, stuck=True, hp=hp, floor=t.floor, act=t.act))
            start(i)
            return
        if t.is_hard_case and t.hp_start is None:      # 첫 프레임: 재생 결과 및 (MAP, floor, act) 일치 검증
            ent = t.hc_entry
            t.hc_entry = None
            if not hard_case.replay_ok(o.extra):
                t.is_hard_case, t.hc_fell_back, t.start_act = False, True, 0
                t.spec["seed"] = t.req["fallback_seed"]
                hc_fallbacks["n"] += 1
                if hc_fallbacks["n"] == 1 or hc_fallbacks["n"] % 100 == 0:
                    print(f"采集进程 {rank}：hard-case 재생 실패 {hc_fallbacks['n']}회(새 런으로 대체), 사유 {(o.extra or {}).get('hard_case')}", flush=True)
            elif ent is not None and (o.decision != DecisionKind.MAP or int(o.floor) != int(ent["floor"]) or int(o.act) != int(ent["act"])):
                t.is_hard_case, t.hc_mismatch, t.start_act = False, True, 0
                hc_mismatches["n"] += 1
                if hc_mismatches["n"] == 1 or hc_mismatches["n"] % 100 == 0:
                    print(f"采集进程 {rank}：hard-case 첫 프레임 불일치 {hc_mismatches['n']}회: "
                          f"기대 (MAP, f={ent['floor']}, a={ent['act']}) ≠ 실제 ({o.decision.name}, f={int(o.floor)}, a={int(o.act)})", flush=True)
        if t.mode == MODE_RUN and o.extra and "combat" in o.extra:
            c = o.extra["combat"]
            t.room, t.cb_hp, t.cb_max = c["room"], o.hp, o.max_hp
            t.fight0 = len(t.obs)
            if srch is not None:
                b3 = c["room"] == "Boss" and int(c.get("act", -1)) == 2
                t.srch_b3 += int(b3)
                t.srch_ctx = {"boss3_first": b3 and t.srch_b3 == 1, "floor0": int(o.floor)}
            if t.room == "Elite":
                t.elite_fights += 1
            elif t.room == "Boss":
                t.boss_pots.append((int(o.act), potions_held(o)))
            t.cb_key, t.cb_floor = f"{c['act']}:{c['room']}:{c['encounter']}", o.floor
            # 跳过稳赢战斗：标记下一次推理的是开战第一帧；"map" 为选路之后直接开打（上一步是地图决策），其余（事件里开的战等）不跳
            if cfg.skip_easy:
                t.cb_first = "map" if (t.obs and t.obs[-1].decision == DecisionKind.MAP) else "other"
                if c["room"] == "Boss" and int(c["act"]) == 2 and not any(b[0].startswith("2:") for b in t.bosses):
                    # 进第三幕第一个 Boss 时的血量比例与药水瓶数，按局的类别记（护栏：允许跳过的局与完全真打的局差多少）
                    kind = "real" if t.co_real else "skip"
                    t.choices[f"B3_N:{kind}"] += 1; t.choices[f"B3_HP:{kind}"] += o.hp / max(1, o.max_hp)
                    t.choices[f"B3_POT:{kind}"] += potions_held(o)
            t.cb_log = ({"src": "hard_case" if t.is_hard_case else "run", "v": t.version, "act": int(c["act"]), "floor": int(o.floor), "room": c["room"], "enc": c["encounter"],
                         "snap": t.snap, "hp0": int(o.hp), "max0": int(o.max_hp), "pots0": potions_held(o), "step0": len(t.obs)}
                        if t.snap and room_log.sample() else None)
        if o.extra and "act_start" in o.extra:
            ast = o.extra["act_start"]
            if ast.get("Act") in act_pools:
                act_pools[ast["Act"]].append(ast)
        if o.extra:
            if "snapshot" in o.extra:
                t.snap, t.view, t.snap_n = o.extra["snapshot"], deck_view(o), len(t.obs)
                if not t.is_hard_case and rng.random() < cfg.probe_prob:     # hard-case 런은 전투 연습 풀에 넣지 않는다(분포 왜곡)
                    pools.add_probe(o.act, t.snap, t.view)
            elif "combat" in o.extra and t.snap and len(t.obs) != t.snap_n + 1:
                # 快照只在选路线时导出：选路之后先经过事件（问号房里的事件开战、事件里回血或加最大生命等）才开打的战斗，
                # 快照已经不是开战时的状态，不进练习池（第十三份外部评审，决策记录 206）；只收选路之后紧接着开打的
                t.choices["SNAP_STALE"] += 1
            elif "combat" in o.extra and t.snap and not t.is_hard_case:
                # 同一幕已经打过一个 Boss：这是 A10 最后一幕的第二个 Boss，带着第一场打完后的血量
                c = o.extra["combat"]
                second = c["room"] == "Boss" and any(b[0].startswith(f"{c['act']}:") for b in t.bosses)
                # 第三幕第一个 Boss 的快照记下紧接着的第二个 Boss（头部 17），连打练习用（决策记录 187）
                nxt = vocab[int(o.header[17])] if c["room"] == "Boss" and not second and 0 < int(o.header[17]) < len(vocab) else None
                # 第二个 Boss 的快照记下本幕已经打赢的第一个 Boss（单打时填进观测头部 16，与整局对齐，观测格式 15）
                prev = next((b[0].split(":", 1)[1] for b in t.bosses if b[0].startswith(f"{c['act']}:")), None) if second else None
                ent = pools.add(c, t.snap, t.view, second=second, next_encounter=nxt, prev_encounter=prev)
                # 第三幕第一个 Boss：这一步算完价值后记到池里的这一条上（按学习潜力选题，决策记录 226）
                t.pq_entry = ent if (cfg.boss_pq_weight and nxt) else None
                solver.maybe_export(o.extra["combat"], t.snap)
        if t.hp_start is None:
            t.hp_start, t.max_hp, t.floor = o.hp, max(1, o.max_hp), o.floor
            t.hp_last = hp_potential(cfg, o.hp, o.max_hp, t.max_hp)
            t.relic_phi = cfg.relic_coef * relics_held(o)
        elif t.mode == MODE_RUN:
            shape_hp_relic(cfg, t, o)
            if t.room is not None and (not o.in_combat or o.done):        # 战斗结束：非 Boss 战按净掉血扣分，记在最后一步
                if t.co_pred is not None:       # 跳过稳赢战斗：够条件但真打了的战斗，打完更新校准偏差、平均步数与药水头的校准统计
                    key, pm, mx0, vids, pps, step0 = t.co_pred
                    t.co_pred = None
                    rk = f"{key[0]}:{key[1]}"
                    if o.done and not o.victory:
                        t.choices[f"SKIP_ELIG_LOST:{rk}"] += 1
                    elif not o.stuck:
                        res = o.hp / max(1, mx0) - pm
                        skip_off[key] = (1 - cfg.skip_hp_ema) * skip_off.get(key, 0.0) + cfg.skip_hp_ema * res
                        t.choices[f"SKIP_RES_N:{rk}"] += 1; t.choices[f"SKIP_RES_SUM:{rk}"] += float(res)
                        skip_steps[key] = 0.98 * skip_steps.get(key, SKIP_STEPS0.get(key, 35)) + 0.02 * (len(t.obs) - step0)
                        if not o.done:
                            left_pots = Counter(int(x) for x in held_potion_ids(o) if x > 0)     # 不能叫 end：会遮住这里的 end() 函数
                            for v, q in zip(vids, pps):
                                if v <= 0:
                                    continue
                                kept = left_pots.get(int(v), 0) > 0
                                if kept:
                                    left_pots[int(v)] -= 1
                                t.choices["SKIP_POT_N"] += 1; t.choices["SKIP_POT_P"] += float(q); t.choices["SKIP_POT_Y"] += int(not kept)
                if t.room == "Boss" and not o.stuck:
                    act, _, enc = t.cb_key.split(":", 2)
                    t.bosses.append([f"{act}:{enc}", not o.done or o.victory])
                    boss3_first_reward(cfg, t, o, act)
                if t.room != "Boss":
                    r = cfg.combat_dmg_coef * max(0, t.cb_hp - o.hp) / max(1, t.cb_max)
                    t.rewards[-1] -= r; t.dmg_shaped -= r
                    reward_event(t, "combat_damage", -r)
                if t.cb_log is not None and not o.stuck:
                    rec, t.cb_log = t.cb_log, None
                    rec.update(hp1=int(o.hp), max1=int(o.max_hp), pots1=potions_held(o), win=bool(not o.done or o.victory), steps=len(t.obs) - rec.pop("step0"))
                    room_log.write(rec)
                t.room = None
            milestone_rewards(cfg, t, o)
        t.act = o.act
        if t.mode == MODE_RUN:
            settle_discards(cfg, t, o, o.done or o.stuck or o.num_actions == 0 or o.decision == DecisionKind.MAP)
            shape_deck(cfg, t, o)
        if o.done or o.stuck or o.num_actions == 0:
            if o.stuck:
                log_stuck(t, "引擎判卡住")
            end(t, o)
            start(i)
        elif len(t.obs) >= (cfg.max_steps_run if t.mode == MODE_RUN else cfg.max_steps_combat):
            # 来回打转：按卡住结束（记为失败），引擎直接开下一局
            log_stuck(t, "超过步数上限", f"{len(t.obs)} 步")
            end(t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
            start(i)
        elif t.mode == MODE_RUN and cfg.max_steps_fight and t.room is not None and len(t.obs) - t.fight0 >= cfg.max_steps_fight:
            # 整局里单场战斗打转（亡灵契约师决策记录第 4 条补记二：十足蜈蚣节段反复接回，无进展判输判不下来）：按卡住结束（记为失败）。
            # 整局只在选路前切段提交，不截的话这一场几千步、每帧越来越大的数据会一次交给学习端
            log_stuck(t, "单场战斗超过步数上限", f"{len(t.obs) - t.fight0} 步")
            end(t, SimpleNamespace(victory=False, stuck=True, hp=o.hp, floor=o.floor, act=o.act))
            start(i)
        else:
            ready_obs[i] = o

    def luck_req(st: dict, j: int) -> dict:
        """第 j 个推演：恢复到选“结束回合”之前的局面，按公开信息换随机数（保留已知的抽牌堆顶，不换战后奖励），走同一个动作。"""
        return {"op": "restore", "slot": cfg.luck_cv_slot, "reseed": st["seeds"][j], "first": st["a"], "keep_top": True, "rewards": False}

    def reply(i: int, o) -> None:
        """引擎回复的分流：运气校正的推演回复先收下，推演齐了再恢复局面走真实的那一步；真实那一步的回复照常交给 receive。"""
        st = cv.get(i)
        if st is None:
            receive(i, o)
            return
        if isinstance(o, EngineError) or st["sent_real"]:
            del cv[i]
            if not isinstance(o, EngineError):
                t_ = st["t"]
                ends = [luck_ended(b) for b in st["obs"]] + [luck_ended(o)]
                if any(ends):
                    t_.choices["LUCK_SKIP"] += 1
                    t_.choices["LUCK_MIXED"] += int(not all(ends))     # 推演与真实那一步有的打完了、有的没打完
                else:
                    cv_ready.append((t_, st["step"], st["obs"]))
            receive(i, o)
            return
        st["obs"].append(o)
        if len(st["obs"]) < cfg.luck_cv_k:
            env.send(i, luck_req(st, len(st["obs"])))
        else:
            st["sent_real"] = True
            env.send(i, {"op": "restore", "slot": cfg.luck_cv_slot, "first": st["a"]})

    last_check = last_labels = time.time()
    _PROF[0] = None
    try:
        for i in range(n):
            start(i)
        prof = _PROF[0] = ActorProf() if cfg.actor_profile else None
        while not stop_event.is_set():
            if prof is not None:
                prof.lap(None)      # 上一轮末尾的每秒检查（查权重等）不记进任何一段
            ready = env.recv_ready(timeout=0.5)
            if prof is not None:
                prof.lap("t_env")
            for i, o in ready:
                reply(i, o)
            # 凑批：所有在途的引擎都回来，或等满 infer_wait_ms
            if ready_obs and env.pending:
                deadline = time.time() + cfg.infer_wait_ms / 1000
                while env.pending and time.time() < deadline:
                    if prof is not None:
                        prof.lap("t_post")
                    ready = env.recv_ready(timeout=max(0.0, deadline - time.time()))
                    if prof is not None:
                        prof.lap("t_env")
                    for i, o in ready:
                        reply(i, o)
            if prof is not None:
                prof.lap("t_post")
            if ready_obs:
                ids = list(ready_obs.keys())
                obs = [ready_obs[i] for i in ids]
                modes = np.array([trajs[i].mode for i in ids])
                # 整局里的非战斗决策：局面视图拼在同一批后面，一遍前向同时得到打分；
                # 同一幕内与上一个非战斗决策相比的变化记为上一个决策的奖励
                macro = [k for k, i in enumerate(ids) if trajs[i].mode == MODE_RUN and is_macro(obs[k])] if shaping > 0 else []
                views = [deck_view(obs[k]) for k in macro]
                # 运气校正的推演帧（config.luck_cv）拼在局面视图之后，同一遍前向得到它们的价值
                cvo = [b for e in cv_ready for b in e[2]]
                cvm = np.array([e[0].mode for e in cv_ready for _ in e[2]], dtype=modes.dtype)
                r_all = Ragged.from_obs(obs + views + cvo, np.concatenate([modes, np.full(len(views), MODE_RUN), cvm]))
                if client is not None:
                    if prof is not None:
                        prof.lap("t_feat")
                    # 共用推理进程：组批、前向都在那边（同一个 collate_ragged + infer_phi），回复带这一批实际用的权重版本
                    try:
                        lg_np, vl_np, z_np, sv = client.infer(r_all)
                    except (ConnectionError, OSError):
                        if stop_event.is_set():     # 学习进程收尾时推理进程先退了
                            break
                        raise
                    if prof is not None:
                        prof.lap("t_infer")
                    logits, values, z = torch.from_numpy(lg_np), torch.from_numpy(vl_np), torch.from_numpy(z_np)
                    if sv != version:
                        version = sv; _cur_version[0] = sv
                    _, p, sh = client.apply_meta(w_extra)
                    if p >= 0:
                        progress, shaping = p, sh
                    if "combat_temp" in w_extra:
                        combat_temp = float(w_extra["combat_temp"])
                else:
                    bt = collate_ragged(r_all, dedup=dd)
                    batch = bt.to("cpu") if getattr(cfg, "actor_cudagraph", False) else bt.to(device)
                    if net.fast and net.cfg.unified_cand:
                        upk = unified_packed_meta(bt.core_idx, bt.core_mask, bt.cand_step)
                        batch.update({k: (torch.from_numpy(v).to(device, non_blocking=True) if isinstance(v, np.ndarray) else v)
                                      for k, v in upk.items()})
                with torch.no_grad():
                    if client is None:
                        if prof is not None:
                            prof.lap("t_feat")
                        logits, values, z = infer_phi(net, batch, cfg, device)     # actor_bf16：前向 bf16，输出转回 fp32
                        if prof is not None:
                            if device.type == "cuda":       # 显卡前向是异步的：计时时等它做完，免得算到后面取回结果的 t_post 里
                                torch.cuda.synchronize(device)
                            prof.lap("t_infer")
                    values_cv = values[len(ids) + len(views):].float().cpu().numpy() if cvo else None
                    logits, values = logits[:len(ids)], values[:len(ids)]
                    if combat_temp != 1.0:
                        row_temp_np = np.array([1.0 if (trajs[i].mode == MODE_RUN and is_macro(o)) else combat_temp for i, o in zip(ids, obs)], dtype=np.float32)
                        inv_t = torch.from_numpy((1.0 / row_temp_np).astype(np.float32)).to(logits.device)
                        sample_logits = logits * inv_t[:, None]
                    else:
                        row_temp_np = None
                        sample_logits = logits
                    dist = torch.distributions.Categorical(logits=sample_logits)
                    acts = dist.sample()
                    if cfg.combat_greedy:       # 只训局外（决策记录 267）：整局里的战斗取概率最大的动作，局外照常采样
                        gm = torch.tensor([trajs[i].mode == MODE_RUN and not is_macro(o) for i, o in zip(ids, obs)], device=logits.device)
                        acts = torch.where(gm, logits.argmax(-1), acts)
                    if cfg.macro_greedy:        # 战斗阶段（决策记录 270）：整局里的局外决策取概率最大的动作，战斗照常采样
                        gm = torch.tensor([trajs[i].mode == MODE_RUN and is_macro(o) for i, o in zip(ids, obs)], device=logits.device)
                        acts = torch.where(gm, logits.argmax(-1), acts)
                    logp = dist.log_prob(acts)
                    pmax_np = policy_pmax(logits) if (getattr(cfg, "stage0_telemetry", False) or getattr(cfg, "confident_keep", 1.0) < 1.0) else None
                acts, logp, values = acts.cpu().numpy(), logp.cpu().numpy(), values.cpu().numpy()
                if cvo:
                    j = 0
                    for t_, step, bobs in cv_ready:
                        vs = values_cv[j:j + len(bobs)]; j += len(bobs)
                        if t_.seg0 <= step < len(t_.nv):
                            t_.nv[step] = float(vs.mean()); t_.choices["LUCK_N"] += 1
                    cv_ready.clear()
                forced = np.zeros(len(ids), bool); logp_mu = logp.copy()
                anc_step = ancient_rows(obs, modes, vocab)  # 统计识别独立于强制探索开关
                lsm = None
                if explore and not cfg.macro_greedy and (cfg.explore_until is None or version < cfg.explore_until):
                    for k, i in enumerate(ids):
                        if trajs[i].mode != MODE_RUN or not is_macro(obs[k]) or (spec := explore_spec(obs[k], vocab, explore, temper)) is None:
                            continue
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        pi_k = np.exp(lsm[k, :obs[k].num_actions].astype(np.float64))
                        vk = dedup_valid(obs[k], dd, True)      # 动作去重：只在代表候选里改选（None 为不限定，与原来相同）
                        if (ex := explore_choice(obs[k], int(acts[k]), vocab, explore, rng, spec, pi_k, valid=vk)) is not None:
                            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
                            trajs[i].choices["EXPLORE:" + ex[0]] += 1
                        # 行为概率：会改选的界面上每一步（改没改都算）都按 μ 记，学习端用它算重要性比率（决策记录 197）
                        logp_mu[k] = explore_logmu(pi_k, int(acts[k]), spec, valid=vk)
                # 战斗定向探索（决策记录 238）：整局里的战斗与战斗练习都做，房间取整局当前战斗的 t.room 或练习题的 spec["room"]
                if cexp and (cfg.combat_explore_until is None or version < cfg.combat_explore_until):
                    for k, i in enumerate(ids):
                        tr = trajs[i]
                        room = tr.room if tr.mode == MODE_RUN else tr.spec.get("room")
                        if (spec := combat_explore_spec(obs[k], tr, vocab, cexp, room, cgate)) is None:
                            continue
                        if dd != "off" and (spec := combat_explore_valid(spec, dedup_valid(obs[k], dd, tr.mode == MODE_RUN and is_macro(obs[k])))) is None:
                            continue
                        if lsm is None:
                            lsm = torch.log_softmax(logits.float(), -1).cpu().numpy()
                        pi_k = np.exp(lsm[k, :obs[k].num_actions].astype(np.float64))
                        if (ex := combat_explore_choice(int(acts[k]), spec, rng)) is not None:
                            acts[k], logp[k], forced[k] = ex[1], lsm[k, ex[1]], True
                            tr.choices["EXPLORE:combat:" + ex[0]] += 1
                        logp_mu[k] = combat_explore_logmu(pi_k, int(acts[k]), spec)
                # 胜率势能（决策记录 189）：整局的每一步算特征，抽样留作胜率模型的训练样本；有模型、系数大于 0 时算势能
                det = np.zeros(len(ids), bool)
                if srch is not None or det_rooms:     # 照部署方式出手（覆盖采样与战斗定向探索），记为 det：search_collect_rooms 做搜索，det_greedy_rooms 只取最大
                    pr_all = None
                    for k, i in enumerate(ids):
                        tr = trajs[i]
                        if tr.mode != MODE_RUN or not obs[k].in_combat:
                            continue
                        use_s = srch is not None and srch.wants(tr, obs[k])
                        if not use_s and tr.room not in det_rooms:
                            continue
                        if pr_all is None:
                            pr_all = torch.softmax(logits.float(), -1).double().cpu().numpy()
                        nk = int(obs[k].num_actions)
                        a_k, did = srch.decide(tr, obs[k], pr_all[k, :nk], version) if use_s else (int(np.argmax(pr_all[k, :nk])), False)
                        if dd != "off":     # 动作去重：搜索选中的若是重复候选，换成同类的代表（概率在代表上）
                            a_k = dedup_rep(obs[k], a_k, dd, False)
                        acts[k] = a_k; logp[k] = float(np.log(max(pr_all[k, a_k], 1e-30))); logp_mu[k] = logp[k]; forced[k] = False; det[k] = True
                        tr.choices["SEARCH:det"] += 1
                        if did:
                            tr.choices["SEARCH:searched"] += 1
                            tr.choices["SEARCH:changed"] += int(a_k != int(np.argmax(pr_all[k, :nk])))
                wp_phi, pg_phi = {}, {}
                if cfg.wp_shaping > 0 or prog_on:
                    run_k = []
                    rows = []
                    for k, i in enumerate(ids):
                        t, o = trajs[i], obs[k]
                        if t.mode != MODE_RUN:
                            continue
                        key = winprob_online.checkpoint(o)      # 只在战斗外的决策、战斗中每回合第一步算
                        if key == t.wp_key and key[2] < 0:
                            continue
                        t.wp_key = key; run_k.append(k)
                        if prog_on:     # 进度势能：层数、打过的幕末 Boss（进到第二、三幕）、打过的第三幕第一个 Boss
                            b3 = any(b[0].startswith("2:") and b[1] for b in t.bosses)
                            pg_phi[k] = (cfg.prog_floor * float(o.floor) + cfg.prog_boss[0] * (o.act >= 1) + cfg.prog_boss[1] * (o.act >= 2)
                                         + cfg.prog_boss[2] * b3)
                        if cfg.wp_shaping <= 0:
                            continue
                        dk = winprob_online.deck_of(o)
                        if dk is not None:
                            t.wp_deck, t.wp_up = dk, winprob_online.upgraded(o)
                        row = winprob_online.features(o, t.wp_deck, t.wp_up)
                        rows.append(row)
                        fl = t.wp_rows.setdefault(int(o.floor), [0, []])
                        fl[0] += 1
                        if len(fl[1]) < cfg.wp_per_floor:
                            fl[1].append(row)
                        elif (j := int(rng.integers(fl[0]))) < cfg.wp_per_floor:
                            fl[1][j] = row
                    if wp.get("net") is not None and wp["coef"] > 0 and run_k:
                        p_win = winprob_online.predict(wp["net"], rows, wp["device"])
                        wp_phi = {k: float(wp["coef"] * p) for k, p in zip(run_k, p_win)}
                bv_phi = {}
                if bv_est is not None:      # 构筑价值势能：整局里每个战斗外的决策算一次
                    bv_c = cfg.bv_shaping if cfg.bv_start is None else cfg.bv_shaping * float(np.clip((version - cfg.bv_start) / max(1, cfg.bv_ramp), 0, 1))
                    bk, brows = [], []
                    for k, i in enumerate(ids):
                        if trajs[i].mode == MODE_RUN and bv_c > 0 and (bv_r := bv_row(obs[k])) is not None and bv_r[5] not in (0, 12):
                            bk.append(k); brows.append(bv_r)
                    if bk:
                        bv_phi = {k: float(bv_c * pb) for k, pb in zip(bk, bv_est(brows))}
                phi = np.full(len(ids), np.nan, np.float32)
                if macro:
                    phi[macro] = torch.sigmoid(z[len(ids):len(ids) + len(views)]).cpu().numpy()
                for k in macro:
                    t, o = trajs[ids[k]], obs[k]
                    if not np.isnan(phi[k]):
                        if t.phi_prev is not None and t.phi_prev[1] == o.act:
                            r = shaping * (float(phi[k]) - t.phi_prev[2])
                            t.rewards[t.phi_prev[0]] += r; t.shaped += r
                            reward_event(t, "learned_deck_potential", r, t.phi_prev[0])
                        t.phi_prev = (len(t.obs), o.act, float(phi[k]))
                # 跳过稳赢战斗（config.skip_easy）：开战第一帧够条件的，以 skip_prob 的概率不打，发 resolve 直接结束（这一帧不进轨迹）
                skip_k = {}
                if co is not None:
                    firsts = []
                    for k, i in enumerate(ids):
                        t = trajs[i]
                        if t.mode == MODE_RUN and t.cb_first:
                            # 第一帧要是普通的出牌决策：开战时就要选牌的（遗物、效果让开局先选牌）引擎的 resolve 不接，照常打
                            if (t.cb_first == "map" and obs[k].decision == DecisionKind.COMBAT and t.room in cfg.skip_rooms and co["ok"] and t.cb_key
                                    and (cfg.skip_from is None or version >= cfg.skip_from)
                                    and not t.cb_key.split(":", 2)[2].startswith(skip_black)):
                                firsts.append(k)
                            t.cb_first = False
                    if firsts:
                        sub = [obs[k] for k in firsts]
                        with torch.no_grad():
                            bt = collate_ragged(Ragged.from_obs(sub, np.full(len(sub), MODE_RUN)), dedup=dd).to(device)
                            co_vid = np.stack([held_potion_ids(o_) for o_ in sub])
                            with infer_autocast(cfg, device):      # actor_bf16：结果头吃主干的 g，同在 autocast 里（输出下面都 .float()）
                                _, _, _, ex = net.forward_all(bt)
                                hl, pl = co["mod"](ex["g"], net.id_emb, torch.from_numpy(co_vid).to(device))
                            co_pw = torch.sigmoid(ex["aux"][:, 0].float()).cpu().numpy()
                            hp_pr = torch.softmax(hl.float(), -1).double().cpu().numpy(); pot_pr = torch.sigmoid(pl.float()).cpu().numpy()
                        cen = co["mod"].centers.double().cpu().numpy(); edg = co["mod"].edges.double().cpu().numpy()
                        for j, k in enumerate(firsts):
                            t, o = trajs[ids[k]], obs[k]
                            if co_pw[j] < cfg.skip_p:
                                continue
                            key = (int(o.act), t.room); rk = f"{key[0]}:{key[1]}"
                            t.choices[f"SKIP_ELIG:{rk}"] += 1
                            pm = float(hp_pr[j] @ cen)
                            has_pot = bool((co_vid[j] > 0).any())
                            go = (not t.co_real and skip_rng.random() < cfg.skip_prob
                                  and (not has_pot or cfg.skip_pot_from is None or version >= cfg.skip_pot_from))
                            if not go:      # 真打：打完拿来校准
                                t.co_pred = (key, pm, int(o.max_hp), co_vid[j].copy(), pot_pr[j].copy(), len(t.obs))
                                continue
                            pb = hp_pr[j] / hp_pr[j].sum()
                            b_ = int(skip_rng.choice(len(pb), p=pb))
                            frac = edg[b_] + skip_rng.random() * (edg[b_ + 1] - edg[b_]) + skip_off.get(key, 0.0)
                            mx = max(1, int(o.max_hp))
                            hp_new = int(min(max(1, round(frac * mx)), mx))
                            used = [vocab[int(v)] for v, q in zip(co_vid[j], pot_pr[j]) if v > 0 and skip_rng.random() < q]
                            skip_k[k] = {"op": "resolve", "hp": hp_new, "potions": used}
                            t.choices[f"SKIP_DONE:{rk}"] += 1
                            t.choices[f"SKIP_DHP_SUM:{rk}"] += (hp_new - int(o.hp)) / mx      # 抽到的血量变化（负为掉血），看板对照真打
                            t.choices["SKIP_POT_USED"] += len(used)
                            t.seg_fill += int(round(skip_steps.get(key, SKIP_STEPS0.get(key, 35))))
                pr = None       # 抽中另存回放的局要每步的出手概率，一批里有才算一次
                for k, i in enumerate(ids):
                    o, t, a = obs[k], trajs[i], int(acts[k])
                    if k in skip_k:
                        env.send(i, skip_k[k])
                        continue
                    if t.tape is not None:
                        if pr is None:
                            pr = torch.softmax(logits.float(), -1).cpu().numpy()
                        t.tape.append(json.dumps(describe(o, a, pr[k, :o.num_actions]), separators=(",", ":")))
                    # 整局分段提交：在选路线决策前切。白丢药水到这时已结算（settle_discards），牌组打分奖励记在上一个局外决策上、
                    # 它总在没送出的部分里，所以切开后不会再改已送出的步
                    if k in wp_phi:      # 胜率势能塑形：这一步的势能减上一步的，记在上一步（要在分段送出之前）
                        if t.wp_last is not None and t.rewards:
                            reward_event(t, "winprob_potential", wp_phi[k] - t.wp_last)
                            t.rewards[-1] += wp_phi[k] - t.wp_last; t.wp_shaped += wp_phi[k] - t.wp_last
                        t.wp_last = wp_phi[k]
                    if k in pg_phi:      # 进度势能塑形，同上
                        if t.pg_last is not None and t.rewards:
                            reward_event(t, "progress_potential", pg_phi[k] - t.pg_last)
                            t.rewards[-1] += pg_phi[k] - t.pg_last; t.pg_shaped += pg_phi[k] - t.pg_last
                        t.pg_last = pg_phi[k]
                    if k in bv_phi:      # 构筑价值势能塑形，同上
                        if t.bv_last is not None and t.rewards:
                            reward_event(t, "buildvalue_potential", bv_phi[k] - t.bv_last)
                            t.rewards[-1] += bv_phi[k] - t.bv_last; t.bv_shaped += bv_phi[k] - t.bv_last
                        t.bv_last = bv_phi[k]
                    if (cfg.run_segment_steps and t.mode == MODE_RUN and o.decision == DecisionKind.MAP
                            and len(t.obs) - t.seg0 + t.seg_fill >= cfg.run_segment_steps):
                        send_segment(t, float(values[k]), out_queue, rank, o, cfg.model)
                    t.phi.append(float(phi[k]))
                    # 连打练习：头部 23（引擎记的第几场）到 1，就是第二场开打了
                    if t.stage2 is None and t.spec.get("next_encounter") and int(o.header[23]) >= 1:
                        t.stage2 = len(t.obs)
                    t.obs.append(o); t.actions.append(a); t.logp.append(float(logp[k])); t.logp_mu.append(float(logp_mu[k])); t.values.append(float(values[k])); t.rewards.append(0.0); t.vers.append(version); t.nv.append(float("nan"))
                    t.temp.append(float(row_temp_np[k]) if row_temp_np is not None else 1.0)
                    if pmax_np is not None:
                        t.pmax.append(float(pmax_np[k]))
                    if getattr(t, "pq_entry", None) is not None:
                        t.pq_entry["v"] = float(values[k]); t.pq_entry = None
                    t.forced.append(bool(forced[k])); t.anc.append(bool(anc_step[k])); t.det.append(bool(det[k]))
                    t.sig.append(frame_sig(o) if cfg.run_group > 1 and t.mode == MODE_RUN and is_macro(o) else 0)
                    if o.cand_ints[a, 0] == ActionKind.USE_POTION:
                        # 免扣的药水（config.potion_free，如药水形状的石头）：整局与战斗课程里用了都不扣分
                        pa = int(o.cand_ints[a, 1])
                        free = pa >= 0 and int(o.tok_ints[pa, 1]) in free_pots
                        t.potions += not free
                        t.elite_pots += t.mode == MODE_RUN and o.in_combat and t.room == "Elite"
                        # 非 Boss 战用药水扣分；elite_potion_free 时精英战也不扣（2026-10-27 起的对照实验）
                        if not free and t.mode == MODE_RUN and o.in_combat and t.room not in (None, "Boss") and not (cfg.elite_potion_free and t.room == "Elite"):
                            t.rewards[-1] -= cfg.run_potion_coef; t.pot_cost -= cfg.run_potion_coef
                            reward_event(t, "potion_use", -cfg.run_potion_coef)
                    if t.mode == MODE_RUN and is_macro(o):
                        t.choices[choice_key(o, a, vocab)] += 1
                        if (ro := relic_offer(o, a, vocab)) is not None:     # 跳过遗物的探针：训练里只计次数（采样的动作，详情看评测）
                            t.choices[f"RELIC_OFFER:{o.decision.name}"] += 1
                            if ro[3]:
                                t.choices[f"RELIC_SKIP:{o.decision.name}"] += 1
                        if o.decision == DecisionKind.REWARDS and any(cand_name(o, k, vocab) == "REWARD:GoldReward" for k in range(o.num_actions)):
                            t.choices["GOLD_OFFER"] += 1
                        nr, ng = skipped_free(o, a, vocab)
                        if nr or ng:        # 放弃无负面遗物、金币：衰减的惩罚（决策记录 160）
                            t.choices["FREE_SKIP:RELIC"] += nr; t.choices["FREE_SKIP:GOLD"] += ng
                            left = 1.0 - ramp(cfg.skip_penalty_start, cfg.skip_penalty_span, version) if cfg.skip_penalty_start is not None else 0.0
                            r = left * (cfg.relic_skip_penalty * nr + cfg.gold_skip_penalty * ng)
                            t.rewards[-1] -= r; t.skip_cost -= r
                            reward_event(t, "skip", -r)
                        if (anc := ancient_offer(o, a, vocab)) is not None:
                            t.ancient[(int(o.floor), anc[0])] = (int(o.act), anc[1])
                        if o.decision == DecisionKind.CARD_REWARD:
                            names, picked = card_offer(o, a, vocab)
                            t.cards[(int(o.floor), names)] = (int(o.act), picked)
                    if t.mode == MODE_RUN and o.cand_ints[a, 0] == ActionKind.DISCARD_POTION:
                        t.pot_pending.append(len(t.obs) - 1)
                    if (cfg.luck_cv and o.in_combat and not o.done and int(o.cand_ints[a, 0]) == ActionKind.END_TURN
                            and luck_room(cfg, t)):
                        # 运气校正：存下这一刻的局面，先走 luck_cv_k 个换了随机数的推演，齐了再恢复局面走真实的一步（reply 里接着发）
                        try:
                            env.envs[i].snapshot(cfg.luck_cv_slot)
                        except Exception as e:     # 存不下（引擎出错）：这一步不校正，照常走
                            print(f"采集进程 {rank} 引擎 {i} 运气校正存局面失败，这一步不校正：{str(e).splitlines()[0][:200]}", flush=True)
                            env.send_step(i, a)
                        else:
                            st = {"t": t, "step": len(t.obs) - 1, "a": a, "obs": [], "sent_real": False,
                                  "seeds": [int(x) for x in luck_rng.integers(1, 1 << 32, cfg.luck_cv_k)]}
                            cv[i] = st
                            env.send(i, luck_req(st, 0))
                    else:
                        env.send_step(i, a)
                ready_obs.clear()
                if prof is not None:
                    prof.lap("t_post")
            if time.time() - last_check > 1.0:
                last_check = time.time()
                if last_check - last_labels > 30:
                    last_labels = last_check
                    solver.refresh()
                if os.getppid() != parent:       # 学习进程已退出（含被强行终止），不再空转
                    break
                if client is not None:      # 共用推理进程：版本等随每次推理回复更新
                    continue
                v, p, sh = load_weights(net, weights_path, version, wp, use_ema=use_ema_act, co=co, extra_out=w_extra)
                if v != version:
                    version = v; _cur_version[0] = v
                    net.to(device)
                    if co is not None:
                        co["mod"].to(device)
                    if "combat_temp" in w_extra:
                        combat_temp = float(w_extra["combat_temp"])
                if p >= 0:
                    progress, shaping = p, sh
    finally:
        if client is not None:
            client.close()
        if cfg.env_backend != "rust":
            env.close()
        if srch is not None:
            srch.close()
        if value_probe:
            value_probe.writer.close()


def save_run_replay(rec_dir: str, keep: int, t: Trajectory, win: bool, final, rng) -> None:
    """抽中的整局存成回放（格式同 evaluator.save_replay：第一行概要，之后每行一步），先写临时文件再改名；
    约每 200 局按修改时间删掉最旧的，目录里只留最近 keep 局（几个采集进程都会删，删重了就跳过）。存不下不影响采集。"""
    try:
        os.makedirs(rec_dir, exist_ok=True)
        seed = t.spec.get("seed")
        head = {"version": t.version, "seed": seed, "time": time.time(), "win": win, "floor": int(final.floor), "act": int(final.act),
                "combats": [], "steps": len(t.tape), "src": "train", "auto_gold": t.req.get("auto_gold", True) if t.req else True}
        name = f"v{t.version}_{seed}"
        tmp = os.path.join(rec_dir, f".{name}.tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps(head, ensure_ascii=False) + "\n")
            for s in t.tape:
                f.write(s + "\n")
        os.replace(tmp, os.path.join(rec_dir, f"{name}.jsonl.gz"))
        if rng.random() < 1 / 200:
            fs = []
            for e in os.scandir(rec_dir):
                try:
                    if e.name.endswith(".jsonl.gz"):
                        fs.append((e.stat().st_mtime, e.path))
                except FileNotFoundError:
                    pass
            for _, path in sorted(fs)[:max(0, len(fs) - keep)]:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
    except Exception as e:
        print(f"整局回放保存失败：{e}", flush=True)


def _put(out_queue, item) -> None:
    """队列满时阻塞（反压），但每秒检查一次是否要停止。"""
    while True:
        try:
            out_queue.put(item, timeout=1.0)
            return
        except queue.Full:
            if (_STOP is not None and _STOP.is_set()) or os.getppid() == 1:
                return


_FH_LABELS = [0]        # 候选未来读数头（model.future_head）打开时为读数的步数 fh_h（采集进程开头设置），0 为不算标签


_CO_LABELS = [False]    # 学习端训练跳过稳赢战斗的结果头（config.co_heads）时，逐步数据另带结果头的标签（采集进程开头设置）


def _steps(t: Trajectory, boot: float, after=None, model=None) -> dict:
    """还没送出的那一段（t.seg0 起）的逐步数据；boot 为这一段之后下一步的价值（局末为 0），学习端算优势时自举用。
    after 为这一段之后的那一帧（分段时的选路线帧、局末的终局帧），算战斗辅助头的标签用。"""
    s = t.seg0
    aux_m, aux_win, aux_hp = combat_aux_labels(t.obs[s:], after)
    co = {}
    if _FH_LABELS[0]:       # 候选未来读数头的标签（愚者决策记录第 25 条）
        fm, fy = future_labels(t.obs[s:], t.values[s:], t.rewards[s:], boot, after, _FH_LABELS[0])
        co = {"fh_m": fm, "fh_y": fy}
    if _CO_LABELS[0] and t.mode == MODE_RUN:     # 跳过稳赢战斗的结果头的标签（只用整局里的战斗）
        cm, ch, cv, cy = co_labels(t.obs[s:], after)
        co = {**co, "co_m": cm, "co_hp": ch, "co_vid": cv, "co_y": cy}
    if model and (model.combat_aux_v5 or model.cand_room_head):
        from .actor_labels import risk_labels
        co.update(risk_labels(t.obs[s:], after, model.combat_aux_v5, model.cand_room_head and t.mode == MODE_RUN))
    if model and model.combat_hp_dist:
        from .actor_labels import hp_dist_labels
        co["hp_end_y"] = hp_dist_labels(t.obs[s:], after)
    return {**t.slot_tags, **co, "aux_m": aux_m, "aux_win": aux_win, "aux_hp": aux_hp, "mode": t.mode, "macro": np.array([t.mode == MODE_RUN and is_macro(o) for o in t.obs[s:]], bool),
            "phi": np.array(t.phi[s:], np.float32), "ragged": Ragged.from_obs(t.obs[s:], np.full(len(t.obs) - s, t.mode)),
            "actions": np.array(t.actions[s:], np.int64), "logp": np.array(t.logp[s:], np.float32),
            "logp_mu": np.array(t.logp_mu[s:], np.float32), "forced": np.array(t.forced[s:], bool), "anc": np.array(t.anc[s:], bool),
            "det": np.array(t.det[s:], bool),
            "values": np.array(t.values[s:], np.float32), "rewards": np.array(t.rewards[s:], np.float32), "vers": np.array(t.vers[s:], np.int32),
            **({"nv": nv} if np.isfinite(nv := np.array(t.nv[s:], np.float32)).any() else {}),
            **({"temp": np.array(t.temp[s:], np.float32)} if any(x != 1.0 for x in t.temp[s:]) else {}),
            **({"pmax": np.array(t.pmax[s:], np.float32)} if t.pmax and len(t.pmax) == len(t.obs) else {}),
            "len": len(t.obs) - s, "boot": float(boot), "dedup_mode": _DEDUP_MODE[0], "v_send": _cur_version[0], "t_send": time.time(), "gid": t.gid,
            "sig": np.array(t.sig[s:], np.int64), "grp": [t.spec["seed"], int(t.spec["grp"])] if t.spec.get("grp") else None,
            **({"value_probe": {"episode_id": t.probe["episode_id"], "root_id": t.probe["root_id"],
                               "split": t.probe["split"], "start": s, "segment_id": len(t.probe["segments"])}} if t.probe else {})}


def send_segment(t: Trajectory, boot: float, out_queue, rank: int, after=None, model=None) -> None:
    """整局中途送出一段（run_segment_steps）：只有逐步数据，不计入对局统计；结局和整局统计随最后一段送。after 为这一段之后的选路线帧。"""
    _put(out_queue, ("traj", rank, {**_steps(t, boot, after, model), "segment": True, "version": t.version,
                                    **({"start_act": t.start_act, "hard_case": True} if t.is_hard_case else {}), **_prof_key()}))
    if t.probe:
        t.probe["segments"].append({"start": t.seg0, "end": len(t.obs), "boot": float(boot), "terminal": False})
    t.seg0 = len(t.obs)
    t.seg_fill = 0


def _finish(cfg, t: Trajectory, final, out_queue, rank: int) -> bool:
    """对局结束：补上终局奖励，把轨迹打包送出；返回是否打赢。"""
    win = bool(final.victory) and not final.stuck
    if not t.obs:
        return win
    if t.mode == MODE_RUN and cfg.skip_easy:     # 跳过稳赢战斗：按局的类别（完全真打 / 允许跳过）记局数与通关，看板对照
        kind = "real" if t.co_real else "skip"
        t.choices[f"SKIPRUN_N:{kind}"] += 1; t.choices[f"SKIPRUN_WIN:{kind}"] += int(win)
    settle_terminal(cfg, t, final, win, t.mode == MODE_RUN)
    phi_label = None
    deck_n = None       # 真实快照的 Boss 练习：快照那一刻的牌组张数（含诅咒）
    if t.label_view is not None:
        v = t.label_view
        deck_n = int(((v.tok_ints[:, 0] == TokenKind.CARD) & (v.tok_ints[:, 2] == Zone.DECK)).sum())
    if t.label_view is not None and not final.stuck:
        phi_label = {"view": Ragged.from_obs([t.label_view], np.full(1, MODE_RUN)), "act": int(t.spec["act"]),
                     "y": (boss_score(t, win, cfg.phi_dmg_weight) if not t.spec.get("next_encounter") or win       # 连打：按两场的进度
                           else cfg.phi_dmg_weight * ((t.stage2 is not None)
                                                      + (boss_score(t, False, 1.0, first=t.stage2 or 0) if (t.stage2 or 0) < len(t.obs) else 0.0)) / 2),
                     "probe": bool(t.spec.get("probe"))}
    surv_ragged = surv_det = None
    if (t.mode == MODE_RUN and not final.stuck and cfg.model.survival_head and cfg.survival_coef > 0
            and (not t.spec.get("start_act") or cfg.model.survival_mode == "hazard")):
        # V4-E 생존 곡선: 완료된 정규 런 전체(1–3막, 전투+비전투)에서 균등 무작위 최대 24프레임 추출(선택·지연 편향 제거)
        k_s = min(len(t.obs), 24)
        idx_s = np.sort(np.random.choice(len(t.obs), k_s, replace=False))
        surv_ragged = Ragged.from_obs([t.obs[i] for i in idx_s], np.full(k_s, MODE_RUN))
        if cfg.surv_det_coef > 0:       # L_det: 체인 분류는 연속 프레임이 있는 여기서만 할 수 있다. 난수는 국 번호로 만든 전용 생성기
            from . import det_chain
            surv_det = det_chain.run_payload(t.obs, t.actions, cfg.surv_det_pairs_per_run, cfg.surv_det_scope, int(t.gid, 16))
    _put(out_queue, ("traj", rank, {
        **_steps(t, 0.0, final, cfg.model),
        "surv_ragged": surv_ragged,
        **({"surv_det": surv_det} if surv_det is not None else {}),
        "shaped": t.shaped, "phi_label": phi_label, "hp_shaped": t.hp_shaped, "choices": dict(t.choices),
        "pot_wasted": t.pot_wasted, "deck_shaped": t.deck_shaped,
        "dmg_shaped": t.dmg_shaped, "pot_cost": t.pot_cost, "skip_cost": t.skip_cost, "relic_shaped": t.relic_shaped,
        "elite_fights": t.elite_fights, "elite_pots": t.elite_pots, "boss_pots": t.boss_pots, "ancient": offer_counts(t.ancient), "cards": offer_counts(t.cards),
        "reward": float(sum(t.rewards)),
        # len 为这最后一段的步数（学习用），run_len 为整局步数（统计用）
        "version": t.version, "win": win, "stuck": bool(final.stuck), "run_len": len(t.obs), "seconds": time.time() - t.t0,
        **({"probe_terminated": bool(getattr(final, "done", final.victory)) and not final.stuck} if t.probe else {}),
        "hp_delta": (final.hp - t.hp_start) / t.max_hp,
        # 战斗课程
        "act": t.spec.get("act", final.act), "encounter": t.spec.get("encounter", "run"), "slot": t.spec.get("slot"),
        "room": t.spec.get("room"), "real": "player_snapshot" in t.spec, "probe": bool(t.spec.get("probe")), "deck_n": deck_n,
        "cert": t.spec.get("cert"), "second": bool(t.spec.get("second")),
        "chain": bool(t.spec.get("next_encounter")), "chain_reached": t.stage2 is not None,
        # 胜率势能（决策记录 189）：这一局的塑形合计；整局（没卡住）的抽样步与标签（是否通关）、权重（1 / 这一层留下的步数）
        "wp_shaped": t.wp_shaped, "pg_shaped": t.pg_shaped, "bv_shaped": t.bv_shaped,
        "wp": [(r[0], r[1], float(win), 1.0 / len(v[1])) for v in t.wp_rows.values() for r in v[1]] if t.mode == MODE_RUN and not final.stuck else None,
        # 整局
        "floor": int(final.floor), "final_act": int(final.act), "start_act": int(t.spec.get("start_act", 0)),
        # 死因：输掉的局死在哪场战斗（键同评测的 deaths；死在战斗之外记“非战斗”，打赢或卡住为 None）；打过的 Boss 及胜负
        "death": None if win or final.stuck or t.mode != MODE_RUN else (t.cb_key if t.cb_key and t.cb_floor == final.floor else "非战斗"),
        "bosses": t.bosses,
        # 어려운 사례 재시작: 해당 런(또는 새 런으로 대체·불일치된 런)에만 키를 붙인다
        **({"hard_case": True} if t.is_hard_case else {}), **({"hc_fallback": True} if t.hc_fell_back else {}),
        **({"hc_mismatch": True} if t.hc_mismatch else {}), **_prof_key(),
    }))
    return win
