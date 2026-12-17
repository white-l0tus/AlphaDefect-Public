from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sts2env.protocol import DecisionKind

from .actor import MODE_COMBAT, MODE_RUN
from .features import Ragged, dedup_rows
from .greedy import rep_actions
from .model import CO_POT_SLOTS, SURV_BINS
from .shm_batch import _shm_release
from .traj_transport import Frame, TrajSock, serve

from .advantage import (
    explained_variance, fight_cuts, fight_end_center, gae, gae_macro, group_release, macro_defer, survival_label,
)


LAG_BINS = 11

# 局外学习诊断（决策记录 200，只统计）：ppo_g 的分组（多选局外决策为 决策类型 × 2 + 是否改选；古神三选一另成 DIAG_ANCIENT + 是否改选，
# 决策记录 202），每组每遍累加 DIAG_COLS 这几项
DIAG_COMBAT, DIAG_SINGLE, DIAG_ANCIENT = 32, 33, 34
DIAG_COMBAT_F = DIAG_ANCIENT + 2         # 战斗定向探索改选的战斗步（决策记录 238）
DIAG_N = DIAG_COMBAT_F + 1
DIAG_COLS = ("n", "r", "r2", "clip", "extreme", "lp", "lp_pos", "n_pos", "lp_neg", "n_neg", "cut_pos", "cut_neg")


def cur_key(item: dict) -> str:
    """课程统计（决策记录 197）的类别：整局为 run（中途开局 mid）；战斗练习按 slot，Boss 练习再分幕与连打、第二个 Boss、中途牌组挑战，
    真实局面与随机构筑分普通战、精英战。"""
    if item["mode"] == MODE_RUN:
        return "mid" if item.get("start_act") else "run"
    slot = item.get("slot") or "progress"
    if slot == "boss":
        a = int(item.get("act") or 0) + 1
        return f"boss{a}" + ("_chain" if item.get("chain") else "_second" if item.get("second") else "_probe" if item.get("probe") else "")
    return f"{slot}_{str(item.get('room') or '').lower()}" if slot in ("act1", "act2", "act3", "mix") else slot


def slot_statistics(slots, ended, per_step, fresh):
    """스텝은 학습에 들어온 최신 행, 승률과 층수는 처음부터 시작해 종료한 런 기준이다."""
    counts = np.bincount(per_step["ppo_slot"][fresh], minlength=len(slots))
    out = {}
    for i, slot in enumerate(slots):
        runs = [t for t in ended if t["slot_id"] == i and t["mode"] == MODE_RUN and not t.get("start_act")]
        bosses = [win for t in runs for key, win in t.get("bosses", ()) if key.startswith("2:")]
        out[slot["name"]] = dict(episodes=len(runs), steps=int(counts[i]),
                                 run_win_rate=float(np.mean([t["win"] for t in runs])) if runs else None,
                                 run_floor_mean=float(np.mean([t["floor"] for t in runs])) if runs else None,
                                 boss3_win_rate=float(np.mean(bosses)) if bosses else None)
    return out


def intake_stats(items: list[dict], runs: list[dict]) -> dict:
    """（决策记录 168，只统计、不影响学习）整局各步有没有进学习，以及强制探索改选的去向。items 为这一批收到的整局轨迹
    （分段提交时含中途送出的段），runs 为这一批结束的整局；都含全部过旧、没进学习的。
    run_fresh_act：各幕 [收到步数, 入训步数]，幕取该步观测里的幕（原来还有各幕落后版本数 run_lag_act，决策记录 197 起由 lag_split 代替）；run_fresh_kind：局外决策按类型 [收到, 入训, 改选, 改选且入训]；
    explore_td：局外决策沿决策序列的一步差（两次决策间的奖励 + 下一次决策的价值 − 这一步的价值，局末下一次价值为 0）
    按类型 [步数, 合计]，键 "forced:类型" 为改选步、"natural:类型" 为其余（古神计在 EVENT 里）；
    explore_runs：[局数, 层数合计, 通关数]，"none" 为没有改选的局，其余键为局里改选过这一类的局（类别同 explore_probs）。"""
    fresh_act = [[0, 0] for _ in range(3)]
    fresh_kind: dict[str, list[int]] = {}
    td: dict[str, list[float]] = {}
    out_runs: dict[str, list[int]] = {}
    for t in items:
        hd = t["ragged"].header
        act = np.clip(hd[:, 6], 0, 2); fr = t["fresh"]; macro = t["macro"]
        forced = t["forced"] if t.get("forced") is not None and len(t["forced"]) == t["len"] else np.zeros(t["len"], bool)
        for a in range(3):
            m = act == a
            fresh_act[a][0] += int(m.sum()); fresh_act[a][1] += int((m & fr).sum())
        idx = np.flatnonzero(macro)
        csum = np.concatenate([[0.0], np.cumsum(t["rewards"], dtype=np.float64)])
        for j, i in enumerate(idx):
            name = DecisionKind(int(hd[i, 1])).name
            c = fresh_kind.setdefault(name, [0, 0, 0, 0])
            c[0] += 1; c[1] += int(fr[i]); c[2] += int(forced[i]); c[3] += int(forced[i] and fr[i])
            nxt = idx[j + 1] if j + 1 < len(idx) else len(t["rewards"])
            d = csum[nxt] - csum[i] + (float(t["values"][nxt]) if nxt < len(t["values"]) else t.get("boot", 0.0)) - float(t["values"][i])
            s = td.setdefault(("forced:" if forced[i] else "natural:") + name, [0, 0.0]); s[0] += 1; s[1] += d
    for t in runs:
        kinds = [k[8:] for k, n in t["choices"].items() if k.startswith("EXPLORE:") and n > 0] or ["none"]
        for k in kinds:
            r = out_runs.setdefault(k, [0, 0, 0]); r[0] += 1; r[1] += int(t["floor"]); r[2] += int(t["win"])
    return {"run_fresh_act": fresh_act, "run_fresh_kind": fresh_kind,
            "explore_td": {k: [n, round(s, 3)] for k, (n, s) in td.items()}, "explore_runs": out_runs}


REMOTE_RANK0 = 100     # 远程采集机上采集进程的编号起点（tools/remote/remote_actors.py），与本机的 0…actors−1 不重叠，随机数种子也就不同


class Feeder:
    """后台取数：线程持续从采集进程的队列里取轨迹（取的时候反序列化，这一步原来在主线程里，4090 机上每次更新约 1.3 秒，
    和学习串行），放进本地缓冲，主线程组批时直接拿，与上一轮学习重叠。缓冲按条数限容（约 prefetch 批），满了线程就停着，
    采集进程照常被队列反压挡住，不会因此多囤过旧的数据。
    src 가 TrajSock(config.traj_transport = "sock")이면 여기서 소켓을 열어 듣고, 취수 스레드는 연결을 받아 연결(수집 프로세스)마다
    수신 스레드를 하나씩 띄운다(traj_transport.serve); 버퍼가 차면 수신 스레드가 멈춰 소켓으로 역압이 걸린다."""

    def __init__(self, src, cap_items: int):
        self.src, self.buf, self.stop = src, queue.Queue(maxsize=max(1, cap_items)), threading.Event()
        # completed transfers, source.get seconds, buffer.put seconds（sock：各接收线程合计，get 只算收一条的时间，不含空等）
        self.activity = (0, 0.0, 0.0)
        if isinstance(src, TrajSock):
            self._lock = threading.Lock()
            self.thread = threading.Thread(target=serve, args=(src.listen(), self._deliver, self.stop), daemon=True, name="feeder")
        else:
            self.thread = threading.Thread(target=self._run, daemon=True, name="feeder")
        self.thread.start()

    def _deliver(self, item, seconds: float) -> bool:
        start = time.perf_counter()
        while not self.stop.is_set():
            try:
                self.buf.put(item, timeout=0.25)
            except queue.Full:
                continue
            with self._lock:
                n, getting, putting = self.activity
                self.activity = (n + 1, getting + seconds, putting + time.perf_counter() - start)
            return True
        return False

    def _run(self) -> None:
        while not self.stop.is_set():
            start = time.perf_counter()
            try:
                item = self.src.get(timeout=1.0)
            except queue.Empty:
                continue
            except Exception:        # 队列坏了（采集进程全退出等）：交给主线程报错
                import traceback
                item = ("error", -1, traceback.format_exc())
            received = time.perf_counter()
            while not self.stop.is_set():
                try:
                    self.buf.put(item, timeout=1.0)
                    n, getting, putting = self.activity
                    self.activity = (n + 1, getting + received - start, putting + time.perf_counter() - received)
                    break
                except queue.Full:
                    continue

    def get(self, timeout: float):
        item = self.buf.get(timeout=timeout)
        return item.load() if type(item) is Frame else item     # sock: 복원은 여기(꺼내는 스레드)에서 한다


class PrepCancelled(Exception):
    """后台组批线程收到停止信号（学习进程退出）时中止收集。"""


@dataclass
class PrepState:
    """收集 + 组批独占的跨批状态。async_prep 时只有后台组批线程读写它（主线程只读 PreparedBatch 里的快照），所以没有竞争。"""
    macro_pending: dict = field(default_factory=dict)    # 局外优势跨段计算（决策记录 255）：局编号 → [最后收到的时刻, 各段的局外决策]
    group_pending: dict = field(default_factory=dict)    # 同种子成组采集（决策记录 267）：种子 → [第一局到的时刻, 组大小, 各局的延后局外轨迹]
    group_c: float = 0.0       # 同组基线的控制变量系数（逐版滑动平均，从 0 起）
    got_any: bool = False      # 收到过轨迹没有（之前多等一会，等引擎初始化）


@dataclass
class PreparedBatch:
    """一批组好的学习数据（collect_and_prep 的结果）：PPO 更新与更新后的记录要用的全部数组与统计快照。
    new_wp、phi_fresh、ended 由主线程追加进 wp_buf、phi_buf、recent（组批线程不碰共享缓冲）。"""
    version_ref: int
    trajs: list
    ended: list
    run_items: list
    n_steps: int
    dropped: int
    stale: int
    n_deferred: int
    long_kept: int
    grp_acc: dict
    lag_split: dict
    rank_lag: dict
    cur: dict
    phi_fresh: list
    new_wp: list
    new_surv: list | dict
    group_c: float
    n_macro_pending: int
    n_group_pending: int
    luck: list
    fight_end: dict
    data: Ragged
    actions: np.ndarray
    old_logp: np.ndarray
    beh_logp: np.ndarray
    adv: np.ndarray
    ret: np.ndarray
    macro: np.ndarray
    fresh: np.ndarray
    forced: np.ndarray
    legacy: np.ndarray
    det: np.ndarray
    use: np.ndarray
    adv_n: np.ndarray
    w_pi: np.ndarray
    det_used: int
    N: int
    dec: np.ndarray
    multi: np.ndarray
    macro_eff: dict
    per_step: dict
    health_ev: dict
    t_collect: float
    t_prep: float
    # 组批进程（async_prep_proc）才填：主进程不再拿得到整份轨迹，局外入训统计与远程步数在组批进程里算好送回；None 时主线程照原样自己算
    intake: dict | None = None
    remote_used: int | None = None
    # 제안 5 0단계 계측(config.stage0_telemetry): log.jsonl["stage0"]에 그대로 들어가는 작은 dict. 꺼져 있으면 None. 학습 수치와 무관
    stage0: dict | None = None
    # 제안 5 K 암(config.confident_keep < 1): 서브샘플링 통계(ck_n_total, ck_n_kept, ck_kappa, ck_kept_conf, ck_dropped_conf, ck_ipw_mean). 꺼져 있으면 None
    ck: dict | None = None
    slot_stats: dict | None = None

    def release(self) -> None:
        """组批进程（async_prep_proc）送来的批：解除 /dev/shm 共享内存块的名字并关闭映射。同步、线程组批的批没有共享内存，什么也不做。
        主线程在这一轮用完（PPO、记录之后）、换下一批之前调用；可重复调用。"""
        h = self.__dict__.pop("_shm", None)
        if h is not None:
            _shm_release(h)


def _get_item(src, wait: float, stop: threading.Event | None):
    """从轨迹来源取一条。stop 为 None 时（同步组批）与原来相同：直接 get(timeout=wait)；
    给了 stop（后台组批线程）时分小段等，收到停止信号就抛 PrepCancelled，学习进程退出时不会卡在这里。"""
    if stop is None:
        return src.get(timeout=wait)
    deadline = time.time() + wait
    while True:
        if stop.is_set():
            raise PrepCancelled()
        rem = deadline - time.time()
        if rem <= 0:
            raise queue.Empty()
        try:
            return src.get(timeout=min(0.5, rem))
        except queue.Empty:
            continue


def dedup_fix_actions(trajs: list[dict], data: Ragged, actions: np.ndarray, dd: str) -> tuple[np.ndarray, int]:
    """动作换成同类的代表（rep_actions），只对不可信的轨迹做：标了 dedup_mode == dd 的轨迹（同一去重模式的采集端，actor._DEDUP_MODE）
    动作已经都是代表候选，重算等价类（整批 np.unique、附加记录排序）是白算，跳过。没有标注（旧采集端）、模式不同、跨段拼接时各段不一致的轨迹
    仍按原办法换。等价类逐步独立，只对一部分步算与整批算在这些步上逐位相同。返回 (动作 int64, 改了几步)。"""
    trusted = np.fromiter((t.get("dedup_mode") == dd for t in trajs), bool, len(trajs))
    if trusted.all():
        return np.asarray(actions, np.int64), 0
    on = dedup_rows(data, dd)
    if trusted.any():
        on = on & np.repeat(~trusted, np.fromiter((t["len"] for t in trajs), np.int64, len(trajs)))
    return rep_actions(data, actions, on)


def pack_hazard(buf):
    """리스트는 준비 프로세스에서 통째로 직렬화된다. 연속 배열로 합쳐 기존 공유 메모리에 둔다.
    항목의 6번째 값(있을 때)은 det_chain.run_payload: det_rag(쌍 프레임), det_pairs[P, 2](det_rag 안의 src·end 행),
    det_run[P](쌍이 속한 항목 번호, 오름차순)로 합친다. 쌍이 하나도 없으면 세 키 모두 없다."""
    out = dict(rag=Ragged.concat([x[0] for x in buf]),
               sizes=np.array([len(x[0]) for x in buf], np.int64),
               targets=np.array([x[1] if x[1] is not None else [-1.] * 4 for x in buf], np.float32),
               ends=np.array([[x[2], int(x[3])] for x in buf], np.int64))
    if any(len(x) > 4 for x in buf):
        out["weights"] = np.array([float(x[4]) if len(x) > 4 else 1.0 for x in buf], np.float32)
    det = [(i, x[5]) for i, x in enumerate(buf) if len(x) > 5]
    if det:
        out["det_rag"] = Ragged.concat([d["rag"] for _, d in det])
        base = np.cumsum([0] + [len(d["rag"]) for _, d in det[:-1]])
        counts = [len(d["src"]) for _, d in det]
        out["det_pairs"] = (np.stack([np.concatenate([d["src"] for _, d in det]), np.concatenate([d["end"] for _, d in det])], 1)
                            + np.repeat(base, counts)[:, None])
        out["det_run"] = np.repeat(np.array([i for i, _ in det], np.int64), counts)
    return out


def collect_and_prep(st: PrepState, src, version_ref: int, cfg, *, dd: str = "off", run_dir: Path | None = None, want_wp: bool = False,
                     want_fh: bool = False, want_co: bool = False, stop: threading.Event | None = None,
                     arena=None, profile=None) -> PreparedBatch:
    """收集一批轨迹并组好学习数据（优势、目标、拼接、标准化优势、各类标签）。version_ref 为这一批实际入训的版本（判过旧、算落后版本数用）：
    同步时就是当前版本；async_prep 在第 k 批的 PPO 开始时提交第 k+1 批，传 version + 1。
    只读写 st 与自己的局部变量，不碰网络、优化器与主线程的缓冲，可以放在后台线程里跑。"""
    version = version_ref
    # ---- 收集
    # 按步判断过旧：只把用太旧权重做出的那几步排除在学习之外，整局照常保留（优势按整局算）。
    # 以前按开局版本整局丢弃，打得越深的局越容易被丢，学不到 Boss 和后几幕。
    # 全部过旧的局不参与学习，但结局照样计入统计（ended），统计才不偏向短局。
    trajs, ended, run_items, n_steps, dropped, stale, n_deferred = [], [], [], 0, 0, 0, 0
    long_kept = 0       # 超长局里本该判过旧、照样入训的步数（long_keep_steps）
    grp_acc: dict = {}
    if cfg.macro_cross_segment:      # 太久等不到最后一段的整局（采集端重启、连接断开）丢掉
        for g in [g for g, v in st.macro_pending.items() if time.time() - v[0] > cfg.macro_defer_ttl]:
            del st.macro_pending[g]
    for g in [g for g, v in st.group_pending.items() if time.time() - v[0] > cfg.group_ttl]:     # 等不齐的组按已到的局放行
        for d in group_release(st.group_pending.pop(g)[2], version, cfg, grp_acc, st.group_c):
            trajs.append(d); n_steps += int(d["fresh"].sum()); n_deferred += int(d["fresh"].sum())
    # 落后版本数的拆分（决策记录 196，只统计）：actor 为送出时采集进程已落后几版（v_send − 该步版本），queue 为送出到收到之间又过了几版
    # （收到时版本 − v_send，含采集进程在队列满时的阻塞）；按步计数。rank 为各采集进程 [收到步数, 过旧步数, 等待秒数合计（按步）]
    lag_split = {k: {"actor": np.zeros(LAG_BINS, np.int64), "queue": np.zeros(LAG_BINS, np.int64)} for k in ("local", "remote")}
    rank_lag: dict[int, list[float]] = {}
    # 各类练习这一批的 [结束局数, 收到步数, 入训步数, 胜场, 战损合计（战斗练习：血量变化占最大生命，负为掉血）]（决策记录 197，只统计）
    cur: dict[str, list[float]] = {}
    phi_fresh = []      # 这一批新到的打分标签：训练打分头之前先打一次分，看它在没见过的局面上的区分能力
    new_wp = []         # 这一批新到的胜率势能样本（主线程按顺序追加进 wp_buf）
    new_surv = []       # V4-E 생존 곡선 균등 추출 샘플: (Ragged, surv_y[4], surv_cls)
    get_seconds = 0.0
    actor_prof: dict[str, float] = {}      # 采集进程分段计时（config.actor_profile，只统计）：这一批收到的各条轨迹所带 prof 的合计，n 为条数
    t_collect = time.time()
    while n_steps < cfg.batch_steps:
        # 刚启动时引擎要一起初始化（v0.111.0 起 192 个引擎同时启动要 60 多秒），收到第一条轨迹之前多等一会
        wait = (180 if getattr(cfg, "actor_compile", False) else 60) if st.got_any else 600
        try:
            get_start = time.perf_counter()
            kind, rank, item = _get_item(src, wait, stop)
        except queue.Empty:
            raise RuntimeError(f"{wait} 秒没有收到轨迹，采集进程可能已退出")
        get_seconds += time.perf_counter() - get_start
        st.got_any = True
        if kind == "error":
            raise RuntimeError(f"采集进程 {rank} 出错：\n{item}")
        if cfg.slot_mix:
            sid = item.get("slot_id")
            if (type(sid) is not int or not 0 <= sid < len(cfg.slot_mix)
                    or item.get("game_mode_id") != int(cfg.slot_mix[sid]["game_mode"] == "dread")):
                raise ValueError(f"액터 {rank}의 궤적 슬롯 또는 모드 오류")
        if (pf := item.pop("prof", None)) is not None:
            actor_prof["n"] = actor_prof.get("n", 0) + 1
            for pk, pv in pf.items():
                actor_prof[pk] = actor_prof.get(pk, 0.0) + pv
        item["remote"] = rank >= REMOTE_RANK0       # 远程采集机（bridge.py）的采集进程编号从 REMOTE_RANK0 起
        if item["mode"] == MODE_RUN:
            run_items.append(item)
        if not item.get("segment"):     # 整局中途送出的段只用来学习，不算一局
            ended.append(item)
        if item.get("wp") and want_wp:
            new_wp.extend(item["wp"])
        if item.get("phi_label"):
            phi_fresh.append(item["phi_label"])
        surv_rag = item.pop("surv_ragged", None)
        surv_det = item.pop("surv_det", None)
        if surv_rag is not None and len(surv_rag) and cfg.model.survival_head and cfg.survival_coef > 0:
            run_w = (min(float(max(int(item.get("run_len") or len(surv_rag)), len(surv_rag))) / len(surv_rag),
                         float(cfg.survival_ips_cap))
                     if cfg.survival_ips else 1.0)
            if cfg.model.survival_mode == "hazard":
                # 중간 구간의 마지막 층은 생존이 확정되지 않았다. 완료 런의 균등 표본만 사용한다.
                label = survival_label(item)
                if label is not None:
                    y = label[0].copy()
                    start_act = int(item.get("start_act") or 0)
                    if start_act > 0:
                        y[:start_act] = -1.0
                    last = int(item.get("floor", surv_rag.header[-1, 7]) or 0)
                    det_x = (surv_det,) if surv_det is not None and cfg.surv_det_coef > 0 else ()
                    new_surv.append((surv_rag, y, max(0, min(last, SURV_BINS - 2)), not bool(item.get("win")), run_w) + det_x)
            else:
                lb_s = survival_label(item)
                if lb_s is not None:
                    new_surv.append((surv_rag, lb_s[0], lb_s[1], run_w))
        # 版本差为负（回退之后作废时间线上的轨迹，版本号比现在大）也算过旧（决策记录 196）
        item["fresh"] = (version - item["vers"] >= 0) & (version - item["vers"] <= cfg.max_policy_lag)
        if cfg.long_keep_steps and item["len"] >= cfg.long_keep_steps:      # 超长局整份入训，不按过旧丢（用户，2026-11-07）
            long_kept += int((~item["fresh"] & (version - item["vers"] >= 0)).sum())
            item["fresh"] = version - item["vers"] >= 0
        if "v_send" in item:
            src_k = "remote" if item["remote"] else "local"
            lag_split[src_k]["actor"] += np.bincount(np.clip(item["v_send"] - item["vers"], 0, LAG_BINS - 1), minlength=LAG_BINS)
            lag_split[src_k]["queue"][int(np.clip(version - item["v_send"], 0, LAG_BINS - 1))] += item["len"]
            rl = rank_lag.setdefault(int(rank), [0, 0, 0.0])
            rl[0] += item["len"]; rl[1] += int(item["len"] - item["fresh"].sum()); rl[2] += item["len"] * (time.time() - item["t_send"])
        if item["mode"] == MODE_RUN:
            item["lag"] = version - item["vers"]
        k = int(item["fresh"].sum()); stale += item["len"] - k
        if cfg.macro_cross_segment and item["mode"] == MODE_RUN and item.get("gid"):
            deferred = macro_defer(item, st.macro_pending, version, cfg)
            if cfg.run_group > 1 and item.get("grp") and not item.get("segment"):
                seed, gk = item["grp"][0], int(item["grp"][1])
                ent = st.group_pending.setdefault(seed, [time.time(), gk, []]); ent[2].append(deferred)
                if len(ent[2]) >= ent[1]:
                    for d in group_release(st.group_pending.pop(seed)[2], version, cfg, grp_acc, st.group_c):
                        trajs.append(d); n_steps += int(d["fresh"].sum()); n_deferred += int(d["fresh"].sum())
            elif deferred is not None:
                trajs.append(deferred); n_steps += int(deferred["fresh"].sum()); n_deferred += int(deferred["fresh"].sum())
            k = int(item["fresh"].sum())        # 这一段的局外步已挪走，只剩战斗步按段训练
        c = cur.setdefault(cur_key(item), [0, 0, 0, 0, 0.0])
        c[1] += item["len"]; c[2] += k
        if not item.get("segment"):
            c[0] += 1; c[3] += int(bool(item.get("win"))); c[4] += float(item.get("hp_delta") or 0.0) if item["mode"] == MODE_COMBAT else 0.0
        if k == 0:
            dropped += 1
            continue
        trajs.append(item); n_steps += k
    t_collect = time.time() - t_collect; t_prep = time.time()
    if profile is not None:
        profile["source_get"] = get_seconds
        if actor_prof:
            profile["actor"] = actor_prof
    prep_start = time.perf_counter()
    parts = [t["ragged"] for t in trajs]
    if arena and arena.pool:
        arena.task = arena.pool.submit(Ragged.concat, parts, join_columns=arena.join_columns)
    if grp_acc.get("mm", 0.0) > 0:     # 这一版放行的组估出的最优系数，滑动平均进下一版用
        st.group_c = 0.9 * st.group_c + 0.1 * float(np.clip(grp_acc["am"] / grp_acc["mm"], 0.0, 1.0))

    # ---- 优势与目标
    # 强制探索改过的步（actor.explore_choice）：没有这个字段的旧轨迹视为全部未改
    for t in trajs:
        if t.get("forced") is None or len(t["forced"]) != t["len"]:
            t["forced"] = np.zeros(t["len"], bool)
        # 改选纳入行为分布（决策记录 197）：带 logp_mu 的轨迹，比率用 π_新 / μ，改选的步正常进策略梯度、价值目标用实际回报；
        # 没有 logp_mu 的（旧代码的采集端）照原来的办法：改选的步不进策略梯度、价值目标取原值。两种都在改选处截断前面的优势
        t["mu_ok"] = bool(cfg.explore_offpolicy) and t.get("logp_mu") is not None and len(t["logp_mu"]) == t["len"]
        t["legacy"] = t["forced"] if not t["mu_ok"] else np.zeros(t["len"], bool)
    # 优势只在局外改选处截断；战斗定向探索改选的战斗步不截断（战斗价值头可靠，截断会让前面的步少看到后果，决策记录 238），combat_explore_cut 时也截断
    def step_cut(t):        # 优势截断处：强制探索的步；combat_fight_boot 时另加每场战斗打完处（决策记录 270，只对整局）
        c = t["forced"] if cfg.combat_explore_cut else t["forced"] & t["macro"]
        if cfg.combat_fight_boot and t["mode"] == MODE_RUN:
            c = c | fight_cuts(t["ragged"].header, at_map=cfg.combat_fight_boot_map)
        return c
    cuts = [None if t.get("deferred") else step_cut(t) for t in trajs]
    luck = [0, 0.0, 0.0, 0.0, 0.0]     # 运气校正（config.luck_cv）：[步数, Σ运气, Σ运气², Σδ², Σδ'²]
    cuts_done = time.perf_counter()
    advs, rets = zip(*((t["adv"].copy(), t["ret"].copy()) if t.get("deferred") else      # 跨段算好的局外优势（决策记录 255）
                       gae(t["values"], t["rewards"], cfg.gamma, cfg.lam, c, t.get("boot", 0.0),
                           t.get("nv") if cfg.luck_cv_apply else None, luck) for t, c in zip(trajs, cuts)))
    if not cfg.luck_cv_apply:      # 只量不用：照样统计运气有多大，优势不改
        for t in trajs:
            if not t.get("deferred") and t.get("nv") is not None:
                v_ = t["values"]; nx = np.append(v_[1:], t.get("boot", 0.0)); nv_ = t["nv"]
                if len(nv_) == len(v_) and (m_ := np.isfinite(nv_)).any():
                    lk = nx[m_] - nv_[m_]; d0 = t["rewards"][m_] + cfg.gamma * nx[m_] - v_[m_]
                    luck[0] += int(m_.sum()); luck[1] += float(lk.sum()); luck[2] += float((lk * lk).sum())
                    luck[3] += float((d0 * d0).sum()); luck[4] += float(((d0 - cfg.gamma * lk) ** 2).sum())
    step_gae_done = time.perf_counter()
    for t, a_, r_ in zip(trajs, advs, rets):
        if not t.get("deferred"):
            gae_macro(t["values"], t["rewards"], t["macro"], cfg.macro_lam, a_, r_, t["forced"], t.get("boot", 0.0))
        r_[t["legacy"]] = t["values"][t["legacy"]]      # 价值目标取原值：这一步的回报是被改选的动作的，不是策略的（只对旧办法的轨迹）
    # 战斗收尾落差按幕去均值（愚者决策记录第 8 条）：只动战斗步，局外步的优势已由 gae_macro 改写
    fight_end = fight_end_center(trajs, advs, rets, cuts, cfg.gamma * cfg.lam) \
        if cfg.combat_fight_boot and cfg.combat_fight_boot_map and cfg.combat_fight_center else {}
    gae_done = time.perf_counter()
    data = (arena.task.result() if arena and arena.task else
            Ragged.concat(parts, join_columns=arena.join_columns if arena else None))
    joined = time.perf_counter()
    actions = np.concatenate([t["actions"] for t in trajs]); old_logp = np.concatenate([t["logp"] for t in trajs])
    if dd != "off":     # 动作去重：动作若是重复候选（采集端没按同一设置去重时才会有），换成同类的代表，免得新策略的对数概率为 −inf
        actions, n_fix = dedup_fix_actions(trajs, data, actions, dd)
        if n_fix:
            print(f"动作去重：第 {version} 版有 {n_fix} 步的动作是重复候选，已换成代表（采集端的 action_dedup 设置与学习端不一致？）", flush=True)
    dedup_done = time.perf_counter()
    beh_logp = np.concatenate([t["logp_mu"] if t["mu_ok"] else t["logp"] for t in trajs])    # 算比率用的行为概率
    adv = np.concatenate(advs); ret = np.concatenate(rets)
    macro = np.concatenate([t["macro"] for t in trajs])
    fresh = np.concatenate([t["fresh"] for t in trajs])
    forced = np.concatenate([t["forced"] for t in trajs])
    legacy = np.concatenate([t["legacy"] for t in trajs])
    # 照部署方式确定性出手的步（search_collect，sts2rl/actor_search.py）：动作不是策略采样的，不进策略梯度、不参与战斗优势的标准化；回报与价值照常
    det = np.concatenate([t["det"] if t.get("det") is not None and len(t["det"]) == t["len"] else np.zeros(t["len"], bool) for t in trajs])
    use = np.flatnonzero(fresh)
    if cfg.combat_value_frac < 1:       # 只训局外（决策记录 267）：战斗步只抽一部分训价值头与辅助头
        use = use[macro[use] | (np.random.random(len(use)) < cfg.combat_value_frac)]
    # 非战斗决策与战斗步的优势尺度不同，分开标准化；策略损失里非战斗决策加权
    adv_n = np.zeros_like(adv)
    for grp in (fresh & macro & ~legacy, fresh & ~macro & ~det):
        if grp.any():
            adv_n[grp] = (adv[grp] - adv[grp].mean()) / (adv[grp].std() + 1e-8)
    w_pi = np.where(legacy, 0.0, np.where(macro, 0.0 if cfg.combat_only_pi else cfg.macro_pi_coef, 0.0 if cfg.macro_only_pi else 1.0)).astype(np.float32)   # 旧办法：强制探索的步不进策略梯度
    w_pi[det] = 0.0
    use_full, ipw_full, ck_stats = use, None, None
    if getattr(cfg, "confident_keep", 1.0) < 1.0:       # 제안 5 K 암: GAE·fight_end_center·adv_n 정규화가 끝난 뒤 적격 확신 전투 행을 솎고 역확률 가중을 준다(꺼짐이면 이 블록은 없는 것과 같다)
        from . import confident_keep as ck
        from .stage0 import concat_pmax
        elig = ck.eligible_rows(concat_pmax(trajs), macro, forced, det, legacy, cfg.confident_tau)
        use, ipw_full, ck_stats = ck.subsample(use, elig, len(fresh), cfg.confident_keep, ck.ck_seed(cfg, version_ref), cfg.confident_sampling)
    det_used = int(det[use].sum())
    N = len(use)
    # 局外有效样本（决策记录 197，只统计）：按决策类型 [入训步数, 其中多选, 其中改选, 多选步 |标准化优势| 合计, 多选步 策略权重 × |优势| 合计]
    dec = data.header[:, 1].astype(np.int64); multi = np.diff(data.cand_off) > 1
    macro_eff = {}
    for d in np.unique(dec[fresh & macro]):
        m = fresh & macro & (dec == d); mm = m & multi
        macro_eff[DecisionKind(int(d)).name] = [int(m.sum()), int(mm.sum()), int((m & forced).sum()),
                                                round(float(np.abs(adv_n[mm]).sum()), 1), round(float((w_pi[mm] * np.abs(adv_n[mm])).sum()), 1)]
    if run_dir is not None and (run_dir / "DUMP").exists():     # 调优用：把这一批学习数据存下来离线测速，存完删掉标记
        import pickle
        (run_dir / "DUMP").unlink()
        with open(run_dir / "batch_dump.pkl", "wb") as f:
            pickle.dump(data.select(use), f)
    # ---- 逐步的 PPO 输入与标签（纯 numpy，原来在 PPO 计时里；挪到这里好与上一批的 PPO 重叠）
    # ppo_olp 为行为概率（算比率），ppo_klp 为策略自己的概率（算 KL，改选的步不计：那是策略本来很少选的动作）
    # ppo_g：局外学习诊断（决策记录 200，只统计）的分组：多选的局外决策按 决策类型 × 2 + 是否改选，战斗步 DIAG_COMBAT，单选的局外决策 DIAG_SINGLE（不统计）
    assembled = time.perf_counter()
    anc = np.concatenate([t["anc"] if t.get("anc") is not None and len(t["anc"]) == t["len"] else np.zeros(t["len"], bool) for t in trajs])
    diag_g = np.where(macro & multi, np.where(anc, DIAG_ANCIENT + forced, dec * 2 + forced),
                      np.where(macro, DIAG_SINGLE, np.where(forced, DIAG_COMBAT_F, DIAG_COMBAT))).astype(np.int64)
    per_step = {"ppo_a": actions, "ppo_olp": beh_logp, "ppo_adv": adv_n, "ppo_ret": ret, "ppo_w": w_pi,
                "ppo_klp": old_logp, "ppo_klw": (~forced).astype(np.float32), "ppo_g": diag_g}
    if any(t.get("temp") is not None for t in trajs):
        temp_arr = np.concatenate([t["temp"] if t.get("temp") is not None and len(t["temp"]) == t["len"]
                                   else np.ones(t["len"], np.float32) for t in trajs]).astype(np.float32)
        per_step["ppo_it"] = (1.0 / temp_arr).astype(np.float32)
    if any(t.get("hard_case") for t in trajs):
        per_step["is_hc"] = np.concatenate([np.full(t["len"], 1.0 if t.get("hard_case") else 0.0, np.float32) for t in trajs])
    if cfg.model.obs_v16:        # L1-d（2026-12-07）：每步有没有遗物交换选项记录，学习端按它在主机上判定 gain_gate 有没有梯度（不切进小批）
        from .ddp import gain_any_steps
        per_step["gain_any"] = gain_any_steps(data)
    if cfg.model.combat_aux:     # 战斗辅助头的标签（决策记录 261）：旧采集端、跨段的局外轨迹没有，按没有标签算
        aux_get = lambda t, k, dt: t[k] if t.get(k) is not None and len(t[k]) == t["len"] else np.zeros(t["len"], dt)
        per_step["aux_m"] = np.concatenate([aux_get(t, "aux_m", bool) for t in trajs]).astype(np.float32) * (~macro)
        per_step["aux_win"] = np.concatenate([aux_get(t, "aux_win", np.float32) for t in trajs])
        per_step["aux_hp"] = np.concatenate([aux_get(t, "aux_hp", np.float32) for t in trajs])
    for key, enabled, width in (("risk_y", cfg.model.combat_aux_v5, 3), ("room_y", cfg.model.cand_room_head, 4)):
        if enabled:
            per_step[key] = np.concatenate([t[key] if key in t else np.zeros((t["len"], width), np.float32) for t in trajs])
    if cfg.model.combat_hp_dist:     # 전투 종료 HP 라벨. 비전투 지연 궤적과 옛 수집기에는 없으므로 -1(라벨 없음)
        per_step["hp_end_y"] = np.concatenate([t["hp_end_y"] if "hp_end_y" in t else np.full(t["len"], -1, np.int16) for t in trajs])
    if want_fh:      # 候选未来读数头的标签：旧采集端、局外步没有，按没有标签算
        fh_get = lambda t, k, shape, dt: (t[k] if t.get(k) is not None and len(t[k]) == t["len"] else np.zeros((t["len"],) + shape, dt))
        per_step["fh_m"] = np.concatenate([fh_get(t, "fh_m", (), bool) for t in trajs]).astype(np.float32) * (~macro)
        per_step["fh_y"] = np.concatenate([fh_get(t, "fh_y", (cfg.model.fh_dims,), np.float32) for t in trajs]).astype(np.float32)
    if want_co:      # 跳过稳赢战斗的结果头的标签：旧采集端、练习战、跨段的局外轨迹没有，按没有标签算
        co_get = lambda t, k, shape, dt, fill: (t[k] if t.get(k) is not None and len(t[k]) == t["len"]
                                                else np.full((t["len"],) + shape, fill, dt))
        per_step["co_m"] = np.concatenate([co_get(t, "co_m", (), bool, False) for t in trajs]).astype(np.float32)
        per_step["co_hp"] = np.concatenate([co_get(t, "co_hp", (), np.float32, 0.0) for t in trajs]).astype(np.float32)
        per_step["co_vid"] = np.concatenate([co_get(t, "co_vid", (CO_POT_SLOTS,), np.int64, 0) for t in trajs]).astype(np.int64)
        per_step["co_y"] = np.concatenate([co_get(t, "co_y", (CO_POT_SLOTS,), np.float32, -1.0) for t in trajs]).astype(np.float32)
    # 训练健康统计（决策记录 220，只统计）：这一批开始时的价值对回报的解释方差（分战斗、局外）
    vals_all = np.concatenate([t["values"] for t in trajs]).astype(np.float64)
    health_ev = {"combat": explained_variance(vals_all[fresh & ~macro], ret[fresh & ~macro].astype(np.float64)),
                 "macro": explained_variance(vals_all[fresh & macro & ~legacy], ret[fresh & macro & ~legacy].astype(np.float64))}
    if ipw_full is not None:     # ipw_all: 모든 행별 손실에 같은 가중(설계 2.4). 마스크 열은 가중치로 쓰이는 열이라 곱하면 분모(Σ마스크)도 함께 보정된다
        per_step["ppo_w"] = w_pi * ipw_full
        per_step["ppo_klw"] = per_step["ppo_klw"] * ipw_full
        for key in ("aux_m", "fh_m", "co_m"):
            if key in per_step:
                per_step[key] = per_step[key] * ipw_full
        per_step["ppo_vw"] = ipw_full
    stage0 = None
    if getattr(cfg, "stage0_telemetry", False):      # 제안 5 0단계: 읽기 전용 계측(입력 배열·난수 불변)
        from .stage0 import concat_pmax, stage0_stats
        stage0 = stage0_stats(pmax=concat_pmax(trajs), fresh=fresh, macro=macro, forced=forced, det=det, legacy=legacy, use=use_full,
                              adv=adv, adv_n=adv_n, ret=ret, values=vals_all, w_pi=w_pi, old_logp=old_logp, dec=dec, multi=multi,
                              act=data.header[:, 6])
    if profile is not None:
        profile.update(cuts=cuts_done-prep_start, step_gae=step_gae_done-cuts_done,
                       macro_gae_center=gae_done-step_gae_done, ragged_wait=joined-gae_done,
                       ragged_copy=arena.copy_seconds if arena else 0.0, actions=dedup_done-joined,
                       normalize_stats=assembled-dedup_done, per_step_ev=time.perf_counter()-assembled)
    slot_stats = None
    if cfg.slot_mix:
        for col, key in (("ppo_slot", "slot_id"), ("ppo_game_mode", "game_mode_id")):
            per_step[col] = np.repeat(np.array([t[key] for t in trajs], np.int32), [t["len"] for t in trajs])
        slot_stats = slot_statistics(cfg.slot_mix, ended, per_step, fresh)
    if new_surv and cfg.model.survival_mode == "hazard":
        new_surv = pack_hazard(new_surv)
    t_prep = time.time() - t_prep
    return PreparedBatch(
        version_ref=version_ref, trajs=trajs, ended=ended, run_items=run_items, n_steps=n_steps, dropped=dropped, stale=stale,
        n_deferred=n_deferred, long_kept=long_kept, grp_acc=grp_acc, lag_split=lag_split, rank_lag=rank_lag, cur=cur,
        phi_fresh=phi_fresh, new_wp=new_wp, new_surv=new_surv, group_c=st.group_c, n_macro_pending=len(st.macro_pending), n_group_pending=len(st.group_pending),
        luck=luck, fight_end=fight_end, data=data, actions=actions, old_logp=old_logp, beh_logp=beh_logp, adv=adv, ret=ret, macro=macro,
        fresh=fresh, forced=forced, legacy=legacy, det=det, use=use, adv_n=adv_n, w_pi=w_pi, det_used=det_used, N=N, dec=dec, multi=multi,
        macro_eff=macro_eff, per_step=per_step, health_ev=health_ev, t_collect=t_collect, t_prep=t_prep, stage0=stage0, ck=ck_stats, slot_stats=slot_stats)


class PrepPipeline:
    """1 深的收集 + 组批流水线（config.async_prep）：一个专用后台线程只跑 fn(version_ref, stop)（即 collect_and_prep），
    主线程在 PPO 开始时 submit 下一批、下一轮开头 result() 取走。同一时刻最多一批在做（req/res 队列容量 1），
    组批线程出错时异常原样交给主线程的 result() 抛出；close() 置停止信号并等线程退出（收集里每 0.5 秒查一次信号，不会卡住）。"""

    def __init__(self, fn, name: str = "prep"):
        self.fn, self.stop = fn, threading.Event()
        self.req: queue.Queue = queue.Queue(maxsize=1); self.res: queue.Queue = queue.Queue(maxsize=1)
        self.pending = False
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop.is_set():
            try:
                v = self.req.get(timeout=0.5)
            except queue.Empty:
                continue
            if v is None or self.stop.is_set():     # close() 放的结束标记
                return
            try:
                out = (True, self.fn(v, self.stop))
            except PrepCancelled:
                return
            except BaseException as e:      # 交给主线程抛
                out = (False, e)
            self.res.put(out)       # 同时最多一批在做，结果队列一定有空位
            if not out[0]:
                return

    def submit(self, version_ref: int) -> None:
        if self.pending:
            raise RuntimeError("组批流水线只有 1 深：上一批还没取走")
        if not self.thread.is_alive():
            raise RuntimeError("组批线程已退出")
        self.req.put_nowait(version_ref); self.pending = True

    def result(self) -> PreparedBatch:
        if not self.pending:
            raise RuntimeError("没有在做的批")
        while True:
            try:
                ok, val = self.res.get(timeout=0.5); break
            except queue.Empty:
                if not self.thread.is_alive():
                    try:
                        ok, val = self.res.get_nowait(); break
                    except queue.Empty:
                        self.pending = False
                        raise RuntimeError("组批线程意外退出，没有交回结果") from None
        self.pending = False
        if not ok:
            raise val
        return val

    def close(self, timeout: float = 30.0) -> bool:
        """停下组批线程；返回线程是否已退出。"""
        self.stop.set()
        try:        # 叫醒在等请求的线程，不必等 req.get 的 0.5 秒超时
            self.req.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout)
        return not self.thread.is_alive()
