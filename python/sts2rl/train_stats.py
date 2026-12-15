"""진단 집계: 기울기 분해, 비전투 학습 진단, 건강 그룹. train.py 에서 옮긴 함수(본문 불변).
Wave 2C: main() 의 버전별 기록 조립(M14)을 build_record 로 옮겼다(본문 불변, 지역 이름 → 같은 이름의 키워드 인자)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sts2env.protocol import DecisionKind

from .actor import DECK_BINS, MODE_RUN, deck_bin, merge_counts
from .prep import DIAG_ANCIENT, DIAG_COMBAT, DIAG_COMBAT_F, intake_stats
from .prep_worker import PrepProcessPipeline


# 梯度分解（诊断）：主干 = 编码器与各类嵌入、汇总、绑定网络等策略和价值共用的部分；这些前缀是各个头与只进价值头的特权通道
_HEAD_PREFIX = ("cand_mlp", "value_mlp", "value_hl", "value_aux", "value_pub", "surv_head", "hp_dist_head", "phi_mlp", "fh_", "ca_", "priv_", "fut_", "act_emb", "cand_id_emb", "cand_feat", "none_ref", "cand_v19")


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


def build_record(cfg, *,
                 now, version, total_steps, sps, ended, dropped, stale, long_kept, n_deferred, B, grp_acc, combat, win_rate, boss, fights, runs,
                 mids, fresh, macro, forced, N, card_acc, run_items, lag_split, rank_lag, shaping, phi_steps, phi_buf, wp_coef, wp_steps, wp_rounds,
                 wp_loss, wp_buf, label_stats, phi_stats, distill_stats, ppg_stats, cur, macro_eff, mdiag, health, fight_end, luck, trajs, bridge,
                 progress, t_collect, t_learn, t_prep, t_ppo, timing, prep_pipe, sync_seconds, publish_seconds, t_prep_wait, epochs_done, stats) -> tuple[dict, bool]:
    """M14 기록 조립(설계서 4.2절 Wave 2C): 한 버전의 log.jsonl 기록 rec 과 이번에 선택 계수(card_acc)를 내보냈는지(flush_cards).
    본문은 옛 train.main() 의 "---- 记录" 구간(sps 계산 다음 줄부터 rec 식 끝까지) 그대로다. rec 의 키 순서·반올림이 대시보드 계약이다(F2).
    인자 이름은 main() 의 지역 이름 그대로이고, 호출하는 쪽이 같은 이름으로 넘긴다. 부수 효과도 옛 순서 그대로 여기서 일어난다:
    card_acc 의 두 목록에 이번 런을 덧붙이고(제자리), rec 식 안에서 label_stats.update()·bridge.stats() 를 부른다.
    shaping·wp_coef 는 main() 의 클로저(호출 가능 객체)다. 뒤따르는 ppo_profile·parent_profile 은 main() 이 rec 에 덧붙인다."""
    def mean(xs, k):     # 缺这个字段的轨迹（如协同采集机还在跑旧代码）按 0 计，不让学习进程因此退出
        return round(float(np.mean([x.get(k, 0.0) for x in xs])), 4) if xs else None
    # 어려운 사례 재시작 런(start_act ≠ 0이라 runs에는 없다)은 중간 시작 통계(mid_runs)에서도 빼고 따로 센다
    hc_runs = [t for t in ended if t.get("hard_case")]
    hc_fallback = sum(1 for t in ended if t.get("hc_fallback"))
    hc_mismatch = sum(1 for t in ended if t.get("hc_mismatch"))
    mids = [t for t in mids if not t.get("hard_case")]
    run_floors = [t["floor"] for t in runs]
    boss_deck = [[[0, 0] for _ in range(len(DECK_BINS) + 1)] for _ in range(3)]
    for t in boss:
        if t["real"] and not t.get("probe") and t.get("deck_n") is not None:
            c = boss_deck[t["act"]][deck_bin(t["deck_n"])]; c[0] += int(t["win"]); c[1] += 1
    # 选牌与古神遗物的计数（每行各约 3 KB，日志里最大的两项）：累计 card_log_every 次更新才写一次（决策记录 197），看板按时间窗口合计
    card_acc["cards"] += [t.get("cards") for t in runs]; card_acc["ancient"] += [t.get("ancient") for t in runs]
    flush_cards = version % max(1, cfg.card_log_every) == 0
    run_choices = {}
    for t in runs:
        for k, c in t["choices"].items():
            run_choices[k] = run_choices.get(k, 0) + c
    # 战斗定向探索（决策记录 238）：这一批结束的对局里各牌的改选次数，整局与战斗练习分开；入训的战斗改选步数
    cx_counts = {}
    for t in ended:
        src = "run" if t["mode"] == MODE_RUN else "practice"
        for k, c in (t.get("choices") or {}).items():
            if k.startswith("EXPLORE:combat:") and c:
                cx_counts[f"{src}:{k[15:]}"] = cx_counts.get(f"{src}:{k[15:]}", 0) + c
    run_deaths: dict[str, int] = {}
    run_bosses: dict[str, list[int]] = {}
    for t in runs:
        if t["death"]:
            run_deaths[t["death"]] = run_deaths.get(t["death"], 0) + 1
        for k, w in t["bosses"]:
            b = run_bosses.setdefault(k, [0, 0]); b[0] += int(w); b[1] += 1
    rec = {"time": round(now, 1), "version": version, "total_steps": total_steps, "sps": round(sps), "episodes": len(ended), "dropped": dropped, "stale_steps": stale, "long_kept": long_kept,
           **({"macro_deferred": n_deferred, "macro_pending": B.n_macro_pending} if cfg.macro_cross_segment else {}),
           # 同种子成组采集（决策记录 267）：放行的组数与到齐的组数、局外步数、有同伴的步数与平均同伴数、有同伴的步上调整前后优势的均方根、
           # 各局第一次没有同伴的局外步序号与层数（中位）、还在等的组数
           **({"group": {"groups": grp_acc.get("groups", 0), "full": grp_acc.get("full", 0), "steps": grp_acc.get("steps", 0),
                         "peer_steps": grp_acc.get("peer_steps", 0), "peers": round(grp_acc.get("peers", 0) / max(grp_acc.get("peer_steps", 0), 1), 3),
                         "rms_raw": round(float(np.sqrt(grp_acc.get("sq_raw", 0.0) / max(grp_acc.get("peer_steps", 0), 1))), 4),
                         "rms_adj": round(float(np.sqrt(grp_acc.get("sq_adj", 0.0) / max(grp_acc.get("peer_steps", 0), 1))), 4),
                         "div_idx": float(np.median(grp_acc["div_idx"])) if grp_acc.get("div_idx") else None,
                         "div_floor": float(np.median(grp_acc["div_floor"])) if grp_acc.get("div_floor") else None,
                         "pending": B.n_group_pending, "c": round(B.group_c, 4),
                         "c_hat": round(grp_acc["am"] / grp_acc["mm"], 4) if grp_acc.get("mm", 0.0) > 0 else None}} if cfg.run_group > 1 else {}),
           "combat_episodes": len(combat), "win_rate": round(win_rate, 4) if combat else None, "return": mean(combat, "reward"),
           "hp_delta": mean(combat, "hp_delta"), "ep_len": round(float(np.mean([t.get("run_len", t["len"]) for t in ended])), 1),
           "boss_episodes": len(boss),
           # 各幕 Boss 的胜场与场数（一批里样本不多，看板上累计多批再算胜率）
           "boss_wins": [int(sum(t["win"] for t in boss if t["act"] == a)) for a in range(3)],
           "boss_n": [int(sum(1 for t in boss if t["act"] == a)) for a in range(3)],
           # 其中用整局真实快照的
           "boss_real_wins": [int(sum(t["win"] for t in boss if t["act"] == a and t["real"])) for a in range(3)],
           "boss_real_n": [int(sum(1 for t in boss if t["act"] == a and t["real"])) for a in range(3)],
           # 各幕真实快照练习（act1/act2/act3）与随机构筑（mix）：[胜场, 场数]，普通战与精英战分开，键如 act2_monster、mix_elite
           **{f"{k}_{r.lower()}": [int(sum(t["win"] for t in ts if t["room"] == r)), int(sum(1 for t in ts if t["room"] == r))]
              for k, ts in fights.items() for r in ("Monster", "Elite")},
           "run_episodes": len(runs), "run_steps": int(sum(t.get("run_len", t["len"]) for t in runs)),
           # 中途开局：按开局的幕 {"1": [局数, 步数, 层数合计, 通关数], "2": [...]}
           **({"mid_runs": {str(a): [len(g), int(sum(t.get("run_len", t["len"]) for t in g)), int(sum(t["floor"] for t in g)), int(sum(t["win"] for t in g))]
                            for a in (1, 2) if (g := [t for t in mids if t["start_act"] == a])}} if mids else {}),
           # hard-case 런: 끝난 수, 이긴 수, 재생 실패로 새 런이 된 수, 첫 프레임 불일치 수(대체 런은 정규 런 통계에 들어간다). 끄면 키가 없다
           **({"hc_n": len(hc_runs), "hc_win": int(sum(t["win"] for t in hc_runs)), "hc_fallback": hc_fallback, "hc_mismatch": hc_mismatch}
              if cfg.hard_case_frac > 0 or hc_runs or hc_fallback or hc_mismatch else {}),
           "run_floor_mean": round(float(np.mean(run_floors)), 2) if runs else None,
           "run_floor_max": int(max(run_floors)) if runs else None,
           "run_reach_act2": round(float(np.mean([t["final_act"] >= 1 or t["win"] for t in runs])), 4) if runs else None,
           "run_reach_act3": round(float(np.mean([t["final_act"] >= 2 or t["win"] for t in runs])), 4) if runs else None,
           "run_win_rate": mean(runs, "win"), "run_return": mean(runs, "reward"), "run_floors": run_floors,
           # 构筑训练：牌组打分奖励（每局合计）、非战斗决策占学习样本的比例、打分头
           "run_shaped": mean(runs, "shaped"), "run_hp_shaped": mean(runs, "hp_shaped"), "run_pot_wasted": mean(runs, "pot_wasted"),
           "run_deck_shaped": mean(runs, "deck_shaped"), "run_dmg_shaped": mean(runs, "dmg_shaped"), "run_pot_cost": mean(runs, "pot_cost"), "run_skip_cost": mean(runs, "skip_cost"),
           "run_relic_shaped": mean(runs, "relic_shaped"), "macro_frac": round(float((fresh & macro).sum() / max(N, 1)), 4),
           # 局外行为：这一批结束的整局里，各类局外选择的次数合计（choice_key；看板上累计多批、按局数折算）
           "run_choices": run_choices,
           **({"combat_explore": {**cx_counts, "steps": int((fresh & forced & ~macro).sum())}} if cfg.combat_explore else {}),
           # 古神三选一遗物（训练整局，带探索）：{遗物: [第1/2/3幕提供次数, 选中次数]}，"_SCREEN" 为各幕界面数与没选遗物的次数；看板按时间累计
           **({"run_ancient": merge_counts(card_acc["ancient"])} if flush_cards else {}),
           # 选牌奖励（训练整局，带探索；2026-10-29 起）：键同评测的 cards；看板“选牌对照”取最近一段合计
           **({"run_cards": merge_counts(card_acc["cards"])} if flush_cards else {}),
           # 这一批结束的整局：死因（局数）与各 Boss 的 [打赢场数, 场数]，键同评测的 deaths、bosses；看板上从开始记录起累计
           "run_deaths": run_deaths, "run_bosses": run_bosses,
           # 整局各幕、各类局外决策的入训比例，强制探索改选的一步差与所在局的结局（决策记录 168；看板上累计多批）
           **(B.intake if B.intake is not None else intake_stats(run_items, runs)), "lag_split": {k: {j: h.tolist() for j, h in v.items()} for k, v in lag_split.items()},
           "rank_lag": {str(r): [int(a), int(b), round(c / max(a, 1), 2)] for r, (a, b, c) in sorted(rank_lag.items())}, "run_segments": int(sum(1 for t in run_items if t.get("segment"))),
           # 这一批结束的整局：精英战 [场数, 用的药水瓶数]；各幕 Boss 战开打时 [场数, 手上药水瓶数合计]
           "run_elite": [int(sum(t["elite_fights"] for t in runs)), int(sum(t["elite_pots"] for t in runs))],
           "run_boss_pots": [[int(sum(1 for t in runs for a, _ in t["boss_pots"] if a == k)),
                              int(sum(h for t in runs for a, h in t["boss_pots"] if a == k))] for k in range(3)],
           "shaping": shaping(), "phi_steps": phi_steps, "phi_buf": len(phi_buf),
           # 胜率势能（决策记录 189）：系数、在线训练步数与损失（指数平均）、样本缓冲，这一批结束的整局里势能塑形的合计
           "wp_coef": round(wp_coef(), 4), "wp_steps": wp_steps, "wp_rounds": wp_rounds, "wp_loss": None if wp_loss is None else round(wp_loss, 4), "wp_buf": len(wp_buf),
           "run_wp_shaped": mean(runs, "wp_shaped"), "run_pg_shaped": mean(runs, "pg_shaped"), "run_bv_shaped": mean(runs, "bv_shaped"),
           "phi_new": [int(sum(1 for t in ended if t.get("phi_label") and t["phi_label"]["act"] == a)) for a in range(3)],
           "boss_probe_n": [int(sum(1 for t in boss if t["act"] == a and t.get("probe"))) for a in range(3)],
           # 真实快照（不含中途快照）的 Boss 练习按牌组张数分档的 [胜场, 场数]：[幕][档]，分档见 actor.DECK_BINS
           "boss_deck": boss_deck,
           # 求解器判定能赢的 Boss 练习：[胜场, 场数]，第一、二幕；标注进度：[幕][能赢, 已标注]（累计）、待标注的快照数
           **({"boss_cert": [[int(sum(t["win"] for t in boss if t["act"] == a and t.get("cert"))),
                              int(sum(1 for t in boss if t["act"] == a and t.get("cert")))] for a in range(3)]} if cfg.solver_share > 0 else {}),
           # 第三幕第二个 Boss 的真实快照练习（残血打第二个）：[胜场, 场数]
           "boss_second": [int(sum(t["win"] for t in boss if t.get("second"))), int(sum(1 for t in boss if t.get("second")))],
           **(label_stats.update() if cfg.solver_share > 0 else {}),
           **phi_stats, **distill_stats, **ppg_stats,
           # 双机协同：这一版用到的步数里来自远程采集机的，以及桥的流量（上一版以来）
           "cur": {k: [int(a), int(b), int(c), int(d), round(e, 2)] for k, (a, b, c, d, e) in sorted(cur.items())}, "macro_eff": macro_eff, "macro_diag": mdiag, "health": health,
           **({"fight_end": fight_end} if fight_end else {}),
           # 运气校正（铁甲战士决策记录第 20 条）：校正的步数、运气的平均与均方根、这些步上 δ 校正前后的均方根（applied 为是否用进优势）
           **({"luck": {"n": luck[0], "mean": round(luck[1] / luck[0], 5), "rms": round((luck[2] / luck[0]) ** 0.5, 5),
                       "d_rms": round((luck[3] / luck[0]) ** 0.5, 5), "d_rms_cv": round((luck[4] / luck[0]) ** 0.5, 5),
                       "applied": bool(cfg.luck_cv_apply)}} if luck[0] else {}),     # 战斗收尾落差（按幕：[场数, 去均值前的平均]），愚者决策记录第 8 条
           "remote_used": B.remote_used if B.remote_used is not None else int(sum(int(t["fresh"].sum()) for t in trajs if t.get("remote"))), **(bridge.stats() if bridge is not None else {}),
           "stuck": int(sum(t["stuck"] for t in ended)), "progress": round(progress, 3),
           "lag": round(float(np.mean([version - 1 - t["vers"][-1] for t in ended])), 2),
           "t_collect": round(t_collect, 2), "t_learn": round(t_learn, 2), "t_prep": round(t_prep, 2), "t_ppo": round(t_ppo, 2), "t_mb_wait": round(timing.get("wait", 0.0), 2),
           **({"prep_profile": {k: {a: round(b, 4) for a, b in v.items()} if isinstance(v, dict) else round(v, 4) for k, v in prep_pipe.profile.items()},
               "t_side_sync": round(sync_seconds, 4), "t_publish": round(publish_seconds, 4)} if isinstance(prep_pipe, PrepProcessPipeline) else {}),
           **({"t_prep_wait": round(t_prep_wait, 2)} if t_prep_wait is not None else {}), "epochs": epochs_done, **{k: round(v, 4) for k, v in stats.items()}}
    return rec, flush_cards
