"""파라미터 소유권의 단일 원천(설계서 4.5절). 표 → 계획 → 계획에서 옵티마이저 생성 → 시작 단언 → 첫 버전 증분 감사.

두 가지를 분리해서 표로 둔다.

- **그룹 배열**(layout, `LAYOUT` + `SWITCH_GROUPS`/`SWITCH_SELECT` + `PUB_HL` + `DC_GROUP`): 주 옵티마이저(`opt`, `opt_sf`) 파라미터 그룹의
  이름·순서·그룹 안 파라미터 순서. 체크포인트 형식 그 자체다(불변식 I-2). Adam 상태는 위치 번호로 저장되므로 한 칸도 바꾸지 않는다.
- **소유**(stepper, `STEPPER_RULES`): 그 파라미터의 스텝을 누가 밟는가. 규칙에 걸리지 않으면 Muon 자격이 있을 때 MUON, 아니면 MAIN.
  새 헤드를 어디에도 등록하지 않고 넣으면 "이중 소유"가 아니라 "주 옵티마이저 단독 소유"가 된다.

다섯 겹의 보장. ① 규칙표(이 모듈의 표 한 곳) ② 계획(`plan_ownership`: `requires_grad` 파라미터마다 소유자 하나)
③ 생성(`build_*`: 옵티마이저의 파라미터 목록·`no_step_params`·SF-Adam 제외 집합을 전부 계획에서 뽑는다)
④ 시작 단언(`verify_ownership`: 만들어진 객체를 다시 읽어 겹침 0·누락 0·계획과 실물의 일치)
⑤ 첫 버전 증분 감사(`snapshot_steps` → `audit_first_version`: 주 옵티마이저가 MAIN 밖의 파라미터를 실제로 밟았는지).

Wave 1 동작 보존. 계획은 현행 `train.main()`의 M3(그룹 구성)과 SF-Adam 제외 집합·Muon 대상·`fh_opt`·`opt_surv`·
`opt.no_step_params`를 파라미터 객체 단위로 그대로 재현한다(게이트 `F3`, `tests/test_optim_ownership.py`). 알려진 이중 소유
`phi_mlp`(B-2)는 `LEGACY_DUAL`로 현행대로 두고 경고로만 통과시킨다.

`SWITCH_GROUPS`, `switch_groups_of`, `align_opt_groups`는 `train.py`에서 본문 그대로 옮긴 것이다(설계서 4.2절, 부록 A).
`train.py`는 옮긴 이름을 다시 내보내고, `main()`의 M3와 한 줄짜리 자리들은 이 모듈 호출이다(Wave 1Z).

`train.main()`의 연결 지점(설계서 5.2절, 줄 번호는 기준 커밋 `70b2df6`의 `train.py`):

```text
2041–2118  M3 그룹 구성      plan = plan_ownership(net, cfg, rank); groups = plan.param_groups(net); own_clip = plan.clip_groups(net)
                             ca_params = plan.group(net, "ca"); opt, opt_phi = build_adam(net, cfg, plan, device)
2224–2226  SF-Adam           opt, sf_msg = build_sf_adam(net, opt, cfg, plan, sf_state)
2236       Muon              muon = build_muon(net, cfg, plan)   (상태 적재·opt.muon 부착은 main() 그대로)
2319       fh_opt            fh_opt = build_fh_opt(net, cfg, plan, device); fh_params = plan.params(net, FH)
2392       opt_surv(rank 0)  opt_surv = build_opt_surv(net, plan)   (rank ≠ 0 에서는 만들지 않고 단언에 None 을 넘긴다)
2424       no_step           opt.no_step_params = plan.no_step(net)
2424 뒤    시작 단언         verify_ownership(plan, net, opt, muon=muon, fh_opt=fh_opt, opt_surv=…, opt_phi=opt_phi, own_clip=own_clip)
                             own_steps0 = snapshot_steps(opt)   (rank 0)
첫 버전 끝 증분 감사         audit_first_version(plan, net, opt, own_steps0)   (rank 0, 한 번)
```

Wave 2A(설계서 4.2절 골격): main() 의 준비 구간을 함수로 뺐다. 순서는 위 표와 같다.

```text
M3  plan_ownership → build_adam(1단계) → value_side_params        (main)
M4  ckpt_io.load_resume(net, opt, groups, …)                       재개 수술: 1단계 Adam 에 상태 적재·모양 보정·학습률 재설정
M5  ddp.check_layout → broadcast(net) → broadcast(teacher)        (main, DDP)
    finish_optimizers(net, opt, cfg, plan, groups, ca_params, blob, cn_remap) → (opt, muon, ca_group, sf_restart_tag)
                                                                   SF-Adam 전환 → ca_lr_mult → Muon 적재·opt.muon 부착 → sf_restart
M6  train.build_side_models(wp_opt, co_opt) → restore_fh_opt → (첫 발행) → train.start_runtime(안에서 build_opt_surv, rank 0)
    → opt.no_step_params → verify_ownership → snapshot_steps        (main)
```
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Callable

import torch

from . import muon as _muon
from .model_state import zero_new_vocab_state
from .muon import Muon
from .schedulefree import AdamScheduleFree
from .vocab_compat import pad_optimizer_rows



# 排在最后的几组可开关的参数：（组名, ModelConfig 的开关），顺序即参数组的顺序（train 里 groups 的末尾几组）
SWITCH_GROUPS = (("fut", "future_content"), ("hl", "value_hl"), ("aux", "combat_aux"), ("att", "macro_attend"), ("orc", "oracle"),
                 ("v26", "obs_v26"), ("v27", "obs_v27"), ("rcy", "recycle"), ("v29", "obs_v29"), ("ca", "cand_attn"),
                 ("uc", "unified_cand"), ("xm", "xmem_attn"), ("ts", "typed_stem"), ("surv", "survival_head"))


V5_GROUPS = (("aux_v5", "combat_aux_v5", "value_aux_v5."), ("cand_room", "cand_room_head", "cand_room."),
             ("hp_dist", "combat_hp_dist", "hp_dist_head."))
TAIL_GROUPS = V5_GROUPS + (("cx", "char_adapter", "cx."),)


def switch_groups_of(model_cfg: dict) -> list[str]:
    """模型配置（字典）里打开了的可开关参数组名，按组的顺序。"""
    groups = [n for n, k in SWITCH_GROUPS if model_cfg.get(k)]
    if all(model_cfg.get(k) for k in ("public_value_head", "value_hl", "public_value_hl")):
        groups.append("pub_hl")
    if model_cfg.get("domain_calc"):    # Proposal 3 도메인 계산기: pub_hl 뒤 맨 끝(DC_GROUP). SWITCH_GROUPS 에 넣으면 pub_hl 앞이 되어 재개 정렬이 막힌다
        groups.append("dc")
    if model_cfg.get("tactical_calc"):  # Rust 전술 계산기: dc 뒤 맨 끝(TC_GROUP). 이후에 추가하는 그룹도 항상 이 뒤여야 한다(재개 정렬 align_opt_groups)
        groups.append("tc")
    groups.extend(name for name, flag, _ in TAIL_GROUPS if model_cfg.get(flag))
    return groups


def align_opt_groups(sd: dict, old_x: list[str], new_x: list[str], sizes: list[int], fresh: dict | None = None, tag: str = "") -> dict:
    """优化器状态字典（Adam 或免调度 Adam）按现在的参数组对齐：检查点与现在可开关组（SWITCH_GROUPS）的开关不同时，按名字把检查点的组
    对到现在的组上，关掉的组连同状态去掉，参数编号按新顺序重排；新开的组从零开始（没有状态，组的超参数抄第 0 组，再用 fresh 覆盖，
    免调度时是这一组自己的步数与平均权重）。sizes 为现在各组的参数个数。原有参数的状态（矩、步数、z）一律原样保留。"""
    nb = len(sd["param_groups"]) - len(old_x)
    if old_x != new_x and nb == len(sizes) - len(new_x):
        names = [f"b{i}" for i in range(nb)] + old_x
        byname = dict(zip(names, sd["param_groups"]))
        pgs, state, nid = [], {}, 0
        kept = [x for x in new_x if x in byname]
        # V5 보조 헤드 그룹은 마지막 cx 앞에 끼어든다(cx가 있는 검사점에서 새 V5 헤드를 켤 때). 그 자리에 빈 상태의 그룹을 만든다
        mid = {x for i, x in enumerate(new_x) if x not in byname and any(y in byname for y in new_x[i + 1:])}
        if not mid <= {n for n, _, _ in V5_GROUPS}:
            mid = set()
        for n, size in zip([f"b{i}" for i in range(nb)] + new_x, sizes):
            if n in mid:
                pgs.append({**byname["b0"], "params": list(range(nid, nid + size)), **(fresh or {})}); nid += size
                continue
            if n not in byname:
                continue
            g = dict(byname[n]); ids = []
            for pid in g["params"]:
                if pid in sd["state"]:
                    state[nid] = sd["state"][pid]
                ids.append(nid); nid += 1
            g["params"] = ids; pgs.append(g)
        sd = {"state": state, "param_groups": pgs}
        print(f"{tag or '优化器'}：可开关参数组 {old_x} → {new_x}，状态按名字对齐（去掉 {[x for x in old_x if x not in new_x]}）", flush=True)
        # 新开的组若排在保留的组之前，要等补组后按新顺序排：只有 new_x 里新开的都排在保留的之后时才能直接补在末尾
        if [x for x in new_x if x not in mid][:len(kept)] != kept:
            raise SystemExit(f"可开关参数组的新顺序 {new_x} 不能在保留的 {kept} 之后直接补齐，需要手工迁移优化器状态")
    else:
        sd = {"state": dict(sd["state"]), "param_groups": [dict(g) for g in sd["param_groups"]]}
    while len(sd["param_groups"]) < len(sizes):
        g = dict(sd["param_groups"][0]); n0 = sum(len(x["params"]) for x in sd["param_groups"])
        g["params"] = list(range(n0, n0 + sizes[len(sd["param_groups"])]))
        g.update(fresh or {})
        sd["param_groups"].append(g)
    return sd


# =============================================================================================== 표(단일 원천)

MAIN, MUON, FH, SURV, PHI, NONE = "main", "muon", "fh_opt", "opt_surv", "opt_phi", "none"
OWNERS = (MAIN, MUON, FH, SURV, PHI)        # 실제 옵티마이저가 있는 소유자(NONE 은 아무도 밟지 않는다)


class OwnershipError(RuntimeError):
    """소유 계획 또는 시작 단언 위반. 학습을 시작하지 않는다."""


@dataclass(frozen=True)
class StepperRule:
    prefix: str                                  # 파라미터 이름 접두사(위에서부터 첫 일치)
    owner: str                                   # 소유자
    on: Callable[[object], bool]                 # 규칙이 켜지는 조건(cfg). 파라미터가 망에 생기는 조건과 같다
    steps: Callable[[object, int], bool]         # 그 소유자 옵티마이저가 이 프로세스(cfg, rank)에 만들어지는가. 아니면 소유자는 NONE
    in_layout: bool                              # 주 그룹에 배열하는가(False 면 주 옵티마이저 그룹 어디에도 넣지 않는다)


# ① 소유 규칙: 위에서부터 첫 일치. 여기 없는 파라미터는 Muon 자격이 있으면 MUON, 아니면 MAIN.
STEPPER_RULES = (
    # 후보 미래 판독 헤드(model.future_head): 전용 Adam(fh_opt). 주 그룹·SF-Adam·Muon 밖, 따로 클립(own_clip 의 마지막 그룹). 모든 랭크
    StepperRule("fh_", FH, lambda cfg: cfg.model.future_head, lambda cfg, rank: True, False),
    # 생존 헤드(model.survival_head): 형식 호환을 위해 주 그룹 surv 에 두되 주 스텝에서는 뺀다(opt.no_step_params, 부록 D.1).
    # 밟는 것은 rank 0 의 opt_surv(survival_coef > 0 일 때). survival_coef = 0 이거나 rank ≠ 0 이면 소유자는 NONE(아무도 밟지 않는다)
    StepperRule("surv_head.", SURV, lambda cfg: cfg.model.survival_head, lambda cfg, rank: rank == 0 and cfg.survival_coef > 0, True),
    # 비전투 전용 생존 헤드(model.survival_split_ooc): 주 그룹 배열을 건드리지 않도록 in_layout=False, rank 0 의 opt_surv 전용 소유.
    StepperRule("surv_head_m.", SURV, lambda cfg: cfg.model.survival_head and cfg.model.survival_split_ooc,
                lambda cfg, rank: rank == 0 and cfg.survival_coef > 0, False),
)
# B-2 수정 뒤에는 StepperRule("phi_mlp.", PHI, lambda cfg: cfg.phi_detach and cfg.phi_coef > 0, ..., True) 가 여기에 들어오고
# LEGACY_DUAL 의 phi_mlp 줄을 지운다(설계서 4.5절, 5.4절 W3-E).

# Muon 이 모양 조건을 만족해도 Adam 에 남기는 Linear 모듈 경로(muon.select 의 제외 조건). STEPPER_RULES 의 접두사도 제외된다(muon_deny).
MUON_DENY_PREFIX = ("ca_", "value_pub.", "value_pub_hl.", "dc.", "tc.", "value_aux_v5.", "cand_room.", "hp_dist_head.", "cx.")       # dc.·tc.: 계산기의 0 초기화 사영(Adam 꼬리 그룹 "dc", "tc"; 폭 24·16 은 Muon 하한 64 미만이라 지금은 안 걸리지만 폭을 늘리는 날 조용한 소유권 이동을 막는다)
MUON_DENY_SUFFIX = ("_v29",)

# 알려진 이중 소유(B-2): (접두사, 추가 소유자, 그 옵티마이저가 만들어지는 조건(cfg, rank)). 계획의 소유자는 MAIN·MUON 그대로이고
# 이 옵티마이저가 같은 파라미터를 하나 더 밟는다. 시작 단언은 이 겹침만 경고로 통과시킨다. 수정 커밋에서 규칙으로 옮기고 이 줄을 지운다.
LEGACY_DUAL = (
    ("phi_mlp.", PHI, lambda cfg, rank: cfg.phi_detach and rank == 0),       # opt_phi(cfg.phi_detach, 결정 기록 179)
)


# 전용 소유자 요구(STEPPER_RULES 와 독립된 교차 확인): (접두사, 소유자, 조건(cfg, rank)). 조건이 참이면 그 접두사의 requires_grad
# 파라미터는 반드시 이 소유자(전용 옵티마이저)가 밟아야 한다. 규칙이 지워지거나 바뀌어 MAIN·MUON 으로 빠지면(부록 D.1 재현)
# plan_ownership 이, 전용 옵티마이저가 없거나 그 파라미터를 갖지 않으면 verify_ownership 이 OwnershipError 를 낸다.
DEDICATED = (
    ("surv_head.", SURV, lambda cfg, rank: bool(cfg.model.survival_head and cfg.survival_coef > 0 and rank == 0)),
    ("surv_head_m.", SURV, lambda cfg, rank: bool(cfg.model.survival_head and cfg.model.survival_split_ooc and cfg.survival_coef > 0 and rank == 0)),
)


def muon_deny() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Muon 제외 규칙(Linear 모듈 경로의 접두사, 접미사): 주 옵티마이저 밖 소유 규칙의 접두사 + MUON_DENY_PREFIX, MUON_DENY_SUFFIX.
    muon.select 가 deny 인자를 받지 않으면 이 함수를 읽는다(원천 하나, Wave 1Z)."""
    return tuple(r.prefix for r in STEPPER_RULES) + MUON_DENY_PREFIX, MUON_DENY_SUFFIX


# ② 그룹 배열 표. 선택자: ("mods", 속성들, None 허용) = 그 모듈들의 parameters() 를 순서대로 · ("params", 속성들) = 그 파라미터 속성 ·
# ("prefix", 접두사) = named_parameters() 에서 이름 접두사. 속성이 없으면 AttributeError(현행과 같다). None 허용이 아닌 모듈이 None 이어도 오류.
def _mods(*attrs: str, none_ok: bool = False) -> tuple:
    return ("mods", attrs, none_ok)


def _params(*attrs: str) -> tuple:
    return ("params", attrs)


def _prefix(p: str) -> tuple:
    return ("prefix", p)


MAIN_GROUP = "main"         # 나머지 전부: 다른 그룹에 들지 않고 주 그룹 밖 소유 규칙(in_layout=False)에도 걸리지 않는 파라미터, net.parameters() 순서
# (그룹 이름, 선택자, 켜는 ModelConfig 스위치 또는 None, 비어 있어도 두는가). 순서 = 주 옵티마이저 그룹 순서(뒤에 SWITCH_GROUPS, PUB_HL 이 붙는다).
# 공유 ID 표(model.shared_id_emb)일 때 어휘 표들은 None: 해당 그룹은 빈 목록(빈 파라미터 그룹은 Adam 이 허용)이고 sid_* 는 주 그룹에 든다.
LAYOUT = (
    (MAIN_GROUP, None, None, True),
    ("phi", (_mods("phi_mlp"),), None, True),
    ("macro", (_mods("cand_mlp_m", "value_mlp_m"),), None, True),
    ("boss", (_mods("boss_emb", none_ok=True),), None, True),
    ("move", (_mods("move_in", "move_out"),), None, True),
    ("v9", (_mods("feat_x", "cand_feat_x", "content_proj"),), None, True),             # 관측 형식 9와 내용 선험
    ("v10", (_mods("feat_c"),), None, True),                                            # 관측 형식 10: 생물 기록의 턴 종료 예행
    ("pool_n", (_params("pool_n"),), None, True),                                       # 요약 슬롯 장수
    ("v11", (_mods("priv_enc", "priv_roll", "feat_v11"),), None, True),
    ("v13", (_mods("feat_v13", "bind_pw_in", "bind_pw_out", "bind_pool_in", "bind_pool_out"),), None, True),
    ("boss2", (_mods("boss2_emb", none_ok=True),), None, True),
    ("v14", (_mods("feat_v14", "hist_lin", "hist_n_emb", "hist_e_emb", none_ok=True),), None, True),
    ("v15", (_mods("feat_v15", "stage_lin", "cand_feat_v15", "enc_next", "enc_bag", "enc_seen", none_ok=True),), None, True),
    ("v16", (_mods("draw_lin", "feat_v16", "cand_feat_v16"), _params("gain_gate")), "obs_v16", False),
    ("v17", (_mods("shop_lin", "pw_order"), _params("ret_gate")), "obs_v17", False),
    ("v18", (_mods("v18_lin", "map_v18"), _params("bridge_gate")), "obs_v18", False),
    ("v19", (_mods("cand_v19", "v19_lin", "feat_v19"), _params("shop_gate")), "obs_v19", False),
)
# SWITCH_GROUPS(이름, 스위치, 순서)의 각 그룹이 고르는 파라미터. 켜졌고 비어 있지 않을 때만 둔다.
SWITCH_SELECT = {
    "fut": (_mods("fut_emb", "fut_slot", "fut_in", "fut_out"),),                         # 런 전체 사전 생성 내용(결정 기록 259)
    "hl": (_mods("value_hl", "value_hl_m"),),                                           # 분류 가치 헤드(결정 기록 261)
    "aux": (_mods("value_aux"),),                                                       # 전투 보조 헤드
    "att": (_mods("kind_x"),),                                                          # 비전투 프레임 확장 주의(결정 기록 262)
    "orc": (_mods("orc_emb", "orc_slot", "orc_sub", "orc_in", "orc_out"),),             # 예지 기록(결정 기록 280)
    "v26": (_mods("cand_v26"),),
    "v27": (_mods("feat_v27"),),
    "rcy": (_mods("rcy_a", "rcy_b", "rcy_c", "rcy_p"),),
    "v29": (_mods("feat_v29", "cand_v29"),),
    "ca": (_prefix("ca_"),),                                                            # 후보 간 주의(Muon 제외: MUON_DENY_PREFIX)
    "uc": (_prefix("uc_"),),                                                            # 아키텍처 1(uc_in 가중치는 Muon)
    "xm": (_prefix("xm_"),),
    "ts": (_prefix("ts_"),),
    "surv": (_prefix("surv_head."),),                                                   # 생존 헤드(소유자는 STEPPER_RULES; surv_head_m은 주 그룹 밖)
}
# 공개 가치 HL 헤드: 망에 value_pub_hl 이 있을 때 맨 끝 그룹. switch_groups_of 의 pub_hl 조건과 같은지는 시작 단언이 본다.
PUB_HL = ("pub_hl", (_mods("value_pub_hl"),))
# Proposal 3 도메인 계산기(model.domain_calc): pub_hl 뒤 맨 끝 그룹. 꺼진 검사점(v5200_full.pt·v7000_full.pt 등)에서 켜고 재개하면
# align_opt_groups 가 기존 그룹·상태를 그대로 두고 이 그룹만 새로 붙인다(SWITCH_GROUPS 안에 두면 pub_hl 보다 앞이라 SystemExit).
DC_GROUP = ("dc", (_prefix("dc."),))
# Rust 전술 계산기(model.tactical_calc): dc 뒤 맨 끝 그룹. dc 앞이나 SWITCH_GROUPS 안, 또는 dc 그룹 안에 파라미터를 끼우면 v8000_dc_full.pt 재개가 막힌다(설계서 3.5절)
TC_GROUP = ("tc", (_prefix("tc."),))
# 따로 클립하는 그룹(own_clip, guarded_step 의 own) 순서: (원천 종류, 이름, 켜는 조건, 비어 있어도 두는가). 하나라도 켜지면 목록, 아니면 None.
OWN_CLIP = (
    ("group", "hl", lambda cfg: cfg.head_own_clip, False),
    ("group", "aux", lambda cfg: cfg.head_own_clip, False),
    ("mods", "value_pub", lambda cfg: cfg.model.public_value_head, True),
    ("group", "pub_hl", lambda cfg: True, False),
    ("owner", FH, lambda cfg: True, False),
    # 분리된 헤드의 큰 기울기가 전역 클리핑으로 정책 업데이트를 줄이지 않게 한다.
    ("group", "aux_v5", lambda cfg: cfg.model.combat_aux_v5, False),
    ("group", "cand_room", lambda cfg: cfg.model.cand_room_head, False),
    ("group", "hp_dist", lambda cfg: cfg.model.combat_hp_dist, False),
)

if tuple(SWITCH_SELECT) != tuple(n for n, _ in SWITCH_GROUPS):     # 표끼리의 일치는 임포트 때 확정
    raise ImportError(f"SWITCH_SELECT {tuple(SWITCH_SELECT)} 와 SWITCH_GROUPS {tuple(n for n, _ in SWITCH_GROUPS)} 의 이름·순서가 다르다")


def _select(net, spec) -> list:
    out = []
    for item in spec:
        kind = item[0]
        if kind == "mods":
            for a in item[1]:
                m = getattr(net, a)
                if m is None and item[2]:
                    continue
                out += list(m.parameters())
        elif kind == "params":
            out += [getattr(net, a) for a in item[1]]
        elif kind == "prefix":
            out += [p for n, p in net.named_parameters() if n.startswith(item[1])]
        else:
            raise ValueError(f"알 수 없는 선택자 {item!r}")
    return out


# =============================================================================================== 계획

@dataclass(frozen=True)
class OwnershipPlan:
    layout: tuple            # ((그룹 이름, (파라미터 이름, …)), …) — opt / opt_sf 의 그룹 순서
    stepper: dict            # 파라미터 이름 → MAIN | MUON | FH | SURV | NONE  (requires_grad 인 것 전부)
    muon_items: tuple        # ((이름, 조각 수), …) — muon.select 와 같은 순서. Muon 을 안 쓰면 ()
    own_clip: tuple | None   # ((파라미터 이름, …), …) — 따로 클립하는 그룹. 하나도 없고 head_own_clip 도 꺼졌으면 None
    dual: tuple              # ((추가 소유자, (이름, …)), …) — LEGACY_DUAL 에서 이 설정·랭크로 켜진 것
    order: tuple             # named_parameters() 순서의 이름
    use_muon: bool           # cfg.optimizer == "muon"
    rank: int
    outside: tuple           # 주 그룹 어디에도 넣지 않는 파라미터(in_layout=False 규칙, 현재 FH), named_parameters() 순서
    switch_layout: tuple     # 배열에 실제로 든 스위치 그룹(SWITCH_GROUPS + pub_hl) 이름
    switch_config: tuple     # switch_groups_of(cfg.model.__dict__) — align_opt_groups 가 쓰는 이름. switch_layout 과 같아야 한다
    dedicated: tuple = ()    # ((소유자, (이름, …)), …) — DEDICATED 에서 이 설정·랭크로 켜진 것(전용 옵티마이저가 반드시 밟을 것)

    def names(self, who: str) -> tuple:
        """소유자별 파라미터 이름. MUON 은 muon_items 순서, 나머지는 named_parameters() 순서. PHI 등 추가 소유자는 dual 에서."""
        if who == MUON:
            return tuple(n for n, _ in self.muon_items)
        extra = tuple(n for w, ns in self.dual for n in ns if w == who)
        return tuple(n for n in self.order if self.stepper.get(n) == who) + extra

    def params(self, net, who: str) -> list:
        named = dict(net.named_parameters())
        return [named[n] for n in self.names(who)]

    def group(self, net, name: str) -> list:
        """주 그룹 하나의 파라미터(없는 그룹이면 빈 목록)."""
        named = dict(net.named_parameters())
        return next(([named[n] for n in ns] for g, ns in self.layout if g == name), [])

    def param_groups(self, net) -> list[list]:
        """주 옵티마이저 그룹(배열 순서). torch.optim.Adam([{"params": g} for g in …]) 의 입력이자 align_opt_groups 의 크기."""
        named = dict(net.named_parameters())
        return [[named[n] for n in ns] for _, ns in self.layout]

    def group_names(self) -> tuple:
        return tuple(g for g, _ in self.layout)

    def no_step_names(self) -> tuple:
        """주 그룹에 있으나 주 옵티마이저가 밟으면 안 되는 것 = 배열에는 있고 소유자가 MAIN·MUON 이 아닌 것(배열 순서)."""
        return tuple(n for _, ns in self.layout for n in ns if self.stepper.get(n, MAIN) not in (MAIN, MUON))

    def no_step(self, net) -> list:
        named = dict(net.named_parameters())
        return [named[n] for n in self.no_step_names()]

    def muon_select(self, net) -> list:
        """Muon(…) 의 입력 [(이름, 파라미터, 조각 수)] — muon.select(net) 와 같은 항목·순서."""
        named = dict(net.named_parameters())
        return [(n, named[n], k) for n, k in self.muon_items]

    def muon_exclude(self, net) -> set | None:
        """AdamScheduleFree.from_adam 의 exclude: Muon 이 밟는 파라미터의 id. Muon 을 안 쓰면 None(현행과 같다)."""
        return {id(p) for _, p, _ in self.muon_select(net)} if self.use_muon else None

    def clip_groups(self, net) -> list | None:
        if self.own_clip is None:
            return None
        named = dict(net.named_parameters())
        return [[named[n] for n in g] for g in self.own_clip]

    def summary(self) -> str:
        cnt = {w: len(self.names(w)) for w in (MAIN, MUON, FH, SURV, NONE)}
        dual = ", ".join(f"{w} {len(ns)}" for w, ns in self.dual)
        return (f"소유 계획: 텐서 {len(self.stepper)} · 주 그룹 {len(self.layout)} · " + " · ".join(f"{w} {c}" for w, c in cnt.items() if c)
                + (f" · 알려진 이중 소유(LEGACY_DUAL) {dual}" if dual else ""))


def plan_ownership(net, cfg, rank: int = 0) -> OwnershipPlan:
    """규칙표와 배열 표에서 계획을 만든다. 표끼리 어긋나면(같은 파라미터가 두 그룹, 주 그룹 밖 규칙의 파라미터가 그룹에 듦,
    Muon 이 다른 소유자의 파라미터나 제외 대상을 고름) OwnershipError."""
    named = list(net.named_parameters())
    name_of = {id(p): n for n, p in named}
    mc = cfg.model
    errors = []
    # ① 소유 규칙(켜진 것만, 위에서부터 첫 일치)
    rules = [r for r in STEPPER_RULES if r.on(cfg)]
    claimed = {}
    for n, _ in named:
        r = next((r for r in rules if n.startswith(r.prefix)), None)
        if r is not None:
            claimed[n] = r
    outside = {n for n, r in claimed.items() if not r.in_layout}
    # ② 그룹 배열
    groups: list[tuple[str, list[str]]] = []

    def take(name, spec, keep_empty):
        ns = [name_of[id(p)] for p in _select(net, spec)]
        if ns or keep_empty:
            groups.append((name, ns))

    for name, spec, flag, keep_empty in LAYOUT:
        if name == MAIN_GROUP:
            groups.append((MAIN_GROUP, None))        # 자리만 잡고 나머지를 모은 뒤 채운다
        elif flag is None or getattr(mc, flag):
            take(name, spec, keep_empty)
    n_fixed = len(groups)
    for name, flag in SWITCH_GROUPS:
        if getattr(mc, flag):
            take(name, SWITCH_SELECT[name], False)
    if hasattr(net, "value_pub_hl"):
        take(PUB_HL[0], PUB_HL[1], False)
    if getattr(mc, "domain_calc", False):
        take(DC_GROUP[0], DC_GROUP[1], False)
    if getattr(mc, "tactical_calc", 0):
        take(TC_GROUP[0], TC_GROUP[1], False)
    for name, flag, prefix in TAIL_GROUPS:
        if getattr(mc, flag, False):
            take(name, (_prefix(prefix),), False)
    switch_layout = tuple(g for g, _ in groups[n_fixed:])
    grouped: dict[str, str] = {}
    for g, ns in groups:
        for n in ns or ():
            if n in grouped:
                errors.append(f"{n} 이(가) 주 그룹 {grouped[n]} 과 {g} 에 함께 든다")
            grouped[n] = g
            if n in outside:
                errors.append(f"{n} 은(는) 주 그룹 밖 소유자 {claimed[n].owner} 의 규칙에 걸리는데 주 그룹 {g} 에 든다")
    rest = [n for n, _ in named if n not in grouped and n not in outside]
    groups = [(g, tuple(rest) if ns is None else tuple(ns)) for g, ns in groups]
    in_layout = set(grouped) | set(rest)
    # ③ Muon 대상(muon.select 의 모양 조건과 제외 조건) — 다른 소유자의 파라미터나 제외 대상을 고르면 규칙 충돌
    use_muon = cfg.optimizer == "muon"
    muon_items = tuple((n, k) for n, _, k in _muon.select(net)) if use_muon else ()
    deny_prefix, deny_suffix = MUON_DENY_PREFIX, MUON_DENY_SUFFIX
    for n, _ in muon_items:
        mod = n.rsplit(".", 1)[0]
        if n in claimed:
            errors.append(f"규칙 충돌: {n} 은(는) {claimed[n].owner} 소유(STEPPER_RULES {claimed[n].prefix!r})인데 Muon 이 골랐다")
        elif mod.startswith(deny_prefix) or mod.endswith(deny_suffix):
            errors.append(f"규칙 충돌: {n} 은(는) Muon 제외 대상(MUON_DENY_*)인데 Muon 이 골랐다")
        elif n not in in_layout:
            errors.append(f"Muon 대상 {n} 이(가) 주 그룹 어디에도 없다")
    muon_names = {n for n, _ in muon_items}
    # ④ 소유자: 규칙 → Muon → MAIN
    stepper = {}
    for n, p in named:
        if not p.requires_grad:
            continue
        r = claimed.get(n)
        stepper[n] = (r.owner if r.steps(cfg, rank) else NONE) if r is not None else MUON if n in muon_names else MAIN
    # ④' 전용 소유자 요구(규칙표와 독립): 켜진 조건의 파라미터가 그 소유자에게 배정되었는가
    dedicated = []
    for prefix, who, on in DEDICATED:
        if on(cfg, rank):
            ns = tuple(n for n, p in named if n.startswith(prefix) and p.requires_grad)
            bad = [n for n in ns if stepper.get(n) != who]
            if bad:
                errors.append(f"전용 소유자 누락: {bad[:8]} 은(는) {who} 가 밟아야 하는데 계획의 소유자는 "
                              f"{sorted({stepper.get(n) for n in bad})}(STEPPER_RULES 의 {prefix!r} 규칙이 없거나 바뀌었다, 부록 D.1)")
            dedicated.append((who, ns))
    # ⑤ 알려진 이중 소유
    dual = []
    for prefix, who, on in LEGACY_DUAL:
        if on(cfg, rank):
            ns = tuple(n for n, p in named if n.startswith(prefix) and p.requires_grad)
            bad = [n for n in ns if stepper.get(n) not in (MAIN, MUON)]
            if bad:
                errors.append(f"LEGACY_DUAL {prefix!r} 의 {bad} 는 MAIN·MUON 소유가 아니다(규칙과 겹친다)")
            dual.append((who, ns))
    # ⑥ 따로 클립하는 그룹
    gmap = dict(groups)
    clip, any_on = [], bool(cfg.head_own_clip)
    for kind, name, on, keep_empty in OWN_CLIP:
        if not on(cfg):
            continue
        if kind == "group":
            ns = gmap.get(name, ())
        elif kind == "mods":
            ns = tuple(name_of[id(p)] for p in _select(net, (_mods(name),)))
        else:
            ns = tuple(n for n, _ in named if stepper.get(n) == name)
        if ns or keep_empty:
            clip.append(tuple(ns))
            any_on = True
    if errors:
        raise OwnershipError("소유 계획 위반:\n  " + "\n  ".join(errors))
    return OwnershipPlan(layout=tuple(groups), stepper=stepper, muon_items=muon_items, own_clip=tuple(clip) if any_on else None,
                         dual=tuple(dual), order=tuple(n for n, _ in named), use_muon=use_muon, rank=rank,
                         outside=tuple(n for n, _ in named if n in outside),
                         switch_layout=switch_layout, switch_config=tuple(switch_groups_of(mc.__dict__)), dedicated=tuple(dedicated))


# =============================================================================================== 생성(계획에서만)
# net 의 파라미터에 옵티마이저를 만드는 호출은 이 모듈 밖에서 금지한다(설계서 4.5절 구조적 차단, 정적 검사는 tests/test_optim_ownership.py).
# 각 함수의 인자·하이퍼파라미터는 train.main() 의 현행 식 그대로다. 파라미터 목록만 계획에서 온다.

def build_adam(net, cfg, plan: OwnershipPlan, device) -> tuple:
    """1단계(재개 적재 전): 주 Adam 과 opt_phi. 현행 main() M3 끝의 두 줄."""
    # 显卡上用融合实现（一次内核更新全部参数，结果与逐个张量的实现等价；2026-10-26 起，原来优化器步骤约占学习进程 6%）
    opt = torch.optim.Adam([{"params": g} for g in plan.param_groups(net)], lr=cfg.lr, eps=1e-5, fused=device.type == "cuda")
    # 打分头独立（cfg.phi_detach，决策记录 179）：只训练打分头自己的参数，用它自己的优化器（状态不存进检查点，重启后从零开始）
    phi = plan.params(net, PHI)
    opt_phi = torch.optim.Adam(phi, lr=cfg.lr, eps=1e-5, fused=device.type == "cuda") if phi else None
    return opt, opt_phi


def build_sf_adam(net, opt, cfg, plan: OwnershipPlan, sf_state: dict | None = None) -> tuple:
    """주 Adam → 免调度 Adam(cfg.sf_adam). exclude(Muon 이 밟는 것)는 계획에서. sf_state 의 그룹 정렬(align_opt_groups)은 호출하는 쪽."""
    return AdamScheduleFree.from_adam(opt, lr=cfg.sf_lr or cfg.lr, betas=(cfg.sf_beta1, cfg.sf_beta2), warmup_steps=cfg.sf_warmup,
                                      r=cfg.sf_r, weight_lr_power=cfg.sf_power, sf_state=sf_state, exclude=plan.muon_exclude(net))


def build_muon(net, cfg, plan: OwnershipPlan):
    """Muon(cfg.optimizer == "muon"), 대상은 계획에서. 상태 적재(load_state_dict / init_from_adam)와 opt.muon 부착은 호출하는 쪽."""
    if not plan.use_muon:
        return None
    return Muon(plan.muon_select(net), cfg.muon_lr or cfg.lr, cfg.muon_momentum, cfg.muon_nesterov, cfg.muon_ns_steps,
                sf=cfg.sf_muon, sf_beta=cfg.sf_beta1, sf_warmup=cfg.sf_warmup, sf_power=cfg.sf_power, sf_r=cfg.sf_r)


def build_fh_opt(net, cfg, plan: OwnershipPlan, device):
    """후보 미래 판독 헤드 전용 Adam(소유자 FH). 계획에 FH 가 없으면 None."""
    fh = plan.params(net, FH)
    return torch.optim.Adam(fh, lr=cfg.fh_lr, fused=device.type == "cuda") if fh else None


def build_opt_surv(net, plan: OwnershipPlan):
    """생존 헤드 전용 AdamW(소유자 SURV, rank 0, survival_coef > 0). 계획에 SURV 가 없으면 None."""
    sv = plan.params(net, SURV)
    return torch.optim.AdamW(sv, lr=3e-4, weight_decay=1e-4) if sv else None


def finish_optimizers(net, opt, cfg, plan: OwnershipPlan, groups: list, ca_params: list, blob: dict | None, cn_remap=None) -> tuple:
    """2단계(재개 적재·DDP 방송 뒤, 설계서 4.2절 M5): SF-Adam 전환 → ca_lr_mult → Muon(상태 적재, opt.muon 부착) → sf_restart.
    opt 는 load_resume 이 상태를 적재한 1단계 주 Adam, groups 는 plan.param_groups(net), blob 은 재개 체크포인트(없으면 None).
    돌려주는 (opt, muon, ca_group, sf_restart_tag) 의 opt 는 최종 주 옵티마이저다(sf_adam 이면 SF-Adam). 전환 전 Adam 은
    돌려주지도 담지도 않는다: 호출하는 쪽이 opt 를 다시 묶으면 남는 참조가 없어야 verify_ownership 의 표 밖 검사가 통과한다.
    본문은 옛 train.main() 그대로다(ckpt.exists() → blob is not None)."""
    # Muon（储君决策记录第 25 条）：隐藏层的二维权重改由 Muon 更新，挂在 opt.muon 上（guarded_step 先走它）；
    # 检查点里有 muon 就接着它的动量，否则（刚从 Adam 切过来）接着 Adam 的一阶矩
    # 免调度 Adam（cfg.sf_adam，2026-11-15）：Adam 那部分参数换成免调度更新（模型参数里存 y，平均点 x 只在导出时算），Muon 不变；
    # 检查点里有 opt_sf 就接着它，否则从当前的 Adam 切过来（z 从当前参数起，二阶矩接着 Adam 的）
    if cfg.sf_adam:
        sf_state = blob.get("opt_sf") if blob is not None else None
        if sf_state:        # 可开关参数组与检查点不同时（如新开 cand_attn）免调度状态同样按名字对齐，新开的组从零开始（自己的 k、平均权重）
            sf_state = align_opt_groups(sf_state, switch_groups_of((blob.get("config") or {}).get("model") or {}), switch_groups_of(cfg.model.__dict__),
                                        [len(g) for g in groups], fresh={"k": 0, "weight_sum": 0.0, "lr_max": -1.0}, tag="免调度 Adam")
        opt, sf_msg = build_sf_adam(net, opt, cfg, plan, sf_state)      # exclude（Muon 管的参数）取自计划
        pad_optimizer_rows(opt, net)        # 어휘 표를 늘려 이어 학습할 때 검사점의 작은 z·모멘트를 맞춘다
        if blob is not None and "new_vocab_rows" in blob:     # 0 으로 만든 새 어휘 행의 z·모멘트(sf_restart 보다 먼저)
            zero_new_vocab_state(opt, net, *blob["new_vocab_rows"])
        print(f"免调度 Adam（Adam 部分，Muon 不变）：学习率 {cfg.sf_lr or cfg.lr}，β {cfg.sf_beta1} / {cfg.sf_beta2}，预热 {cfg.sf_warmup} 步，"
              f"平均权重 lr_max^{cfg.sf_power}·k^{cfg.sf_r}；{sf_msg}", flush=True)
    ca_group = next((pg for pg in opt.param_groups if any(q is ca_params[0] for q in pg["params"])), None) if ca_params else None     # uc 组排在它后面
    if ca_group is not None and cfg.ca_lr_mult != 1.0:
        base_lr = (cfg.sf_lr or cfg.lr) if cfg.sf_adam else cfg.lr
        ca_group["lr"] = base_lr * cfg.ca_lr_mult
        print(f"候选注意力头学习率倍数：ca_lr_mult={cfg.ca_lr_mult}（lr={ca_group['lr']}，主组 lr={base_lr}）", flush=True)
    muon = None
    if cfg.optimizer == "muon":
        muon = build_muon(net, cfg, plan)       # 对象取自计划的 Muon 대상；sf_muon：免调度平均（愚者决策记录第 16 条）
        msd = blob.get("muon") if blob is not None else None
        if msd and cn_remap is not None and "content_proj.weight" in (msd.get("buf") or {}):
            msd = {**msd, "buf": {**msd["buf"], "content_proj.weight": cn_remap(msd["buf"]["content_proj.weight"])}}
            print("Muon 动量：内容先验的列按特征名对齐", flush=True)
        n_ok = muon.load_state_dict(msd) if msd else muon.init_from_adam(opt)
        opt.muon = muon
        n_el = sum(p.numel() for p in muon.params)
        print(f"Muon：{len(muon.params)} 个二维权重、{n_el} 个参数（共 {sum(p.numel() for p in net.parameters())}），学习率 {muon.lr}，"
              f"动量 {muon.momentum}{'（Nesterov）' if muon.nesterov else ''}，迭代 {muon.ns_steps} 次；"
              f"动量{'接着检查点里的' if msd else '接着 Adam 的一阶矩'} {n_ok} 个", flush=True)
    elif blob is not None and blob.get("muon"):
        print("检查点里有 Muon 的动量，但这次用 Adam：Muon 管过的参数接着 Adam 里切换前留下的状态", flush=True)
    # 重新开始免调度平均（config.sf_restart，愚者决策记录第 19 条）：检查点里记的标记与配置不同才做（从零开训也不做），做完把标记存进检查点
    sf_restart_tag = (blob.get("sf_restart") or "") if blob is not None else cfg.sf_restart
    if cfg.sf_restart and cfg.sf_restart != sf_restart_tag and (cfg.sf_adam or cfg.sf_muon):
        na = opt.restart_average() if cfg.sf_adam else 0
        nm = muon.restart_average() if muon is not None else 0
        print(f"免调度平均重新开始（标记 {cfg.sf_restart!r}，检查点里原为 {sf_restart_tag!r}）：参数与 z 都换成平均点 x、累计权重清零；"
              f"Adam 部分 {na} 个参数，Muon {nm} 个", flush=True)
        sf_restart_tag = cfg.sf_restart
    if blob is not None and cfg.opt_warmup:
        old = switch_groups_of(blob.get("config", {}).get("model", {}))
        if cfg.model.char_adapter and "cx" not in old:
            opt.param_groups[-1]["cx_start"] = blob.get("version", 0)
        for name, group in zip(plan.group_names(), opt.param_groups):
            if name in ("aux_v5", "cand_room", "hp_dist") and name not in old:
                group["v5_start"] = blob.get("version", 0)
    if cfg.model.char_adapter:
        group = opt.param_groups[-1]  # TAIL_GROUPS의 마지막 그룹
        base = (cfg.sf_lr or cfg.lr) if cfg.sf_adam else cfg.lr
        group.update(name="cx", lr=base * cfg.cx_lr_mult, weight_decay=cfg.cx_weight_decay)
        if not cfg.sf_adam:
            group["decoupled_weight_decay"] = True
        if cfg.opt_warmup and cfg.cx_start >= 0:
            group["cx_start"] = cfg.cx_start
    return opt, muon, ca_group, sf_restart_tag


def warmup_v5(opt, cfg, version, lr_now):
    """새 그룹의 시작 버전은 옵티마이저와 함께 저장한다."""
    for group in opt.param_groups:
        if group.get("name") == "cx":
            base = lr_now * ((cfg.sf_lr or cfg.lr) / cfg.lr if cfg.sf_adam else 1.0)
            scale = 1.0
            if "cx_start" in group and cfg.opt_warmup:
                step = max(0, version - group["cx_start"])
                scale = 0.1 + 0.9 * min(step / cfg.opt_warmup, 1.0)
                if step >= cfg.opt_warmup:
                    del group["cx_start"]
            group["lr"] = base * cfg.cx_lr_mult * scale
        if "v5_start" in group:
            step = version - group["v5_start"] + 1
            base = lr_now * ((cfg.sf_lr or cfg.lr) / cfg.lr if cfg.sf_adam else 1.0)
            group["lr"] = base * (0.1 + 0.9 * min(step / max(cfg.opt_warmup, 1), 1.0))
            if step >= cfg.opt_warmup:
                del group["v5_start"]


def restore_fh_opt(net, cfg, plan: OwnershipPlan, blob: dict | None, device) -> tuple:
    """후보 미래 판독 헤드(愚者决策记录第 25 条)의 전용 Adam 과 판독 각 차원의 이동 표준편차(fh_sd): 생성 → 체크포인트에 있으면 적재.
    계획에 FH 가 없으면 (None, None). 옵티마이저 생성 순서(…, wp_opt, co_opt, fh_opt, opt_surv)를 지키도록 결과 헤드 뒤에 부른다."""
    # 显卡上用融合实现：非有限值的小批靠 found_inf 跳过，不让主机每步等显卡（skip_step）
    fh_opt = build_fh_opt(net, cfg, plan, device)
    fh_sd = torch.ones(cfg.model.fh_dims, device=device) if plan.params(net, FH) else None
    if fh_opt is not None and blob is not None and blob.get("fh_opt"):
        fh_opt.load_state_dict(blob["fh_opt"])
        fh_sd = blob.get("fh_sd", fh_sd).to(device)
        print("未来读数头：优化器接着检查点里的", flush=True)
    elif fh_opt is not None:
        print(f"未来读数头：新开（残差最后一层清零，策略输出不变；辅助损失系数 {cfg.fh_coef}、步数 {cfg.fh_h}、学习率 {cfg.fh_lr}"
              f"{'，读 z 的 detach 副本' if cfg.model.fh_detach else '，辅助梯度传回主干'}）", flush=True)
    return fh_opt, fh_sd


# 专项日程（决策记录 287）：价值一侧的参数（只训价值时只更新它们）与做权重衰减的参数（二维及以上）. 소유가 아니라 일정(value_only·weight_decay)용 목록
VALUE_SIDE = ("value_pub", "value_pub_hl", "value_mlp", "value_mlp_m", "value_hl", "value_hl_m", "value_aux", "priv_proj", "priv_enc", "priv_roll", "phi_mlp",
              "fut_emb", "fut_slot", "fut_in", "fut_out", "orc_emb", "orc_slot", "orc_sub", "orc_in", "orc_out")


def value_side_params(net) -> tuple:
    """(value_params, nonvalue_params, decay_params, decay_value): 只训价值时清掉其余参数的梯度、解耦权重衰减的对象. 옛 train.main() 의 네 식 그대로."""
    value_params = [p for n, p in net.named_parameters() if n.split(".")[0] in VALUE_SIDE]
    nonvalue_params = [p for n, p in net.named_parameters() if n.split(".")[0] not in VALUE_SIDE]
    # cx는 자체 그룹의 학습률과 감쇠를 쓴다.
    decay_params = [p for n, p in net.named_parameters() if p.dim() >= 2 and not n.startswith("cx.")]
    decay_value = [p for p in value_params if p.dim() >= 2]
    return value_params, nonvalue_params, decay_params, decay_value


# =============================================================================================== 시작 단언

def _opt_params(o) -> list:
    return [p for g in o.param_groups for p in g["params"]] if o is not None else []


def _live_optimizers(ids: set) -> list:
    """살아 있는 torch 옵티마이저·Muon 가운데 ids 의 파라미터를 하나라도 가진 것(gc 추적 객체를 한 번 훑는다).
    순환 참조로만 남은 쓰레기(버려진 옵티마이저)를 오탐하지 않도록 먼저 한 번 수거한다. 시작 때 한 번이므로 비용은 무시할 만하다."""
    gc.collect()
    out = []
    for o in gc.get_objects():
        t = type(o)             # isinstance 는 __class__ 를 읽어 지연 객체(torch.distributed.reduce_op 등)를 건드린다: 실제 타입만 본다
        try:
            if issubclass(t, torch.optim.Optimizer):
                ps = _opt_params(o)
            elif issubclass(t, Muon):
                ps = list(o.params)
            else:
                continue
        except Exception:
            continue
        if any(id(p) in ids for p in ps):
            out.append(o)
    return out


_UNSET = object()


def verify_ownership(plan: OwnershipPlan, net, opt, *, muon=None, fh_opt=None, opt_surv=None, opt_phi=None, own_clip=_UNSET,
                     scan: bool = True, log=None) -> dict:
    """시작 단언(설계서 4.5절 ④). 만들어진 옵티마이저 객체를 다시 읽어 실제 스텝 집합을 구하고 계획과 대조한다. 위반이면 OwnershipError.

    - 주 그룹: opt 의 그룹 수·순서·그룹 안 파라미터가 계획의 배열과 같다. 주 그룹 안 중복 0, 주 그룹에 없는 것은 in_layout=False 규칙(FH)뿐.
      스위치 그룹 이름이 switch_groups_of(cfg.model) 과 같다(align_opt_groups 의 전제).
    - 실효 스텝 집합: 주 옵티마이저 = 그룹 전체 − opt.no_step_params − opt.muon.params(guarded_step 이 grad 를 None 으로 만든다),
      Muon = muon.params, 나머지 = 각 옵티마이저의 그룹. 동결 파라미터(requires_grad=False)는 기울기를 받지 않으므로 실효 집합에서 뺀다
      (그룹 배열 검사에는 그대로 둔다: 체크포인트의 위치 번호). 각각이 계획과 같다(계획과 실물의 일치). 옵티마이저 유무도 계획과 같다.
    - 전용 소유자(plan.dedicated, DEDICATED 표): 그 옵티마이저가 있고 해당 파라미터를 전부 밟는다.
    - 스텝 집합끼리 겹침 0(LEGACY_DUAL 만 경고), 합집합 = requires_grad 전체 − NONE(누락 0).
    - opt.no_step_params, opt.muon, Muon 대상·순서가 계획과 같다. own_clip 그룹끼리 겹치지 않고, 주면 계획과 같다.
    - scan: 살아 있는 옵티마이저 가운데 net 의 파라미터를 가진 것이 위의 것뿐이다(표 밖 옵티마이저 금지).
    DDP 에서는 랭크마다 각자 계획을 만들어 단언한다. 랭크 사이의 파라미터·클립 그룹 일치는 ddp.check_layout 이 본다."""
    named = dict(net.named_parameters())
    name_of = {id(p): n for n, p in named.items()}
    nm = lambda p: name_of.get(id(p), f"<망 밖 {type(p).__name__}{tuple(p.shape)}>")
    errors, warnings = [], []
    # 주 그룹 배열
    actual_layout = [[nm(p) for p in g["params"]] for g in opt.param_groups]
    if len(actual_layout) != len(plan.layout):
        errors.append(f"주 옵티마이저 그룹 수 {len(actual_layout)} ≠ 계획 {len(plan.layout)}")
    for i, ((g, ns), got) in enumerate(zip(plan.layout, actual_layout)):
        if tuple(got) != ns:
            miss, extra = sorted(set(ns) - set(got)), sorted(set(got) - set(ns))
            errors.append(f"주 그룹 {i}({g})가 계획과 다르다: 빠짐 {miss[:8]} · 더함 {extra[:8]}" + (" · 순서만 다름" if not miss and not extra else ""))
    flat = [n for g in actual_layout for n in g]
    dup = sorted({n for n in flat if flat.count(n) > 1})
    if dup:
        errors.append(f"주 그룹 안 중복: {dup[:8]}")
    outside_now = set(named) - set(flat)
    if outside_now != set(plan.outside):
        errors.append(f"주 그룹에 없는 것은 주 그룹 밖 소유 규칙(FH)의 파라미터뿐이어야 한다: 주 그룹 밖 {sorted(outside_now)[:8]} · "
                      f"규칙 {sorted(plan.outside)[:8]}")
    if plan.switch_layout != plan.switch_config:
        errors.append(f"배열의 스위치 그룹 {plan.switch_layout} ≠ switch_groups_of(cfg.model) {plan.switch_config}(align_opt_groups 가 어긋난다)")
    # 부속물: no_step_params, Muon 부착과 대상
    no_step = list(getattr(opt, "no_step_params", ()))
    if [nm(p) for p in no_step] != list(plan.no_step_names()):
        errors.append(f"opt.no_step_params {[nm(p) for p in no_step]} ≠ 계획 {list(plan.no_step_names())}")
    attached = getattr(opt, "muon", None)
    if plan.use_muon and muon is None:
        errors.append("계획은 Muon 을 쓰는데 muon 이 없다")
    if attached is not muon:
        errors.append("opt.muon 이 Muon 객체와 다르다(guarded_step 이 Muon 대상의 grad 를 지우지 않는다)")
    if muon is not None and [(n, k) for n, _, k in muon.items] != list(plan.muon_items):
        errors.append("Muon 대상(이름·조각 수·순서)이 계획과 다르다")
    if muon is not None and any(nm(p) != n for n, p, _ in muon.items):
        errors.append("Muon 항목의 이름과 파라미터 객체가 어긋난다")
    # 실효 스텝 집합
    skip = {id(p) for p in no_step} | ({id(p) for p in attached.params} if attached is not None else set())
    live = lambda ps: [nm(p) for p in ps if p.requires_grad]          # 실효 집합: 동결 파라미터는 아무도 밟지 않는다
    actual = {MAIN: live(p for p in _opt_params(opt) if id(p) not in skip),
              MUON: live(muon.params) if muon is not None else [],
              FH: live(_opt_params(fh_opt)), SURV: live(_opt_params(opt_surv)), PHI: live(_opt_params(opt_phi))}
    objs = {MAIN: opt, MUON: muon, FH: fh_opt, SURV: opt_surv, PHI: opt_phi}
    for who, ns in plan.dedicated:
        if objs[who] is None or not set(ns) <= set(actual[who]):
            errors.append(f"전용 소유자 {who}: 옵티마이저 {'없음' if objs[who] is None else '있음'} · 밟지 않는 것 "
                          f"{sorted(set(ns) - set(actual[who]))[:8]}(부록 D.1)")
    for who in OWNERS:
        want = plan.names(who)
        if who != MAIN and (objs[who] is not None) != bool(want):
            errors.append(f"{who}: 옵티마이저 {'있음' if objs[who] is not None else '없음'} · 계획 {len(want)}개")
        if set(actual[who]) != set(want):
            errors.append(f"{who} 의 실제 스텝 집합이 계획과 다르다: 계획에만 {sorted(set(want) - set(actual[who]))[:8]} · "
                          f"실제에만 {sorted(set(actual[who]) - set(want))[:8]}")
        elif who in (FH, SURV, PHI) and tuple(actual[who]) != want:
            errors.append(f"{who} 의 파라미터 순서가 계획과 다르다")
    dual_names = {n for _, ns in plan.dual for n in ns}
    for i, a in enumerate(OWNERS):
        for b in OWNERS[i + 1:]:
            both = set(actual[a]) & set(actual[b])
            if not both:
                continue
            if both <= dual_names:
                warnings.append(f"알려진 이중 소유(LEGACY_DUAL, B-2) {a} ∩ {b}: {sorted(both)}")
            else:
                errors.append(f"이중 소유 {a} ∩ {b}: {sorted(both - dual_names)[:8]}")
    union = set().union(*map(set, actual.values()))
    need = {n for n, p in named.items() if p.requires_grad and plan.stepper.get(n) != NONE}
    if union != need:
        errors.append(f"스텝 집합의 합이 requires_grad − NONE 과 다르다: 누락 {sorted(need - union)[:8]} · 남는 것 {sorted(union - need)[:8]}")
    # 따로 클립하는 그룹
    clip = plan.own_clip or ()
    seen = {}
    for i, g in enumerate(clip):
        for n in g:
            if n in seen:
                errors.append(f"own_clip 그룹 {seen[n]} 과 {i} 가 {n} 을(를) 함께 갖는다")
            seen[n] = i
    if own_clip is not _UNSET:
        got = None if own_clip is None else tuple(tuple(nm(p) for p in g) for g in own_clip)
        if got != plan.own_clip:
            errors.append("own_clip 이 계획과 다르다")
    # 표 밖 옵티마이저
    if scan:
        known = {id(o) for o in objs.values() if o is not None}
        for o in _live_optimizers(set(map(id, named.values()))):
            if id(o) not in known:
                ps = list(o.params) if isinstance(o, Muon) else _opt_params(o)
                errors.append(f"표 밖 옵티마이저 {type(o).__name__} 가 망 파라미터 {[nm(p) for p in ps if id(p) in name_of][:8]} 를 갖는다")
    if errors:
        raise OwnershipError("소유권 시작 단언 실패(학습을 시작하지 않는다):\n  " + "\n  ".join(errors))
    for w in warnings:
        (log or (lambda s: print(s, flush=True)))(f"경고: {w}")
    return {"tensors": len(named), "groups": len(plan.layout), "steppers": {w: len(actual[w]) for w in OWNERS},
            "none": len(plan.names(NONE)), "dual": {w: len(ns) for w, ns in plan.dual}, "warnings": warnings}


# =============================================================================================== 첫 버전 증분 감사

def _step_count(st: dict | None) -> float:
    st = st or {}
    v = st.get("sf_steps", st.get("step", 0))
    return float(v.item() if torch.is_tensor(v) else v)


def snapshot_steps(opt) -> dict:
    """시작할 때(재개 적재 뒤): 주 옵티마이저의 파라미터별 스텝 수(SF-Adam 은 sf_steps, Adam 은 step). 재개한 체크포인트의 과거 값이 있으므로 증분으로 본다."""
    return {p: _step_count(opt.state.get(p)) for g in opt.param_groups for p in g["params"]}


def audit_first_version(plan: OwnershipPlan, net, opt, before: dict) -> list:
    """첫 버전이 끝난 뒤(rank 0, 한 번): 주 옵티마이저가 스텝을 늘린 파라미터가 MAIN 의 부분집합인지. 컴파일 경로가 None 대신 0 기울기를
    주는 탓에 생긴 부록 D.1 의 기전을 행동으로 잡는다. 위반이면 OwnershipError, 아니면 스텝이 늘어난 파라미터 이름(정렬)."""
    name = {id(p): n for n, p in net.named_parameters()}
    stepped = sorted(name.get(id(p), "?") for p, n0 in before.items() if _step_count(opt.state.get(p)) > n0)
    bad = sorted(set(stepped) - set(plan.names(MAIN)))
    if bad:
        raise OwnershipError(f"주 옵티마이저가 소유하지 않은 파라미터를 밟았다(이중 옵티마이저, 부록 D.1): {bad}")
    return stepped
