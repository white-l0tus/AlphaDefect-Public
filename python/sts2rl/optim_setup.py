"""파라미터 소유권의 단일 원천(설계서 4.5절). 표 → 계획 → 계획에서 옵티마이저 생성 → 시작 단언 → 첫 버전 증분 감사.

두 가지를 분리해서 표로 둔다.

- **그룹 배열**(layout, `LAYOUT` + `SWITCH_GROUPS`/`SWITCH_SELECT` + `PUB_HL`): 주 옵티마이저(`opt`, `opt_sf`) 파라미터 그룹의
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
Wave 1 절편 1C 시점에는 `train.py`의 원본이 남아 있고, 통합 절편 1Z가 `train.py`의 M3와 한 줄짜리 다섯 곳을 이 모듈 호출로 바꾸고
옮긴 이름을 `train`에서 다시 내보낸다.

1Z 연결 지점(설계서 5.2절, 줄 번호는 기준 커밋 `70b2df6`의 `train.py`):

```text
2041–2118  M3 그룹 구성      plan = plan_ownership(net, cfg, rank); groups = plan.param_groups(net); own_clip = plan.clip_groups(net)
                             ca_params = plan.group(net, "ca"); opt, opt_phi = build_adam(net, cfg, plan, device)
2224–2226  SF-Adam           opt, sf_msg = build_sf_adam(net, opt, cfg, plan, sf_state)
2236       Muon              muon = build_muon(net, cfg, plan)   (상태 적재·opt.muon 부착은 main() 그대로)
2319       fh_opt            fh_opt = build_fh_opt(net, cfg, plan, device); fh_params = plan.params(net, FH)
2392       opt_surv(rank 0)  opt_surv = build_opt_surv(net, plan)   (rank ≠ 0 에서는 opt_surv = None 으로 둔다)
2424       no_step           opt.no_step_params = plan.no_step(net)
2424 뒤    시작 단언         verify_ownership(plan, net, opt, muon=muon, fh_opt=fh_opt, opt_surv=opt_surv, opt_phi=opt_phi, own_clip=own_clip)
                             steps0 = snapshot_steps(opt)   (rank 0)
첫 버전 끝 증분 감사         audit_first_version(plan, net, opt, steps0)   (rank 0, 한 번)
```
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Callable

import torch

from . import muon as _muon
from .muon import Muon
from .schedulefree import AdamScheduleFree



# 排在最后的几组可开关的参数：（组名, ModelConfig 的开关），顺序即参数组的顺序（train 里 groups 的末尾几组）
SWITCH_GROUPS = (("fut", "future_content"), ("hl", "value_hl"), ("aux", "combat_aux"), ("att", "macro_attend"), ("orc", "oracle"),
                 ("v26", "obs_v26"), ("v27", "obs_v27"), ("rcy", "recycle"), ("v29", "obs_v29"), ("ca", "cand_attn"),
                 ("uc", "unified_cand"), ("xm", "xmem_attn"), ("ts", "typed_stem"), ("surv", "survival_head"))


def switch_groups_of(model_cfg: dict) -> list[str]:
    """模型配置（字典）里打开了的可开关参数组名，按组的顺序。"""
    groups = [n for n, k in SWITCH_GROUPS if model_cfg.get(k)]
    if all(model_cfg.get(k) for k in ("public_value_head", "value_hl", "public_value_hl")):
        groups.append("pub_hl")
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
        for n in [f"b{i}" for i in range(nb)] + [x for x in new_x if x in byname]:
            g = dict(byname[n]); ids = []
            for pid in g["params"]:
                if pid in sd["state"]:
                    state[nid] = sd["state"][pid]
                ids.append(nid); nid += 1
            g["params"] = ids; pgs.append(g)
        sd = {"state": state, "param_groups": pgs}
        print(f"{tag or '优化器'}：可开关参数组 {old_x} → {new_x}，状态按名字对齐（去掉 {[x for x in old_x if x not in new_x]}）", flush=True)
        # 新开的组若排在保留的组之前，要等补组后按新顺序排：只有 new_x 里新开的都排在保留的之后时才能直接补在末尾
        kept = [x for x in new_x if x in byname]
        if new_x[:len(kept)] != kept:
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
)
# B-2 수정 뒤에는 StepperRule("phi_mlp.", PHI, lambda cfg: cfg.phi_detach and cfg.phi_coef > 0, ..., True) 가 여기에 들어오고
# LEGACY_DUAL 의 phi_mlp 줄을 지운다(설계서 4.5절, 5.4절 W3-E).

# Muon 이 모양 조건을 만족해도 Adam 에 남기는 Linear 모듈 경로(muon.select 의 제외 조건). STEPPER_RULES 의 접두사도 제외된다(muon_deny).
MUON_DENY_PREFIX = ("ca_", "value_pub.", "value_pub_hl.")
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
)


def muon_deny() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Muon 제외 규칙(Linear 모듈 경로의 접두사, 접미사): 주 옵티마이저 밖 소유 규칙의 접두사 + MUON_DENY_PREFIX, MUON_DENY_SUFFIX.
    Wave 1 절편 1C 시점의 muon.select 는 같은 집합을 본문에 갖고 있고(테스트가 대조한다), 1Z 가 select 의 기본값을 이 함수로 바꾼다."""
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
    "surv": (_prefix("surv_"),),                                                        # 생존 헤드(소유자는 STEPPER_RULES)
}
# 공개 가치 HL 헤드: 망에 value_pub_hl 이 있을 때 맨 끝 그룹. switch_groups_of 의 pub_hl 조건과 같은지는 시작 단언이 본다.
PUB_HL = ("pub_hl", (_mods("value_pub_hl"),))
# 따로 클립하는 그룹(own_clip, guarded_step 의 own) 순서: (원천 종류, 이름, 켜는 조건, 비어 있어도 두는가). 하나라도 켜지면 목록, 아니면 None.
OWN_CLIP = (
    ("group", "hl", lambda cfg: cfg.head_own_clip, False),
    ("group", "aux", lambda cfg: cfg.head_own_clip, False),
    ("mods", "value_pub", lambda cfg: cfg.model.public_value_head, True),
    ("group", "pub_hl", lambda cfg: True, False),
    ("owner", FH, lambda cfg: True, False),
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
    return torch.optim.AdamW(sv, lr=3e-4, weight_decay=0.0) if sv else None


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
