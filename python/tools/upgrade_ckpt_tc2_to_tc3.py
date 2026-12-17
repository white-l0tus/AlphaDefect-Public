#!/usr/bin/env python3
"""tactical_calc=2 풀 체크포인트를 옵티마이저·Schedule-Free 상태 그대로 tactical_calc=3 으로 옮긴다(무손실).

    python tools/upgrade_ckpt_tc2_to_tc3.py <in_tc2_full.pt> <out_tc3_full.pt> --cap 1024 [--verify-frames 64]

v2 와 v3 의 파라미터 차이는 `tc.cand.weight` 의 폭(16 → 19) 하나다. 바꾸는 것은 다음이 전부다.

- `state`·`ema`·`sf_x`(있으면 `ema_state`)의 `tc.cand.weight`: 끝에 0인 3열
- `opt`·`opt_sf` 에서 그 파라미터의 상태 중 파라미터와 모양이 같은 텐서(exp_avg, exp_avg_sq, z 등): 끝에 0인 3열. step·n·sf_steps 는 그대로
- `config.model.tactical_calc` = 3, `config.tactical_calc_cap` = --cap
  (상한은 TrainConfig 필드다. `config.model` 에 넣으면 EvalContract 의 `ModelConfig(**config["model"])` 가 깨진다)

옵티마이저 상태의 위치 번호 → 파라미터 이름은 체크포인트 config 로 만든 망의 소유 계획(optim_setup.plan_ownership)에서 얻는다.
모양으로 찾으면 안 된다: 실물에는 (256, 16) 인 다른 파라미터들이 있다.

저장 전에 임시 파일을 두고 검사하며, 전부 통과해야 출력 경로로 이름을 바꾼다.
  0. 임시 파일을 다시 읽어 입력과 모든 잎을 대조: 위 목록 밖의 차이 0
  1. state·ema·sf_x 각각 tc=2 망과 tc=3 망의 출력 전부가 비트 동일(새 3열 입력은 10, -5, 3 규모)
  2. train.main 과 같은 재개 경로(load_resume → finish_optimizers → …)로 두 파일을 올려, 적재된 옵티마이저 상태가 파일과 같은지 보고
     같은 배치로 한 스텝씩 밟는다: 유한, 새 3열에 기울기, 새 3열 밖의 파라미터·옵티마이저 상태는 tc=2 의 스텝 결과와 비트 동일
  3. extract_infer_checkpoint(validate=True) → EvalContract 가 tactical_calc=3, tactical_calc_cap=--cap
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sts2env import protocol as P  # noqa: E402
from sts2eval.contract import EvalContract  # noqa: E402
from sts2rl import features as FEAT  # noqa: E402
from sts2rl import optim_setup as OS  # noqa: E402
from sts2rl.catalog import Catalog  # noqa: E402
from sts2rl.ckpt_io import extract_infer_checkpoint, load_resume, restore_surv  # noqa: E402
from sts2rl.config import TrainConfig  # noqa: E402
from sts2rl.content import with_catalog  # noqa: E402
from sts2rl.model import PolicyValueNet  # noqa: E402
from sts2rl.optim_step import guarded_step, skip_step  # noqa: E402

TARGET = "tc.cand.weight"
W_OLD, W_NEW = P.tac_cand_width(2), P.tac_cand_width(3)
WEIGHT_SECTIONS = ("state", "ema", "sf_x", "ema_state")
# save_checkpoint + train.main 의 ck_extra 가 쓰는 키 전부(+ ema_state). 모르는 키가 있으면 전술 폭에 의존할 수 있으므로 거부한다
KNOWN_KEYS = frozenset({
    "version", "progress", "total_steps", "phi_steps", "vocab_n", "obs_format", "state", "content_names", "catalog_version", "opt", "config",
    "winprob", "ema", "ema_state", "transfer_warmup_left", "opt_surv", "muon", "opt_sf", "sf_x", "sf_restart", "co", "co_opt", "fh_opt", "fh_sd",
})


class UpgradeError(RuntimeError):
    pass


def check(cond, msg: str) -> None:       # assert 는 python -O 에서 사라진다
    if not cond:
        raise UpgradeError(msg)


@contextmanager
def _feature_globals():
    """PolicyValueNet 생성이 바꾸는 features 전역을 되돌린다."""
    names = ("DEDUP", "ATTEND", "XMEM", "DOMAIN_CALC", "TACTICAL_CALC")
    saved = {n: getattr(FEAT, n) for n in names}
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(FEAT, n, v)


def train_config(config: dict) -> TrainConfig:
    cfg = TrainConfig()
    for k, v in config.items():
        if k == "model":
            for mk, mv in v.items():
                setattr(cfg.model, mk, tuple(mv) if isinstance(getattr(cfg.model, mk, None), tuple) else mv)
        else:
            setattr(cfg, k, copy.deepcopy(v))
    return cfg


def build_net(cfg: TrainConfig):
    return with_catalog(PolicyValueNet(cfg.model), cfg.game_version)


def upgraded_config(config: dict, cap: int) -> dict:
    out = copy.deepcopy(config)
    out["model"]["tactical_calc"] = 3
    out["tactical_calc_cap"] = P.check_tac_cap(cap)
    if "tactical_calc" in out:
        out["tactical_calc"] = 3
    return out


def _pad(t: torch.Tensor) -> torch.Tensor:
    return torch.cat([t, t.new_zeros(t.shape[0], W_NEW - W_OLD)], 1)


def _named_state_ids(key: str, sd: dict, plan: OS.OwnershipPlan) -> dict:
    """옵티마이저 state_dict 의 위치 번호 → 파라미터 이름."""
    if key in ("opt", "opt_sf"):
        layout = plan.layout
    else:
        layout = ((key, plan.names(OS.SURV if key == "opt_surv" else OS.FH)),)
    pgs = sd["param_groups"]
    check(len(pgs) == len(layout), f"{key}: 파라미터 그룹 {len(pgs)}개, config 의 소유 계획은 {len(layout)}개")
    out = {}
    for (gname, names), g in zip(layout, pgs):
        check(len(g["params"]) == len(names), f"{key}: 그룹 {gname} 의 파라미터 {len(g['params'])}개, 소유 계획은 {len(names)}개")
        out.update(zip(g["params"], names))
    return out


def upgrade_blob(blob: dict, cap: int) -> tuple[dict, list]:
    """(tc=3 blob, 늘린 텐서 목록 [(경로, 이전 모양, 이후 모양)]). 입력 blob 은 바꾸지 않는다. 안 바뀌는 텐서는 같은 객체다."""
    unknown = sorted(set(blob) - KNOWN_KEYS)
    check(not unknown, f"모르는 최상위 키 {unknown}: 전술 폭에 의존하는지 확인한 뒤 KNOWN_KEYS 에 더한다")
    config = blob.get("config")
    check(isinstance(config, dict) and isinstance(config.get("model"), dict), "config.model 이 없다")
    check(config["model"].get("tactical_calc") == 2, f"입력은 tactical_calc=2 여야 한다(지금 {config['model'].get('tactical_calc')!r})")
    cfg = train_config(config)
    check("state" in blob and "opt" in blob, "풀 체크포인트가 아니다(state·opt 필요)")
    check(not cfg.sf_adam or blob.get("opt_sf"), "config.sf_adam 인데 opt_sf 가 없다: 재개하면 Schedule-Free 가 초기화된다")
    muon = blob.get("muon")
    check(cfg.optimizer != "muon" or muon, "config.optimizer=muon 인데 muon 상태가 없다")
    check(not (cfg.sf_muon and cfg.optimizer == "muon") or muon.get("sf"), "config.sf_muon 인데 muon.sf 가 없다")
    with _feature_globals(), torch.random.fork_rng(devices=[]):
        net = build_net(cfg)
        plan = OS.plan_ownership(net, cfg, 0)
        shapes = {n: tuple(p.shape) for n, p in net.named_parameters()}
    check(TARGET in shapes and shapes[TARGET][1] == W_OLD, f"tc=2 망에 {TARGET} [d, {W_OLD}] 이 없다")

    out, padded = dict(blob), []

    def pad(path: str, t: torch.Tensor) -> torch.Tensor:
        check(tuple(t.shape) == shapes[TARGET], f"{path}: 모양 {tuple(t.shape)}, 기대 {shapes[TARGET]}")
        r = _pad(t)
        padded.append((path, tuple(t.shape), tuple(r.shape)))
        return r

    for sec in WEIGHT_SECTIONS:
        sd = blob.get(sec)
        if sd is None:
            continue
        check(TARGET in sd, f"{sec}: {TARGET} 이 없다")
        for k, v in sd.items():
            check(k not in shapes or tuple(v.shape) == shapes[k], f"{sec}.{k}: 모양 {tuple(v.shape)}, config 의 망은 {shapes.get(k)}")
        new = copy.copy(sd)         # OrderedDict 의 _metadata 까지 유지
        new[TARGET] = pad(f"{sec}.{TARGET}", sd[TARGET])
        out[sec] = new

    for key in ("opt", "opt_sf", "opt_surv", "fh_opt"):
        sd = blob.get(key)
        if not sd:
            continue
        names = _named_state_ids(key, sd, plan)
        state = dict(sd["state"])
        for pid, st in sd["state"].items():
            check(pid in names, f"{key}.state[{pid}]: 어느 그룹에도 없는 번호")
            name = names[pid]
            new_st = dict(st)
            for k, v in st.items():
                if not torch.is_tensor(v) or v.dim() == 0 or (tuple(v.shape) == (1,) and shapes[name] != (1,)):
                    continue        # step, n, sf_steps 같은 스칼라
                check(tuple(v.shape) == shapes[name], f"{key}.state[{pid}].{k}: 모양 {tuple(v.shape)}, {name} 은(는) {shapes[name]}")
                if name == TARGET:
                    new_st[k] = pad(f"{key}.state.{pid}.{k}", v)
            state[pid] = new_st
        out[key] = {**sd, "state": state}

    if muon:
        for where, d in (("muon.buf", muon.get("buf") or {}), ("muon.sf.z", (muon.get("sf") or {}).get("z") or {})):
            check(TARGET not in d, f"{where} 에 {TARGET} 이 있다: tc. 는 Muon 제외 대상이다")
            for k, v in d.items():
                check(shapes.get(k) == tuple(v.shape), f"{where}.{k}: 모양 {tuple(v.shape)}, config 의 망은 {shapes.get(k)}")

    out["config"] = upgraded_config(config, cap)
    return out, padded


# ---------------------------------------------------------------- 검사 0: 잎 단위 대조

def diff_paths(a, b, path: str = "") -> set:
    """두 체크포인트에서 값이 다른 잎의 경로. 텐서는 dtype·모양·바이트까지 같아야 같다."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        same = (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.detach().cpu().contiguous().reshape(-1).view(torch.uint8), b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)))
        return set() if same else {path}
    if isinstance(a, dict) and isinstance(b, dict):
        out = set()
        for k in set(a) | set(b):
            p = f"{path}.{k}" if path else str(k)
            out |= {p} if (k not in a or k not in b) else diff_paths(a[k], b[k], p)
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return {path}
        return set().union(*(diff_paths(x, y, f"{path}.{i}") for i, (x, y) in enumerate(zip(a, b))))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        same = isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        return set() if same else {path}
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return set()
    return set() if type(a) is type(b) and a == b else {path}


# ---------------------------------------------------------------- 검사 1: 출력 비트 동일

def synthetic_batch(config: dict, obs_format: int, n: int, seed: int = 0) -> dict:
    """전투·지도 프레임을 섞은 합성 tc=3 배치(cand_tc 19열). 새 3열은 10, -5, 3 규모의 0 아닌 값."""
    rng = np.random.default_rng(seed)
    TK, Z, A, D = P.TokenKind, P.Zone, P.ActionKind, P.DecisionKind
    frames = []
    for i in range(n):
        combat = i % 3 != 2
        toks = [(TK.GLOBAL, 0, Z.NONE), (TK.CREATURE, 7, Z.ALLY)]
        cands = []
        if combat:
            toks += [(TK.CREATURE, int(rng.integers(300, 340)), Z.ENEMY) for _ in range(int(rng.integers(1, 4)))]
            for _ in range(int(rng.integers(2, 7))):
                vid = int(rng.integers(100, 400))
                cands.append((A.PLAY_CARD, len(toks), vid))
                toks.append((TK.CARD, vid, Z.HAND))
            toks += [(TK.CARD, int(rng.integers(100, 400)), Z.DRAW) for _ in range(int(rng.integers(1, 5)))]
            cands.append((A.END_TURN, -1, 0))
        else:
            for j in range(int(rng.integers(2, 4))):
                cands.append((A.MAP_MOVE, len(toks), j))
                toks.append((TK.MAP_NODE, 0, Z.NONE))
            toks += [(TK.ROUTE_SUMMARY, 0, Z.NONE) for _ in range(2)]
            toks += [(TK.CARD, int(rng.integers(100, 400)), Z.DECK) for _ in range(3)]
        ti = np.zeros((len(toks), P.TOK_INTS), np.int32)
        ti[:, 0] = [int(t[0]) for t in toks]; ti[:, 1] = [t[1] for t in toks]; ti[:, 2] = [int(t[2]) for t in toks]; ti[:, 3] = -1
        tf = np.zeros((len(toks), P.TOK_FEATS), np.float32)
        tf[:, :P.TOK_FEATS_V28] = rng.uniform(0, 2, (len(toks), P.TOK_FEATS_V28))
        ci = np.zeros((len(cands), P.CAND_INTS), np.int32)
        for j, (act, ref, key) in enumerate(cands):
            ci[j, :4] = [int(act), ref, -1, key]
        cf = np.zeros((len(cands), P.CAND_FEATS), np.float32)
        cf[:, :14] = rng.uniform(0, 1, (len(cands), 14))
        h = np.zeros(P.HEADER_INTS, np.int32)
        h[0] = obs_format; h[1] = int(D.COMBAT if combat else D.MAP); h[2] = len(ti); h[3] = len(ci)
        h[7] = 3; h[8] = 70; h[9] = 80; h[10] = 99; h[11] = int(combat)
        o = P.Obs(h, ti, tf, np.zeros((len(ti), P.TOK_PRIV), np.float32), ci, cf)
        o.tac_glob = rng.uniform(-1, 2, P.TAC_GLOB).astype(np.float32)
        o.tac_glob[0] = 1.0
        o.tac_glob[23] = float(rng.integers(0, 14))
        o.tac_cand = rng.uniform(-1, 2, (len(ci), W_NEW)).astype(np.float32)
        o.tac_cand[:, W_OLD:] = np.array([10.0, -5.0, 3.0], np.float32) * rng.uniform(0.5, 1.5, (len(ci), W_NEW - W_OLD)).astype(np.float32)
        frames.append(o)
    r = FEAT.Ragged.from_obs(frames, np.ones(n, np.int64))
    c3 = EvalContract.from_checkpoint({"config": upgraded_config(config, P.TAC_CAP), "obs_format": obs_format, "version": 0})
    return dict(FEAT.collate_ragged(r, **c3.collate_kwargs()).to("cpu"))


def as_tc2_batch(b: dict) -> dict:
    return {**b, "cand_tc": b["cand_tc"][:, :W_OLD].contiguous()}


@torch.no_grad()
def _outputs(net, b: dict) -> dict:
    logits, value, phi, ex = net.forward_all(dict(b), private_value=True)
    out = {"logits": logits, "value": value, "phi": phi}
    out.update({k: v for k, v in ex.items() if torch.is_tensor(v)})
    return out


def verify_forward(blob: dict, up: dict, frames: int) -> dict:
    """가중치 구역별로 tc=2·tc=3 출력을 대조한다. {구역: (출력 수, max_abs_diff)}."""
    batch = synthetic_batch(blob["config"], int(blob["obs_format"]), frames)
    result = {}
    with _feature_globals(), torch.random.fork_rng(devices=[]):
        n2, n3 = build_net(train_config(blob["config"])).eval(), build_net(train_config(up["config"])).eval()
        mc = n3.cfg
        need = {"logits", "value"} | ({"v_scalar", "hl_logits"} if mc.value_hl else set()) | ({"surv"} if mc.survival_head else set())
        need |= {"hp_dist"} if mc.combat_hp_dist else set()
        need |= {"v_pub"} if mc.public_value_head else set()
        for sec in WEIGHT_SECTIONS:
            if blob.get(sec) is None:
                continue
            # ema 에는 hl_beta 가 없다: state 위에 덮는다(build_teacher·extract_infer_checkpoint 와 같다)
            n2.load_state_dict({**blob["state"], **blob[sec]}, strict=True)
            n3.load_state_dict({**up["state"], **up[sec]}, strict=True)
            o2, o3 = _outputs(n2, as_tc2_batch(batch)), _outputs(n3, batch)
            check(o2.keys() == o3.keys() and need <= o3.keys(), f"{sec}: 출력 키 불일치 또는 헤드 누락 {sorted(need - o3.keys())}")
            worst = 0.0
            for k, a in o2.items():
                b = o3[k]
                check(a.shape == b.shape, f"{sec}.{k}: 모양 {tuple(a.shape)} vs {tuple(b.shape)}")
                check(not a.isnan().any() and not b.isnan().any(), f"{sec}.{k}: NaN")
                fin = a.isfinite() & b.isfinite()      # 후보 없는 칸의 로짓은 -inf
                d = float((a[fin].double() - b[fin].double()).abs().max()) if fin.any() else 0.0
                check(torch.equal(a, b), f"{sec}.{k}: tc=2 와 tc=3 출력이 다르다(max_abs_diff {d})")
                worst = max(worst, d)
            result[sec] = (len(o2), worst)
    return result


# ---------------------------------------------------------------- 검사 2: 실제 재개 경로 + 한 스텝

def _check_loaded(blob: dict, opt, muon, fh_opt, opt_surv) -> list:
    """적재 직후의 옵티마이저 상태가 파일과 같은지(초기화·누락 0). 대조한 구역 이름을 돌려준다."""
    seen = []
    main_key = "opt_sf" if blob.get("opt_sf") and isinstance(opt, OS.AdamScheduleFree) else "opt"
    for key, o in ((main_key, opt), ("fh_opt", fh_opt), ("opt_surv", opt_surv)):
        if o is None or not blob.get(key):
            continue
        bad = diff_paths(blob[key]["state"], o.state_dict()["state"])
        check(not bad, f"{key}: 적재된 상태가 파일과 다르다 {sorted(bad)[:8]}")
        if key == "opt_sf":
            for i, (a, b) in enumerate(zip(blob[key]["param_groups"], o.state_dict()["param_groups"])):
                for f in ("k", "weight_sum", "lr_max"):
                    check(a[f] == b[f], f"opt_sf 그룹 {i} 의 {f}: 파일 {a[f]}, 적재 후 {b[f]}")
        seen.append(key)
    if muon is not None and blob.get("muon"):
        sd = muon.state_dict()
        bad = diff_paths(blob["muon"]["buf"], sd["buf"]) | (diff_paths(blob["muon"]["sf"], sd["sf"]) if blob["muon"].get("sf") else set())
        check(not bad, f"muon: 적재된 상태가 파일과 다르다 {sorted(bad)[:8]}")
        seen.append("muon")
    return seen


def resume_and_step(path: Path, obs_format: int, batch: dict) -> dict:
    """train.main 의 준비 순서대로 체크포인트를 올리고 한 스텝 밟는다. 스텝 뒤의 파라미터·옵티마이저 상태를 돌려준다."""
    dev = torch.device("cpu")
    with _feature_globals(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config = torch.load(path, map_location="cpu", weights_only=False)["config"]
        cfg = train_config(config)
        net = build_net(cfg)
        plan = OS.plan_ownership(net, cfg, 0)
        groups, own_clip = plan.param_groups(net), plan.clip_groups(net)
        ca_params = plan.group(net, "ca")
        opt, opt_phi = OS.build_adam(net, cfg, plan, dev)
        rs = load_resume(net, opt, groups, cfg, Path(path), dev, Catalog(cfg.game_version).vocab_size)
        blob = rs.blob
        check(rs.warmup_left == 0 or "transfer_warmup_left" in blob, "재개가 옵티마이저를 새로 만들었다")
        live = net.state_dict()
        for k, v in (rs.ema_loaded or {}).items():      # 모양이 다르면 build_side_models 가 말없이 EMA 를 초기화한다
            check(k in live and live[k].shape == v.shape, f"ema.{k}: 망과 모양이 달라 재개 때 초기화된다")
        opt, muon, _, _ = OS.finish_optimizers(net, opt, cfg, plan, groups, ca_params, blob, rs.cn_remap)
        fh_opt, _ = OS.restore_fh_opt(net, cfg, plan, blob, dev)
        opt_surv = OS.build_opt_surv(net, plan)
        if cfg.model.survival_mode == "hazard":
            restore_surv(net, opt_surv, blob)
        opt.no_step_params = plan.no_step(net)
        OS.verify_ownership(plan, net, opt, muon=muon, fh_opt=fh_opt, opt_surv=opt_surv, opt_phi=opt_phi, own_clip=own_clip)
        loaded = _check_loaded(blob, opt, muon, fh_opt, opt_surv)
        for o in (opt, fh_opt, opt_surv):       # GPU 에서 저장된 fused 표지는 CPU 검사에서 쓰지 않는다
            for g in (o.param_groups if o is not None else ()):
                if g.get("fused"):
                    g["fused"] = None
        k_before = opt.param_groups[0].get("k")
        muon_k = muon.sf_k if muon is not None else None

        net.train()
        logits, value, _, ex = net.forward_all(dict(batch), private_value=True)
        loss = -torch.log_softmax(logits.float(), -1)[:, 0].mean() + value.float().square().mean()
        for k, v in ex.items():
            if k != "g" and torch.is_tensor(v) and v.requires_grad:
                loss = loss + 0.1 * v.float().square().mean()
        check(bool(loss.isfinite()), "손실이 유한하지 않다")
        net.zero_grad(set_to_none=True)
        loss.backward()
        grads = {n: p.grad for n, p in net.named_parameters() if p.grad is not None}
        nonfinite = sorted(n for n, g in grads.items() if not g.isfinite().all())
        check(not nonfinite, f"유한하지 않은 기울기 {nonfinite[:8]}")
        check(TARGET in grads, f"{TARGET} 에 기울기가 없다")
        tc_grad = grads[TARGET].clone()
        surv_grads = [(p, p.grad.clone()) for p in plan.params(net, OS.SURV) if p.grad is not None]     # 주 스텝이 None 으로 지운다
        del grads
        # 클립 계수를 1로 둔다: 새 3열의 기울기가 전역 노름에 들어가므로 클립이 걸리면 tc=2 스텝과의 비트 대조가 성립하지 않는다
        bad = guarded_step(net, opt, 1e30, own_clip)
        check(float(bad) == 0.0, "guarded_step 이 스텝을 건너뛰었다(기울기 노름이 유한하지 않다)")
        if fh_opt is not None:
            skip_step(fh_opt, bad, guarded_step.last_bad_host)
        if opt_surv is not None and surv_grads:
            for p, g in surv_grads:
                p.grad = g
            opt_surv.step()

        state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        nonfinite = sorted(k for k, v in state.items() if v.is_floating_point() and not v.isfinite().all())
        check(not nonfinite, f"스텝 뒤 유한하지 않은 파라미터 {nonfinite[:8]}")
        snap = {"state": state}
        for key, o in (("opt_step", opt), ("fh_opt", fh_opt), ("opt_surv", opt_surv)):
            if o is not None:
                snap[key] = copy.deepcopy(o.state_dict()["state"])
                for pid, st in snap[key].items():
                    for f, v in st.items():
                        check(not torch.is_tensor(v) or bool(v.isfinite().all()), f"{key}.state[{pid}].{f}: 스텝 뒤 NaN/Inf")
        if muon is not None:
            snap["muon"] = muon.state_dict()
            for d in [snap["muon"]["buf"], (snap["muon"].get("sf") or {}).get("z") or {}]:
                check(all(bool(v.isfinite().all()) for v in d.values()), "muon: 스텝 뒤 NaN/Inf")
        info = {"loaded": loaded, "tc_grad": tc_grad, "version": rs.version,
                "sf_k": (k_before, opt.param_groups[0].get("k")), "muon_k": (muon_k, muon.sf_k if muon is not None else None),
                "target_pid": next((i for i, n in enumerate(n for _, ns in plan.layout for n in ns) if n == TARGET), None)}
        return {"snap": snap, "info": info}


def verify_step(src: Path, dst: Path, config: dict, obs_format: int, frames: int) -> dict:
    batch = synthetic_batch(config, obs_format, frames, seed=1)
    r3 = resume_and_step(dst, obs_format, batch)
    g = r3["info"]["tc_grad"]
    new_grad = g[:, W_OLD:]
    check(bool((new_grad.abs().sum(0) > 0).all()), f"새 3열 중 기울기가 0인 열이 있다: {new_grad.abs().sum(0).tolist()}")
    r2 = resume_and_step(src, obs_format, as_tc2_batch(batch))

    def narrowed(snap: dict) -> dict:
        out = {k: v for k, v in snap.items()}
        out["state"] = dict(snap["state"])
        out["state"][TARGET] = snap["state"][TARGET][:, :W_OLD].contiguous()
        out["opt_step"] = dict(snap["opt_step"])
        pid = r3["info"]["target_pid"]
        if pid in out["opt_step"]:
            d = out["opt_step"][pid].items()
            out["opt_step"][pid] = {k: v[:, :W_OLD].contiguous() if torch.is_tensor(v) and v.dim() == 2 else v for k, v in d}
        return out

    bad = diff_paths(r2["snap"], narrowed(r3["snap"]))
    check(not bad, f"스텝 뒤 tc=2 와 다른 잎 {len(bad)}개(새 3열 제외): {sorted(bad)[:12]}")
    info = dict(r3["info"])
    info.pop("tc_grad")
    info["new_col_grad_abs_sum"] = new_grad.abs().sum(0).tolist()
    info["new_col_weight_abs_max"] = float(r3["snap"]["state"][TARGET][:, W_OLD:].abs().max())
    check(info["new_col_weight_abs_max"] > 0, "스텝 뒤에도 새 3열이 0이다")
    return info


# ---------------------------------------------------------------- 검사 3: 평가 계약

def verify_contract(up: dict, cap: int) -> None:
    weights = "sf_x" if isinstance(up.get("sf_x"), dict) else "auto"
    c = EvalContract.from_checkpoint(extract_infer_checkpoint(up, weights=weights, validate=True))
    check(c.tactical_calc == 3 and c.tactical_calc_cap == cap, f"평가 계약: tactical_calc={c.tactical_calc}, cap={c.tactical_calc_cap}")


# ---------------------------------------------------------------- CLI

def upgrade_file(src: Path, dst: Path, cap: int, verify_frames: int = 64, force: bool = False, log=print) -> dict:
    src, dst = Path(src), Path(dst)
    check(src.resolve() != dst.resolve(), "입력과 출력이 같은 경로다")
    check(force or not dst.exists(), f"출력이 이미 있다: {dst} (--force 로 덮어쓴다)")
    check(verify_frames >= 3, "--verify-frames 는 3 이상(전투·비전투 프레임이 모두 필요하다)")
    blob = torch.load(src, map_location="cpu", weights_only=False)
    up, padded = upgrade_blob(blob, cap)
    for path, a, b in padded:
        log(f"  pad  {path}  {list(a)} -> {list(b)}")
    tmp = dst.with_name(dst.name + ".upgrading")
    try:
        torch.save(up, tmp)
        del up
        up = torch.load(tmp, map_location="cpu", weights_only=False)

        expected = {p for p, _, _ in padded} | {"config.model.tactical_calc", "config.tactical_calc_cap"}
        if "tactical_calc" in blob["config"]:
            expected.add("config.tactical_calc")
        if blob["config"].get("tactical_calc_cap") == cap:
            expected.discard("config.tactical_calc_cap")
        changed = diff_paths(blob, up)
        check(changed == expected, f"의도 밖 차이 {sorted(changed - expected)[:12]}, 빠진 변경 {sorted(expected - changed)[:12]}")
        for sec in WEIGHT_SECTIONS:
            if up.get(sec) is not None:
                t, o = up[sec][TARGET], blob[sec][TARGET]
                check(torch.equal(t[:, :W_OLD], o) and not t[:, W_OLD:].any(), f"{sec}.{TARGET}: 앞 16열 보존 또는 새 3열 0 위반")
        for key, sec in (("opt", "opt"), ("opt_sf", "opt_sf")):
            for path, _, _ in padded:
                if path.startswith(f"{sec}.state."):
                    _, _, pid, f = path.split(".")
                    t, o = up[key]["state"][int(pid)][f], blob[key]["state"][int(pid)][f]
                    check(torch.equal(t[:, :W_OLD], o) and not t[:, W_OLD:].any(), f"{path}: 앞 16열 보존 또는 새 3열 0 위반")
        log(f"[0] 잎 대조 통과: 바뀐 잎 {len(changed)}개(늘린 텐서 {len(padded)} + config), 나머지 비트 동일")

        fwd = verify_forward(blob, up, verify_frames)
        for sec, (n, d) in fwd.items():
            log(f"[1] forward {sec}: 출력 {n}종, {verify_frames}프레임, max_abs_diff = {d}")

        verify_contract(up, cap)
        log(f"[3] EvalContract 통과: tactical_calc=3, tactical_calc_cap={cap}")
        config, obs_format = blob["config"], int(blob["obs_format"])
        del blob, up

        step = verify_step(src, tmp, config, obs_format, verify_frames)
        log(f"[2] 재개 적재 일치: {', '.join(step['loaded'])} (version {step['version']})")
        log(f"[2] 1스텝: nan=0 inf=0, SF-Adam k {step['sf_k'][0]} -> {step['sf_k'][1]}, Muon sf_k {step['muon_k'][0]} -> {step['muon_k'][1]}")
        log(f"[2] 새 3열 |grad| 합 {['%.3e' % x for x in step['new_col_grad_abs_sum']]}, 스텝 뒤 |w| 최대 {step['new_col_weight_abs_max']:.3e}")
        log("[2] 새 3열을 뺀 파라미터·옵티마이저 상태 전부: tc=2 의 같은 스텝과 비트 동일")
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    log(f"저장: {dst}")
    return {"padded": padded, "changed": changed, "forward": fwd, "step": step}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="tactical_calc=2 풀 체크포인트(v*_full.pt, latest.pt)")
    ap.add_argument("dst", type=Path, help="쓸 tactical_calc=3 풀 체크포인트")
    ap.add_argument("--cap", type=int, default=P.TAC_CAP, help="tactical_calc_cap(턴 탐색 노드 상한, 기본 1024)")
    ap.add_argument("--verify-frames", type=int, default=64, help="검사에 쓰는 합성 프레임 수(기본 64)")
    ap.add_argument("--force", action="store_true", help="출력 파일이 있으면 덮어쓴다")
    a = ap.parse_args(argv)
    try:
        upgrade_file(a.src, a.dst, a.cap, a.verify_frames, a.force, log=lambda s: print(s, flush=True))
    except (UpgradeError, OS.OwnershipError) as e:
        print(f"실패(출력 파일을 만들지 않았다): {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
