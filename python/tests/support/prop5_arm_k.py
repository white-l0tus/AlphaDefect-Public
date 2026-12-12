"""prop5_arm_k 공용 테스트 도구."""
from __future__ import annotations

import json
import signal

import numpy as np
import torch

from sts2rl import train as T  # noqa: E402
from sts2rl.features import Ragged  # noqa: E402
from tests.support.batches import PREP_KW, ListSource, _common, _log_lines, make_items  # noqa: E402
from tests.support.models import varied_frame  # noqa: E402


# ---------------------------------------------------------------- prep: 꺼짐 비트 동일 · 적격 판정

def _items(seed=3, n_groups=60, n_combat=120):
    """pmax 를 0.5 / 0.985 / 0.99 / 1.0 중에서 뽑아 붙인다(일부 궤적은 구 액터처럼 pmax 키 없음 → NaN)."""
    items = make_items(seed, version=10, n_groups=n_groups, n_combat=n_combat)
    rng = np.random.default_rng(seed + 100)
    for _, _, it in items:
        if rng.random() < 0.75:
            it["pmax"] = rng.choice(np.array([0.5, 0.985, 0.99, 1.0], np.float32), it["len"])
    return items


def _prep(cfg, seed=3, n_batches=1, version=10, **kw):
    items = _items(seed)
    st, src = T.PrepState(), ListSource(items)
    return [T.collect_and_prep(st, src, version + i, cfg, **{**PREP_KW, **kw}) for i in range(n_batches)]


def _rng_sig():
    s = np.random.get_state()
    return s[1].copy(), s[2]


# ---------------------------------------------------------------- 실제 train.main: 손실·그래디언트·KL·스텝 수·DDP

N_ROWS = 96


def _model_cfg():
    return {"d": 64, "heads": 4, "layers": 1, "unified_cand": True, "cand_attn": True, "cand_attn_cross": False, "cand_edge_bias": True,
            "cand_zero_sum": True, "combat_aux": True, "future_head": True, "public_value_head": True, "value_hl": True, "public_value_hl": True}


class Replay:
    """train.collect_and_prep 의 대역: 같은 전투 궤적을 매번 새로 만들어 진짜 collect_and_prep 에 먹인다. draw 로 prep 에 넘기는 버전을 바꿔 드롭 마스크만 달리한다."""

    def __init__(self, collect, n=N_ROWS, pmax_mode="mixed"):
        self.collect, self.n, self.pmax_mode, self.draw, self.versions = collect, n, pmax_mode, 0, []

    def __call__(self, st, src, version, cfg, **kwargs):
        n = self.n
        rng = np.random.default_rng(49)
        modes = np.full(n, T.MODE_COMBAT)
        item = {"mode": T.MODE_COMBAT, "slot": None, "stuck": 0, "win": True,
                "ragged": Ragged.from_obs([varied_frame(2 + i % 5, i) for i in range(n)], modes), "macro": np.zeros(n, bool), "hp_delta": -0.2}
        v = version + self.draw
        _common(rng, item, n, v, cfg.model.fh_dims)
        item["vers"].fill(v)
        item["forced"].fill(False)
        item["forced"][5] = item["forced"][40] = True
        item.pop("det", None)
        item.pop("phi_label", None)
        item.pop("wp", None)
        item["logp_mu"] = item["logp"].copy()
        item["fh_m"][:] = np.arange(n) % 3 != 0
        item["rewards"] = item["rewards"] + np.float32(0.05)      # 보상 표류: 리턴이 스텝 위치에 따라 크게 달라진다
        if self.pmax_mode == "mixed":        # 앞쪽 절반은 확신(0.99), 뒤쪽 절반은 아님(0.6): 적격 여부가 리턴·가치 잔차와 상관 → 가중을 빼먹으면 손실·그래디언트가 크게 편향된다
            item["pmax"] = np.where(np.arange(n) < n // 2, 0.99, 0.6).astype(np.float32)
        elif self.pmax_mode == "none_eligible":
            item["pmax"] = np.full(n, 0.9, np.float32)
        self.versions.append(v)
        return self.collect(st, ListSource([("traj", 0, item)]), v, cfg, **kwargs)


def _main_config(n=N_ROWS, **extra):
    return {"actors": 0, "eval_runs": 0, "learner_threads": 1, "batch_steps": n, "total_steps": 1, "minibatch": n, "grad_accum": 1, "epochs": 1,
            "target_kl": 1e9, "sf_adam": True, "sf_muon": True, "optimizer": "muon", "muon_lr": 1e-4, "lr": 1e-4, "fh_coef": 0.2, "fh_lr": 1e-4,
            "co_heads": True, "max_policy_lag": 0, "model": _model_cfg(), **extra}


def _run_main(tmp_path, monkeypatch, config, device="cpu", draw=0, pmax_mode="mixed", capture=None, n=N_ROWS, name="run"):
    """진짜 train.main 을 한 버전 돌리고 (마지막 로그, 체크포인트, 첫 미니배치의 원 그래디언트)를 돌려준다."""
    replay = Replay(_REAL_COLLECT, n=n, pmax_mode=pmax_mode)
    replay.draw = draw
    monkeypatch.setattr(T, "collect_and_prep", replay)
    monkeypatch.setattr(T, "start_sampler", lambda *a: None)
    grads = []
    real_step = _REAL_STEP

    def spy(net, opt, max_norm, own_clip, **kw):
        if not grads:
            grads.append({k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None})
        out = real_step(net, opt, max_norm, own_clip, **kw)
        spy.last_gn, spy.last_bad_host = real_step.last_gn, real_step.last_bad_host
        return out

    monkeypatch.setattr(T, "guarded_step", spy)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    run_dir = tmp_path / name
    handler = signal.getsignal(signal.SIGTERM)
    rng_state = np.random.get_state()
    try:
        np.random.seed(9876)
        T.main(["--config", str(path), "--learner-device", device, "--run-dir", str(run_dir)])
    finally:
        signal.signal(signal.SIGTERM, handler)
        np.random.set_state(rng_state)
    log = _log_lines(run_dir)[-1]
    blob = torch.load(run_dir / "latest.pt", weights_only=False)
    return log, blob, grads[0] if grads else None


_REAL_COLLECT = T.collect_and_prep
_REAL_STEP = T.guarded_step
