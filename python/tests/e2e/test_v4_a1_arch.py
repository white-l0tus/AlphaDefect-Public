"""v4 주력 아키텍처 A1(run10_v4a) = V4-A(교차 주의 메모리) + V4-B(유형별 수치 스템 + 공유 ID 표) + V4-D(공개 크리틱 종단 학습) + V4-E(생존 곡선 헤드).

  nice -n 15 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 python -m pytest -q python/tests/e2e/test_v4_a1_arch.py

검증 항목
  1. v4 플래그를 모두 끄면 v4 이전 코드(git 3304a20의 model.py)와 같은 시드에서 파라미터·출력이 비트 단위로 같다.
  2. V4-A, V4-B(typed_stem / shared_id_emb), V4-D, V4-E 개별 ON과 A1 번들 ON에서 전투·비전투 혼합 배치(메모리가 빈 행 포함)의
     순전파·역전파, 유한 기울기, BF16 autocast, 패딩 경로 ↔ 패킹 경로 일치, 실물 크기 파라미터 수(22.83M → ≈14.2M).
  3. run9_v3 교사 → A1 학생 교차 아키텍처 KL(train.build_teacher + combat_anchor_rows="all" 손실식).
  4. torch.compile(dynamic=True, fullgraph=True) 재컴파일 없음(CPU 패딩 경로, CUDA가 있으면 BF16 패킹 경로).
  5. train.survival_label 라벨과 학습기 통합(Rust 수집기 + CPU DDP 3랭크, 교사 KL·생존 손실 포함; 바이너리 없으면 건너뜀).
"""
from __future__ import annotations
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import pytest
import torch

from tests.support.architecture import (
    A1,
    RUN9,
    SMALL,
    _blob,
)

ROOT = Path(__file__).resolve().parents[3]
from sts2rl.model import ModelConfig, PolicyValueNet  # noqa: E402


@pytest.mark.e2e
@pytest.mark.parametrize("device", ["cpu"])
def test_rust_ddp_a1_teacher_survival(tmp_path, device):
    """학습기 통합(바이너리 있을 때): Rust 수집기 + CPU DDP 3랭크로 A1 학생을 스크래치 학습, run9 구조 교사 KL(all), 생존 손실, 공개 크리틱 종단 학습.
    약 20 버전 동안 NaN 건너뜀 0, 손실 유한, 생존 라벨 손실이 기록되는지 확인한다.
    생존 갱신은 끝난 런 8개부터 돈다. env 8개 × 런 상한 400스텝이므로 3,200스텝을 넘겨야(192 × 20) 부하와 무관하게 8개가 끝난다."""
    from tests.support.engine import DEFAULT_BIN
    from sts2rl.config import TrainConfig
    binary = Path(os.environ.get("STS2_RUST_BIN", DEFAULT_BIN))
    if not binary.is_file():
        pytest.skip("Pillar 1 fool-envd release build required")
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), env_backend="rust", rust_bin=str(binary), character="FOOL",
                      actors=1, envs_per_actor=8, run_fraction=1.0, run_segment_steps=8, boss_fraction=0.0, solver_share=0.0,
                      route_summary=True, eval_runs=0, learner_threads=1, actor_threads=1, epochs=1, batch_steps=192, minibatch=96,
                      total_steps=192 * 20, learner_device="cpu,cpu,cpu", pub_val_coef=0.25, survival_coef=0.1,
                      combat_anchor_coef=0.1, combat_anchor_rows="all", max_steps_run=400)
    for k, v in {**SMALL, **RUN9, **A1, "heads": 4, "layers": 2, "xmem_layers": (0, 1)}.items():
        setattr(cfg.model, k, v)
    teacher_cfg = ModelConfig(**{**SMALL, **RUN9, "heads": 4, "layers": 2})
    torch.manual_seed(0)
    teacher = PolicyValueNet(teacher_cfg)
    tpath = tmp_path / "teacher.pt"
    torch.save(_blob(teacher), tpath)
    cfg.combat_anchor_ckpt = str(tpath)
    (tmp_path / "run").mkdir()
    cpath = tmp_path / "run" / "config.json"
    cpath.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TORCH_NUM_THREADS="1")
    r = subprocess.run([sys.executable, str(ROOT / "python/train_defect.py"), "--config", str(cpath)], cwd=str(ROOT / "python"),
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    logs = [json.loads(row) for row in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    # 배치는 batch_steps 를 넘길 수 있어 총 스텝을 채우는 버전 수는 부하에 따라 조금 줄어든다
    assert [row["version"] for row in logs] == list(range(1, len(logs) + 1)) and len(logs) >= 10
    for row in logs:
        assert row["nan_skipped"] == 0
        assert all(math.isfinite(row[k]) for k in ("loss_v", "loss_pi", "loss_v_pub"))
    assert any("loss_surv_ms" in row for row in logs)
    for row in logs:
        if "loss_surv_ms" in row:
            assert math.isfinite(row["loss_surv_ms"]) and math.isfinite(row["loss_surv_floor"])
    blob = torch.load(tmp_path / "run" / "latest.pt", weights_only=False)
    assert any(k.startswith("xm_") for k in blob["state"]) and "sid_emb.weight" in blob["state"]
    assert "id_emb.weight" not in blob["state"]


@pytest.mark.e2e
def test_engine_ddp_a1_teacher_survival_resume(tmp_path):
    """학습기 통합(C# 엔진): A1 학생 스크래치 + v4 이전 구조 교사 KL(combat_anchor_rows="all") + 생존 손실 + 공개 크리틱 종단 학습,
    CPU DDP 2랭크, Muon + 스케줄프리 Adam/Muon + EMA(실전 옵티마이저 구성). 2 버전 학습 후 재시작해 1 버전 더(옵티마이저 그룹 정렬·검사점 왕복)."""
    from tests.support.batches import _log_lines
    from tests.support.engine import SMOKE_ARGS, _smoke_env, ENGINE_DLL, DOTNET_HOME
    if not (ENGINE_DLL.exists() and (DOTNET_HOME / "dotnet").exists()):
        pytest.skip("没有引擎或 dotnet")
    common = dict(d=64, layers=2, heads=4, public_value_head=True, unified_cand=True, cand_attn=True, cand_attn_cross=False,
                  cand_edge_bias=True, cand_zero_sum=True)
    torch.manual_seed(0)
    teacher = PolicyValueNet(ModelConfig(**common))
    tpath = tmp_path / "teacher.pt"
    torch.save(_blob(teacher), tpath)
    cfg = {"learner_device": "cpu,cpu", "learner_threads": 1, "optimizer": "muon", "sf_adam": True, "sf_muon": True, "ema_decay": 0.9,
           "pub_val_coef": 0.25, "survival_coef": 0.1, "combat_anchor_coef": 1.0, "combat_anchor_rows": "all",
           "combat_anchor_until": 50, "combat_anchor_ckpt": str(tpath), "run_fraction": 1.0, "max_steps_run": 300,
           "model": dict(common, xmem_attn=True, xmem_layers=[0, 1], typed_stem=True, shared_id_emb=True, survival_head=True,
                         pub_val_stop_grad=False)}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    run_dir = tmp_path / "run"
    env = _smoke_env(tmp_path)
    # 재개 시 생존 버퍼가 비므로 각 첫 배치에도 완료 런 8개 이상이 필요하다.
    batch_steps = 768
    for total in (batch_steps * 2, batch_steps * 3):
        p = subprocess.run([sys.executable, "-m", "sts2rl.train", "--config", str(config), *SMOKE_ARGS, "--batch-steps", str(batch_steps),
                            "--async-prep-proc", "false",
                            "--run-dir", str(run_dir), "--total-steps", str(total)],
                           cwd=ROOT / "python", env=env, capture_output=True, text=True, timeout=900)
        assert p.returncode == 0, (p.stdout + p.stderr)[-6000:]
    out = p.stdout
    assert "战斗锚定" in out and "unified_cand=True" in out
    logs = _log_lines(run_dir)
    assert len(logs) >= 3 and logs[-1]["version"] >= 3
    for row in logs:
        assert row["nan_skipped"] == 0
        assert all(math.isfinite(row[k]) for k in ("loss_v", "loss_pi", "loss_v_pub"))
        assert "surv_n" in row and math.isfinite(row["loss_surv_ms"]) and math.isfinite(row["loss_surv_floor"])
    print("surv_n", [r["surv_n"] for r in logs], "loss_surv_ms", [round(r["loss_surv_ms"], 4) for r in logs],
          "loss_v_pub", [round(r["loss_v_pub"], 4) for r in logs], "versions", [r["version"] for r in logs])
    blob = torch.load(run_dir / "latest.pt", weights_only=False)
    st = blob["state"]
    assert "sid_emb.weight" in st and "id_emb.weight" not in st and any(k.startswith("xm_read.") for k in st)
    assert any(k.startswith("ts_") for k in st) and any(k.startswith("surv_head.") for k in st)
    assert all(torch.isfinite(v).all() for v in st.values() if v.is_floating_point())
