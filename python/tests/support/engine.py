"""Rust 수집기와 실엔진 학습 실행 환경."""
import os
from pathlib import Path
import pytest
from sts2env.rust_collector import DEFAULT_BIN  # noqa: F401
from sts2rl.config import TrainConfig


@pytest.fixture
def cfg(tmp_path):
    binary = Path(os.environ.get("STS2_RUST_BIN", DEFAULT_BIN))
    if not binary.is_file():
        pytest.skip("Pillar 1 fool-envd release build required")
    cfg = TrainConfig(run_dir=str(tmp_path), env_backend="rust", rust_bin=str(binary), character="FOOL",
                      actors=1, envs_per_actor=8, run_fraction=0.5, run_segment_steps=8,
                      boss_fraction=1.0, solver_share=0.0, route_summary=True, eval_runs=0,
                      learner_threads=1, actor_threads=1, epochs=1, batch_steps=64, minibatch=32)
    cfg.model.d, cfg.model.heads, cfg.model.layers = 32, 4, 1
    cfg.model.n_zones = 19
    cfg.model.cand_attn = cfg.model.unified_cand = cfg.model.cand_edge_bias = True
    cfg.model.obs_v26 = cfg.model.obs_v27 = True
    cfg.model.future_head = cfg.model.future_content = cfg.model.combat_aux = True
    return cfg


ROOT = Path(__file__).resolve().parents[3]
ENGINE_DLL = ROOT / "engine" / "Sts2Headless" / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"
DOTNET_HOME = Path(os.environ.get("STS2_DOTNET_HOME", Path.home() / ".dotnet9"))     # 放 dotnet 的目录（sts2env.env 认 ~/.dotnet/dotnet）
needs_engine = pytest.mark.skipif(not (ENGINE_DLL.exists() and (DOTNET_HOME / "dotnet").exists()), reason="没有引擎或 dotnet")


def _smoke_env(tmp_path: Path) -> dict:
    home = tmp_path / "home"; home.mkdir(exist_ok=True)
    if not (home / ".dotnet").exists():
        (home / ".dotnet").symlink_to(DOTNET_HOME)
    return dict(os.environ, HOME=str(home), PYTHONPATH=str(ROOT / "python"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")


SMOKE_ARGS = ["--actors", "2", "--envs-per-actor", "2", "--batch-steps", "384", "--minibatch", "128", "--epochs", "1",
              "--eval-runs", "0", "--collate-workers", "2", "--async-prep-proc", "true", "--save-every", "1000"]
