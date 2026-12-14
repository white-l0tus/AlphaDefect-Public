"""Unit tests for sts2rl.ckpt_io.extract_infer_checkpoint."""
import pytest
import torch

pytestmark = pytest.mark.unit

from sts2eval.contract import ContractError, EvalContract
from sts2rl.ckpt_io import INFER_DROP_KEYS, extract_infer_checkpoint
from sts2rl.config import TrainConfig


def _sample_full_ckpt() -> dict:
    cfg = TrainConfig()
    cfg.character = "REGENT"
    cfg.obs_format = 27
    return {
        "version": 1000,
        "total_steps": 524_288_000,
        "obs_format": 27,
        "vocab_n": 2559,
        "catalog_version": "v0.115.0",
        "content_names": ["f0", "f1"],
        "config": cfg.to_dict(),
        "state": {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0])},
        "sf_x": {"w": torch.tensor([10.0, 20.0])},
        "ema": {"w": torch.tensor([5.0, 6.0])},
        "opt": {"state": {}},
        "muon": {"state": {}},
        "opt_surv": {"state": {}},
        "fh_opt": {"state": {}},
    }


def test_extract_sf_x_preserves_metadata_and_strips_optimizers():
    full = _sample_full_ckpt()
    out = extract_infer_checkpoint(full, weights="sf_x", validate=True)
    for k in INFER_DROP_KEYS:
        assert k not in out
    assert out["config"]["model"]["d"] == full["config"]["model"]["d"]
    assert out["obs_format"] == 27
    assert out["catalog_version"] == "v0.115.0"
    assert out["content_names"] == ["f0", "f1"]
    assert torch.equal(out["state"]["w"], torch.tensor([10.0, 20.0]))
    assert torch.equal(out["state"]["b"], torch.tensor([3.0]))
    # Ensure cloning isolates from source tensors
    out["state"]["w"].zero_()
    assert torch.equal(full["sf_x"]["w"], torch.tensor([10.0, 20.0]))
    contract = EvalContract.from_checkpoint(out)
    assert contract.character == "REGENT"
    assert contract.obs_format == 27


def test_extract_ema_state_and_auto():
    full = _sample_full_ckpt()
    out_ema = extract_infer_checkpoint(full, weights="ema")
    assert torch.equal(out_ema["state"]["w"], torch.tensor([5.0, 6.0]))
    out_state = extract_infer_checkpoint(full, weights="state")
    assert torch.equal(out_state["state"]["w"], torch.tensor([1.0, 2.0]))
    out_auto = extract_infer_checkpoint(full, weights="auto")
    assert torch.equal(out_auto["state"]["w"], torch.tensor([10.0, 20.0]))


def test_extract_missing_contract_metadata_raises():
    bad = _sample_full_ckpt()
    del bad["config"]
    with pytest.raises(ContractError):
        extract_infer_checkpoint(bad, weights="sf_x", validate=True)


def test_extract_missing_requested_weights_raises():
    full = _sample_full_ckpt()
    del full["sf_x"]
    with pytest.raises(KeyError):
        extract_infer_checkpoint(full, weights="sf_x")
