import subprocess
import pytest

from sts2env.env import EngineError
from sts2env.rust_collector import RustCollector

from tests.support.engine import cfg  # noqa: F401


@pytest.mark.integration
def test_unsupported_setting(cfg):
    cfg.luck_cv = True
    with pytest.raises(EngineError, match="luck_cv"):
        RustCollector(cfg, subprocess.DEVNULL)
