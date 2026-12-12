"""sts2eval_rust_driver 공용 테스트 도구."""
from sts2eval.policy import PolicyRunner
from tests.support.checkpoints import write_ckpt
from tests.support.architecture import net_of


def policy(tmp_path, arch, precision="fp32_strict"):
    path = tmp_path / "model.pt"
    write_ckpt(path, net_of(**arch))
    return PolicyRunner.from_checkpoint(path, precision=precision)
