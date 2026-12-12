"""public_value_hl 공용 테스트 도구."""
import torch


def assert_identical(before, after):
    """중첩된 옵티마이저 상태에서 텐서의 부호 비트와 카운터까지 비교한다."""
    if isinstance(before, torch.Tensor):
        assert before.shape == after.shape and before.dtype == after.dtype
        assert torch.equal(before.contiguous().reshape(-1).view(torch.uint8),
                           after.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            assert_identical(before[key], after[key])
    elif isinstance(before, (list, tuple)):
        for a, b in zip(before, after, strict=True):
            assert_identical(a, b)
    else:
        assert before == after
