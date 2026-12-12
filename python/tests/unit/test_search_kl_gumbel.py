import pytest
import torch
from sts2rl.search_kl import gumbel_delta_target, gumbel_search_kl, paired_sigma

pytestmark = pytest.mark.unit


def test_paired_gate():
    d = torch.tensor([0.0, 0.5, 0.11, 0.5, 0.04])
    s = torch.tensor([0.0, 0.0, 0.01, 0.0, 0.02])
    n = torch.tensor([0, 7, 8, 8, 8])
    torch.testing.assert_close(
        paired_sigma(d, s, n), torch.tensor([0.0, 0.0, 1.0, 2.0, 0.0])
    )


@pytest.mark.parametrize("weight", [0.0, 0.3])
def test_delta_loss(weight):
    ref = torch.tensor(
        [[1.0, 0.0, -torch.inf], [2.0, 1.0, -torch.inf]], requires_grad=True
    )
    sigma = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], requires_grad=True)
    logits = ref.detach().clone().requires_grad_()
    aux = logits.detach().clone().requires_grad_()
    t, active = gumbel_delta_target(ref, sigma)
    assert active.tolist() == [True, False]
    assert t[0].argmax() == 1 and t[0, 2] == 0
    baseline = torch.softmax(logits.detach()[0, :2], -1)
    target = torch.softmax(torch.tensor([1.0, 2.0]), -1)
    soft = torch.softmax(torch.tensor([0.25, 0.5]), -1)
    expected = sum(
        (p * (p.log() - baseline.log())).sum() * w
        for p, w in [(target, 1.0), (soft, weight)]
    )
    loss = gumbel_search_kl(logits, ref, sigma, soft_logits=aux, soft_weight=weight)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert ref.grad is None and sigma.grad is None
    torch.testing.assert_close(logits.grad[0, :2], baseline - target)
    assert not logits.grad[1].any()
    assert (aux.grad is None) == (weight == 0)


def test_empty_gate():
    x = torch.tensor([[0.0, -torch.inf]], requires_grad=True)
    loss = gumbel_search_kl(x, x, torch.zeros_like(x))
    loss.backward()
    assert loss == 0 and not x.grad.any()
