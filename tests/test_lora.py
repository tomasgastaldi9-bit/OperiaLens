import torch
from torch import nn

from operia.lora import LoRALinear


def test_low_rank_identity_merge_dimensions_and_gradient():
    torch.manual_seed(91)
    base = nn.Linear(6, 5)
    x = torch.randn(4, 6)
    before = base(x).detach()
    layer = LoRALinear(base, rank=2, alpha=4, dropout=.1)
    assert tuple(layer.a.shape) == (2, 6) and tuple(layer.b.shape) == (5, 2)
    assert sum(p.numel() for p in layer.parameters() if p.requires_grad) == 22
    torch.testing.assert_close(layer(x), before)
    layer(x).square().sum().backward()
    assert base.weight.grad is None and layer.b.grad.norm() > 0
    assert layer.a.grad.norm() == 0
    with torch.no_grad():
        layer.b.add_(layer.b.grad, alpha=.001)
    layer.eval()
    torch.testing.assert_close(layer(x), nn.functional.linear(x, layer.effective_weight(), base.bias))
