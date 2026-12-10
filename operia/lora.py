"""Low-rank adaptation for a frozen PyTorch linear layer."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.):
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("Rank must fit both input and output widths")
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha/rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = (self.dropout(x) @ self.a.T) @ self.b.T
        return self.base(x) + self.scale*update

    def effective_weight(self):
        """Equivalent evaluation weight, with dropout disabled."""
        return self.base.weight + self.scale*(self.b @ self.a)
