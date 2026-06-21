"""Simplified CGAT: softmax-weighted sum of {h_intra, h_inter}."""
from __future__ import annotations

import torch
import torch.nn as nn


class SimpleCGAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2))  # softmax → uniform 0.5/0.5 init

    def forward(self, h_intra: torch.Tensor, h_inter: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.logits, dim=0)
        return alpha[0] * h_intra + alpha[1] * h_inter

    @torch.no_grad()
    def alpha(self) -> torch.Tensor:
        return torch.softmax(self.logits.detach(), dim=0)
