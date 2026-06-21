"""Per-node multi-head Cross-Graph Attention (v2 of CGAT).

Upgrade vs SimpleCGAT (v1):
    - SimpleCGAT: 2 global scalars (one alpha for entire model).
    - PerNodeMultiHeadCGAT: each node has its own attention head per head over
      the two candidate representations {h_intra, h_inter}.  This lets a node
      that primarily benefits from cross-border information weigh h_inter
      high, while a node that doesn't care can ignore it.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PerNodeMultiHeadCGAT(nn.Module):
    """Per-node multi-head attention over two candidate embeddings.

    Inputs:
        query   : (B, N, H) -- usually the LSTM encoder output (pre-GNN)
        h_intra : (B, N, H) -- intra-graph GNN output
        h_inter : (B, N, H) -- inter-graph GNN output
    Output:
        fused : (B, N, H)
        alpha : (B, N, num_heads, 2)
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.h = num_heads
        self.d = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self._last_alpha: torch.Tensor | None = None

    def forward(self, query: torch.Tensor, h_intra: torch.Tensor, h_inter: torch.Tensor):
        B, N, H = query.shape

        q = self.q_proj(query).view(B, N, self.h, self.d)               # (B,N,h,d)

        # Stack two candidates along a "source" dim
        cand = torch.stack([h_intra, h_inter], dim=2)                   # (B,N,2,H)
        k = self.k_proj(cand).view(B, N, 2, self.h, self.d)              # (B,N,2,h,d)
        v = self.v_proj(cand).view(B, N, 2, self.h, self.d)              # (B,N,2,h,d)

        # Scores: each head, per node, vs each source -> (B,N,h,2)
        scores = torch.einsum("bnhd,bnshd->bnhs", q, k) / (self.d ** 0.5)
        alpha = torch.softmax(scores, dim=-1)                           # (B,N,h,2)

        # Weighted sum over the 2 sources -> (B,N,h,d)
        out = torch.einsum("bnhs,bnshd->bnhd", alpha, v)
        out = out.reshape(B, N, H)

        self._last_alpha = alpha.detach()
        return self.out_proj(out), alpha

    @torch.no_grad()
    def mean_alpha_per_node(self) -> torch.Tensor | None:
        """Return (N, 2) the avg attention to {intra, inter} over batch and heads from last forward."""
        if self._last_alpha is None:
            return None
        a = self._last_alpha.mean(dim=(0, 2))  # (N, 2)
        return a
