"""Single-graph GNN block: GCNConv -> ReLU -> dropout.

Operates on (B, N, H) per-batch features with a SHARED edge_index across the batch.
PyG GCNConv expects (num_nodes, H); we loop or batch via block-diagonal merge.
For a fixed small graph we can simply iterate the batch (B is moderate, N is small),
which is clearer and avoids accidental edge_index reuse bugs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GraphBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.conv = GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """x: (B, N, H), edge_index: (2, E) -- same graph for whole batch."""
        if edge_index.numel() == 0:
            # No edges: GCNConv with self loops still works (identity-ish).
            edge_index = torch.empty((2, 0), dtype=torch.long, device=x.device)
        B, N, H = x.shape
        outs = []
        for b in range(B):
            h = self.conv(x[b], edge_index)
            outs.append(h)
        h = torch.stack(outs, dim=0)               # (B, N, H)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h
