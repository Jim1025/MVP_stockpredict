"""B2 IntraOnlyGNN and B3 InterIntraGNN."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.encoders import NodeLSTMEncoder
from src.models.fusion import SimpleCGAT
from src.models.fusion_v2 import PerNodeMultiHeadCGAT
from src.models.gnn_layers import GraphBlock


class IntraOnlyGNN(nn.Module):
    name = "B2_IntraGNN"
    is_torch_module = True

    def __init__(self, in_features: int, hidden_dim: int, output_dim: int = 1,
                 lstm_dropout: float = 0.2, gnn_dropout: float = 0.3):
        super().__init__()
        self.output_dim = output_dim
        self.encoder = NodeLSTMEncoder(in_features, hidden_dim, num_layers=1, dropout=lstm_dropout)
        self.gnn_intra = GraphBlock(hidden_dim, dropout=gnn_dropout)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index_intra: torch.Tensor, edge_index_inter=None):
        h = self.encoder(x)                                 # (B, N, H)
        h_intra = self.gnn_intra(h, edge_index_intra)       # (B, N, H)
        y = self.head(h_intra)                              # (B, N, output_dim)
        if self.output_dim == 1:
            y = y.squeeze(-1)
        return y


class InterIntraGNN(nn.Module):
    name = "B3_InterIntra"
    is_torch_module = True

    def __init__(self, in_features: int, hidden_dim: int, output_dim: int = 1,
                 lstm_dropout: float = 0.2, gnn_dropout: float = 0.3):
        super().__init__()
        self.output_dim = output_dim
        self.encoder = NodeLSTMEncoder(in_features, hidden_dim, num_layers=1, dropout=lstm_dropout)
        self.gnn_intra = GraphBlock(hidden_dim, dropout=gnn_dropout)
        self.gnn_inter = GraphBlock(hidden_dim, dropout=gnn_dropout)
        self.fusion = SimpleCGAT()
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index_intra: torch.Tensor, edge_index_inter: torch.Tensor):
        h = self.encoder(x)                                 # (B, N, H)
        h_intra = self.gnn_intra(h, edge_index_intra)       # (B, N, H)
        h_inter = self.gnn_inter(h, edge_index_inter)       # (B, N, H)
        h_fused = self.fusion(h_intra, h_inter)             # (B, N, H)
        y = self.head(h_fused)                              # (B, N, output_dim)
        if self.output_dim == 1:
            y = y.squeeze(-1)
        return y

    @torch.no_grad()
    def alpha(self) -> torch.Tensor:
        return self.fusion.alpha()


class InterIntraGNNv2(nn.Module):
    """v2: per-node multi-head CGAT fusion + residual + LayerNorm."""

    name = "B3v2_InterIntra"
    is_torch_module = True

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        output_dim: int = 1,
        num_heads: int = 4,
        lstm_dropout: float = 0.2,
        gnn_dropout: float = 0.3,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.encoder = NodeLSTMEncoder(in_features, hidden_dim, num_layers=1, dropout=lstm_dropout)
        self.gnn_intra = GraphBlock(hidden_dim, dropout=gnn_dropout)
        self.gnn_inter = GraphBlock(hidden_dim, dropout=gnn_dropout)
        self.fusion = PerNodeMultiHeadCGAT(hidden_dim, num_heads=num_heads)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, edge_index_intra: torch.Tensor, edge_index_inter: torch.Tensor):
        h_enc = self.encoder(x)                                 # (B, N, H)
        h_intra = self.gnn_intra(h_enc, edge_index_intra)       # (B, N, H)
        h_inter = self.gnn_inter(h_enc, edge_index_inter)       # (B, N, H)
        fused, _ = self.fusion(h_enc, h_intra, h_inter)         # (B, N, H)
        fused = self.norm(fused + h_enc)                        # residual + LN
        y = self.head(fused)                                    # (B, N, output_dim)
        if self.output_dim == 1:
            y = y.squeeze(-1)
        return y

    @torch.no_grad()
    def mean_alpha_per_node(self):
        return self.fusion.mean_alpha_per_node()
