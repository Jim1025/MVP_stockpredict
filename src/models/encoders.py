"""Node-wise time-series encoder.

Input:  (B, N, L, F)
Output: (B, N, H)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class NodeLSTMEncoder(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.post_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        x = x.reshape(B * N, L, F)
        out, (h, c) = self.lstm(x)
        h_last = h[-1]                              # (B*N, H)
        h_last = self.post_dropout(h_last)
        return h_last.reshape(B, N, -1)             # (B, N, H)
