"""Training loop with early stopping; loss computed on TW nodes only.

Supports both regression (MSE) and classification (CrossEntropy) via TaskSpec.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.task import TaskSpec
from src.train.dataset import WindowDataset
from src.train.metrics import (
    aggregate_metrics,
    per_node_classification_metrics,
    per_node_regression_metrics,
)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    batch_size: int = 32
    early_stopping_patience: int = 10
    device: str = "cpu"


@dataclass
class TrainResult:
    best_val_loss: float
    test_metrics: dict[str, float]
    test_per_node: dict[str, np.ndarray]
    history: list[dict] = field(default_factory=list)
    alpha_history: list[list[float]] = field(default_factory=list)
    primary_metric: str = "MSE"

    # back-compat alias
    @property
    def best_val_mse(self) -> float:
        return self.best_val_loss


def _tw_loss_mask(N: int, K: int, device) -> torch.Tensor:
    mask = torch.zeros(N, dtype=torch.bool, device=device)
    mask[:K] = True
    return mask


def _compute_loss(yhat: torch.Tensor, y: torch.Tensor, tw_mask: torch.Tensor,
                  task: TaskSpec, criterion) -> torch.Tensor:
    """yhat: regression -> (B, N), classification -> (B, N, C).
    y: regression -> (B, N) float, classification -> (B, N) long."""
    if task.loss_kind == "mse":
        return criterion(yhat[:, tw_mask], y[:, tw_mask])
    # classification: gather TW nodes, reshape to (B*K, C) and (B*K,)
    B, N = y.shape
    yhat_tw = yhat[:, tw_mask, :]                     # (B, K, C)
    y_tw = y[:, tw_mask]                              # (B, K)
    logits = yhat_tw.reshape(-1, task.num_classes)    # (B*K, C)
    target = y_tw.reshape(-1).long()                  # (B*K,)
    return criterion(logits, target)


def _predict_all(
    model: nn.Module | None,
    is_torch: bool,
    naive,
    loader: DataLoader,
    edge_intra: torch.Tensor | None,
    edge_inter: torch.Tensor | None,
    device: str,
    task: TaskSpec,
):
    """Returns y_true (T, N) and y_pred (T, N) for regression, or
    y_pred_class (T, N) int for classification."""
    preds, trues = [], []
    if is_torch:
        model.eval()
        with torch.no_grad():
            for X, y in loader:
                X = X.to(device)
                yhat = model(X, edge_index_intra=edge_intra, edge_index_inter=edge_inter)
                if task.loss_kind == "ce":
                    pred = yhat.argmax(dim=-1).cpu().numpy()   # (B, N) int
                else:
                    pred = yhat.cpu().numpy()
                preds.append(pred)
                trues.append(y.numpy())
    else:
        for X, y in loader:
            yhat = naive.predict(X.numpy())
            preds.append(yhat)
            trues.append(y.numpy())
    return np.concatenate(trues, axis=0), np.concatenate(preds, axis=0)


def _compute_metrics(y_true, y_pred, task: TaskSpec, K: int):
    if task.loss_kind == "ce":
        per_node = per_node_classification_metrics(y_true.astype(np.int64), y_pred.astype(np.int64),
                                                    num_classes=task.num_classes)
    else:
        per_node = per_node_regression_metrics(y_true, y_pred)
    agg = aggregate_metrics(per_node, node_idx_subset=list(range(K)))
    return per_node, agg


def train_torch_model(
    model: nn.Module,
    train_ds: WindowDataset,
    val_ds: WindowDataset,
    test_ds: WindowDataset,
    edge_intra: torch.Tensor | None,
    edge_inter: torch.Tensor | None,
    K: int,
    cfg: TrainConfig,
    task: TaskSpec,
    alpha_callback: Callable[[], list[float]] | None = None,
) -> TrainResult:
    device = cfg.device
    model = model.to(device)
    N = train_ds.X.shape[1]
    tw_mask = _tw_loss_mask(N, K, device=device)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    if edge_intra is not None:
        edge_intra = edge_intra.to(device)
    if edge_inter is not None:
        edge_inter = edge_inter.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss() if task.loss_kind == "ce" else nn.MSELoss()

    best_val = float("inf")
    best_state = None
    patience = 0
    history: list[dict] = []
    alpha_history: list[list[float]] = []

    for epoch in range(cfg.epochs):
        model.train()
        train_losses = []
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            yhat = model(X, edge_index_intra=edge_intra, edge_index_inter=edge_inter)
            loss = _compute_loss(yhat, y, tw_mask, task, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        # val
        y_true_v, y_pred_v = _predict_all(model, True, None, val_loader, edge_intra, edge_inter,
                                            device, task)
        if task.loss_kind == "ce":
            # val loss = classification error rate on TW nodes (lower better, for early-stopping)
            tw_correct = (y_true_v[:, :K] == y_pred_v[:, :K]).mean()
            val_loss = 1.0 - float(tw_correct)
        else:
            val_loss = float(((y_true_v[:, :K] - y_pred_v[:, :K]) ** 2).mean())
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if alpha_callback is not None:
            alpha_history.append(alpha_callback())

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # test
    y_true_t, y_pred_t = _predict_all(model, True, None, test_loader, edge_intra, edge_inter,
                                        device, task)
    per_node, test_metrics = _compute_metrics(y_true_t, y_pred_t, task, K)
    primary = "accuracy" if task.loss_kind == "ce" else "MSE"

    return TrainResult(
        best_val_loss=best_val,
        test_metrics=test_metrics,
        test_per_node={k: v.tolist() for k, v in per_node.items()},
        history=history,
        alpha_history=alpha_history,
        primary_metric=primary,
    )


def evaluate_naive(naive, test_ds: WindowDataset, K: int, task: TaskSpec) -> TrainResult:
    loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    y_true, y_pred = _predict_all(None, False, naive, loader, None, None, "cpu", task)
    per_node, test_metrics = _compute_metrics(y_true, y_pred, task, K)
    primary = "accuracy" if task.loss_kind == "ce" else "MSE"
    return TrainResult(
        best_val_loss=float("nan"),
        test_metrics=test_metrics,
        test_per_node={k: v.tolist() for k, v in per_node.items()},
        primary_metric=primary,
    )
