"""Build intra / inter graphs from a (N, N) correlation matrix.

Node order convention (set by data pipeline):
    0 .. K-1  : TW nodes (one per pair)
    K .. 2K-1 : ADR nodes (one per pair, same pair index)
"""
from __future__ import annotations

import numpy as np
import torch


def _to_edge_index(adj: np.ndarray) -> torch.Tensor:
    """adj: (N, N) bool. Returns edge_index (2, E) long (no self-loops here)."""
    src, dst = np.where(adj)
    return torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)


def _symmetric_threshold(C: np.ndarray, theta: float, use_abs: bool) -> np.ndarray:
    """Return boolean adjacency (no self loops)."""
    M = np.abs(C) if use_abs else C
    A = M > theta
    np.fill_diagonal(A, False)
    return A


def _topk_fallback(C: np.ndarray, k: int) -> np.ndarray:
    """For each row, keep top-k off-diagonal neighbors by |corr|."""
    N = C.shape[0]
    M = np.abs(C).copy()
    np.fill_diagonal(M, -np.inf)
    A = np.zeros_like(M, dtype=bool)
    for i in range(N):
        idx = np.argpartition(-M[i], k)[:k]
        A[i, idx] = True
    A = A | A.T  # symmetrize
    np.fill_diagonal(A, False)
    return A


def build_intra(
    C: np.ndarray,
    node_slice: slice,
    theta: float,
    use_abs: bool = True,
    topk_fallback: int = 2,
) -> torch.Tensor:
    """Build an intra-market subgraph; edges live in the full (N,N) frame."""
    N = C.shape[0]
    sub = C[node_slice, node_slice]
    A_sub = _symmetric_threshold(sub, theta, use_abs)
    avg_deg = A_sub.sum(axis=1).mean()
    if avg_deg < 1.0:
        print(f"  [build_intra] avg_deg={avg_deg:.2f} < 1, applying top-k={topk_fallback} fallback")
        A_sub = _topk_fallback(sub, k=topk_fallback)

    full = np.zeros((N, N), dtype=bool)
    full[node_slice, node_slice] = A_sub
    return _to_edge_index(full)


def build_inter_corr(
    C: np.ndarray,
    tw_slice: slice,
    adr_slice: slice,
    theta: float,
    use_abs: bool = True,
) -> torch.Tensor:
    """Cross-market edges from correlation threshold."""
    N = C.shape[0]
    cross = C[tw_slice, adr_slice]
    M = np.abs(cross) if use_abs else cross
    A_cross = M > theta
    full = np.zeros((N, N), dtype=bool)
    full[tw_slice, adr_slice] = A_cross
    full[adr_slice, tw_slice] = A_cross.T
    return _to_edge_index(full)


def build_inter_pair(K: int, N: int) -> torch.Tensor:
    """K pairs: edge between TW node i and ADR node K+i."""
    src, dst = [], []
    for i in range(K):
        src += [i, K + i]
        dst += [K + i, i]
    return torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)


def merge_edges(*edge_indices: torch.Tensor) -> torch.Tensor:
    """Union edges (drop duplicates)."""
    if not edge_indices:
        return torch.zeros((2, 0), dtype=torch.long)
    e = torch.cat(edge_indices, dim=1)
    pairs = e.t().tolist()
    seen = set()
    keep = []
    for s, d in pairs:
        key = (s, d)
        if key in seen:
            continue
        seen.add(key)
        keep.append([s, d])
    if not keep:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor(keep, dtype=torch.long).t().contiguous()


def graph_stats(edge_index: torch.Tensor, N: int, name: str = "") -> dict:
    E = edge_index.shape[1]
    deg = np.zeros(N, dtype=np.int64)
    for s in edge_index[0].tolist():
        deg[s] += 1
    avg = float(deg.mean()) if N > 0 else 0.0
    print(f"  {name:20s} N={N} E={E} avg_deg={avg:.2f} deg_min={deg.min()} deg_max={deg.max()}")
    return {"name": name, "N": N, "E": E, "avg_deg": avg}
