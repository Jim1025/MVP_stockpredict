"""Visualize PerNodeCGAT mean attention per node (v2 only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.io import ensure_dir, load_yaml, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    results_dir = resolve(cfg["paths"]["results_dir"])
    figs_dir = ensure_dir(resolve(cfg["paths"]["figs_dir"]))
    detail = results_dir / "per_seed"

    # load node labels
    import json as _json
    meta = _json.loads((resolve(cfg["paths"]["windows_dir"]) / "meta.json").read_text())
    node_labels = meta["node_labels"]
    N = len(node_labels)
    K = N // 2

    for variant in ["B3v2_Inter_pair", "B3v2_Inter_union", "B3v2_Inter_corr"]:
        p = detail / f"{variant}_seed0_mean_alpha.json"
        if not p.exists():
            print(f"missing {p}")
            continue
        data = json.loads(p.read_text())
        arr = np.array(data["per_node"])  # (N, 2)
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(N)
        ax.bar(x - 0.2, arr[:, 0], 0.4, label="α_intra", color="#1f77b4")
        ax.bar(x + 0.2, arr[:, 1], 0.4, label="α_inter", color="#ff7f0e")
        ax.set_xticks(x)
        ax.set_xticklabels(node_labels, rotation=45, ha="right", fontsize=8)
        ax.axvline(K - 0.5, color="grey", linestyle="--", alpha=0.5)
        ax.text(K / 2 - 0.5, 1.02, "TW nodes", ha="center", fontsize=9)
        ax.text(K + K / 2 - 0.5, 1.02, "ADR nodes", ha="center", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("mean attention weight")
        ax.set_title(f"{variant}: per-node PerNodeCGAT attention")
        ax.legend()
        fig.tight_layout()
        out = figs_dir / f"node_alpha_{variant}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
