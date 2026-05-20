"""
Paper Fig. 4 — AUC trajectory across rounds at the three regimes.

Visualizes Table 2 (paper §7.3): clean / cancellation / destructive / deeply destructive
trajectories over 30 federated rounds. The "money shot" showing the empirical signature
of Theorem 3.1's regime classification dynamically.

Output: results/fig4_auc_trajectory.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"


def _read_traj(path):
    return json.load(open(path))["result"]["auc_trajectory"]


def main():
    base = RESULTS / "pareto-merged-anti_drift"
    # clean baseline (no attack) — pull from W1 matrix
    clean = None
    matrix_dir = next(RESULTS.glob("matrix-lstmae-*"), None)
    if matrix_dir is not None:
        for f in matrix_dir.glob("cell-*-fedavg-none*.json"):
            d = json.load(open(f))["result"]
            if "auc_trajectory" in d:
                clean = d["auc_trajectory"]
                break

    targets = {
        0.5: ("C2", "stealth-ineffective ($\\varepsilon=0.5$)"),
        2.0: ("C2", "stealth-ineffective ($\\varepsilon=2$)"),
        5.0: ("C0", "cancellation ($\\varepsilon=5=\\varepsilon_{\\mathrm{crit}}$)"),
        10.0: ("C3", "destructive ($\\varepsilon=10$)"),
        20.0: ("C4", "deep destructive ($\\varepsilon=20$)"),
    }
    trajs = {}
    for p in sorted(base.glob("cell-*.json")):
        d = json.load(open(p))["result"]
        if d.get("is_clean"):
            continue
        eps = d["epsilon"]
        if eps in targets:
            trajs[eps] = d["auc_trajectory"]

    fig, ax = plt.subplots(figsize=(7.0, 3.4))

    # Clean baseline
    if clean is not None:
        rounds = np.arange(1, len(clean) + 1)
        ax.plot(rounds, clean, color="black", linewidth=2.0, linestyle=":",
                label=f"clean (no attack)", alpha=0.7)

    for eps in sorted(trajs.keys()):
        color, label = targets[eps]
        ls = "-" if eps in (5.0, 10.0, 20.0) else "--"
        rounds = np.arange(1, len(trajs[eps]) + 1)
        ax.plot(rounds, trajs[eps], color=color, linestyle=ls, linewidth=1.7,
                marker="o", markersize=3, label=label)

    ax.axhline(0.762, color="gray", linewidth=0.8, linestyle="-.", alpha=0.6,
               label="random-init AUC ($\\approx 0.762$)")
    ax.axhline(0.5, color="C3", linewidth=0.6, linestyle=":", alpha=0.5,
               label="random AUC ($0.5$)")

    ax.set_xlabel("federated round $t$")
    ax.set_ylabel("global AUC")
    ax.set_title("AUC trajectory across rounds (FedAvg + anti-drift, SMD, $\\alpha = 0.2$)")
    ax.set_ylim(0.32, 0.82)
    ax.set_xlim(0, 30)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=7, ncol=2)

    fig.tight_layout()
    out = RESULTS / "fig4_auc_trajectory.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
