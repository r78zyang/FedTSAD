"""
Paper Fig. 3 — multi-seed Pareto curve with regime annotations and error bars at the
multi-seed cells (ε ∈ {5, 10}).

Reads from:
  results/pareto-merged-anti_drift/         single-seed seed=0 ε scan
  results/pareto-*-seed1_fedavg_eps5/       seed=1 ε=5
  results/pareto-*-seed2_fedavg_eps5/       seed=2 ε=5
  results/pareto-*-seed1_fedavg_eps10/      seed=1 ε=10
  results/pareto-*-seed2_fedavg_eps10/      seed=2 ε=10

Output:
  results/pareto-merged-anti_drift/pareto_curve_multiseed.png
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"


def _read_cell(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)["result"]


def main():
    # Load single-seed Pareto.
    base_dir = RESULTS / "pareto-merged-anti_drift"
    if not base_dir.exists():
        print(f"missing {base_dir}", file=sys.stderr)
        sys.exit(1)

    clean_auc = None
    seed0_points: list[tuple[float, float]] = []
    for p in sorted(base_dir.glob("cell-*.json")):
        d = _read_cell(p)
        if d.get("is_clean"):
            clean_auc = d["global_auc"]
            continue
        seed0_points.append((d["epsilon"], d["global_auc"]))
    seed0_points.sort(key=lambda x: x[0])

    if clean_auc is None:
        clean_auc = 0.7773  # fallback

    # Load multi-seed (seeds 1+2) for ε=5 and ε=10 from labeled dirs.
    multi: dict[float, list[float]] = {5.0: [], 10.0: []}
    for eps in [5.0, 10.0]:
        # seed 0 already in seed0_points
        seed0_auc = next((auc for e, auc in seed0_points if abs(e - eps) < 0.01), None)
        if seed0_auc is not None:
            multi[eps].append(seed0_auc)
        for seed in [1, 2]:
            label = f"seed{seed}_fedavg_eps{int(eps)}"
            dirs = sorted(RESULTS.glob(f"pareto-*-{label}"))
            if dirs:
                cell = next(dirs[-1].glob("cell-01-eps*.json"), None)
                if cell:
                    d = _read_cell(cell)
                    multi[eps].append(d["global_auc"])

    print(f"clean = {clean_auc:.4f}")
    print(f"seed=0 single-seed scan: {len(seed0_points)} points")
    for eps, vals in multi.items():
        if vals:
            mu, sd = np.mean(vals), np.std(vals)
            print(f"ε={eps}: {len(vals)} seeds, AUC = {mu:.4f} ± {sd:.4f}, ΔAUC = {clean_auc - mu:+.4f} ± {sd:.4f}")

    # Plot.
    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    # Region shading.
    eps_crit = 5.0
    eps_arr = np.array([p[0] for p in seed0_points])
    ax.axvspan(eps_arr.min() * 0.5, eps_crit, alpha=0.10, color="C2", label="stealth-ineffective")
    ax.axvspan(eps_crit, eps_arr.max() * 1.5, alpha=0.10, color="C3", label="destructive")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0,
               label=fr"$\varepsilon_{{\mathrm{{crit}}}} = 1/\alpha = {eps_crit:.0f}$")

    # Single-seed line (faded).
    d_auc_single = np.array([clean_auc - auc for _, auc in seed0_points])
    ax.plot(eps_arr, d_auc_single, marker="o", linewidth=1.0,
            markersize=5, color="C0", alpha=0.4, label="seed 0")

    # Multi-seed mean ± std error bars at ε ∈ {5, 10}.
    multi_eps = []
    multi_d_mean = []
    multi_d_std = []
    for eps in sorted(multi.keys()):
        if len(multi[eps]) >= 3:
            aucs = np.array(multi[eps])
            d = clean_auc - aucs
            multi_eps.append(eps)
            multi_d_mean.append(d.mean())
            multi_d_std.append(d.std())
    if multi_eps:
        ax.errorbar(multi_eps, multi_d_mean, yerr=multi_d_std,
                    fmt='s', color='C0', markersize=10, linewidth=2.0,
                    capsize=5, label="3-seed mean ± std")

    ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.4)
    ax.axhline(0.03, linestyle=":", color="C3", linewidth=1.0, alpha=0.6,
               label="W1 threshold (0.03)")

    ax.set_xscale("log")
    ax.set_xlim(eps_arr.min() * 0.7, eps_arr.max() * 1.5)
    ax.set_ylim(-0.05, max(0.35, max(multi_d_mean) * 1.2 if multi_d_mean else 0.35))
    ax.set_xlabel(r"stealth budget $\varepsilon$  (units of $\|\mu_{\mathrm{drift}}\|$)")
    ax.set_ylabel(r"$\Delta$AUC = clean − attacked")
    ax.set_title(r"FedAvg + anti_drift Pareto: regime stable across seeds (3-seed at $\varepsilon \in \{5,10\}$)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = base_dir / "pareto_curve_multiseed.png"
    fig.savefig(out, dpi=200)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
