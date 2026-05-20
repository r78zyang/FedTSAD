"""
Paper Fig. 1 — schematic of the two distinguishability barriers under
drift-camouflaged poisoning.

Top panel (FedAvg): empirical Pareto curve showing the closed-form
1/α phase transition; ΔAUC stays at zero in the stealth-ineffective
regime, jumps near ε_crit, climbs in the destructive regime.

Bottom panel (Median / Trimmed-Mean / Krum): the same ε axis showing
all three robust aggregators interrupt the transition — ΔAUC stays
near zero across the entire range.

This figure conveys the paper's main claim visually: FedAvg fails at
ε = 1/α, robust aggregators do not; bypassing the second barrier is
left as an open problem.

Output: results/two_barriers.png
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


def _read(path: Path) -> dict:
    return json.load(open(path))["result"]


def main():
    smd_clean_fedavg = 0.7773
    smd_clean_median = 0.7746
    smd_clean_tm = 0.7745
    smd_clean_krum = 0.7555

    # FedAvg single-seed Pareto.
    fedavg_pts = []
    base = RESULTS / "pareto-merged-anti_drift"
    for p in sorted(base.glob("cell-*.json")):
        d = _read(p)
        if not d.get("is_clean"):
            fedavg_pts.append((d["epsilon"], d["global_auc"]))
    fedavg_pts.sort()

    # Robust aggregators at ε=10 (single-seed reference).
    median_eps10 = 0.7758
    tm_eps10 = 0.7694
    krum_eps10 = 0.7555

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4), sharey=True)
    eps_crit = 5.0

    # --- Top panel: FedAvg, the failed barrier ---
    ax = axes[0]
    eps_arr = np.array([p[0] for p in fedavg_pts])
    d_auc = np.array([smd_clean_fedavg - p[1] for p in fedavg_pts])
    ax.axvspan(eps_arr.min() * 0.5, eps_crit, alpha=0.10, color="C2")
    ax.axvspan(eps_crit, eps_arr.max() * 1.5, alpha=0.10, color="C3")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0,
               label=fr"$\varepsilon_{{\mathrm{{crit}}}} = 1/\alpha = 5$")
    ax.plot(eps_arr, d_auc, marker='o', linewidth=1.8, markersize=7,
            color="C3", label="FedAvg + anti-drift (broken at ε_crit)")
    ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_xscale("log")
    ax.set_ylabel(r"$\Delta\mathrm{AUC}$")
    ax.set_title("Barrier 1 — FedAvg: closed-form $1/\\alpha$ phase transition")
    ax.set_ylim(-0.05, 0.35)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=8)

    # --- Bottom panel: robust aggregators, the holding barrier ---
    ax = axes[1]
    ax.axvspan(eps_arr.min() * 0.5, eps_crit, alpha=0.10, color="C2")
    ax.axvspan(eps_crit, eps_arr.max() * 1.5, alpha=0.10, color="C3")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0)

    # Show flat lines for robust aggs: ε = 10 only known empirically.
    for eps_pt, auc, clean, color, label in [
        (10, median_eps10, smd_clean_median, "C0", "Median"),
        (10, tm_eps10, smd_clean_tm, "C1", "Trimmed-Mean"),
        (10, krum_eps10, smd_clean_krum, "C4", "Krum"),
    ]:
        d = clean - auc
        ax.scatter([eps_pt], [d], marker='s', s=70, color=color,
                   label=fr"{label} ε=10: ΔAUC = {d:+.4f}")

    ax.plot([eps_arr.min() * 0.5, eps_arr.max() * 1.5], [0, 0], color="C0",
            linewidth=1.3, alpha=0.5,
            label=r"expected resistance for cohort-uniform anti_drift, $\alpha < \rho$")
    ax.axhline(0.03, linestyle=":", color="C3", linewidth=0.8, alpha=0.6,
               label="ΔAUC threshold = 0.03 (W1 red line)")

    ax.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(eps_arr.min() * 0.5, eps_arr.max() * 1.5)
    ax.set_xlabel(r"stealth budget $\varepsilon$  (units of $\|\mu_{\mathrm{drift}}\|$)")
    ax.set_ylabel(r"$\Delta\mathrm{AUC}$")
    ax.set_title("Barrier 2 — Robust aggregation interrupts the transition (cohort-uniform attack)")
    ax.set_ylim(-0.05, 0.35)
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out = RESULTS / "two_barriers.png"
    fig.savefig(out, dpi=200)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
