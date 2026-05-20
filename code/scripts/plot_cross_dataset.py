"""
Cross-dataset Pareto: SMD (3-seed mean ± std at ε∈{5,10}) vs PSM (single seed).
Shows that the qualitative regime structure is dataset-independent.

Output: results/pareto_cross_dataset.png
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"


def _read_cell(path):
    return json.load(open(path))["result"]


def main():
    # SMD: from pareto-merged-anti_drift/ for low ε + multi-seed dirs for ε=5,10
    smd_clean = 0.7773
    smd_pts: dict[float, list[float]] = {}
    base = RESULTS / "pareto-merged-anti_drift"
    for p in sorted(base.glob("cell-*.json")):
        d = _read_cell(p)
        if not d.get("is_clean"):
            smd_pts.setdefault(d["epsilon"], []).append(d["global_auc"])
    for eps in [5.0, 10.0]:
        for seed in [1, 2]:
            for d in sorted(RESULTS.glob(f"pareto-*-seed{seed}_fedavg_eps{int(eps)}")):
                cell = next(d.glob("cell-01-eps*.json"), None)
                if cell:
                    smd_pts.setdefault(eps, []).append(_read_cell(cell)["global_auc"])

    # PSM: phase-transition scan (α=0.2) + multi-seed cells if present
    psm_clean = 0.7222
    psm_pts: dict[float, list[float]] = {}
    for d in sorted(RESULTS.glob("pareto-*-psm_phase_transition_alpha0.2")):
        for p in sorted(d.glob("cell-*.json")):
            res = _read_cell(p)
            if not res.get("is_clean"):
                psm_pts.setdefault(res["epsilon"], []).append(res["global_auc"])
    for eps in [5.0, 10.0]:
        for seed in [1, 2]:
            for d in sorted(RESULTS.glob(f"pareto-*-psm_seed{seed}_fedavg_eps{int(eps)}")):
                cell = next(d.glob("cell-01-eps*.json"), None)
                if cell:
                    psm_pts.setdefault(eps, []).append(_read_cell(cell)["global_auc"])

    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    # Shaded regions for α=0.2 case (ε_crit=5).
    ax.axvspan(0.05, 5.0, alpha=0.08, color="C2")
    ax.axvspan(5.0, 25, alpha=0.08, color="C3")
    ax.axvline(5.0, color="gray", linestyle="--", linewidth=1.0,
               label=r"$\varepsilon_{\mathrm{crit}}(\alpha=0.2) = 5$")

    # SMD: plot mean ± std
    smd_eps = sorted(smd_pts.keys())
    smd_d_mean = []
    smd_d_std = []
    for e in smd_eps:
        aucs = np.array(smd_pts[e])
        d = smd_clean - aucs
        smd_d_mean.append(d.mean())
        smd_d_std.append(d.std() if len(aucs) > 1 else 0.0)
    smd_d_mean = np.array(smd_d_mean)
    smd_d_std = np.array(smd_d_std)
    ax.errorbar(smd_eps, smd_d_mean, yerr=smd_d_std,
                fmt='o-', color='C0', linewidth=1.8, markersize=7,
                capsize=4, label=f"SMD (38 features; multi-seed at ε∈{{5,10}})")

    # PSM
    psm_eps_arr = sorted(psm_pts.keys())
    psm_d_mean = []
    psm_d_std = []
    for e in psm_eps_arr:
        aucs = np.array(psm_pts[e])
        d = psm_clean - aucs
        psm_d_mean.append(d.mean())
        psm_d_std.append(d.std() if len(aucs) > 1 else 0.0)
    n_seeds_psm = max((len(v) for v in psm_pts.values()), default=1)
    psm_label = f"PSM (25 features; multi-seed at ε∈{{5,10}})" if n_seeds_psm >= 2 else "PSM (25 features; single seed)"
    ax.errorbar(psm_eps_arr, psm_d_mean, yerr=psm_d_std,
                fmt='s-', color='C1', linewidth=1.8, markersize=8,
                capsize=4, label=psm_label)

    ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.4)
    ax.axhline(0.03, linestyle=":", color="C3", linewidth=1.0, alpha=0.5,
               label="W1 threshold (0.03)")

    ax.set_xscale("log")
    ax.set_xlim(0.07, 25)
    ax.set_ylim(-0.06, 0.40)
    ax.set_xlabel(r"stealth budget $\varepsilon$  (units of $\|\mu_{\mathrm{drift}}\|$)")
    ax.set_ylabel(r"$\Delta$AUC = clean − attacked")
    ax.set_title(r"Cross-dataset replication: phase transition is dataset-independent")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    out = RESULTS / "pareto_cross_dataset.png"
    fig.savefig(out, dpi=200)
    print(f"plot: {out}")
    n_smd_max = max((len(v) for v in smd_pts.values()), default=1)
    print(f"SMD points: {len(smd_eps)} (up to {n_smd_max} seeds); PSM points: {len(psm_eps_arr)} (up to {n_seeds_psm} seeds)")


if __name__ == "__main__":
    main()
