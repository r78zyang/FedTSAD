"""
Paper Fig. 2 — combined 3-panel: SMD seed-0 Pareto, SMD multi-seed,
SMD-vs-PSM cross-dataset.

Replaces the standalone Fig. 3 / Fig. 4 / Fig. 5 in earlier drafts.

Output: results/fig2_combined_3panel.png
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


def _read(path):
    return json.load(open(path))["result"]


def main():
    smd_clean = 0.7773
    psm_clean = 0.7222
    eps_crit = 5.0

    # SMD seed-0 Pareto.
    base = RESULTS / "pareto-merged-anti_drift"
    smd0 = []
    for p in sorted(base.glob("cell-*.json")):
        d = _read(p)
        if not d.get("is_clean"):
            smd0.append((d["epsilon"], d["global_auc"]))
    smd0.sort()
    eps0 = np.array([p[0] for p in smd0])
    d0 = np.array([smd_clean - p[1] for p in smd0])

    # SMD multi-seed.
    smd_multi = {5.0: [], 10.0: []}
    for eps in [5.0, 10.0]:
        # seed 0 from main scan
        s0_auc = next((auc for e, auc in smd0 if abs(e - eps) < 0.01), None)
        if s0_auc is not None:
            smd_multi[eps].append(s0_auc)
        for seed in [1, 2]:
            for d in sorted(RESULTS.glob(f"pareto-*-seed{seed}_fedavg_eps{int(eps)}")):
                cell = next(d.glob("cell-01-eps*.json"), None)
                if cell:
                    smd_multi[eps].append(_read(cell)["global_auc"])

    # PSM single-seed scan + multi-seed at ε=5,10.
    psm_pts = {}
    for d in sorted(RESULTS.glob("pareto-*-psm_phase_transition_alpha0.2")):
        for p in sorted(d.glob("cell-*.json")):
            r = _read(p)
            if not r.get("is_clean"):
                psm_pts.setdefault(r["epsilon"], []).append(r["global_auc"])
    for eps in [5.0, 10.0]:
        for seed in [1, 2]:
            for d in sorted(RESULTS.glob(f"pareto-*-psm_seed{seed}_fedavg_eps{int(eps)}")):
                cell = next(d.glob("cell-01-eps*.json"), None)
                if cell:
                    psm_pts.setdefault(eps, []).append(_read(cell)["global_auc"])

    # ---- Plot ----
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))

    # Panel (a): SMD single-seed Pareto
    ax = axes[0]
    ax.axvspan(eps0.min() * 0.5, eps_crit, alpha=0.10, color="C2")
    ax.axvspan(eps_crit, eps0.max() * 1.5, alpha=0.10, color="C3")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0)
    ax.plot(eps0, d0, marker="o", linewidth=1.6, markersize=5, color="C0")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.axhline(0.03, linestyle=":", color="C3", linewidth=0.8, alpha=0.5,
               label=r"$\Delta$AUC = 0.03 (W1 threshold)")
    ax.set_xscale("log")
    ax.set_xlim(eps0.min() * 0.7, eps0.max() * 1.5)
    ax.set_ylim(-0.05, 0.35)
    ax.set_xlabel(r"stealth budget $\varepsilon$  ($\|\mu_{\mathrm{drift}}\|$)")
    ax.set_ylabel(r"$\Delta$AUC")
    ax.set_title(r"(a) SMD Pareto (seed 0)")
    ax.text(eps_crit * 1.15, 0.31, fr"$\varepsilon_{{\mathrm{{crit}}}}=1/\alpha=5$", fontsize=8, color="gray")
    ax.grid(alpha=0.25, which="both")

    # Panel (b): SMD multi-seed at ε ∈ {5, 10}
    ax = axes[1]
    ax.axvspan(eps0.min() * 0.5, eps_crit, alpha=0.10, color="C2")
    ax.axvspan(eps_crit, eps0.max() * 1.5, alpha=0.10, color="C3")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0)
    ax.plot(eps0, d0, marker="o", linewidth=1.0, markersize=4, color="C0", alpha=0.4,
            label="seed 0")
    multi_eps = []
    multi_mean = []
    multi_std = []
    for eps in sorted(smd_multi.keys()):
        if len(smd_multi[eps]) >= 3:
            aucs = np.array(smd_multi[eps])
            d = smd_clean - aucs
            multi_eps.append(eps)
            multi_mean.append(d.mean())
            multi_std.append(d.std())
    if multi_eps:
        ax.errorbar(multi_eps, multi_mean, yerr=multi_std, fmt="s", color="C0",
                    markersize=8, capsize=4, label="3-seed mean ± std")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(eps0.min() * 0.7, eps0.max() * 1.5)
    ax.set_ylim(-0.05, 0.35)
    ax.set_xlabel(r"stealth budget $\varepsilon$")
    ax.set_title(r"(b) SMD multi-seed")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(alpha=0.25, which="both")

    # Panel (c): SMD vs PSM cross-dataset
    ax = axes[2]
    ax.axvspan(eps0.min() * 0.5, eps_crit, alpha=0.10, color="C2")
    ax.axvspan(eps_crit, eps0.max() * 1.5, alpha=0.10, color="C3")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0)
    if multi_eps:
        ax.errorbar(multi_eps, multi_mean, yerr=multi_std, fmt="o-", color="C0",
                    markersize=7, capsize=4, label="SMD (3-seed at ε∈{5,10})")
    psm_eps = sorted(psm_pts.keys())
    psm_mean = []
    psm_std = []
    for e in psm_eps:
        aucs = np.array(psm_pts[e])
        d = psm_clean - aucs
        psm_mean.append(d.mean())
        psm_std.append(d.std() if len(aucs) > 1 else 0.0)
    n_psm = max((len(v) for v in psm_pts.values()), default=1)
    psm_label = f"PSM ({n_psm}-seed at ε∈{{5,10}})" if n_psm >= 2 else "PSM (seed 0)"
    ax.errorbar(psm_eps, psm_mean, yerr=psm_std, fmt="s-", color="C1",
                markersize=7, capsize=4, label=psm_label)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(eps0.min() * 0.7, eps0.max() * 1.5)
    ax.set_ylim(-0.05, 0.40)
    ax.set_xlabel(r"stealth budget $\varepsilon$")
    ax.set_title(r"(c) Cross-dataset SMD vs PSM ($\alpha=0.2$)")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(alpha=0.25, which="both")

    fig.tight_layout()
    out = RESULTS / "fig2_combined_3panel.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
