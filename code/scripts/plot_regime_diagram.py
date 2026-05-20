"""
Paper Fig. 2 — regime diagram: aggregate magnitude (1 - αε) as a function of ε,
with three regimes annotated and the empirical SMD/PSM data points overlaid.

Conceptual figure showing the closed-form structure of Theorem 3.1.

Output:
  results/regime_diagram.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    eps = np.linspace(0, 12, 500)
    alpha_02 = 0.2
    alpha_03 = 0.3

    agg_02 = 1.0 - alpha_02 * eps
    agg_03 = 1.0 - alpha_03 * eps

    fig, ax = plt.subplots(figsize=(6.5, 4.0))

    # Regime shading (using α=0.2 boundaries).
    ax.axvspan(0, 1.0 / alpha_02, alpha=0.10, color="C2", label="stealth-ineffective")
    ax.axvspan(1.0 / alpha_02, eps[-1], alpha=0.10, color="C3", label="destructive")
    ax.axvline(1.0 / alpha_02, color="C2", linestyle="--", linewidth=1.0,
               label=fr"$\varepsilon_{{\mathrm{{crit}}}}(\alpha=0.2) = 5$")
    ax.axvline(1.0 / alpha_03, color="C3", linestyle=":", linewidth=1.0,
               label=fr"$\varepsilon_{{\mathrm{{crit}}}}(\alpha=0.3) \approx 3.33$")

    # Theoretical curves.
    ax.plot(eps, agg_02, color="C0", linewidth=2,
            label=r"$\mathrm{Agg} / \mu = 1 - 0.2\varepsilon$")
    ax.plot(eps, agg_03, color="C1", linewidth=2, linestyle="--",
            label=r"$\mathrm{Agg} / \mu = 1 - 0.3\varepsilon$")

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)

    # Labels.
    ax.text(2, 0.55, "training\nslowed", ha='center', va='center',
            fontsize=10, color='C2', fontweight='bold')
    ax.text(5, 0.05, "training\nstalls", ha='center', va='center',
            fontsize=10, color='gray', fontweight='bold')
    ax.text(9, -0.5, "training\nreverses", ha='center', va='center',
            fontsize=10, color='C3', fontweight='bold')

    ax.set_xlabel(r"stealth budget $\varepsilon$  (units of $\|\mu_{\mathrm{drift}}\|$)")
    ax.set_ylabel(r"per-round aggregate $\mathrm{Agg}_t / \|\mu_{\mathrm{drift}}\|$")
    ax.set_title(r"Closed-form FedAvg phase transition under anti_drift attack")
    ax.set_xlim(0, eps[-1])
    ax.set_ylim(-1.5, 1.1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out = PROJECT_ROOT / "results" / "regime_diagram.png"
    fig.savefig(out, dpi=200)
    print(f"plot: {out}")


if __name__ == "__main__":
    main()
