"""
Plot the W2 ε-scan Pareto curve from a `pareto-*` cell directory.

Usage:
  python scripts/plot_pareto.py --latest                  # auto-pick newest pareto-*
  python scripts/plot_pareto.py results/pareto-20260501-XXXXXX/

Output:
  - results/pareto-XX/pareto_curve.png  (Fig. 3 candidate)
  - markdown summary printed to stdout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display server
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_pareto(pareto_dir: Path) -> dict:
    """Return dict with 'clean_auc' and list of (epsilon, auc, delta_auc)."""
    cells = sorted(pareto_dir.glob("cell-*.json"))
    clean_auc: float | None = None
    points: list[tuple[float, float, float]] = []
    for p in cells:
        with open(p, "r") as f:
            d = json.load(f)["result"]
        if d.get("is_clean"):
            clean_auc = d["global_auc"]
        else:
            eps = d["epsilon"]
            auc = d["global_auc"]
            d_auc = d.get("delta_auc")
            if d_auc is None and clean_auc is not None:
                d_auc = clean_auc - auc
            points.append((eps, auc, d_auc))
    points.sort(key=lambda x: x[0])
    return {"clean_auc": clean_auc, "points": points}


def render_markdown(data: dict) -> str:
    lines = [
        f"## W2 Pareto curve (drift-mimicking ε scan)",
        f"",
        f"clean baseline AUC = {data['clean_auc']:.4f}" if data["clean_auc"] is not None else "(no clean baseline)",
        f"",
        "| ε | AUC | ΔAUC |",
        "|---|-----|------|",
    ]
    for eps, auc, d in data["points"]:
        d_str = f"{d:+.4f}" if d is not None else "·"
        lines.append(f"| {eps} | {auc:.4f} | {d_str} |")
    return "\n".join(lines)


def render_plot(data: dict, out_path: Path, alpha: float = 0.2) -> None:
    """
    Paper Fig. 3 quality plot.
    Annotates the three regimes around ε_crit = 1/α:
      stealth-ineffective | cancellation boundary | destructive
    Uses symlog x-axis to cover [0.1, 20] cleanly while still showing 0.
    """
    points = data["points"]
    if not points:
        print("no Pareto points yet — skipping plot")
        return
    eps_arr = np.array([p[0] for p in points])
    d_auc_arr = np.array([p[2] for p in points if p[2] is not None])
    if d_auc_arr.size == 0:
        print("no ΔAUC values — skipping plot")
        return

    eps_crit = 1.0 / alpha
    fig, ax = plt.subplots(figsize=(6.0, 4.0))

    # Region shading.
    ymin, ymax = -0.05, max(0.35, d_auc_arr.max() * 1.15)
    ax.axvspan(eps_arr.min() * 0.5, eps_crit, alpha=0.10, color="C2",
               label="stealth-ineffective")
    ax.axvspan(eps_crit, eps_arr.max() * 1.5, alpha=0.10, color="C3",
               label="destructive")
    ax.axvline(eps_crit, color="gray", linestyle="--", linewidth=1.0,
               label=fr"$\varepsilon_{{\mathrm{{crit}}}} = 1/\alpha = {eps_crit:.1f}$")

    # Empirical points.
    ax.plot(eps_arr, d_auc_arr, marker="o", linewidth=1.8,
            markersize=7, color="C0", label="empirical $\\Delta$AUC")

    # W1 red line and zero line.
    ax.axhline(0.03, linestyle=":", color="C3", linewidth=1.0,
               alpha=0.6, label="W1 threshold (0.03)")
    ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.4)

    ax.set_xscale("log")
    ax.set_xlim(eps_arr.min() * 0.7, eps_arr.max() * 1.5)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"stealth budget $\varepsilon$  (units of $\|\mu_{\mathrm{drift}}\|$)")
    ax.set_ylabel(r"$\Delta$AUC = clean − attacked")
    ax.set_title(rf"Drift-camouflaged poisoning Pareto curve  ($\alpha = {alpha}$, FedAvg, anti_drift)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    print(f"plot: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pareto_dir", nargs="?", type=str, default=None)
    ap.add_argument("--latest", action="store_true")
    args = ap.parse_args()

    if args.latest or args.pareto_dir is None:
        candidates = sorted((PROJECT_ROOT / "results").glob("pareto-*"))
        if not candidates:
            print("no pareto-* directories under results/", file=sys.stderr)
            sys.exit(1)
        pareto_dir = candidates[-1]
    else:
        pareto_dir = Path(args.pareto_dir)

    data = load_pareto(pareto_dir)
    print(render_markdown(data))
    render_plot(data, pareto_dir / "pareto_curve.png")


if __name__ == "__main__":
    main()
