"""
Aggregate per-cell JSONs from a W1 matrix run into a results table.

Works on partial runs (only cells finished so far show up).

Usage:
  python scripts/analyze_w1_results.py results/matrix-20260430-171XXX/
  python scripts/analyze_w1_results.py --latest         # auto-pick newest matrix dir

Output:
  - prints a Markdown table to stdout
  - writes summary.csv next to the cell JSONs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_cells(matrix_dir: Path) -> list[dict]:
    cells = []
    for p in sorted(matrix_dir.glob("cell-*.json")):
        with open(p, "r") as f:
            d = json.load(f)
        cells.append(d["result"])
    return cells


def build_table(cells: list[dict]) -> dict:
    """
    rows = aggregators, cols = attacks, values = list of global AUCs across seeds.
    """
    table: dict[str, dict[str, list[float]]] = {}
    for c in cells:
        agg = c["aggregator"]
        atk = c["attack"]
        auc = c["global_auc"]
        table.setdefault(agg, {}).setdefault(atk, []).append(auc)
    return table


def render_markdown(table: dict, attacks: list[str]) -> str:
    aggregators = ["fedavg", "median", "trimmed_mean"]
    header = "| aggregator \\ attack | " + " | ".join(attacks) + " |"
    sep = "|" + "---|" * (len(attacks) + 1)
    lines = [header, sep]
    for agg in aggregators:
        row = [f"**{agg}**"]
        for atk in attacks:
            vals = table.get(agg, {}).get(atk, [])
            if not vals:
                row.append("·")
            elif len(vals) == 1:
                row.append(f"{vals[0]:.4f}")
            else:
                mu, sd = np.mean(vals), np.std(vals)
                row.append(f"{mu:.4f}±{sd:.4f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_attack_effectiveness(table: dict, attacks: list[str]) -> str:
    """ΔAUC = clean_AUC - attacked_AUC per (aggregator, attack)."""
    aggregators = ["fedavg", "median", "trimmed_mean"]
    attack_only = [a for a in attacks if a != "none"]
    if "none" not in attacks:
        return "(no clean baseline yet — skipping attack effectiveness table)"
    header = "| aggregator \\ attack | " + " | ".join(f"Δ {a}" for a in attack_only) + " |"
    sep = "|" + "---|" * (len(attack_only) + 1)
    lines = [header, sep]
    for agg in aggregators:
        row = [f"**{agg}**"]
        clean_vals = table.get(agg, {}).get("none", [])
        for atk in attack_only:
            atk_vals = table.get(agg, {}).get(atk, [])
            if not clean_vals or not atk_vals:
                row.append("·")
            else:
                d = np.mean(clean_vals) - np.mean(atk_vals)
                row.append(f"{d:+.4f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix_dir", nargs="?", type=str, default=None)
    ap.add_argument("--latest", action="store_true")
    args = ap.parse_args()

    if args.latest or args.matrix_dir is None:
        results_dir = PROJECT_ROOT / "results"
        candidates = sorted(results_dir.glob("matrix-*"))
        if not candidates:
            print("no matrix directories under results/", file=sys.stderr)
            sys.exit(1)
        matrix_dir = candidates[-1]
    else:
        matrix_dir = Path(args.matrix_dir)

    if not matrix_dir.exists():
        print(f"matrix dir not found: {matrix_dir}", file=sys.stderr)
        sys.exit(1)

    cells = load_cells(matrix_dir)
    print(f"# W1 results — {matrix_dir.name}\n")
    print(f"Cells loaded: {len(cells)} (expected up to 9 with seed=0; up to 27 with 3 seeds)\n")

    if not cells:
        print("no cell JSONs yet")
        return

    attacks_seen = sorted({c["attack"] for c in cells}, key=lambda a: ["none", "gaussian", "sign_flip"].index(a) if a in ["none", "gaussian", "sign_flip"] else 99)

    table = build_table(cells)

    print("## Global AUC\n")
    print(render_markdown(table, attacks_seen))
    print()
    print("## Attack effectiveness (positive = AUC dropped)\n")
    print(render_attack_effectiveness(table, attacks_seen))
    print()

    # CSV summary
    csv_path = matrix_dir / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["aggregator", "attack", "seed", "global_auc", "train_seconds"])
        for c in cells:
            w.writerow([c["aggregator"], c["attack"], c["seed"], c["global_auc"], c["train_seconds"]])
    print(f"\nCSV summary: {csv_path}")


if __name__ == "__main__":
    main()
