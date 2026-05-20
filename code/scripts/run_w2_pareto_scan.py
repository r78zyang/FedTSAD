"""
W2 — drift-mimicking attack ε scan for the Pareto curve (paper §7.3).

Sweeps ε ∈ {0.5, 1, 2, 5, 10} (in benign-delta-std units) under FedAvg / 30 rounds /
malicious_ratio = 0.2 / direction = random / drift_estimator = oracle.

Each cell saves to results/pareto-{ts}/cell-XX-{eps}.json with global AUC, AUC trajectory,
and the empirical W_2 proxy (||μ_drift|| × ε) for direct P1 verification.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils import load_config

# Import the run_single function from the LSTM AE runner — same training pipeline,
# just a different attack and epsilon override.
import importlib.util
spec = importlib.util.spec_from_file_location(
    "run_w1_lstmae", PROJECT_ROOT / "scripts" / "run_w1_lstmae.py"
)
mod = importlib.util.module_from_spec(spec)  # type: ignore
spec.loader.exec_module(mod)  # type: ignore
run_single = mod.run_single


DEFAULT_EPSILONS = [0.5, 1.0, 2.0, 5.0, 10.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--epsilons", type=str, default=",".join(str(e) for e in DEFAULT_EPSILONS),
                    help="comma-separated ε values to scan")
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--aggregator", type=str, default="fedavg",
                    choices=["fedavg", "median", "trimmed_mean", "krum"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--clean-auc", type=float, default=None,
                    help="skip the clean baseline and use this value instead "
                         "(reuses W1 result; saves ~21 min)")
    ap.add_argument("--label", type=str, default="",
                    help="suffix appended to pareto-{ts}-{label}/ output dir")
    ap.add_argument("--malicious-ratio", type=float, default=None,
                    help="override attack.malicious_ratio (e.g., 0.3 for α-validation scan)")
    ap.add_argument("--dataset", type=str, default=None, choices=["smd", "psm", "msl"],
                    help="override config.data.dataset")
    args = ap.parse_args()

    config = load_config(args.config)
    if args.rounds is not None:
        config["fl"]["rounds"] = args.rounds
    if args.malicious_ratio is not None:
        config["attack"]["malicious_ratio"] = float(args.malicious_ratio)
    if args.dataset is not None:
        config["data"]["dataset"] = args.dataset

    epsilons = [float(s) for s in args.epsilons.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    cells = [(eps, seed) for eps in epsilons for seed in seeds]

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    label_suffix = f"-{args.label}" if args.label else ""
    pareto_dir = out_dir / f"pareto-{ts}{label_suffix}"
    pareto_dir.mkdir(exist_ok=True)

    direction_cfg = config.get("attack", {}).get("drift_mimicking", {}).get("direction", "?")
    print(f"W2 Pareto scan: aggregator={args.aggregator}, direction={direction_cfg}, "
          f"ε in {epsilons}, seeds={seeds} → {len(cells)} attack cells")

    all_results = []

    if args.clean_auc is not None:
        # Skip the expensive clean baseline; record the externally-supplied value.
        print(f"\nUsing externally-supplied clean baseline AUC = {args.clean_auc:.4f} (skipping rerun)")
        clean_r = {"global_auc": float(args.clean_auc), "train_seconds": 0,
                   "aggregator": args.aggregator, "attack": "none", "seed": seeds[0],
                   "skipped": True, "note": "clean AUC reused from prior run; CLI override"}
        all_results.append({"epsilon": None, "is_clean": True, **clean_r})
        cell_path = pareto_dir / "cell-00-clean-reused.json"
        with open(cell_path, "w") as f:
            json.dump({"result": all_results[-1], "config": config}, f, indent=2)
    else:
        clean_cfg = {**config}
        clean_cfg["attack"] = {**config["attack"], "name": "none"}
        print(f"\n=== [0/{len(cells)}] clean baseline (no attack) ===")
        clean_r = run_single(clean_cfg, args.aggregator, "none", seed=seeds[0])
        print(f"    clean global_auc = {clean_r['global_auc']:.4f}  ({clean_r['train_seconds']}s)")
        all_results.append({"epsilon": None, "is_clean": True, **clean_r})
        cell_path = pareto_dir / "cell-00-clean.json"
        with open(cell_path, "w") as f:
            json.dump({"result": all_results[-1], "config": config}, f, indent=2)

    for i, (eps, seed) in enumerate(cells, 1):
        print(f"\n=== [{i}/{len(cells)}] ε={eps} seed={seed} ===")
        cfg_i = {**config}
        cfg_i["attack"] = {
            **config["attack"],
            "name": "drift_mimicking",
            "drift_mimicking": {**config["attack"].get("drift_mimicking", {}), "epsilon": eps},
        }
        r = run_single(cfg_i, args.aggregator, "drift_mimicking", seed=seed)
        d_auc = clean_r["global_auc"] - r["global_auc"]
        print(f"    global_auc = {r['global_auc']:.4f}  ΔAUC = {d_auc:+.4f}  ({r['train_seconds']}s)")
        out = {"epsilon": eps, "delta_auc": d_auc, "is_clean": False, **r}
        all_results.append(out)
        cell_path = pareto_dir / f"cell-{i:02d}-eps{eps}-s{seed}.json"
        with open(cell_path, "w") as f:
            json.dump({"result": out, "config": cfg_i}, f, indent=2)
        with open(pareto_dir / "summary.json", "w") as f:
            json.dump({"results": all_results, "config": config,
                       "n_done": len(all_results), "n_total": len(cells) + 1}, f, indent=2)

    print(f"\nPareto written to {pareto_dir}/")


if __name__ == "__main__":
    main()
