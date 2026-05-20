"""
W1 baseline runner.

Single config:
  python scripts/run_w1_baseline.py --aggregator fedavg --attack none --seed 0

Full W1 matrix (3 aggregators × 3 attacks × N seeds):
  python scripts/run_w1_baseline.py --matrix --seeds 0,1,2

Outputs JSON to results/w1-{timestamp}-{aggregator}-{attack}-{seed}.json,
or a single results/w1-matrix-{timestamp}.json with all cells.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

# Allow `python scripts/run_w1_baseline.py` from project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from attacks import build_attack
from data.smd import (
    NUM_FEATURES,
    SMD_ENTITIES,
    load_smd_clients,
    synthetic_smd_clients,
)
from evaluation import EvalResult, evaluate
from fl import Client, ClientConfig, Server, ServerConfig, build_aggregator
from models.usad import USAD
from utils import load_config, resolve_device, set_seed


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"


def make_clients(config: dict, smd_clients) -> list[Client]:
    window = int(config["data"]["window"])
    input_dim = window * NUM_FEATURES
    hidden_dim = int(config["model"]["hidden_dim"])

    def factory():
        return USAD(input_dim=input_dim, hidden_dim=hidden_dim)

    cc = ClientConfig(
        local_epochs=int(config["fl"]["local_epochs"]),
        batch_size=int(config["fl"]["batch_size"]),
        lr=float(config["fl"]["lr"]),
        optimizer=config["fl"]["optimizer"],
        device=config["experiment"]["device"],
    )
    return [Client(d, factory, cc) for d in smd_clients]


def run_single(
    config: dict,
    aggregator_name: str,
    attack_name: str,
    seed: int,
    use_synthetic: bool = False,
) -> dict:
    """Run one config and return a JSON-serializable result dict."""
    set_seed(seed)

    device = resolve_device(config["experiment"]["device"])
    config["experiment"]["device"] = device

    if use_synthetic:
        smd_clients = synthetic_smd_clients(num_clients=4, seed=seed)
    else:
        smd_clients = load_smd_clients(
            root=config["data"]["root"],
            window=int(config["data"]["window"]),
            stride=int(config["data"]["stride"]),
            normalize=config["data"]["normalize"],
        )

    clients = make_clients(config, smd_clients)

    # Initial global model state on CPU.
    window = int(config["data"]["window"])
    input_dim = window * NUM_FEATURES
    init_model = USAD(input_dim=input_dim, hidden_dim=int(config["model"]["hidden_dim"]))
    initial_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    # Aggregator.
    if aggregator_name == "trimmed_mean":
        agg_kwargs = config["fl"].get("trimmed_mean", {})
    else:
        agg_kwargs = {}
    aggregator = build_aggregator(aggregator_name, **agg_kwargs)

    # Attack.
    attack_kwargs = config["attack"].get(attack_name, {}) if attack_name != "none" else {}
    attack = build_attack(attack_name, **attack_kwargs)

    malicious_ratio = float(config["attack"]["malicious_ratio"])
    n_mal = int(round(malicious_ratio * len(clients)))
    rng = np.random.default_rng(seed)
    malicious_indices = sorted(
        rng.choice(len(clients), size=n_mal, replace=False).tolist()
    ) if n_mal > 0 and attack_name != "none" else []

    sc = ServerConfig(
        rounds=int(config["fl"]["rounds"]),
        device=device,
    )
    server = Server(
        clients=clients,
        initial_state=initial_state,
        aggregator=aggregator,
        config=sc,
        attack=attack,
        malicious_indices=malicious_indices,
    )
    t0 = time.time()
    final_state = server.fit()
    train_seconds = time.time() - t0

    # Eval.
    eval_model = USAD(input_dim=input_dim, hidden_dim=int(config["model"]["hidden_dim"]))
    eval_model.load_state_dict({k: v.to(device) for k, v in final_state.items()})
    res: EvalResult = evaluate(
        eval_model,
        smd_clients,
        device=device,
        alpha=float(config["model"]["alpha"]),
        beta=float(config["model"]["beta"]),
    )

    return {
        "aggregator": aggregator_name,
        "attack": attack_name,
        "seed": seed,
        "malicious_ratio": malicious_ratio,
        "malicious_indices": malicious_indices,
        "rounds": int(config["fl"]["rounds"]),
        "global_auc": res.global_auc,
        "per_client_auc": res.per_client_auc,
        "n_test_windows": res.n_test_windows,
        "train_seconds": round(train_seconds, 1),
        "device": device,
        "synthetic": use_synthetic,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--aggregator", type=str, default=None,
        choices=["fedavg", "median", "trimmed_mean"],
    )
    parser.add_argument(
        "--attack", type=str, default=None,
        choices=["none", "gaussian", "sign_flip"],
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--seeds", type=str, default="0,1,2",
                        help="comma-separated seeds for matrix mode")
    parser.add_argument("--rounds", type=int, default=None,
                        help="override config.fl.rounds (useful for smoke tests)")
    parser.add_argument("--synthetic", action="store_true",
                        help="use synthetic data instead of SMD (smoke test)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.rounds is not None:
        config["fl"]["rounds"] = args.rounds

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")

    if args.matrix:
        aggregators = ["fedavg", "median", "trimmed_mean"]
        attacks = ["none", "gaussian", "sign_flip"]
        seeds = [int(s) for s in args.seeds.split(",")]
        cells = list(product(aggregators, attacks, seeds))
        print(f"Running matrix: {len(cells)} cells")
        matrix_dir = out_dir / f"matrix-{ts}"
        matrix_dir.mkdir(exist_ok=True)
        all_results = []
        for i, (agg, atk, seed) in enumerate(cells, 1):
            print(f"\n=== [{i}/{len(cells)}] aggregator={agg} attack={atk} seed={seed} ===")
            r = run_single(config, agg, atk, seed, use_synthetic=args.synthetic)
            print(f"    global_auc = {r['global_auc']:.4f}  ({r['train_seconds']}s)")
            all_results.append(r)
            # Persist each cell immediately — interruption-safe.
            cell_path = matrix_dir / f"cell-{i:02d}-{agg}-{atk}-s{seed}.json"
            with open(cell_path, "w") as f:
                json.dump({"result": r, "config": config}, f, indent=2)
            # Refresh the rolling summary after each cell.
            with open(matrix_dir / "summary.json", "w") as f:
                json.dump({"results": all_results, "config": config, "n_done": len(all_results), "n_total": len(cells)}, f, indent=2)
        print(f"\nMatrix written to {matrix_dir}/")
    else:
        agg = args.aggregator or config["fl"]["aggregator"]
        atk = args.attack or config["attack"]["name"]
        seed = args.seed if args.seed is not None else int(config["experiment"]["seed"])
        r = run_single(config, agg, atk, seed, use_synthetic=args.synthetic)
        out_path = out_dir / f"w1-{ts}-{agg}-{atk}-s{seed}.json"
        with open(out_path, "w") as f:
            json.dump({"result": r, "config": config}, f, indent=2)
        print(f"\nglobal_auc = {r['global_auc']:.4f}")
        print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
