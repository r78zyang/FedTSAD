"""
σ-Ceiling measurement: capture per-client deltas in benign FedAvg + LSTM-AE,
compute per-coordinate σ_benign / |μ_benign| from round 5 onward.

Outputs JSON with:
  - per-round (mean_sigma, mean_mu, ratio_l2 = ‖σ‖₂/‖μ‖₂)
  - aggregate from round 5+ (sigma/mu summary)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.smd import NUM_FEATURES as SMD_NUM_FEATURES
from data.smd import SMDDataset, load_smd_clients
from data.psm import PSM_NUM_FEATURES, load_psm_clients
from fl.client import _state_apply, _state_diff, _to_device
from models.lstm_ae import LSTMAE, lstmae_loss
from utils import load_config, resolve_device, set_seed


def flatten_delta(delta: dict) -> np.ndarray:
    parts = [v.detach().cpu().numpy().reshape(-1) for v in delta.values()]
    return np.concatenate(parts)


def train_one_client(model, dataset, local_epochs, batch_size, lr, device):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    model.train()
    for _ in range(local_epochs):
        for batch in loader:
            x = batch.to(device)
            recon = model(x)
            loss = lstmae_loss(x, recon)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
    state_cpu = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    return state_cpu


def measure(dataset_name: str, rounds: int = 10, seed: int = 0):
    config = load_config(str(PROJECT_ROOT / "configs" / "base.yaml"))
    config["data"]["dataset"] = dataset_name
    set_seed(seed)
    device = resolve_device(config["experiment"]["device"])

    if dataset_name == "smd":
        clients_meta = load_smd_clients(
            root=config["data"]["root"],
            window=int(config["data"]["window"]),
            stride=int(config["data"]["stride"]),
            normalize=config["data"]["normalize"],
        )
        num_features = SMD_NUM_FEATURES
    elif dataset_name == "psm":
        psm_root = config["data"].get("psm_root", "${PSM_ROOT}")
        clients_meta = load_psm_clients(
            root=psm_root,
            window=int(config["data"]["window"]),
            stride=int(config["data"]["stride"]),
            normalize=config["data"]["normalize"],
        )
        num_features = PSM_NUM_FEATURES
    else:
        raise ValueError(dataset_name)

    window = int(config["data"]["window"])
    hidden_dim = int(config["model"].get("lstmae_hidden_dim", 64))
    local_epochs = int(config["fl"]["local_epochs"])
    batch_size = int(config["fl"]["batch_size"])
    lr = float(config["fl"]["lr"])

    def factory():
        return LSTMAE(num_features=num_features, window=window, hidden_dim=hidden_dim)

    init_model = factory()
    global_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    K = len(clients_meta)
    print(f"[{dataset_name}] K={K} clients, num_features={num_features}, window={window}")
    print(f"  rounds={rounds}, local_epochs={local_epochs}, lr={lr}")

    datasets = [SMDDataset(c.train_windows) for c in clients_meta]

    per_round_stats = []
    deltas_round5plus = []  # list of [K, D] arrays from round 5..rounds-1

    t0 = time.time()
    for round_idx in range(rounds):
        round_t0 = time.time()
        state_before = {k: v.detach().clone() for k, v in global_state.items()}
        client_states = []
        for ds in datasets:
            m = factory()
            m.load_state_dict(_to_device(global_state, device))
            final_state = train_one_client(m, ds, local_epochs, batch_size, lr, device)
            client_states.append(final_state)

        before_cpu = {k: v.detach().cpu() for k, v in state_before.items()}
        client_deltas_dict = [_state_diff(s, before_cpu) for s in client_states]

        # Flatten each client's delta to a 1D vector → matrix [K, D]
        deltas = np.stack([flatten_delta(d) for d in client_deltas_dict], axis=0)
        D = deltas.shape[1]

        # Per-coordinate stats across K clients
        mu = deltas.mean(axis=0)        # [D]
        sigma = deltas.std(axis=0, ddof=1)  # [D]
        abs_mu = np.abs(mu)

        # Aggregate ratio metrics (avoid div-by-zero with eps in denominator)
        eps = 1e-12
        ratio_l2 = float(np.linalg.norm(sigma) / max(np.linalg.norm(mu), eps))
        ratio_per_coord_median = float(np.median(sigma / np.maximum(abs_mu, eps)))
        ratio_per_coord_p25 = float(np.percentile(sigma / np.maximum(abs_mu, eps), 25))
        ratio_per_coord_p75 = float(np.percentile(sigma / np.maximum(abs_mu, eps), 75))
        ratio_per_coord_p90 = float(np.percentile(sigma / np.maximum(abs_mu, eps), 90))
        # Direction-projected ratio along μ̂ (more reviewer-defensible)
        mu_hat = mu / (np.linalg.norm(mu) + eps)
        sigma_along_mu = float(np.sqrt(np.sum((sigma * mu_hat) ** 2)))
        proj_ratio = float(sigma_along_mu / max(np.linalg.norm(mu), eps))

        # Apply FedAvg for next round
        global_delta_dict = {
            k: torch.stack([d[k] for d in client_deltas_dict], dim=0).mean(dim=0)
            for k in client_deltas_dict[0]
        }
        global_state = _state_apply(state_before, global_delta_dict)

        round_dt = time.time() - round_t0
        stats = {
            "round": round_idx + 1,
            "K": K,
            "D": D,
            "mu_l2": float(np.linalg.norm(mu)),
            "sigma_l2": float(np.linalg.norm(sigma)),
            "ratio_l2": ratio_l2,
            "sigma_along_mu": sigma_along_mu,
            "proj_ratio": proj_ratio,
            "ratio_per_coord_median": ratio_per_coord_median,
            "ratio_per_coord_p25": ratio_per_coord_p25,
            "ratio_per_coord_p75": ratio_per_coord_p75,
            "ratio_per_coord_p90": ratio_per_coord_p90,
            "round_seconds": round(round_dt, 1),
        }
        print(
            f"  round {round_idx+1:2d}: ‖μ‖={stats['mu_l2']:.4f} ‖σ‖={stats['sigma_l2']:.4f} "
            f"ratio_l2={ratio_l2:.4f} proj={proj_ratio:.4f} "
            f"per-coord σ/|μ| p25/p50/p75={ratio_per_coord_p25:.2f}/{ratio_per_coord_median:.2f}/{ratio_per_coord_p75:.2f}  "
            f"({round_dt:.0f}s)"
        )
        per_round_stats.append(stats)
        if round_idx + 1 >= 5:
            deltas_round5plus.append(deltas)

    # Aggregate from round 5+
    if deltas_round5plus:
        # Stack all deltas across rounds 5..end into one big [n_rounds*K, D]
        stacked = np.concatenate(deltas_round5plus, axis=0)
        agg_sigma = stacked.std(axis=0, ddof=1)
        agg_mu = stacked.mean(axis=0)
        agg_ratio_l2 = float(np.linalg.norm(agg_sigma) / max(np.linalg.norm(agg_mu), 1e-12))
        agg_proj = float(
            np.sqrt(np.sum((agg_sigma * (agg_mu / (np.linalg.norm(agg_mu) + 1e-12))) ** 2))
            / max(np.linalg.norm(agg_mu), 1e-12)
        )
        # Average per-round ratio_l2 from round 5+
        from5 = [s for s in per_round_stats if s["round"] >= 5]
        avg_ratio_l2 = float(np.mean([s["ratio_l2"] for s in from5]))
        avg_proj_ratio = float(np.mean([s["proj_ratio"] for s in from5]))
    else:
        agg_ratio_l2 = avg_ratio_l2 = avg_proj_ratio = float("nan")

    total_dt = time.time() - t0
    summary = {
        "dataset": dataset_name,
        "rounds": rounds,
        "seed": seed,
        "K": K,
        "D": int(per_round_stats[0]["D"]) if per_round_stats else None,
        "per_round": per_round_stats,
        "from_round5_aggregate": {
            "ratio_l2_pooled": agg_ratio_l2,
            "ratio_l2_avg_per_round": avg_ratio_l2,
            "proj_ratio_avg_per_round": avg_proj_ratio,
        },
        "total_seconds": round(total_dt, 1),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=str, default="smd,psm")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / "results" / "sigma-ceiling-measurement"
    out_dir.mkdir(exist_ok=True, parents=True)
    ts = time.strftime("%Y%m%d-%H%M%S")

    all_summaries = {}
    for ds in args.datasets.split(","):
        ds = ds.strip()
        print(f"\n{'='*60}\nMeasuring σ_benign on {ds}\n{'='*60}")
        s = measure(ds, rounds=args.rounds, seed=args.seed)
        all_summaries[ds] = s
        out_path = out_dir / f"sigma-{ds}-s{args.seed}-{ts}.json"
        with open(out_path, "w") as f:
            json.dump(s, f, indent=2)
        print(f"  → wrote {out_path}")
        agg = s["from_round5_aggregate"]
        print(f"  ★ from round 5+: ratio_l2_avg = {agg['ratio_l2_avg_per_round']:.4f}, "
              f"proj_ratio_avg = {agg['proj_ratio_avg_per_round']:.4f}")

    final_path = out_dir / f"summary-{ts}.json"
    with open(final_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n=== VERDICT TABLE ===")
    print(f"{'dataset':<8} {'ratio_l2':>10} {'proj_ratio':>12} {'verdict':<10}")
    for ds, s in all_summaries.items():
        agg = s["from_round5_aggregate"]
        r = agg["ratio_l2_avg_per_round"]
        if r < 0.1:
            v = "STRONG"
        elif r < 0.2:
            v = "SUGGESTS"
        else:
            v = "ABORT"
        print(f"{ds:<8} {r:>10.4f} {agg['proj_ratio_avg_per_round']:>12.4f} {v:<10}")
    print(f"\nFinal summary: {final_path}")


if __name__ == "__main__":
    main()
