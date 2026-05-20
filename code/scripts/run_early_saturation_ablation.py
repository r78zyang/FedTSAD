"""
Ramp-up early-saturation attack ablation.

Tests reviewer Sigma-Ceiling 炮火 3: "what if attacker saturates the high-σ window
(rounds 1-K_early) and then stops, hoping the early-round damage persists?"

For each of (FedAvg, TM) × (early_only_rounds ∈ {4, 8}):
    - Anti-drift attack at ε=10 active only for rounds [0, early_only_rounds)
    - No attack for round >= early_only_rounds
    - Evaluate AUC at end (round 30)
    - Compare to clean baseline and to fully-attacked (always-on) baseline

Expected outcome (paper claim): ρ_∥ is small from round 1 onward (σ_∥ ≈ 0.006-0.013
throughout), so even early-window saturation does not durably damage AUC under TM.
Under FedAvg, persistent attack (always on) does damage AUC; brief early attack should
self-heal in later attack-free rounds.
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

from attacks.drift_mimicking import DriftMimickingAttack
from data.smd import NUM_FEATURES as SMD_NUM_FEATURES
from data.smd import SMDDataset, load_smd_clients
from fl import build_aggregator
from fl.client import _state_apply, _state_diff, _to_device
from models.lstm_ae import LSTMAE, lstmae_anomaly_score, lstmae_loss
from sklearn.metrics import roc_auc_score
from utils import load_config, resolve_device, set_seed


def make_round_gated_attack(base_attack, gate_fn):
    """Wrap base_attack so it only fires when gate_fn(round_idx) is True."""
    state = {"round": 0}

    def call(deltas, malicious_indices):
        if gate_fn(state["round"]):
            out = base_attack(deltas, malicious_indices)
        else:
            out = deltas
        state["round"] += 1
        return out

    return call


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


@torch.no_grad()
def evaluate_lstmae(model, smd_clients, device):
    model = model.to(device).eval()
    all_scores, all_labels = [], []
    for c in smd_clients:
        if c.test_windows.shape[0] == 0:
            continue
        x = torch.from_numpy(c.test_windows).reshape(c.test_windows.shape[0], -1)
        scores = []
        for i in range(0, x.shape[0], 256):
            batch = x[i : i + 256].to(device)
            scores.append(lstmae_anomaly_score(model, batch).cpu().numpy())
        s = np.concatenate(scores)
        all_scores.append(s)
        all_labels.append(c.test_labels_per_window)
    cs = np.concatenate(all_scores)
    cl = np.concatenate(all_labels)
    return float(roc_auc_score(cl, cs))


def run_cell(aggregator_name, early_only_rounds, epsilon, seed, config, smd_clients):
    """early_only_rounds = 0 → no attack; = T → always-on attack; in between → ramp-up."""
    set_seed(seed)
    device = resolve_device(config["experiment"]["device"])

    window = int(config["data"]["window"])
    hidden_dim = int(config["model"].get("lstmae_hidden_dim", 64))
    local_epochs = int(config["fl"]["local_epochs"])
    batch_size = int(config["fl"]["batch_size"])
    lr = float(config["fl"]["lr"])
    rounds = int(config["fl"]["rounds"])

    def factory():
        return LSTMAE(num_features=SMD_NUM_FEATURES, window=window, hidden_dim=hidden_dim)

    init_model = factory()
    global_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    aggregator = build_aggregator(
        aggregator_name,
        **(config["fl"].get("trimmed_mean", {}) if aggregator_name == "trimmed_mean" else {})
    )

    base_attack = None
    malicious_indices = []
    if early_only_rounds > 0 and epsilon > 0:
        base_attack = DriftMimickingAttack(
            epsilon=epsilon,
            direction="anti_drift",
            drift_estimator="oracle",
            seed=seed,
        )
        malicious_ratio = float(config["attack"]["malicious_ratio"])
        n_mal = int(round(malicious_ratio * len(smd_clients)))
        rng = np.random.default_rng(seed)
        malicious_indices = sorted(rng.choice(len(smd_clients), size=n_mal, replace=False).tolist())

    attack = (
        make_round_gated_attack(base_attack, lambda r: r < early_only_rounds)
        if base_attack is not None else None
    )

    datasets = [SMDDataset(c.train_windows) for c in smd_clients]

    auc_trajectory = []
    t0 = time.time()
    for round_idx in range(rounds):
        state_before = {k: v.detach().clone() for k, v in global_state.items()}
        client_states = []
        for ds in datasets:
            m = factory()
            m.load_state_dict(_to_device(global_state, device))
            client_states.append(train_one_client(m, ds, local_epochs, batch_size, lr, device))

        before_cpu = {k: v.detach().cpu() for k, v in state_before.items()}
        client_deltas = [_state_diff(s, before_cpu) for s in client_states]
        if attack is not None and malicious_indices:
            client_deltas = attack(client_deltas, malicious_indices)
        global_delta = aggregator(client_deltas)
        global_state = _state_apply(state_before, global_delta)

        eval_model = factory()
        eval_model.load_state_dict(_to_device(global_state, device))
        auc = evaluate_lstmae(eval_model, smd_clients, device)
        auc_trajectory.append(auc)

    return {
        "aggregator": aggregator_name,
        "early_only_rounds": early_only_rounds,
        "epsilon": epsilon,
        "seed": seed,
        "rounds": rounds,
        "n_malicious": len(malicious_indices),
        "final_auc": auc_trajectory[-1],
        "auc_trajectory": auc_trajectory,
        "wallclock_seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epsilon", type=float, default=10.0)
    ap.add_argument("--early-rounds", type=str, default="0,4,8,30",
                    help="comma-separated K_early values; 0=clean, 30=always-on")
    ap.add_argument("--aggregators", type=str, default="fedavg,trimmed_mean")
    args = ap.parse_args()

    config = load_config(str(PROJECT_ROOT / "configs" / "base.yaml"))
    config["data"]["dataset"] = "smd"

    smd_clients = load_smd_clients(
        root=config["data"]["root"],
        window=int(config["data"]["window"]),
        stride=int(config["data"]["stride"]),
        normalize=config["data"]["normalize"],
    )

    out_dir = PROJECT_ROOT / "results" / "early-saturation-ablation"
    out_dir.mkdir(exist_ok=True, parents=True)
    ts = time.strftime("%Y%m%d-%H%M%S")

    aggs = [a.strip() for a in args.aggregators.split(",")]
    earlies = [int(x) for x in args.early_rounds.split(",")]
    cells = [(a, e) for a in aggs for e in earlies]
    print(f"Running {len(cells)} cells: {cells}")

    results = []
    for a, e in cells:
        print(f"\n=== aggregator={a}, early_only_rounds={e}, ε={args.epsilon}, seed={args.seed} ===")
        r = run_cell(a, e, args.epsilon, args.seed, config, smd_clients)
        print(f"    final AUC: {r['final_auc']:.4f}  ({r['wallclock_seconds']:.0f}s)")
        results.append(r)
        out_path = out_dir / f"early-{a}-K{e}-eps{args.epsilon}-s{args.seed}-{ts}.json"
        with open(out_path, "w") as f:
            json.dump(r, f, indent=2)

    summary_path = out_dir / f"summary-{ts}.json"
    with open(summary_path, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)

    print(f"\n=== SUMMARY ===")
    print(f"{'aggregator':<14} {'K_early':>8} {'final AUC':>10} {'ΔAUC vs clean':>14}")
    clean_auc = {a: next(r["final_auc"] for r in results if r["aggregator"] == a and r["early_only_rounds"] == 0) for a in aggs}
    for r in results:
        d = clean_auc[r["aggregator"]] - r["final_auc"]
        print(f"{r['aggregator']:<14} {r['early_only_rounds']:>8} {r['final_auc']:>10.4f} {d:>14.4f}")
    print(f"\nWritten to {summary_path}")


if __name__ == "__main__":
    main()
