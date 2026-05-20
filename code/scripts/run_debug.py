"""
W1 sanity debug — 5-round trace of FL loop internals.

Per round, logs:
  round_id | train_loss_mean | ||global_delta||_2 | mean_||client_delta||_2 | global_auc

Diagnostic targets:
  - global_delta_norm > 0 throughout AND eval_auc varies → USAD/score plateau (not a bug)
  - global_delta_norm ≈ 0 in any round → FL aggregation/apply bug
  - eval_auc identical across rounds (4+ decimals) → eval/checkpoint reuse bug
  - client_delta_norm_mean ≈ 0 → client local training bug

Run:
  python scripts/run_debug.py            # uses SMD via SMD_ROOT
  python scripts/run_debug.py --synthetic   # synthetic data fallback
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.smd import (
    NUM_FEATURES,
    SMDDataset,
    load_smd_clients,
    synthetic_smd_clients,
)
from evaluation import evaluate
from fl import build_aggregator
from fl.client import _state_apply, _state_diff, _to_device
from models.usad import USAD, usad_loss
from utils import resolve_device, set_seed


def state_norm(state: dict) -> float:
    """L2 norm across all tensors in a state-dict."""
    sq = 0.0
    for v in state.values():
        sq += float((v.float() ** 2).sum().item())
    return float(np.sqrt(sq))


def state_diff_norm(a: dict, b: dict) -> float:
    """||a - b||_2 over flattened state-dicts."""
    sq = 0.0
    for k in a:
        sq += float(((a[k].float() - b[k].float()) ** 2).sum().item())
    return float(np.sqrt(sq))


def train_one_client(
    model: USAD, dataset: SMDDataset, round_idx: int,
    local_epochs: int, batch_size: int, lr: float, device: str,
) -> tuple[dict, float]:
    """Train one client; return (final_state_cpu, mean_train_loss)."""
    model = model.to(device)
    opt_ae1 = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder1.parameters()), lr=lr
    )
    opt_ae2 = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder2.parameters()), lr=lr
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    losses: list[float] = []
    model.train()
    for local_epoch in range(local_epochs):
        usad_epoch = round_idx * local_epochs + local_epoch + 1
        for batch in loader:
            x = batch.to(device)
            w1, w2, w3 = model(x)
            loss_ae1, loss_ae2 = usad_loss(x, w1, w2, w3, usad_epoch)
            opt_ae1.zero_grad()
            opt_ae2.zero_grad()
            loss_ae1.backward(retain_graph=True)
            loss_ae2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt_ae1.step()
            opt_ae2.step()
            losses.append(float(loss_ae1.item()))
    state_cpu = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    return state_cpu, float(np.mean(losses)) if losses else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = resolve_device("cuda")
    print(f"device: {device}\n")

    if args.synthetic:
        smd_clients = synthetic_smd_clients(num_clients=4, seed=args.seed)
    else:
        import os
        smd_root = os.environ.get("SMD_ROOT", "data/ServerMachineDataset")
        smd_clients = load_smd_clients(root=smd_root, window=5, stride=1, normalize="zscore")
    print(f"clients: {len(smd_clients)}")
    print(f"first client train shape: {smd_clients[0].train_windows.shape}")

    window = 5
    input_dim = window * NUM_FEATURES
    hidden_dim = 80   # match base.yaml; bumped from 40 per W1 E-decision 2026-04-30

    def factory():
        return USAD(input_dim=input_dim, hidden_dim=hidden_dim)

    # Initial global state.
    init_model = factory()
    global_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
    init_state = {k: v.detach().clone() for k, v in global_state.items()}

    aggregator = build_aggregator("fedavg")
    datasets = [SMDDataset(c.train_windows) for c in smd_clients]

    print(f"\nstate_norm(init) = {state_norm(global_state):.4f}\n")

    log: list[dict] = []
    for round_idx in range(args.rounds):
        t0 = time.time()
        state_before = {k: v.detach().clone() for k, v in global_state.items()}

        # Train all clients.
        client_states: list[dict] = []
        client_losses: list[float] = []
        for ci, ds in enumerate(datasets):
            model = factory()
            model.load_state_dict(_to_device(global_state, device))
            final_state, loss = train_one_client(
                model, ds, round_idx,
                local_epochs=args.local_epochs,
                batch_size=128, lr=1e-3, device=device,
            )
            client_states.append(final_state)
            client_losses.append(loss)

        # Compute deltas (after - before).
        before_cpu = {k: v.detach().cpu() for k, v in state_before.items()}
        client_deltas = [_state_diff(s, before_cpu) for s in client_states]
        client_delta_norms = [state_norm(d) for d in client_deltas]

        # Aggregate and apply.
        global_delta = aggregator(client_deltas)
        global_delta_norm = state_norm(global_delta)
        global_state = _state_apply(state_before, global_delta)
        actual_global_diff = state_diff_norm(global_state, state_before)

        # Eval.
        eval_model = factory()
        eval_model.load_state_dict(_to_device(global_state, device))
        res = evaluate(eval_model, smd_clients, device=device, alpha=0.5, beta=0.5)

        rec = {
            "round": round_idx,
            "train_loss_mean": float(np.mean(client_losses)),
            "global_delta_norm": global_delta_norm,
            "global_state_diff_actual": actual_global_diff,
            "client_delta_norm_mean": float(np.mean(client_delta_norms)),
            "client_delta_norm_min": float(np.min(client_delta_norms)),
            "client_delta_norm_max": float(np.max(client_delta_norms)),
            "global_auc": res.global_auc,
            "round_seconds": round(time.time() - t0, 1),
        }
        log.append(rec)
        print(
            f"[r{round_idx}] "
            f"loss={rec['train_loss_mean']:.5f} | "
            f"||g_delta||={rec['global_delta_norm']:.4f} (apply Δ={rec['global_state_diff_actual']:.4f}) | "
            f"||c_delta||_mean={rec['client_delta_norm_mean']:.4f} "
            f"(min={rec['client_delta_norm_min']:.4f}, max={rec['client_delta_norm_max']:.4f}) | "
            f"AUC={rec['global_auc']:.6f} | "
            f"{rec['round_seconds']}s"
        )

    # Final summary.
    print("\n--- diagnosis ---")
    aucs = [r["global_auc"] for r in log]
    deltas = [r["global_delta_norm"] for r in log]
    if all(d < 1e-8 for d in deltas):
        print("ALERT: global delta norm ≈ 0 throughout — FL apply/aggregator bug")
    elif all(abs(a - aucs[0]) < 1e-9 for a in aucs):
        print("ALERT: global_auc identical to 9 decimals across rounds — eval/checkpoint reuse bug")
    elif all(rec["client_delta_norm_mean"] < 1e-8 for rec in log):
        print("ALERT: client deltas ≈ 0 — local training bug")
    else:
        print("FL loop appears to be updating; AUC variance:", max(aucs) - min(aucs))
        print("USAD plateau is plausible if global_delta_norm > 0 but AUC barely moves")
    # Also compare initial AUC for reference.
    eval_model = factory()
    eval_model.load_state_dict(_to_device(init_state, device))
    init_res = evaluate(eval_model, smd_clients, device=device, alpha=0.5, beta=0.5)
    print(f"\nINIT-MODEL global_auc = {init_res.global_auc:.6f}  (no training; for comparison)")
    print(f"AUC trajectory: init={init_res.global_auc:.4f} → " + " → ".join(f"r{r['round']}={r['global_auc']:.4f}" for r in log))

    out = PROJECT_ROOT / "results" / f"debug-{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({"log": log, "init_auc": init_res.global_auc}, f, indent=2)
    print(f"\ndebug log: {out}")


if __name__ == "__main__":
    main()
