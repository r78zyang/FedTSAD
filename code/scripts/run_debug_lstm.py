"""
LSTM-AE 5-round debug — same instrumentation as run_debug.py but with the
LSTM autoencoder backbone and a single-optimizer training step.

Decision: AUC ≥ 0.80 OR ≥ 0.79 (well above USAD's 0.77 ceiling) → adopt LSTM AE for W1 matrix.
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

from attacks import build_attack
from data.smd import (
    NUM_FEATURES,
    SMDDataset,
    load_smd_clients,
    synthetic_smd_clients,
)
from fl import build_aggregator
from fl.client import _state_apply, _state_diff, _to_device
from models.lstm_ae import LSTMAE, lstmae_anomaly_score, lstmae_loss
from sklearn.metrics import roc_auc_score
from utils import resolve_device, set_seed


def state_norm(state: dict) -> float:
    sq = 0.0
    for v in state.values():
        sq += float((v.float() ** 2).sum().item())
    return float(np.sqrt(sq))


def state_diff_norm(a: dict, b: dict) -> float:
    sq = 0.0
    for k in a:
        sq += float(((a[k].float() - b[k].float()) ** 2).sum().item())
    return float(np.sqrt(sq))


def train_one_client(model, dataset, local_epochs, batch_size, lr, device):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    losses = []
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
            losses.append(float(loss.item()))
    state_cpu = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    return state_cpu, float(np.mean(losses))


@torch.no_grad()
def evaluate_lstmae(model, smd_clients, device):
    model = model.to(device)
    model.eval()
    all_scores, all_labels = [], []
    per_client = {}
    for c in smd_clients:
        if c.test_windows.shape[0] == 0:
            per_client[c.entity] = float("nan")
            continue
        x = torch.from_numpy(c.test_windows).reshape(c.test_windows.shape[0], -1)
        scores = []
        for i in range(0, x.shape[0], 256):
            batch = x[i : i + 256].to(device)
            scores.append(lstmae_anomaly_score(model, batch).cpu().numpy())
        s = np.concatenate(scores)
        try:
            auc = roc_auc_score(c.test_labels_per_window, s)
        except ValueError:
            auc = float("nan")
        per_client[c.entity] = float(auc)
        all_scores.append(s)
        all_labels.append(c.test_labels_per_window)
    cs = np.concatenate(all_scores)
    cl = np.concatenate(all_labels)
    global_auc = float(roc_auc_score(cl, cs)) if len(np.unique(cl)) > 1 else float("nan")
    return global_auc, per_client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--local-epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--attack", type=str, default="none", choices=["none", "gaussian", "sign_flip"])
    ap.add_argument("--scale", type=float, default=1.0, help="sign_flip scale or gaussian sigma")
    ap.add_argument("--malicious-ratio", type=float, default=0.0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = resolve_device("cuda")
    print(f"device: {device}\n")

    import os
    smd_root = os.environ.get("SMD_ROOT", "data/ServerMachineDataset")
    smd_clients = load_smd_clients(root=smd_root, window=5, stride=1, normalize="zscore")
    print(f"clients: {len(smd_clients)}")

    window = 5
    hidden_dim = args.hidden_dim

    def factory():
        return LSTMAE(num_features=NUM_FEATURES, window=window, hidden_dim=hidden_dim)

    init_model = factory()
    global_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
    init_state = {k: v.detach().clone() for k, v in global_state.items()}

    aggregator = build_aggregator("fedavg")
    datasets = [SMDDataset(c.train_windows) for c in smd_clients]

    # Set up attack.
    if args.attack == "gaussian":
        attack = build_attack("gaussian", sigma=args.scale)
    elif args.attack == "sign_flip":
        attack = build_attack("sign_flip", scale=args.scale)
    else:
        attack = build_attack("none")
    n_mal = int(round(args.malicious_ratio * len(smd_clients)))
    rng = np.random.default_rng(args.seed)
    malicious_indices = (
        sorted(rng.choice(len(smd_clients), size=n_mal, replace=False).tolist())
        if n_mal > 0 and args.attack != "none"
        else []
    )
    print(f"attack: {args.attack}  scale/sigma: {args.scale}  malicious: {len(malicious_indices)}/{len(smd_clients)}")
    if malicious_indices:
        print(f"malicious indices: {malicious_indices}")

    init_auc, _ = evaluate_lstmae(factory(), smd_clients, device)
    # Re-create init model from the seeded state to ensure init_auc matches starting point.
    eval_init = factory()
    eval_init.load_state_dict(_to_device(init_state, device))
    init_auc, _ = evaluate_lstmae(eval_init, smd_clients, device)
    print(f"INIT global_auc = {init_auc:.6f}\n")

    log = []
    for round_idx in range(args.rounds):
        t0 = time.time()
        state_before = {k: v.detach().clone() for k, v in global_state.items()}

        client_states, client_losses = [], []
        for ds in datasets:
            m = factory()
            m.load_state_dict(_to_device(global_state, device))
            final_state, loss = train_one_client(
                m, ds, args.local_epochs, batch_size=128, lr=1e-3, device=device
            )
            client_states.append(final_state)
            client_losses.append(loss)

        before_cpu = {k: v.detach().cpu() for k, v in state_before.items()}
        client_deltas = [_state_diff(s, before_cpu) for s in client_states]
        client_delta_norms_pre_attack = [state_norm(d) for d in client_deltas]

        # Apply attack — transforms malicious clients' deltas in place.
        if malicious_indices:
            client_deltas = attack(client_deltas, malicious_indices)
        client_delta_norms = [state_norm(d) for d in client_deltas]

        global_delta = aggregator(client_deltas)
        global_delta_norm = state_norm(global_delta)
        global_state = _state_apply(state_before, global_delta)
        actual_global_diff = state_diff_norm(global_state, state_before)

        eval_model = factory()
        eval_model.load_state_dict(_to_device(global_state, device))
        global_auc, _ = evaluate_lstmae(eval_model, smd_clients, device)

        # Per-client delta norm split: malicious vs benign (post-attack).
        if malicious_indices:
            mal_norms = [client_delta_norms[i] for i in malicious_indices]
            ben_norms = [client_delta_norms[i] for i in range(len(client_deltas)) if i not in malicious_indices]
            mal_mean = float(np.mean(mal_norms))
            ben_mean = float(np.mean(ben_norms))
        else:
            mal_mean = float("nan")
            ben_mean = float(np.mean(client_delta_norms))

        rec = {
            "round": round_idx,
            "train_loss_mean": float(np.mean(client_losses)),
            "global_delta_norm": global_delta_norm,
            "client_delta_norm_mean": float(np.mean(client_delta_norms)),
            "client_delta_norm_mean_malicious": mal_mean,
            "client_delta_norm_mean_benign": ben_mean,
            "global_auc": global_auc,
            "round_seconds": round(time.time() - t0, 1),
        }
        log.append(rec)
        print(
            f"[r{round_idx}] loss={rec['train_loss_mean']:.5f} | "
            f"||g_delta||={rec['global_delta_norm']:.4f} | "
            f"||c_ben||={ben_mean:.3f}  ||c_mal||={mal_mean:.3f} | "
            f"AUC={rec['global_auc']:.6f} | {rec['round_seconds']}s"
        )

    print("\n--- diagnosis ---")
    aucs = [r["global_auc"] for r in log]
    print(f"AUC range across rounds: {min(aucs):.4f} — {max(aucs):.4f}")
    print(f"INIT-MODEL: {init_auc:.6f}")
    print(f"trained ceiling: {max(aucs):.6f}")
    print(f"dynamic range (max - init): {max(aucs) - init_auc:+.4f}")
    print(f"\nDecision rule (per user 2026-04-30):")
    print(f"  AUC ≥ 0.80 OR ≥ 0.79: adopt LSTM-AE → strong-attack matrix")
    print(f"  AUC stays in 0.77x or below USAD ceiling: re-evaluate (try TranAD or change dataset)")
    out = PROJECT_ROOT / "results" / f"debug-lstmae-{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(out, "w") as f:
        json.dump({"log": log, "init_auc": init_auc, "model": "lstm_ae", "hidden_dim": hidden_dim}, f, indent=2)
    print(f"\ndebug log: {out}")


if __name__ == "__main__":
    main()
