"""
W1 baseline runner — LSTM AE backbone.

Mirrors scripts/run_w1_baseline.py (USAD) but with LSTM autoencoder.
The original USAD-based runner is preserved for the appendix / weak-baseline reference.

Single config:
  python scripts/run_w1_lstmae.py --aggregator fedavg --attack none --seed 0

Full W1 matrix (3 aggregators × 3 attacks × 1 seed = 9 cells):
  python scripts/run_w1_lstmae.py --matrix --seeds 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from attacks import build_attack
from data.smd import NUM_FEATURES as SMD_NUM_FEATURES
from data.smd import SMDDataset, load_smd_clients
from data.psm import PSM_NUM_FEATURES, load_psm_clients
from data.msl import MSL_NUM_FEATURES, load_msl_clients
from fl import build_aggregator
from fl.client import _state_apply, _state_diff, _to_device
from models.lstm_ae import LSTMAE, lstmae_anomaly_score, lstmae_loss
from sklearn.metrics import roc_auc_score
from utils import load_config, resolve_device, set_seed


def _load_dataset(name: str, config: dict):
    """Return (smd_clients_list, num_features) for dataset name."""
    name = name.lower()
    if name == "smd":
        clients = load_smd_clients(
            root=config["data"]["root"],
            window=int(config["data"]["window"]),
            stride=int(config["data"]["stride"]),
            normalize=config["data"]["normalize"],
        )
        return clients, SMD_NUM_FEATURES
    if name == "psm":
        psm_root = config["data"].get("psm_root", "${PSM_ROOT}")
        clients = load_psm_clients(
            root=psm_root,
            window=int(config["data"]["window"]),
            stride=int(config["data"]["stride"]),
            normalize=config["data"]["normalize"],
        )
        return clients, PSM_NUM_FEATURES
    if name == "msl":
        msl_root = config["data"].get("msl_root", "${MSL_ROOT}")
        clients = load_msl_clients(
            root=msl_root,
            window=int(config["data"]["window"]),
            stride=int(config["data"]["stride"]),
            normalize=config["data"]["normalize"],
        )
        return clients, MSL_NUM_FEATURES
    raise ValueError(f"unknown dataset: {name}")


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"


def state_norm(state: dict) -> float:
    sq = 0.0
    for v in state.values():
        sq += float((v.float() ** 2).sum().item())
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
    return state_cpu, float(np.mean(losses)) if losses else float("nan")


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


def run_single(config, aggregator_name, attack_name, seed):
    set_seed(seed)
    device = resolve_device(config["experiment"]["device"])
    config["experiment"]["device"] = device

    dataset_name = config["data"].get("dataset", "smd")
    smd_clients, num_features = _load_dataset(dataset_name, config)

    window = int(config["data"]["window"])
    hidden_dim = int(config["model"].get("lstmae_hidden_dim", 64))
    local_epochs = int(config["fl"]["local_epochs"])
    batch_size = int(config["fl"]["batch_size"])
    lr = float(config["fl"]["lr"])
    rounds = int(config["fl"]["rounds"])

    def factory():
        return LSTMAE(num_features=num_features, window=window, hidden_dim=hidden_dim)

    init_model = factory()
    global_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    if aggregator_name == "trimmed_mean":
        agg_kwargs = config["fl"].get("trimmed_mean", {})
    elif aggregator_name == "krum":
        # Default num_malicious_estimate = round(malicious_ratio * num_clients)
        n_clients_local = len(smd_clients)
        default_f = max(1, int(round(float(config["attack"]["malicious_ratio"]) * n_clients_local)))
        agg_kwargs = {"num_malicious_estimate": default_f}
    else:
        agg_kwargs = {}
    aggregator = build_aggregator(aggregator_name, **agg_kwargs)

    attack_kwargs = config["attack"].get(attack_name, {}) if attack_name != "none" else {}
    attack = build_attack(attack_name, **attack_kwargs)

    malicious_ratio = float(config["attack"]["malicious_ratio"])
    n_mal = int(round(malicious_ratio * len(smd_clients)))
    rng = np.random.default_rng(seed)
    malicious_indices = (
        sorted(rng.choice(len(smd_clients), size=n_mal, replace=False).tolist())
        if n_mal > 0 and attack_name != "none"
        else []
    )

    datasets = [SMDDataset(c.train_windows) for c in smd_clients]

    t0 = time.time()
    auc_trajectory: list[float] = []
    for round_idx in range(rounds):
        state_before = {k: v.detach().clone() for k, v in global_state.items()}
        client_states = []
        for ds in datasets:
            m = factory()
            m.load_state_dict(_to_device(global_state, device))
            final_state, _loss = train_one_client(
                m, ds, local_epochs, batch_size=batch_size, lr=lr, device=device
            )
            client_states.append(final_state)

        before_cpu = {k: v.detach().cpu() for k, v in state_before.items()}
        client_deltas = [_state_diff(s, before_cpu) for s in client_states]
        if malicious_indices:
            client_deltas = attack(client_deltas, malicious_indices)
        global_delta = aggregator(client_deltas)
        global_state = _state_apply(state_before, global_delta)

        # Cheap per-round AUC for the trajectory log; uses CPU eval to keep main GPU free
        # but we already have the model on GPU after training, so use GPU.
        eval_model = factory()
        eval_model.load_state_dict(_to_device(global_state, device))
        global_auc, _ = evaluate_lstmae(eval_model, smd_clients, device)
        auc_trajectory.append(global_auc)

    train_seconds = time.time() - t0

    # Final per-client AUC (the AUC trajectory only stored global AUCs).
    final_model = factory()
    final_model.load_state_dict(_to_device(global_state, device))
    final_auc, per_client = evaluate_lstmae(final_model, smd_clients, device)

    return {
        "backbone": "lstm_ae",
        "aggregator": aggregator_name,
        "attack": attack_name,
        "seed": seed,
        "malicious_ratio": malicious_ratio,
        "malicious_indices": malicious_indices,
        "rounds": rounds,
        "global_auc": final_auc,
        "auc_trajectory": auc_trajectory,
        "per_client_auc": per_client,
        "train_seconds": round(train_seconds, 1),
        "device": device,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    ap.add_argument("--aggregator", type=str, default=None,
                    choices=["fedavg", "median", "trimmed_mean", "krum"])
    ap.add_argument("--attack", type=str, default=None,
                    choices=["none", "gaussian", "sign_flip", "drift_mimicking"])
    ap.add_argument("--epsilon", type=float, default=None,
                    help="override attack.drift_mimicking.epsilon (W2 ε scan)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--dataset", type=str, default=None, choices=["smd", "psm", "msl"],
                    help="override config.data.dataset")
    args = ap.parse_args()

    config = load_config(args.config)
    if args.rounds is not None:
        config["fl"]["rounds"] = args.rounds
    if args.dataset is not None:
        config["data"]["dataset"] = args.dataset
    if args.epsilon is not None:
        config["attack"].setdefault("drift_mimicking", {})["epsilon"] = float(args.epsilon)

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")

    if args.matrix:
        aggregators = ["fedavg", "median", "trimmed_mean"]
        attacks = ["none", "gaussian", "sign_flip"]
        seeds = [int(s) for s in args.seeds.split(",")]
        cells = list(product(aggregators, attacks, seeds))
        print(f"Running matrix (LSTM AE): {len(cells)} cells")
        matrix_dir = out_dir / f"matrix-lstmae-{ts}"
        matrix_dir.mkdir(exist_ok=True)
        all_results = []
        for i, (agg, atk, seed) in enumerate(cells, 1):
            print(f"\n=== [{i}/{len(cells)}] aggregator={agg} attack={atk} seed={seed} ===")
            r = run_single(config, agg, atk, seed)
            print(f"    global_auc = {r['global_auc']:.4f}  ({r['train_seconds']}s)")
            print(f"    auc_trajectory: {[round(a,3) for a in r['auc_trajectory'][::5]]} (every 5 rounds)")
            all_results.append(r)
            cell_path = matrix_dir / f"cell-{i:02d}-{agg}-{atk}-s{seed}.json"
            with open(cell_path, "w") as f:
                json.dump({"result": r, "config": config}, f, indent=2)
            with open(matrix_dir / "summary.json", "w") as f:
                json.dump({"results": all_results, "config": config,
                           "n_done": len(all_results), "n_total": len(cells)}, f, indent=2)
        print(f"\nMatrix written to {matrix_dir}/")
    else:
        agg = args.aggregator or config["fl"]["aggregator"]
        atk = args.attack or config["attack"]["name"]
        seed = args.seed if args.seed is not None else int(config["experiment"]["seed"])
        r = run_single(config, agg, atk, seed)
        out_path = out_dir / f"w1-lstmae-{ts}-{agg}-{atk}-s{seed}.json"
        with open(out_path, "w") as f:
            json.dump({"result": r, "config": config}, f, indent=2)
        print(f"\nglobal_auc = {r['global_auc']:.4f}")
        print(f"Written to {out_path}")


if __name__ == "__main__":
    main()
