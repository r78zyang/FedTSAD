"""
D_traj diagnostic sketch (single cell, SMD seed 0, anti_drift ε=10, FedAvg).

Goal: validate that the §3.3 framework's "cross-round trajectory" information
source (D_traj) is empirically implementable.

Phase 1: run anti_drift + FedAvg, log per-client cumulative trajectories T_i.
Phase 2: compute trim-mean(T_pop) and cos(T_i, T_pop); flag clients with cos < 0.
         Compare to ground truth malicious_indices → TPR / FPR.
Phase 3: re-run with FedAvg restricted to non-flagged clients → post-filter AUC.

Pass criteria (all 3 must hold):
  TPR ≥ 5/6 (≥0.833)
  FPR ≤ 2/22 (≤0.091)
  filtered AUC ≥ 0.70

Output: results/w3_dtraj_sketch_smd_seed0_eps10.json
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

# Path setup — repo `code/` dir resolved relative to this script (code/scripts/)
CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from attacks import build_attack
from data.smd import load_smd_clients
from fl.client import _state_apply
from models.lstm_ae import LSTMAE
# `_state_diff` lives in run_w1_lstmae.py; import via path
import importlib.util
_w1_path = str(CODE_DIR / "scripts" / "run_w1_lstmae.py")
spec = importlib.util.spec_from_file_location("run_w1_lstmae", _w1_path)
_w1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_w1)
_state_diff = _w1._state_diff
SMDDataset = _w1.SMDDataset
train_one_client = _w1.train_one_client
evaluate_lstmae = _w1.evaluate_lstmae
set_seed = _w1.set_seed
resolve_device = _w1.resolve_device
_to_device = _w1._to_device


def _flatten_state(s: dict) -> torch.Tensor:
    return torch.cat([v.detach().reshape(-1).cpu() for v in s.values()])


def fedavg_subset(deltas, exclude_idx: set[int]):
    """FedAvg over deltas EXCLUDING clients in exclude_idx."""
    keep = [d for i, d in enumerate(deltas) if i not in exclude_idx]
    if not keep:
        raise ValueError("filtered FedAvg: all clients excluded")
    out = {}
    for k in keep[0]:
        stacked = torch.stack([d[k] for d in keep], dim=0)
        out[k] = stacked.mean(dim=0)
    return out


def run_phase(
    config, attack_kwargs, malicious_indices, *,
    flagged: set[int] | None = None, log_trajectories: bool = False
):
    """Run T rounds of FedAvg + anti_drift; optionally exclude flagged from agg.

    Returns dict with global_auc, auc_trajectory, per-client cumulative T_i flat.
    """
    set_seed(config["experiment"]["seed"])
    device = resolve_device(config["experiment"]["device"])

    smd_clients, num_features = _w1._load_dataset("smd", config)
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

    attack = build_attack("drift_mimicking", **attack_kwargs)
    datasets = [SMDDataset(c.train_windows) for c in smd_clients]
    K = len(datasets)

    cum_traj = None
    if log_trajectories:
        # accumulate flat sum of deltas per client
        cum_traj = [None] * K

    auc_trajectory = []
    for r in tqdm(range(rounds), desc=f"rounds (filter={flagged is not None})"):
        state_before = {k: v.detach().clone() for k, v in global_state.items()}
        client_states = []
        for ds in datasets:
            m = factory()
            m.load_state_dict(_to_device(global_state, device))
            final_state, _ = train_one_client(m, ds, local_epochs, batch_size=batch_size, lr=lr, device=device)
            client_states.append(final_state)

        before_cpu = {k: v.detach().cpu() for k, v in state_before.items()}
        client_deltas = [_state_diff(s, before_cpu) for s in client_states]
        if malicious_indices:
            client_deltas = attack(client_deltas, malicious_indices)

        if log_trajectories:
            for i, d in enumerate(client_deltas):
                flat = _flatten_state(d)
                cum_traj[i] = flat if cum_traj[i] is None else cum_traj[i] + flat

        if flagged is not None:
            global_delta = fedavg_subset(client_deltas, exclude_idx=flagged)
        else:
            # Standard FedAvg
            out = {}
            for k in client_deltas[0]:
                out[k] = torch.stack([d[k] for d in client_deltas], dim=0).mean(dim=0)
            global_delta = out

        global_state = _state_apply(state_before, global_delta)

        eval_model = factory()
        eval_model.load_state_dict(_to_device(global_state, device))
        global_auc, _ = evaluate_lstmae(eval_model, smd_clients, device)
        auc_trajectory.append(global_auc)

    final_model = factory()
    final_model.load_state_dict(_to_device(global_state, device))
    final_auc, _ = evaluate_lstmae(final_model, smd_clients, device)

    return {
        "global_auc": final_auc,
        "auc_trajectory": auc_trajectory,
        "cum_trajectories": cum_traj,
    }


def detect_dtraj(cum_trajectories: list[torch.Tensor], trim: int = 6):
    """
    Compute D_traj scores.
      T_i = cum trajectory of client i (flat tensor)
      T_pop = element-wise trim-mean over the K - 2*trim trajectories
              with smallest ||T_i|| (drop top `trim` AND bottom `trim` by L2 norm,
              i.e., trimmed mean approach robust to extremes both ways).
              Actually for our setting attackers have larger ||T_i||, so simpler
              choice: drop top `trim` by L2 norm (since we estimate trim malicious).
      score_i = cos(T_i, T_pop)
    """
    K = len(cum_trajectories)
    flats = torch.stack(cum_trajectories, dim=0)  # (K, d)
    norms = flats.norm(dim=1)  # (K,)

    # Strategy 1: drop top `trim` by norm (assumes attackers have larger T_i)
    keep_idx = norms.argsort()[:K - trim]  # K-trim smallest norms
    T_pop = flats[keep_idx].mean(dim=0)  # (d,)

    # Cosine similarity per client
    eps = 1e-12
    cos = (flats @ T_pop) / (flats.norm(dim=1).clamp(min=eps) * T_pop.norm().clamp(min=eps))
    return {
        "norms": norms.tolist(),
        "cos_to_Tpop": cos.tolist(),
        "T_pop_norm": float(T_pop.norm().item()),
    }


def main():
    cfg_path = str(CODE_DIR / "configs" / "base.yaml")
    config = yaml.safe_load(open(cfg_path))
    config["experiment"]["seed"] = 0
    config["data"]["dataset"] = "smd"
    config["data"]["root"] = os.environ.get("SMD_ROOT", "data/ServerMachineDataset")
    config["fl"]["aggregator"] = "fedavg"

    # Anti_drift attack at ε=10, oracle (A2) drift
    attack_kwargs = {
        **config["attack"].get("drift_mimicking", {}),
        "epsilon": 10.0,
        "direction": "anti_drift",
        "drift_estimator": "oracle",
        "seed": 0,
    }

    # Determine malicious_indices (matches existing run convention, seed=0)
    malicious_ratio = float(config["attack"]["malicious_ratio"])
    n_clients = 28  # SMD has 28
    n_mal = int(round(malicious_ratio * n_clients))
    rng = np.random.default_rng(0)
    malicious_indices = sorted(rng.choice(n_clients, size=n_mal, replace=False).tolist())
    print(f"malicious_indices = {malicious_indices}")

    out_dir = CODE_DIR / "results" / "w3_dtraj_sketch_smd_seed0_eps10"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----- Phase 1: anti_drift + FedAvg, log trajectories -----
    print("\n=== Phase 1: anti_drift + FedAvg (logging T_i) ===")
    t0 = time.time()
    phase1 = run_phase(config, attack_kwargs, malicious_indices, log_trajectories=True)
    print(f"  attacked AUC = {phase1['global_auc']:.4f}  ({time.time()-t0:.0f}s)")

    # ----- Phase 2: detector -----
    print("\n=== Phase 2: D_traj detection ===")
    detection = detect_dtraj(phase1["cum_trajectories"], trim=6)
    cos_scores = detection["cos_to_Tpop"]
    norms = detection["norms"]
    flagged = sorted([i for i, c in enumerate(cos_scores) if c < 0])
    tp = sum(1 for i in flagged if i in malicious_indices)
    fp = sum(1 for i in flagged if i not in malicious_indices)
    n_mal_actual = len(malicious_indices)
    n_ben_actual = n_clients - n_mal_actual
    tpr = tp / max(1, n_mal_actual)
    fpr = fp / max(1, n_ben_actual)

    print(f"  flagged = {flagged}")
    print(f"  malicious_indices = {malicious_indices}")
    print(f"  TPR = {tp}/{n_mal_actual} = {tpr:.3f}  (threshold ≥ 5/6 = 0.833)")
    print(f"  FPR = {fp}/{n_ben_actual} = {fpr:.3f}  (threshold ≤ 2/22 = 0.091)")
    print(f"  per-client cos to T_pop:")
    for i, (c, n) in enumerate(zip(cos_scores, norms)):
        tag = "[MAL]" if i in malicious_indices else "     "
        flagged_tag = "<--FLAG" if i in flagged else ""
        print(f"    client {i:2d} {tag}: cos={c:+.4f}  ||T||={n:.3f}  {flagged_tag}")

    # ----- Phase 3: filtered FedAvg -----
    print(f"\n=== Phase 3: FedAvg filtered (excluding {len(flagged)} flagged) ===")
    flagged_set = set(flagged)
    t0 = time.time()
    phase3 = run_phase(config, attack_kwargs, malicious_indices, flagged=flagged_set)
    filtered_auc = phase3["global_auc"]
    print(f"  filtered AUC = {filtered_auc:.4f}  ({time.time()-t0:.0f}s)")

    # ----- Decision -----
    pass_tpr = tpr >= 5/6 - 1e-9
    pass_fpr = fpr <= 2/22 + 1e-9
    pass_auc = filtered_auc >= 0.70 - 1e-9
    overall_pass = pass_tpr and pass_fpr and pass_auc

    print(f"\n=== Decision ===")
    print(f"  TPR ≥ 5/6: {'PASS' if pass_tpr else 'FAIL'}  ({tp}/{n_mal_actual})")
    print(f"  FPR ≤ 2/22: {'PASS' if pass_fpr else 'FAIL'}  ({fp}/{n_ben_actual})")
    print(f"  AUC ≥ 0.70: {'PASS' if pass_auc else 'FAIL'}  ({filtered_auc:.4f})")
    print(f"  Overall: {'***PASS — write into §5***' if overall_pass else '***FAIL — withdraw, do not write***'}")

    out = {
        "malicious_indices": malicious_indices,
        "attacked_auc": phase1["global_auc"],
        "attacked_auc_trajectory": phase1["auc_trajectory"],
        "detection": {
            "flagged": flagged,
            "cos_scores": cos_scores,
            "trajectory_norms": norms,
            "T_pop_norm": detection["T_pop_norm"],
            "trim": 6,
            "threshold": "cos < 0",
        },
        "tpr": tpr,
        "fpr": fpr,
        "filtered_auc": filtered_auc,
        "filtered_auc_trajectory": phase3["auc_trajectory"],
        "pass_tpr": pass_tpr,
        "pass_fpr": pass_fpr,
        "pass_auc": pass_auc,
        "overall_pass": overall_pass,
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
