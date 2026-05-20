"""
Evaluate a global USAD model across all clients' test sets.

Computes per-client AUC and a global AUC over the concatenated test windows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from data.smd import SMDClientData
from models.usad import USAD, usad_anomaly_score


@dataclass
class EvalResult:
    per_client_auc: dict[str, float]
    global_auc: float
    n_test_windows: int


@torch.no_grad()
def evaluate(
    model: USAD,
    clients: list[SMDClientData],
    device: str,
    alpha: float = 0.5,
    beta: float = 0.5,
    batch_size: int = 256,
) -> EvalResult:
    model.eval()
    model = model.to(device)

    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    per_client: dict[str, float] = {}

    for c in clients:
        if c.test_windows.shape[0] == 0:
            per_client[c.entity] = float("nan")
            continue
        x = torch.from_numpy(c.test_windows).reshape(c.test_windows.shape[0], -1)
        scores: list[np.ndarray] = []
        for i in range(0, x.shape[0], batch_size):
            batch = x[i : i + batch_size].to(device)
            s = usad_anomaly_score(model, batch, alpha=alpha, beta=beta)
            scores.append(s.detach().cpu().numpy())
        scores_np = np.concatenate(scores)
        labels_np = c.test_labels_per_window
        try:
            auc = roc_auc_score(labels_np, scores_np)
        except ValueError:
            # Single-class test split (no positive or no negative); skip.
            auc = float("nan")
        per_client[c.entity] = float(auc)
        all_scores.append(scores_np)
        all_labels.append(labels_np)

    cat_scores = np.concatenate(all_scores) if all_scores else np.array([])
    cat_labels = np.concatenate(all_labels) if all_labels else np.array([])
    if cat_labels.size > 0 and len(np.unique(cat_labels)) > 1:
        global_auc = float(roc_auc_score(cat_labels, cat_scores))
    else:
        global_auc = float("nan")

    return EvalResult(
        per_client_auc=per_client,
        global_auc=global_auc,
        n_test_windows=int(cat_scores.size),
    )
