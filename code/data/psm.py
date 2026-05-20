"""
PSM (Pooled Server Metrics) loader, eBay/RANSynCoders.

Source: https://github.com/eBay/RANSynCoders/tree/main/data
Files:
  train.csv         (132481 rows, 25 features + 1 timestamp column)
  test.csv          ( 87841 rows, 25 features + 1 timestamp column)
  test_label.csv    ( 87841 rows, timestamp + binary label)

PSM is a single continuous time-series. To match our federated setup, we split the
train series into N_CLIENTS contiguous chronological chunks; each chunk is one
client's local data. The test set is shared (server-side eval after global model
training, same labels).

This intentionally introduces *temporal heterogeneity* across clients (different time
windows have different metric profiles), mirroring the SMD per-entity setup.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .smd import SMDClientData, _windowize  # reuse the dataclass + windowing logic


PSM_NUM_FEATURES = 25
PSM_DEFAULT_NUM_CLIENTS = 28  # match SMD


def _resolve_root(root: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(root)))


def _load_csv_features(path: Path, n_features: int = PSM_NUM_FEATURES) -> np.ndarray:
    """Load a PSM CSV, dropping the timestamp column. Returns (T, F) float32."""
    if not path.exists():
        raise FileNotFoundError(
            f"PSM file not found: {path}. "
            f"Did you set PSM_ROOT to .../RANSynCoders/data ?"
        )
    arr = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float32)
    # First col is timestamp, drop it.
    feats = arr[:, 1:]
    # Some PSM rows have NaN — replace with column mean for safety.
    if np.isnan(feats).any():
        col_mean = np.nanmean(feats, axis=0)
        nan_idx = np.where(np.isnan(feats))
        feats[nan_idx] = np.take(col_mean, nan_idx[1])
    if feats.shape[1] != n_features:
        raise ValueError(
            f"expected {n_features} features in {path}, got {feats.shape[1]}"
        )
    return feats


def _load_test_labels(path: Path) -> np.ndarray:
    """Load PSM test labels: 2 cols (timestamp, label). Returns (T,) int64."""
    arr = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float32)
    return arr[:, 1].astype(np.int64)


def _zscore_with(stats_train: np.ndarray, x: np.ndarray) -> np.ndarray:
    mu = stats_train.mean(axis=0, keepdims=True)
    sigma = stats_train.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)
    return (x - mu) / sigma


def load_psm_clients(
    root: str,
    window: int = 5,
    stride: int = 1,
    normalize: str = "zscore",
    num_clients: int = PSM_DEFAULT_NUM_CLIENTS,
) -> list[SMDClientData]:
    """
    Load PSM and split train into `num_clients` contiguous chronological chunks.
    Returns a list of SMDClientData (re-used dataclass) — same shape as SMD loader.

    Args:
        root: path to RANSynCoders/data/
        window, stride: sliding window
        normalize: 'zscore' (per-CLIENT, not per-dataset, to mirror SMD) or 'none'
        num_clients: number of chunks to split train into. 28 to match SMD.
    """
    root_path = _resolve_root(root)
    train_full = _load_csv_features(root_path / "train.csv")  # (T_train, F)
    test_full = _load_csv_features(root_path / "test.csv")     # (T_test, F)
    labels_full = _load_test_labels(root_path / "test_label.csv")  # (T_test,)
    if labels_full.shape[0] != test_full.shape[0]:
        raise ValueError(
            f"PSM test ({test_full.shape[0]}) and label ({labels_full.shape[0]}) lengths mismatch"
        )

    n_train = train_full.shape[0]
    chunk_len = n_train // num_clients
    if chunk_len < window + 5:
        raise ValueError(
            f"train chunk_len {chunk_len} too small for window={window}; "
            f"reduce num_clients or window"
        )

    clients: list[SMDClientData] = []
    for ci in range(num_clients):
        start = ci * chunk_len
        end = start + chunk_len if ci < num_clients - 1 else n_train
        train_chunk = train_full[start:end]

        # Per-client z-score using THIS client's training statistics, applied to its
        # share of the test set. We give every client the SAME test set (server-side
        # global eval), z-scored using each client's stats — so we compute test once
        # using a shared "global" normalization.
        if normalize == "zscore":
            train_norm = _zscore_with(train_chunk, train_chunk)
            # For PSM, test is shared; use the global train (across all clients) stats.
            # For consistency, do this once outside the loop using train_full.
            pass
        elif normalize == "none":
            train_norm = train_chunk
        else:
            raise ValueError(f"unknown normalize: {normalize}")

        train_w = _windowize(train_norm, window, stride)
        # Test windows + labels are computed once below.
        clients.append(SMDClientData(
            entity=f"psm-chunk-{ci:02d}",
            train_windows=train_w,
            test_windows=np.empty((0, window, train_chunk.shape[1]), dtype=np.float32),
            test_labels_per_window=np.empty((0,), dtype=np.int64),
        ))

    # Compute shared test windows + labels once (using global train stats).
    if normalize == "zscore":
        test_norm = _zscore_with(train_full, test_full)
    else:
        test_norm = test_full
    test_w = _windowize(test_norm, window, stride)
    if labels_full.shape[0] >= window:
        label_w = np.stack(
            [labels_full[i : i + window].max() for i in range(test_w.shape[0])]
        )
    else:
        label_w = np.zeros(test_w.shape[0], dtype=np.int64)

    # Assign the same test set to every client.
    for c in clients:
        c.test_windows = test_w
        c.test_labels_per_window = label_w

    return clients
