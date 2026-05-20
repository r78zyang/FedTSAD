"""
MSL (Mars Science Laboratory) loader from THUML/Anomaly-Transformer consolidated format.

Source: HuggingFace mirror of THUML release. Files (in `MSL_ROOT`):
    MSL_train.npy        (58317, 55)  float64
    MSL_test.npy         (73729, 55)  float64
    MSL_test_label.npy   (73729,)     bool
    labeled_anomalies.csv             (telemanom CSV with chan_id, num_values)

Both train and test arrays are concatenations of 27 channels in the same chronological
order. The CSV gives per-channel num_values for the test set (sum = 73729). We
split test exactly by num_values, and split train proportionally
(per-channel train_share = train_total * test_num_values / 73729).

Each channel becomes one federated client (27 clients total — slightly fewer than
SMD's 28 / PSM's 28, but no resampling needed). The loader returns SMDClientData
(reused dataclass) with the same window / normalization conventions as SMD/PSM.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from .smd import SMDClientData, _windowize


MSL_NUM_FEATURES = 55
MSL_NUM_CLIENTS = 27  # number of MSL channels in labeled_anomalies.csv


def _resolve_root(root: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(root)))


def _read_msl_channels(csv_path: Path) -> list[tuple[str, int]]:
    """Read labeled_anomalies.csv, return [(chan_id, num_values), ...] for MSL only."""
    out: list[tuple[str, int]] = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["spacecraft"] == "MSL":
                out.append((row["chan_id"], int(row["num_values"])))
    return out


def _zscore_with(stats_train: np.ndarray, x: np.ndarray) -> np.ndarray:
    mu = stats_train.mean(axis=0, keepdims=True)
    sigma = stats_train.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)
    return (x - mu) / sigma


def load_msl_clients(
    root: str,
    window: int = 5,
    stride: int = 1,
    normalize: str = "zscore",
) -> list[SMDClientData]:
    """
    Load MSL and split into 27 channels (clients).

    Args:
        root: path to MSL_ROOT (containing MSL_train.npy, MSL_test.npy, etc.)
        window, stride: sliding window
        normalize: 'zscore' or 'none'
    """
    root_path = _resolve_root(root)
    train_full = np.load(root_path / "MSL_train.npy").astype(np.float32)
    test_full = np.load(root_path / "MSL_test.npy").astype(np.float32)
    labels_full = np.load(root_path / "MSL_test_label.npy").astype(np.int64)

    if test_full.shape[1] != MSL_NUM_FEATURES:
        raise ValueError(
            f"expected {MSL_NUM_FEATURES} features, got {test_full.shape[1]}"
        )
    if labels_full.shape[0] != test_full.shape[0]:
        raise ValueError(
            f"MSL test ({test_full.shape[0]}) and label ({labels_full.shape[0]}) mismatch"
        )

    channels = _read_msl_channels(root_path / "labeled_anomalies.csv")
    if len(channels) != MSL_NUM_CLIENTS:
        raise ValueError(
            f"expected {MSL_NUM_CLIENTS} MSL channels in CSV, got {len(channels)}"
        )

    sum_test = sum(n for _, n in channels)
    if sum_test != test_full.shape[0]:
        raise ValueError(
            f"sum num_values ({sum_test}) != test rows ({test_full.shape[0]})"
        )

    train_ratio = train_full.shape[0] / test_full.shape[0]

    clients: list[SMDClientData] = []
    test_offset = 0
    train_offset = 0
    for ci, (chan_id, n_test) in enumerate(channels):
        n_train = max(1, int(round(n_test * train_ratio)))
        # last channel takes whatever is left
        if ci == len(channels) - 1:
            n_train = train_full.shape[0] - train_offset

        train_chunk = train_full[train_offset : train_offset + n_train]
        test_chunk = test_full[test_offset : test_offset + n_test]
        labels_chunk = labels_full[test_offset : test_offset + n_test]

        if normalize == "zscore":
            train_norm = _zscore_with(train_chunk, train_chunk)
            test_norm = _zscore_with(train_chunk, test_chunk)
        elif normalize == "none":
            train_norm = train_chunk
            test_norm = test_chunk
        else:
            raise ValueError(f"unknown normalize: {normalize}")

        train_w = _windowize(train_norm, window, stride)
        test_w = _windowize(test_norm, window, stride)
        if labels_chunk.shape[0] >= window:
            label_w = np.stack(
                [labels_chunk[i : i + window].max() for i in range(test_w.shape[0])]
            )
        else:
            label_w = np.zeros(test_w.shape[0], dtype=np.int64)

        clients.append(SMDClientData(
            entity=f"msl-{chan_id}",
            train_windows=train_w,
            test_windows=test_w,
            test_labels_per_window=label_w,
        ))

        test_offset += n_test
        train_offset += n_train

    return clients
