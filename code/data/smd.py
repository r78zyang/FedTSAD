"""
SMD (Server Machine Dataset) loader.

Layout expected (from OmniAnomaly repo):
  ServerMachineDataset/
    train/machine-{group}-{idx}.txt
    test/machine-{group}-{idx}.txt
    test_label/machine-{group}-{idx}.txt

Each .txt is comma-separated, 38 features per row.
28 entities total: machine-1-1..1-8, machine-2-1..2-9, machine-3-1..3-11.

For W1: each entity is one client (28 clients, naturally non-IID).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SMD_ENTITIES = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)
assert len(SMD_ENTITIES) == 28, f"expected 28 SMD entities, got {len(SMD_ENTITIES)}"

NUM_FEATURES = 38


def _resolve_root(root: str) -> Path:
    """Resolve ${SMD_ROOT} or ~/... in config strings."""
    expanded = os.path.expandvars(os.path.expanduser(root))
    return Path(expanded)


def _load_entity_split(root: Path, entity: str, split: str) -> np.ndarray:
    """Load one .txt file. split in {'train', 'test', 'test_label'}."""
    path = root / split / f"{entity}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"SMD file not found: {path}. "
            f"Did you set SMD_ROOT to .../ServerMachineDataset ?"
        )
    return np.loadtxt(path, delimiter=",", dtype=np.float32)


def _zscore(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature z-score using train statistics."""
    mu = train.mean(axis=0, keepdims=True)
    sigma = train.std(axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-6, 1.0, sigma)
    return (train - mu) / sigma, (test - mu) / sigma


def _windowize(x: np.ndarray, window: int, stride: int) -> np.ndarray:
    """Slide a window over a (T, D) matrix → (N, window, D)."""
    if x.shape[0] < window:
        return np.empty((0, window, x.shape[1]), dtype=x.dtype)
    n = (x.shape[0] - window) // stride + 1
    out = np.stack([x[i * stride : i * stride + window] for i in range(n)], axis=0)
    return out


@dataclass
class SMDClientData:
    entity: str
    train_windows: np.ndarray   # (N_train, window, D)
    test_windows: np.ndarray    # (N_test, window, D)
    test_labels_per_window: np.ndarray  # (N_test,) — 1 if any timestep in window is anomaly


class SMDDataset(Dataset):
    """Wraps one client's training windows for unsupervised training."""

    def __init__(self, windows: np.ndarray):
        self.windows = torch.from_numpy(windows)  # (N, W, D)

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        # Flatten window to (W*D,) — USAD expects 1-D input per sample.
        return self.windows[idx].reshape(-1)


def load_smd_clients(
    root: str,
    window: int = 5,
    stride: int = 1,
    normalize: str = "zscore",
    entities: list[str] | None = None,
) -> list[SMDClientData]:
    """
    Load all (or a subset of) SMD entities and return one SMDClientData per entity.

    Args:
        root: path to ServerMachineDataset/
        window, stride: sliding window params
        normalize: 'zscore' or 'none'
        entities: subset of SMD_ENTITIES; None = all 28
    """
    root_path = _resolve_root(root)
    if entities is None:
        entities = list(SMD_ENTITIES)

    clients: list[SMDClientData] = []
    for entity in entities:
        train_raw = _load_entity_split(root_path, entity, "train")
        test_raw = _load_entity_split(root_path, entity, "test")
        labels_raw = _load_entity_split(root_path, entity, "test_label").astype(np.int64)

        if train_raw.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"{entity}: expected {NUM_FEATURES} features, got {train_raw.shape[1]}"
            )

        if normalize == "zscore":
            train_norm, test_norm = _zscore(train_raw, test_raw)
        elif normalize == "none":
            train_norm, test_norm = train_raw, test_raw
        else:
            raise ValueError(f"unknown normalize: {normalize}")

        train_w = _windowize(train_norm, window, stride)
        test_w = _windowize(test_norm, window, stride)

        # Window-level label: any anomaly in window → label 1.
        if labels_raw.shape[0] >= window:
            label_w = np.stack(
                [labels_raw[i : i + window].max() for i in range(test_w.shape[0])]
            )
        else:
            label_w = np.zeros(test_w.shape[0], dtype=np.int64)

        clients.append(
            SMDClientData(
                entity=entity,
                train_windows=train_w,
                test_windows=test_w,
                test_labels_per_window=label_w,
            )
        )

    return clients


def synthetic_smd_clients(num_clients: int = 4, seed: int = 0) -> list[SMDClientData]:
    """For tests without real SMD data."""
    rng = np.random.default_rng(seed)
    clients: list[SMDClientData] = []
    window = 5
    for i in range(num_clients):
        train = rng.standard_normal((400, NUM_FEATURES)).astype(np.float32)
        test = rng.standard_normal((200, NUM_FEATURES)).astype(np.float32)
        # Inject anomalies in last 50 timesteps
        test[-50:] += rng.standard_normal((50, NUM_FEATURES)).astype(np.float32) * 5
        labels = np.zeros(test.shape[0], dtype=np.int64)
        labels[-50:] = 1
        train_w = _windowize(train, window, 1)
        test_w = _windowize(test, window, 1)
        label_w = np.stack(
            [labels[j : j + window].max() for j in range(test_w.shape[0])]
        )
        clients.append(
            SMDClientData(
                entity=f"synthetic-{i}",
                train_windows=train_w,
                test_windows=test_w,
                test_labels_per_window=label_w,
            )
        )
    return clients
