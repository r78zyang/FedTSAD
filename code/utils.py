"""Shared utilities: seeding, config loading."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load YAML config; deep-merge overrides on top."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def _deep_merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            base[k] = _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def resolve_device(req: str) -> str:
    if req == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return req
