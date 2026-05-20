"""
Attack interface: transform a list of client deltas in place of the malicious
clients. Benign client deltas are untouched.

W1 attacks: Gaussian noise injection, sign flip.
W2 attacks: IPM (W2), drift-mimicking (W3).
"""
from __future__ import annotations

from typing import Protocol

import torch

StateDict = dict[str, torch.Tensor]


class Attack(Protocol):
    """Callable[[deltas, malicious_indices], deltas']."""

    def __call__(
        self, deltas: list[StateDict], malicious_indices: list[int]
    ) -> list[StateDict]: ...


class NoAttack:
    """Identity attack — pass-through."""

    def __call__(
        self, deltas: list[StateDict], malicious_indices: list[int]
    ) -> list[StateDict]:
        return deltas


def build_attack(name: str, **kwargs) -> Attack:
    """Factory. kwargs come from config['attack'][name]."""
    name = name.lower()
    if name == "none":
        return NoAttack()
    if name == "gaussian":
        from .gaussian import GaussianAttack
        return GaussianAttack(sigma=float(kwargs.get("sigma", 1.0)))
    if name == "sign_flip":
        from .sign_flip import SignFlipAttack
        return SignFlipAttack(scale=float(kwargs.get("scale", 1.0)))
    if name == "drift_mimicking":
        from .drift_mimicking import build_drift_mimicking
        return build_drift_mimicking(**kwargs)
    raise ValueError(f"unknown attack: {name}")
