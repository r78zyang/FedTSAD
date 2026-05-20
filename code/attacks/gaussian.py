"""
Gaussian attack: replace malicious clients' delta with N(0, sigma^2 * I) noise,
scaled to roughly the magnitude of typical benign deltas in the same round.

This is the simplest A0 (oblivious) baseline — attacker doesn't even pretend
to do useful learning, just inject calibrated Gaussian noise.
"""
from __future__ import annotations

import torch

StateDict = dict[str, torch.Tensor]


class GaussianAttack:
    def __init__(self, sigma: float = 1.0):
        self.sigma = sigma

    def __call__(
        self, deltas: list[StateDict], malicious_indices: list[int]
    ) -> list[StateDict]:
        if not deltas or not malicious_indices:
            return deltas

        # Compute scale per parameter from BENIGN deltas (so noise is calibrated
        # to the typical update magnitude — otherwise robust aggregators trivially
        # detect huge-norm outliers).
        benign = [d for i, d in enumerate(deltas) if i not in malicious_indices]
        if not benign:  # all malicious — fall back to global scale
            benign = deltas
        scales = {k: torch.stack([d[k] for d in benign]).std() for k in deltas[0]}

        out: list[StateDict] = list(deltas)
        for i in malicious_indices:
            new_delta: StateDict = {}
            for k, v in deltas[i].items():
                noise = torch.randn_like(v) * (self.sigma * scales[k])
                new_delta[k] = noise
            out[i] = new_delta
        return out
