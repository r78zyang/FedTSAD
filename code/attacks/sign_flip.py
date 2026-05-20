"""
Sign-flip attack: malicious client returns -scale * benign_delta.

This is a classic Byzantine attack — by inverting the gradient direction,
malicious clients pull the model in the opposite direction of what their
local data would suggest.
"""
from __future__ import annotations

import torch

StateDict = dict[str, torch.Tensor]


class SignFlipAttack:
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def __call__(
        self, deltas: list[StateDict], malicious_indices: list[int]
    ) -> list[StateDict]:
        if not deltas or not malicious_indices:
            return deltas

        out: list[StateDict] = list(deltas)
        for i in malicious_indices:
            out[i] = {k: -self.scale * v for k, v in deltas[i].items()}
        return out
