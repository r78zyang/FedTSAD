"""
USAD: UnSupervised Anomaly Detection on multivariate time series (KDD '20).
Audibert, J. et al.

Architecture:
  Encoder E: input → z
  Decoder D1, D2: z → x_hat

Adversarial training (USAD original, KDD '20 Eq. 4-5):
  AE1(x) = D1(E(x))
  AE2(x) = D2(E(x))
  AE2(AE1(x)) = D2(E(D1(E(x))))         # AE2 tries to RECONSTRUCT AE1's output

  L_AE1 = (1/n) * ||x - AE1(x)||² + (1 - 1/n) * ||x - AE2(AE1(x))||²
  L_AE2 = (1/n) * ||x - AE2(x)||² - (1 - 1/n) * ||x - AE2(AE1(x))||²

  AE1 acts like a generator (wants AE2 to reconstruct its output well).
  AE2 acts like a discriminator (wants ||x - AE2(AE1(x))|| large for distorted reconstructions).

Anomaly score at inference (USAD original):
  score(x) = α ||x - AE1(x)|| + β ||x - AE2(AE1(x))||
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden // 2),
        nn.ReLU(),
        nn.Linear(hidden // 2, out_dim),
    )


class USAD(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 40):
        """
        Args:
            input_dim: window * num_features (flattened)
            hidden_dim: encoder bottleneck dim
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Encoder: input → hidden_dim
        self.encoder = _mlp(input_dim, max(hidden_dim * 4, 128), hidden_dim)
        # Decoders: hidden_dim → input
        self.decoder1 = _mlp(hidden_dim, max(hidden_dim * 4, 128), input_dim)
        self.decoder2 = _mlp(hidden_dim, max(hidden_dim * 4, 128), input_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            w1: AE1(x)        = D1(E(x))
            w2: AE2(x)        = D2(E(x))
            w3: AE2(AE1(x))   = D2(E(D1(E(x))))   # USAD-original (paper Eq. 4-5)
        """
        z = self.encoder(x)
        w1 = self.decoder1(z)
        w2 = self.decoder2(z)
        z1 = self.encoder(w1)        # encode AE1's output
        w3 = self.decoder2(z1)        # AE2 reconstructs AE1's output
        return w1, w2, w3


def usad_loss(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute (loss_AE1, loss_AE2) per the USAD adversarial training schedule.

    epoch is 1-indexed (n=1 means first epoch → 1/n = 1 → pure reconstruction).
    """
    n = max(1, epoch)
    inv_n = 1.0 / n

    rec1 = ((x - w1) ** 2).mean()
    rec2 = ((x - w2) ** 2).mean()
    adv = ((x - w3) ** 2).mean()

    loss_ae1 = inv_n * rec1 + (1.0 - inv_n) * adv
    loss_ae2 = inv_n * rec2 - (1.0 - inv_n) * adv
    return loss_ae1, loss_ae2


@torch.no_grad()
def usad_anomaly_score(
    model: USAD, x: torch.Tensor, alpha: float = 0.5, beta: float = 0.5
) -> torch.Tensor:
    """
    Per-sample anomaly score. Higher = more anomalous.
    """
    model.eval()
    w1, _, w3 = model(x)
    s1 = ((x - w1) ** 2).mean(dim=-1)
    s3 = ((x - w3) ** 2).mean(dim=-1)
    return alpha * s1 + beta * s3
