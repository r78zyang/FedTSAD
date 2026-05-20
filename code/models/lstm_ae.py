"""
LSTM Autoencoder for time-series anomaly detection.

Architecture (Malhotra et al., 2016 — sequence-to-sequence autoencoder):
  Encoder LSTM: (B, W, D) → final hidden state (B, hidden)
  Decoder LSTM: replicate hidden W times → (B, W, hidden) → output projection → (B, W, D)
  Reconstruct x; anomaly score = per-window MSE.

Single loss, single optimizer — much simpler than USAD's adversarial setup.
Used in W1 after USAD plateau on SMD (init AUC 0.76, trained ceiling 0.77).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMAE(nn.Module):
    """
    Sequence-to-sequence LSTM autoencoder.

    Input: (B, W*D) flat (matches existing SMDDataset shape)
    Internally reshapes to (B, W, D) for LSTM.
    """

    def __init__(
        self,
        num_features: int,
        window: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
    ):
        super().__init__()
        self.num_features = num_features
        self.window = window
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_proj = nn.Linear(hidden_dim, num_features)

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_flat: (B, W*D)
        Returns:
            recon: (B, W*D) reconstructed
        """
        b = x_flat.shape[0]
        x_seq = x_flat.view(b, self.window, self.num_features)  # (B, W, D)

        # Encode: take final hidden state.
        _, (h, _) = self.encoder(x_seq)  # h: (num_layers, B, hidden_dim)

        # Decode: repeat the encoded representation W times as input,
        # let the decoder LSTM predict the next-step features.
        decoder_input = h[-1].unsqueeze(1).repeat(1, self.window, 1)  # (B, W, hidden)
        decoded, _ = self.decoder(decoder_input)  # (B, W, hidden)
        recon = self.output_proj(decoded)  # (B, W, D)

        return recon.reshape(b, -1)  # (B, W*D)


def lstmae_loss(x_flat: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
    """MSE reconstruction loss."""
    return ((x_flat - recon) ** 2).mean()


@torch.no_grad()
def lstmae_anomaly_score(model: LSTMAE, x_flat: torch.Tensor) -> torch.Tensor:
    """Per-sample anomaly score = mean squared reconstruction error per window."""
    model.eval()
    recon = model(x_flat)
    return ((x_flat - recon) ** 2).mean(dim=-1)
