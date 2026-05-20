"""Sanity checks for USAD architecture (no GPU needed)."""
import torch

from models.usad import USAD, usad_anomaly_score, usad_loss


def test_usad_forward_shapes():
    model = USAD(input_dim=190, hidden_dim=40)  # window=5, features=38
    x = torch.randn(7, 190)
    w1, w2, w3 = model(x)
    assert w1.shape == (7, 190)
    assert w2.shape == (7, 190)
    assert w3.shape == (7, 190)


def test_usad_loss_runs():
    model = USAD(input_dim=190, hidden_dim=40)
    x = torch.randn(4, 190)
    w1, w2, w3 = model(x)
    l1, l2 = usad_loss(x, w1, w2, w3, epoch=1)
    assert l1.dim() == 0 and l2.dim() == 0
    # Both losses depend on graph; gradient should flow.
    l1.backward(retain_graph=True)


def test_usad_anomaly_score_shape():
    model = USAD(input_dim=190, hidden_dim=40)
    x = torch.randn(11, 190)
    s = usad_anomaly_score(model, x, alpha=0.5, beta=0.5)
    assert s.shape == (11,)
    assert (s >= 0).all()
