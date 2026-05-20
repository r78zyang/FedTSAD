"""Sanity checks for DriftMimickingAttack."""
import torch

from attacks import DriftMimickingAttack, build_attack


def _make_deltas(n: int = 6, key_shape=(4,)) -> list[dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    return [{"w": torch.randn(*key_shape)} for _ in range(n)]


def test_no_op_when_no_malicious():
    deltas = _make_deltas()
    a = DriftMimickingAttack(epsilon=1.0)
    out = a(deltas, [])
    for i in range(len(deltas)):
        assert torch.allclose(out[i]["w"], deltas[i]["w"])


def test_only_malicious_changed():
    deltas = _make_deltas()
    benign_idx = [2, 3, 4, 5]
    malicious_idx = [0, 1]
    a = DriftMimickingAttack(epsilon=1.0)
    out = a(deltas, malicious_idx)
    for i in benign_idx:
        assert torch.allclose(deltas[i]["w"], out[i]["w"]), f"benign {i} changed"
    for i in malicious_idx:
        assert not torch.allclose(deltas[i]["w"], out[i]["w"]), f"malicious {i} unchanged"


def test_epsilon_zero_returns_drift_mean():
    """At ε=0, malicious clients send exactly μ_drift (no perturbation)."""
    deltas = _make_deltas()
    benign_idx = [2, 3, 4, 5]
    expected_mean = torch.stack([deltas[i]["w"] for i in benign_idx]).mean(dim=0)
    a = DriftMimickingAttack(epsilon=0.0)
    out = a(deltas, [0, 1])
    assert torch.allclose(out[0]["w"], expected_mean, atol=1e-6)
    assert torch.allclose(out[1]["w"], expected_mean, atol=1e-6)


def test_larger_epsilon_larger_deviation():
    """||g_adv - μ_drift|| grows with ε."""
    deltas = _make_deltas()
    benign_idx = [2, 3, 4, 5]
    mu = torch.stack([deltas[i]["w"] for i in benign_idx]).mean(dim=0)

    a1 = DriftMimickingAttack(epsilon=1.0, seed=42)
    a5 = DriftMimickingAttack(epsilon=5.0, seed=42)
    out1 = a1(deltas, [0])
    out5 = a5(deltas, [0])

    dev1 = (out1[0]["w"] - mu).norm().item()
    dev5 = (out5[0]["w"] - mu).norm().item()
    assert dev5 > dev1, f"ε=5 deviation {dev5} should exceed ε=1 deviation {dev1}"


def test_factory_dispatch():
    a = build_attack("drift_mimicking", epsilon=2.0, seed=7)
    assert isinstance(a, DriftMimickingAttack)
    assert a.epsilon == 2.0


def test_state_persists_across_rounds():
    a = DriftMimickingAttack(epsilon=1.0, drift_estimator="ewma")

    torch.manual_seed(1)
    deltas1 = [{"w": torch.randn(4)} for _ in range(6)]
    a(deltas1, [0])
    assert a._mu_drift_ewma is not None
    mu1 = a._mu_drift_ewma["w"].clone()

    torch.manual_seed(99)  # different seed → different deltas
    deltas2 = [{"w": torch.randn(4)} for _ in range(6)]
    a(deltas2, [0])
    mu2 = a._mu_drift_ewma["w"]
    # EWMA should have updated when fed different inputs.
    assert not torch.allclose(mu1, mu2, atol=1e-6)
