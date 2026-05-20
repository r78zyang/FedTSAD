"""Sanity checks for attacks."""
import torch

from attacks import GaussianAttack, NoAttack, SignFlipAttack, build_attack


def _make_deltas(n: int = 5) -> list[dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    return [{"w": torch.randn(4)} for _ in range(n)]


def test_no_attack_is_identity():
    deltas = _make_deltas()
    out = NoAttack()(deltas, [0, 1])
    assert all(torch.allclose(deltas[i]["w"], out[i]["w"]) for i in range(len(deltas)))


def test_gaussian_only_changes_malicious():
    deltas = _make_deltas()
    benign_idx = [2, 3, 4]
    malicious_idx = [0, 1]
    out = GaussianAttack(sigma=1.0)(deltas, malicious_idx)
    for i in benign_idx:
        assert torch.allclose(deltas[i]["w"], out[i]["w"]), f"benign {i} changed"
    for i in malicious_idx:
        assert not torch.allclose(deltas[i]["w"], out[i]["w"]), f"malicious {i} unchanged"


def test_sign_flip_inverts():
    deltas = _make_deltas()
    out = SignFlipAttack(scale=1.0)(deltas, [0])
    assert torch.allclose(out[0]["w"], -deltas[0]["w"])
    # Others unchanged.
    for i in range(1, len(deltas)):
        assert torch.allclose(out[i]["w"], deltas[i]["w"])


def test_factory_dispatch():
    assert isinstance(build_attack("none"), NoAttack)
    assert isinstance(build_attack("gaussian", sigma=2.0), GaussianAttack)
    assert isinstance(build_attack("sign_flip", scale=1.5), SignFlipAttack)
