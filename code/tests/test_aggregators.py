"""Sanity checks for FedAvg / Median / Trimmed-Mean / Krum."""
import torch

from fl.aggregators import build_aggregator, fedavg, krum, median, trimmed_mean


def _dummy_deltas(values: list[float]) -> list[dict[str, torch.Tensor]]:
    """One-parameter state-dict per client: 'w' is a (3,) tensor of `v`."""
    return [{"w": torch.full((3,), v)} for v in values]


def test_fedavg_is_mean():
    deltas = _dummy_deltas([1.0, 2.0, 3.0, 4.0])
    out = fedavg(deltas)
    assert torch.allclose(out["w"], torch.full((3,), 2.5))


def test_median_picks_middle():
    deltas = _dummy_deltas([1.0, 2.0, 100.0])
    out = median(deltas)
    # Coordinate-wise median of [1, 2, 100] is 2.
    assert torch.allclose(out["w"], torch.full((3,), 2.0))


def test_trimmed_mean_drops_extremes():
    # 5 clients, trim_ratio=0.2 → drop 1 lowest + 1 highest, average 3 middle.
    deltas = _dummy_deltas([0.0, 1.0, 2.0, 3.0, 100.0])
    out = trimmed_mean(deltas, trim_ratio=0.2)
    # Mean of [1, 2, 3] = 2.
    assert torch.allclose(out["w"], torch.full((3,), 2.0))


def test_trimmed_mean_zero_trim_equals_fedavg():
    deltas = _dummy_deltas([1.0, 2.0, 3.0])
    a = trimmed_mean(deltas, trim_ratio=0.0)
    b = fedavg(deltas)
    assert torch.allclose(a["w"], b["w"])


def test_factory_dispatch():
    deltas = _dummy_deltas([1.0, 3.0])
    assert torch.allclose(build_aggregator("fedavg")(deltas)["w"], torch.full((3,), 2.0))
    assert torch.allclose(build_aggregator("median")(deltas)["w"], torch.full((3,), 1.0))
    # 2 clients, trim=0.2 → trim 0 each side → mean = 2.0
    assert torch.allclose(
        build_aggregator("trimmed_mean", trim_ratio=0.2)(deltas)["w"],
        torch.full((3,), 2.0),
    )


def test_krum_picks_central_client():
    """6 benign clustered around 0 + 2 outliers far away → Krum should pick a benign."""
    torch.manual_seed(0)
    benign_deltas = [{"w": torch.randn(4) * 0.1} for _ in range(6)]
    outliers = [{"w": torch.full((4,), 100.0)}, {"w": torch.full((4,), -100.0)}]
    deltas = benign_deltas + outliers
    out = krum(deltas, num_malicious_estimate=2)
    # Selected delta should be one of the benign — its w should be small.
    assert out["w"].abs().max().item() < 1.0, f"Krum picked an outlier: {out['w']}"


def test_krum_factory_dispatch():
    deltas = [{"w": torch.randn(4)} for _ in range(10)]
    a = build_aggregator("krum", num_malicious_estimate=2)
    out = a(deltas)
    # Should return a single client's delta — must equal one of the input deltas exactly.
    assert any(torch.allclose(out["w"], d["w"]) for d in deltas)


def test_aggregator_preserves_shape_and_dtype():
    deltas = [
        {"a": torch.randn(2, 3), "b": torch.randn(5)} for _ in range(4)
    ]
    out = fedavg(deltas)
    assert out["a"].shape == (2, 3)
    assert out["b"].shape == (5,)
    assert out["a"].dtype == torch.float32
