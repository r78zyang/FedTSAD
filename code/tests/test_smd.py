"""Sanity checks for SMD synthetic loader (real SMD test deferred to integration)."""
from data.smd import SMD_ENTITIES, NUM_FEATURES, synthetic_smd_clients


def test_smd_entities_count():
    assert len(SMD_ENTITIES) == 28
    assert NUM_FEATURES == 38


def test_synthetic_loader_basic():
    clients = synthetic_smd_clients(num_clients=3, seed=0)
    assert len(clients) == 3
    for c in clients:
        assert c.train_windows.ndim == 3
        assert c.train_windows.shape[2] == NUM_FEATURES
        assert c.test_windows.shape[2] == NUM_FEATURES
        assert c.test_labels_per_window.shape[0] == c.test_windows.shape[0]
