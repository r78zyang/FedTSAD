"""End-to-end smoke test on synthetic data (no GPU, no SMD download needed)."""
import torch

from attacks import NoAttack
from data.smd import NUM_FEATURES, synthetic_smd_clients
from fl import Client, ClientConfig, Server, ServerConfig, build_aggregator
from models.usad import USAD


def test_one_round_synthetic_runs():
    """Sanity: 2 clients × 1 round × 1 epoch on synthetic data should finish."""
    smd_clients = synthetic_smd_clients(num_clients=2, seed=0)
    window = 5
    input_dim = window * NUM_FEATURES
    hidden_dim = 16

    def factory() -> USAD:
        return USAD(input_dim=input_dim, hidden_dim=hidden_dim)

    cc = ClientConfig(
        local_epochs=1, batch_size=64, lr=1e-3, optimizer="adam", device="cpu"
    )
    clients = [Client(d, factory, cc) for d in smd_clients]

    init_model = factory()
    initial_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    server = Server(
        clients=clients,
        initial_state=initial_state,
        aggregator=build_aggregator("fedavg"),
        config=ServerConfig(rounds=1, device="cpu"),
        attack=NoAttack(),
        malicious_indices=[],
    )
    final = server.fit()

    # Final state must have same keys as initial.
    assert set(final.keys()) == set(initial_state.keys())
    # And different values (training happened).
    diffs = [
        (final[k] - initial_state[k]).abs().sum().item() for k in initial_state
    ]
    assert sum(diffs) > 0, "model didn't change after training"
