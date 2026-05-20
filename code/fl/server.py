"""
Synchronous FL server. Drives the federated training loop.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from tqdm import tqdm

from .aggregators import Aggregator, StateDict
from .client import Client, _state_apply


@dataclass
class ServerConfig:
    rounds: int = 30
    device: str = "cuda"


def _state_zeros_like(state: StateDict) -> StateDict:
    return {k: torch.zeros_like(v) for k, v in state.items()}


class Server:
    """
    Holds global model state. Each round:
      1. Broadcast global state to all clients.
      2. Each client trains locally, returns a delta.
      3. (Optional) attack hook transforms deltas of malicious clients.
      4. Aggregator combines deltas → global delta.
      5. Apply global delta to global state.
    """

    def __init__(
        self,
        clients: list[Client],
        initial_state: StateDict,
        aggregator: Aggregator,
        config: ServerConfig,
        attack=None,  # callable(deltas, malicious_indices) -> deltas; or None
        malicious_indices: list[int] | None = None,
    ):
        self.clients = clients
        self.global_state = {k: v.detach().clone() for k, v in initial_state.items()}
        self.aggregator = aggregator
        self.config = config
        self.attack = attack
        self.malicious_indices = malicious_indices or []

    def fit(self) -> StateDict:
        for round_idx in tqdm(range(self.config.rounds), desc="federated rounds"):
            # 1-2. Broadcast + local train (sequentially; W1 single-GPU).
            deltas: list[StateDict] = []
            for client in self.clients:
                delta = client.train_round(self.global_state, round_idx)
                deltas.append(delta)

            # 3. Apply attack (transforms malicious clients' deltas).
            if self.attack is not None and self.malicious_indices:
                deltas = self.attack(deltas, self.malicious_indices)

            # 4. Aggregate.
            global_delta = self.aggregator(deltas)

            # 5. Apply.
            self.global_state = _state_apply(self.global_state, global_delta)

        return self.global_state
