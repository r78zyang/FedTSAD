"""
FL client: receive global state, train locally, return delta.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from data.smd import SMDClientData, SMDDataset
from models.usad import USAD, usad_loss


StateDict = dict[str, torch.Tensor]


@dataclass
class ClientConfig:
    local_epochs: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    optimizer: str = "adam"
    device: str = "cuda"


def _state_diff(after: StateDict, before: StateDict) -> StateDict:
    """delta = after - before, per parameter."""
    return {k: (after[k] - before[k]).detach().clone() for k in after}


def _state_apply(state: StateDict, delta: StateDict) -> StateDict:
    """new = state + delta, per parameter."""
    return {k: (state[k] + delta[k]).detach().clone() for k in state}


def _to_device(state: StateDict, device: str) -> StateDict:
    return {k: v.to(device) for k, v in state.items()}


class Client:
    """
    One client = one SMD entity. Stateless across rounds; state is held by server.
    """

    def __init__(self, entity_data: SMDClientData, model_factory, config: ClientConfig):
        """
        Args:
            entity_data: SMDClientData for this client
            model_factory: callable () -> USAD instance (fresh model with right input_dim)
            config: training hyperparams
        """
        self.data = entity_data
        self.model_factory = model_factory
        self.config = config

        self._dataset = SMDDataset(entity_data.train_windows)

    @property
    def num_samples(self) -> int:
        return len(self._dataset)

    def train_round(self, global_state: StateDict, round_idx: int) -> StateDict:
        """
        Run local_epochs of training starting from global_state, return the delta.

        round_idx is 0-indexed and used to compute USAD's epoch-dependent loss schedule.
        """
        device = self.config.device
        model = self.model_factory().to(device)
        global_state_dev = _to_device(global_state, device)
        model.load_state_dict(global_state_dev)

        before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        loader = DataLoader(
            self._dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False,
        )
        # USAD has two AEs; train each with its own optimizer.
        opt_kwargs = dict(lr=self.config.lr)
        if self.config.optimizer == "adam":
            opt_ae1 = torch.optim.Adam(
                list(model.encoder.parameters()) + list(model.decoder1.parameters()),
                **opt_kwargs,
            )
            opt_ae2 = torch.optim.Adam(
                list(model.encoder.parameters()) + list(model.decoder2.parameters()),
                **opt_kwargs,
            )
        else:
            raise ValueError(f"unsupported optimizer: {self.config.optimizer}")

        model.train()
        for local_epoch in range(self.config.local_epochs):
            usad_epoch = round_idx * self.config.local_epochs + local_epoch + 1
            for batch in loader:
                x = batch.to(device)

                # Single forward for both losses (USAD original) — both opts see
                # the same model state. Two-step (forward → step → forward → step)
                # diverges adversarially because the second loss is computed on a
                # different model than the first.
                w1, w2, w3 = model(x)
                loss_ae1, loss_ae2 = usad_loss(x, w1, w2, w3, usad_epoch)

                opt_ae1.zero_grad()
                opt_ae2.zero_grad()
                loss_ae1.backward(retain_graph=True)
                loss_ae2.backward()

                # Grad clip — adversarial training is sensitive; cap norms.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                opt_ae1.step()
                opt_ae2.step()

        after = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
        before_cpu = {k: v.detach().clone().cpu() for k, v in before.items()}
        delta = _state_diff(after, before_cpu)
        return delta
