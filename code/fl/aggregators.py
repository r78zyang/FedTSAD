"""
Aggregators operate on lists of state-dicts (deltas), one per client.

Convention: a "delta" is `state_after - state_before` for each parameter tensor.
The aggregator returns a single state-dict-shaped delta to be applied to the
global model.

W1: FedAvg, Median, Trimmed-Mean.
W3: Krum (this file).
TODO: FLTrust (needs server-side root dataset + training step; deferred).
"""
from __future__ import annotations

from typing import Callable

import torch

StateDict = dict[str, torch.Tensor]
Aggregator = Callable[[list[StateDict]], StateDict]


def _stack(deltas: list[StateDict], key: str) -> torch.Tensor:
    """Stack the given key across clients → (K, *param_shape)."""
    return torch.stack([d[key] for d in deltas], dim=0)


def fedavg(deltas: list[StateDict]) -> StateDict:
    """Element-wise mean across clients."""
    if not deltas:
        raise ValueError("fedavg got empty deltas list")
    out: StateDict = {}
    for k in deltas[0]:
        out[k] = _stack(deltas, k).mean(dim=0)
    return out


def median(deltas: list[StateDict]) -> StateDict:
    """Coordinate-wise median across clients."""
    if not deltas:
        raise ValueError("median got empty deltas list")
    out: StateDict = {}
    for k in deltas[0]:
        out[k] = _stack(deltas, k).median(dim=0).values
    return out


def _flatten_state(s: StateDict) -> torch.Tensor:
    """Flatten a state-dict into a single 1-D tensor (in iteration order)."""
    return torch.cat([v.reshape(-1) for v in s.values()])


def krum(
    deltas: list[StateDict],
    num_malicious_estimate: int = 6,
) -> StateDict:
    """
    Krum (Blanchard et al., NeurIPS 2017).

    Picks the single client whose update minimizes the sum of squared
    distances to its k = K - f - 2 nearest neighbors (where f is the
    estimated number of malicious clients). Returns that client's delta.

    Args:
        deltas: client deltas (list of state-dicts)
        num_malicious_estimate: f. Default 6 (matches our α=0.2, K=28 setup).

    Note: Krum returns a SINGLE client's delta — not a weighted average.
    Training under Krum has higher variance per round than FedAvg.
    """
    if not deltas:
        raise ValueError("krum got empty deltas list")
    K = len(deltas)
    f = num_malicious_estimate
    k = K - f - 2
    if k <= 0:
        raise ValueError(f"Krum needs K - f - 2 > 0; got K={K}, f={f}")

    flats = torch.stack([_flatten_state(d) for d in deltas], dim=0)  # (K, d)
    sq_norms = (flats * flats).sum(dim=1)  # (K,)
    # Pairwise squared distances: ||x||² + ||y||² - 2<x,y>
    pair_dist_sq = (sq_norms.unsqueeze(0) + sq_norms.unsqueeze(1)
                    - 2.0 * (flats @ flats.transpose(0, 1)))  # (K, K)
    pair_dist_sq.fill_diagonal_(float("inf"))  # exclude self

    # For each row i, sort ascending and sum the smallest k.
    sorted_dists, _ = pair_dist_sq.sort(dim=1)  # (K, K)
    scores = sorted_dists[:, :k].sum(dim=1)  # (K,)

    selected = int(scores.argmin().item())
    return {key: deltas[selected][key].detach().clone() for key in deltas[0]}


def trimmed_mean(deltas: list[StateDict], trim_ratio: float = 0.2) -> StateDict:
    """
    Coordinate-wise trimmed mean: drop top and bottom `trim_ratio` fraction
    of values per coordinate, then average the rest.

    trim_ratio=0.2 with 28 clients drops 5 highest + 5 lowest, averages 18.
    """
    if not deltas:
        raise ValueError("trimmed_mean got empty deltas list")
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError(f"trim_ratio must be in [0, 0.5), got {trim_ratio}")

    k_clients = len(deltas)
    n_trim = int(trim_ratio * k_clients)

    out: StateDict = {}
    for key in deltas[0]:
        stacked = _stack(deltas, key)  # (K, *)
        sorted_vals, _ = stacked.sort(dim=0)
        if n_trim == 0:
            out[key] = sorted_vals.mean(dim=0)
        else:
            out[key] = sorted_vals[n_trim:-n_trim].mean(dim=0)
    return out


def build_aggregator(name: str, **kwargs) -> Aggregator:
    """Factory. Reads aggregator-specific kwargs from config."""
    name = name.lower()
    if name == "fedavg":
        return fedavg
    if name == "median":
        return median
    if name == "trimmed_mean":
        trim_ratio = float(kwargs.get("trim_ratio", 0.2))
        return lambda deltas: trimmed_mean(deltas, trim_ratio=trim_ratio)
    if name == "krum":
        f = int(kwargs.get("num_malicious_estimate", 6))
        return lambda deltas: krum(deltas, num_malicious_estimate=f)
    raise ValueError(f"unknown aggregator: {name}")
