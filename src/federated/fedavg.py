"""FedAvg: Federated Averaging (McMahan et al., 2017).

FedAvg aggregates **all** model parameters by a weighted average, where each
client's weight is proportional to its number of local training samples:

    w_global = sum_k (n_k / n_total) * w_k

This includes the BatchNorm affine parameters (weight, bias) and the BatchNorm
running statistics (running_mean, running_var). That is the key difference from
FedBN, and the reason FedAvg can struggle under feature heterogeneity: it forces
every client to share a single set of normalisation statistics even though their
input distributions differ.
"""

from typing import Dict, Iterable, List, Optional, Sequence

import torch


def average_state_dicts(
    client_states: Sequence[Dict[str, torch.Tensor]],
    client_weights: Sequence[float],
    exclude_keys: Optional[Iterable[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Weighted average of a list of state dicts.

    Args:
        client_states: one state dict per client.
        client_weights: aggregation weight per client (e.g. #local samples).
        exclude_keys: keys to skip entirely (used by FedBN for BatchNorm keys).

    Returns:
        A new state dict containing the averaged tensors for every non-excluded
        key. Integer buffers (e.g. ``num_batches_tracked``) are averaged in
        float and cast back to their original dtype.
    """
    exclude = set(exclude_keys or ())
    total = float(sum(client_weights))
    if total <= 0:
        raise ValueError("Sum of client weights must be positive.")

    averaged: Dict[str, torch.Tensor] = {}
    reference = client_states[0]
    for key in reference.keys():
        if key in exclude:
            continue
        acc = torch.zeros_like(reference[key], dtype=torch.float32)
        for state, weight in zip(client_states, client_weights):
            acc += state[key].float() * (weight / total)
        averaged[key] = acc.to(reference[key].dtype)
    return averaged


class FedAvg:
    """FedAvg strategy: nothing is excluded from aggregation."""

    name = "fedavg"

    def __init__(self, model=None):
        # FedAvg averages every parameter, so there is nothing to exclude.
        self.exclude_keys: set = set()

    def aggregate(
        self,
        client_states: List[Dict[str, torch.Tensor]],
        client_weights: List[float],
    ) -> Dict[str, torch.Tensor]:
        return average_state_dicts(client_states, client_weights, self.exclude_keys)
