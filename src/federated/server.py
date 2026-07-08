"""The federated server.

The server holds the *global* (shared) parameters. Under FedAvg this contains
every parameter of the model; under FedBN the BatchNorm keys are simply never
stored/broadcast, so clients keep them local. The server itself does not need to
know which strategy is used - it just stores whatever the strategy aggregates
and broadcasts whatever the caller asks for (minus any excluded keys).
"""

from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn


class Server:
    def __init__(self, model: nn.Module):
        # Initialise the global state from the freshly-initialised model.
        self.global_state: Dict[str, torch.Tensor] = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    def get_broadcast_state(self, exclude_keys: Optional[Iterable[str]] = None) -> Dict[str, torch.Tensor]:
        """Return a copy of the shared parameters to send to clients.

        Keys in ``exclude_keys`` (e.g. BatchNorm keys for FedBN) are withheld so
        that clients retain their own local versions.
        """
        exclude = set(exclude_keys or ())
        return {
            k: v.detach().cpu().clone()
            for k, v in self.global_state.items()
            if k not in exclude
        }

    def update(self, aggregated_state: Dict[str, torch.Tensor]) -> None:
        """Overwrite the shared parameters with the freshly aggregated values."""
        for key, value in aggregated_state.items():
            self.global_state[key] = value.detach().cpu().clone()
