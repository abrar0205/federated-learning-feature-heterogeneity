"""FedBN: Federated learning with local BatchNorm (Li et al., ICLR 2021).

FedBN is a tiny but effective modification of FedAvg:

    * Aggregate every parameter EXCEPT the BatchNorm layers.
    * Each client KEEPS its own BatchNorm affine parameters (weight, bias) and
      running statistics (running_mean, running_var, num_batches_tracked).

Why this helps under feature heterogeneity
------------------------------------------
BatchNorm normalises activations using per-channel statistics estimated from the
data. When clients have different input styles (dark, high-contrast, noisy,
blurry, ...), their activation statistics genuinely differ. Averaging BatchNorm
parameters/statistics across such clients (as FedAvg does) blends incompatible
distributions and produces a normalisation that fits no client well.

By keeping BatchNorm local, FedBN lets each client absorb its own
domain/feature shift in the normalisation layers, while still collaboratively
learning the shared convolutional/linear feature extractor and classifier. The
result is a *personalised* model per client that typically trains more stably
and reaches higher, more uniform accuracy across heterogeneous clients.

Implementation
--------------
FedBN == FedAvg with ``exclude_keys`` set to all BatchNorm parameter/buffer keys.
Because the server never broadcasts these keys, ``Client.set_parameters`` leaves
each client's BatchNorm layers untouched between rounds.
"""

from typing import Set

import torch.nn as nn

from .fedavg import FedAvg

# BatchNorm variants whose parameters/buffers must stay local under FedBN.
_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def get_bn_keys(model: nn.Module) -> Set[str]:
    """Collect the state_dict keys belonging to BatchNorm layers.

    This captures BOTH learnable parameters (weight, bias) AND buffers
    (running_mean, running_var, num_batches_tracked), matching how they appear
    in ``model.state_dict()``.
    """
    keys: Set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, _BN_TYPES):
            for param_name, _ in module.named_parameters(recurse=False):
                keys.add(f"{module_name}.{param_name}" if module_name else param_name)
            for buffer_name, _ in module.named_buffers(recurse=False):
                keys.add(f"{module_name}.{buffer_name}" if module_name else buffer_name)
    return keys


class FedBN(FedAvg):
    """FedBN strategy: FedAvg but with BatchNorm keys excluded from aggregation."""

    name = "fedbn"

    def __init__(self, model: nn.Module):
        super().__init__(model)
        # The ONLY difference from FedAvg: never aggregate BatchNorm keys.
        self.exclude_keys = get_bn_keys(model)
