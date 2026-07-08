"""A single federated client.

Each client owns:
* a *persistent* local model (important for FedBN, whose BatchNorm layers must
  survive across rounds instead of being overwritten by the server),
* its own styled train/test data (feature heterogeneity),
* a plain SGD local optimiser.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class Client:
    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader,
        test_loader,
        style: str,
        device: torch.device,
        lr: float = 0.01,
        momentum: float = 0.9,
    ):
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.style = style
        self.device = device
        self.lr = lr
        self.momentum = momentum

    @property
    def num_samples(self) -> int:
        """Number of local training samples (used as the aggregation weight)."""
        return len(self.train_loader.dataset)

    def set_parameters(self, shared_state: Dict[str, torch.Tensor]) -> None:
        """Load parameters received from the server.

        Only the keys present in ``shared_state`` are overwritten. Any key that
        the server withholds (e.g. BatchNorm parameters under FedBN) keeps its
        current *local* value, which is exactly what makes BN personalisation
        work.
        """
        local_state = self.model.state_dict()
        for key, value in shared_state.items():
            local_state[key] = value.to(self.device)
        self.model.load_state_dict(local_state)

    def get_parameters(self) -> Dict[str, torch.Tensor]:
        """Return a CPU copy of the full local state dict."""
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def train(self, epochs: int = 1) -> Dict[str, torch.Tensor]:
        """Run ``epochs`` of local SGD and return the updated parameters."""
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=self.momentum)
        criterion = nn.CrossEntropyLoss()

        for _ in range(epochs):
            for inputs, targets in self.train_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

        return self.get_parameters()

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float, int, float, int]:
        """Evaluate the current local model on this client's styled test set.

        Returns (accuracy, avg_loss, num_correct, sum_loss, num_samples). The raw
        counts are returned as well so the server can compute a sample-weighted
        aggregate across all clients.
        """
        self.model.eval()
        criterion = nn.CrossEntropyLoss(reduction="sum")

        num_correct = 0
        sum_loss = 0.0
        total = 0
        for inputs, targets in self.test_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            outputs = self.model(inputs)
            sum_loss += criterion(outputs, targets).item()
            preds = outputs.argmax(dim=1)
            num_correct += (preds == targets).sum().item()
            total += targets.size(0)

        accuracy = num_correct / total
        avg_loss = sum_loss / total
        return accuracy, avg_loss, num_correct, sum_loss, total
