"""A small CNN with BatchNorm layers for CIFAR-10 classification.

The BatchNorm layers are essential to this project: FedBN's whole idea is to
keep these layers *local* to each client. The network is intentionally tiny so
the benchmark runs quickly on a CPU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """Two conv blocks + one hidden FC layer, each followed by BatchNorm.

    Input : 3 x 32 x 32 (CIFAR-10)
    Output: logits over ``num_classes``.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Block 1: 3 -> 32 channels, then 2x2 max-pool (32x32 -> 16x16).
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Block 2: 32 -> 64 channels, then 2x2 max-pool (16x16 -> 8x8).
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)

        # Classifier head.
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # -> 32 x 16 x 16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # -> 64 x 8 x 8
        x = torch.flatten(x, 1)                          # -> 4096
        x = F.relu(self.bn3(self.fc1(x)))                # -> 128
        x = self.fc2(x)                                  # -> num_classes
        return x
