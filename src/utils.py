"""General utilities: reproducibility, device selection, small helpers."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix all relevant RNGs so runs are reproducible.

    Note: perfect determinism on GPU is not guaranteed, but this is more than
    enough for an educational benchmark.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "auto") -> torch.device:
    """Return a torch.device.

    preference: "auto" | "cpu" | "cuda".
    The project runs on CPU by default and uses CUDA only if it is available.
    """
    preference = (preference or "auto").lower()
    if preference == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Number of trainable parameters (handy for the report)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
