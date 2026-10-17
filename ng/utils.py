"""NewsGuard utility functions for seeding, hardware device detection, and execution timing.

Inputs: seeds, device preferences
Outputs: configured seeds, torch.device, elapsed execution times
"""

from __future__ import annotations
import os
import random
import time
from typing import Optional
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set random seeds across python random, numpy, and torch for strict determinism.

    Args:
        seed: Integer seed value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto") -> torch.device:
    """Resolve compute device automatically (cuda, mps, or cpu).

    Args:
        preference: 'auto', 'cuda', 'mps', or 'cpu'.

    Returns:
        torch.device: Resolved PyTorch device object.
    """
    pref = preference.lower().strip()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    return torch.device("cpu")


class Timer:
    """Context manager to measure wall-clock execution time in seconds.

    Attributes:
        elapsed: Elapsed time in seconds (float). Updated upon exiting context.
    """

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> Timer:
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed = time.perf_counter() - self.start_time
