"""Shared interface, routing policy and helpers for all routers."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and, when installed, PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Router(ABC):
    """Predicts, for each prompt, the probability that each tier succeeds."""

    name = "router"

    def fit(self, prompts: Sequence[str], success: np.ndarray, usages: Sequence[str]) -> "Router":
        """Learn from a ``(prompts, tiers)`` 0/1 success matrix. No-op by default."""
        return self

    @abstractmethod
    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Return a ``(prompts, tiers)`` matrix of success probabilities."""

    def predict_usage(self, prompts: Sequence[str]) -> tuple[list[str], np.ndarray] | None:
        """Return the usage names and their probabilities, if supported."""
        return None

    def save(self, folder: Path) -> None:
        """Persist the router. Only learned routers support this."""
        raise NotImplementedError(f"{self.name} has nothing to save")


def choose_tier(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Pick the cheapest tier whose success probability reaches the threshold.

    Columns are ordered from cheapest to most expensive. If no tier is confident
    enough, the most promising one is used.
    """
    probabilities = np.atleast_2d(probabilities)
    confident = probabilities >= threshold
    return np.where(confident.any(axis=1), confident.argmax(axis=1), probabilities.argmax(axis=1))
