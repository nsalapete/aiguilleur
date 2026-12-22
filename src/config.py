"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load a YAML configuration file and check the tier definitions."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    names = [tier["name"] for tier in config["tiers"]]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("The configuration needs at least two uniquely named tiers.")
    prices = [tier["price"] for tier in config["tiers"]]
    if prices != sorted(prices):
        raise ValueError("Tiers must be listed from cheapest to most expensive.")
    return config


def resolve(path: str | Path) -> Path:
    """Resolve a path from the configuration relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
