"""Routing decisions with their explanation."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.utils import Router, choose_tier
from src.config import resolve
from src.training import load_router


@dataclass
class Decision:
    """The outcome of routing one prompt."""

    tier: str
    probabilities: dict[str, float]
    threshold: float
    usage: str | None
    usage_probabilities: dict[str, float]
    routing_ms: float


class RoutingEngine:
    """Wraps a trained router, its tuned threshold and the tier names."""

    def __init__(self, router: Router, tiers: list[str], threshold: float) -> None:
        self.router, self.tiers, self.threshold = router, tiers, threshold

    @classmethod
    def from_config(cls, config: dict[str, Any], kind: str | None = None) -> "RoutingEngine":
        """Load the trained router selected in the configuration."""
        kind = kind or config["gateway"]["router"]
        folder: Path = resolve(config["gateway"]["artifacts"]) / kind
        if not (folder / "policy.json").exists():
            raise FileNotFoundError(f"No trained '{kind}' router. Run `python -m src.training --router {kind}`.")
        policy = json.loads((folder / "policy.json").read_text(encoding="utf-8"))
        tiers = [t["name"] for t in config["tiers"]]
        if policy["tiers"] != tiers:
            raise ValueError("The tiers changed since training: collect outcomes and train again.")
        return cls(load_router(kind, folder), tiers, policy["threshold"])

    def route(self, prompt: str, threshold: float | None = None) -> Decision:
        """Choose a tier for one prompt."""
        if not prompt.strip():
            raise ValueError("The prompt is empty.")
        threshold = self.threshold if threshold is None else threshold
        if not 0 <= threshold <= 1:
            raise ValueError("The threshold must be between 0 and 1.")
        start = time.perf_counter()
        success = self.router.predict_success([prompt])
        usage = self.router.predict_usage([prompt])
        elapsed = (time.perf_counter() - start) * 1000
        names, values = (usage[0], usage[1][0]) if usage else ([], [])
        usages = {name: float(value) for name, value in zip(names, values)}
        return Decision(
            tier=self.tiers[int(choose_tier(success, threshold)[0])],
            probabilities={name: float(value) for name, value in zip(self.tiers, success[0])},
            threshold=threshold,
            usage=max(usages, key=usages.get) if usages else None,
            usage_probabilities=usages,
            routing_ms=elapsed,
        )

    def word_influence(self, prompt: str, tier: str, max_words: int = 60) -> list[tuple[str, float]]:
        """Occlusion: how much P(success) drops when each word is removed.

        Positive values mean that the word makes the tier look more reliable.
        """
        words = prompt.split()[:max_words]
        if len(words) < 2:
            return [(word, 0.0) for word in words]
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
        scores = self.router.predict_success(variants)[:, self.tiers.index(tier)]
        return [(word, float(scores[0] - score)) for word, score in zip(words, scores[1:])]
