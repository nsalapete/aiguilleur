"""Train routers and tune their threshold: ``python -m src.training``."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from models.baseline import TfidfRouter
from models.utils import Router, choose_tier, set_seed
from src.config import DEFAULT_CONFIG, load_config, resolve
from src.preprocessing import read_jsonl
from src.scoring import is_correct, is_correct_lenient

LEARNED = ["tfidf", "knn", "transformer"]


@dataclass
class Table:
    """Prompts aligned with the outcome of every tier."""

    examples: list[dict]
    success: np.ndarray  # (prompts, tiers), 0 or 1
    cost: np.ndarray  # (prompts, tiers), price units per million requests
    lenient: np.ndarray | None = None  # like ``success``, but forgiving about presentation

    @property
    def prompts(self) -> list[str]:
        """Prompt texts."""
        return [e["prompt"] for e in self.examples]

    @property
    def usages(self) -> list[str]:
        """Usage labels."""
        return [e["usage"] for e in self.examples]

    def subset(self, keep: np.ndarray) -> "Table":
        """Select rows by index."""
        lenient = None if self.lenient is None else self.lenient[keep]
        return Table([self.examples[i] for i in keep], self.success[keep], self.cost[keep], lenient)

    def split(self, name: str) -> "Table":
        """Select one dataset split."""
        return self.subset(np.array([i for i, e in enumerate(self.examples) if e["split"] == name], dtype=int))


def load_table(config: dict[str, Any]) -> Table:
    """Join prompts with outcomes; prompts missing a tier are dropped."""
    outcomes: dict[str, dict[str, dict]] = {}
    for row in read_jsonl(resolve(config["data"]["outcomes"])):
        outcomes.setdefault(row["id"], {})[row["tier"]] = row
    # Grade from the raw outputs so that a change of grader never needs a new collection.
    tiers = config["tiers"]
    examples = [e for e in read_jsonl(resolve(config["data"]["examples"]))
                if all(t["name"] in outcomes.get(e["id"], {}) for t in tiers)]
    if not examples:
        raise ValueError("No complete outcomes found. Run `python -m src.collect` first.")
    success = np.array([[
        int(is_correct(outcomes[e["id"]][t["name"]]["output"], e["answer"], e["scorer"])) for t in tiers]
        for e in examples])
    cost = np.array([[
        t["price"] * (outcomes[e["id"]][t["name"]]["prompt_tokens"] + outcomes[e["id"]][t["name"]]["completion_tokens"])
        for t in tiers] for e in examples])
    lenient = np.array([[
        int(is_correct_lenient(outcomes[e["id"]][t["name"]]["output"], e["answer"], e["scorer"], e["prompt"]))
        for t in tiers] for e in examples])
    return Table(examples, success, cost, lenient)


def build_router(kind: str, config: dict[str, Any], **overrides: Any) -> Router:
    """Instantiate a learned router; neural ones are imported lazily."""
    options = {**config["routers"][kind], **overrides}
    if kind == "tfidf":
        return TfidfRouter(seed=config["seed"], **options)
    from models.advanced import KnnRouter, TransformerRouter

    return KnnRouter(**options) if kind == "knn" else TransformerRouter(seed=config["seed"], **options)


def load_router(kind: str, folder: Path) -> Router:
    """Load a trained router."""
    if kind == "tfidf":
        return TfidfRouter.load(folder)
    from models.advanced import KnnRouter, TransformerRouter

    return {"knn": KnnRouter, "transformer": TransformerRouter}[kind].load(folder)


def tune_threshold(probabilities: np.ndarray, table: Table, tolerance: float) -> float:
    """Cheapest threshold whose accuracy stays within ``tolerance`` of the best tier.

    If none qualifies, return the most accurate one (cheapest on ties).
    """
    rows = np.arange(len(table.examples))
    target = table.success.mean(axis=0).max() - tolerance
    candidates = []
    for threshold in np.linspace(0.02, 0.98, 49):
        choice = choose_tier(probabilities, threshold)
        candidates.append((table.success[rows, choice].mean(), table.cost[rows, choice].mean(), float(threshold)))
    valid = [c for c in candidates if c[0] >= target]
    best = min(valid, key=lambda c: c[1]) if valid else max(candidates, key=lambda c: (c[0], -c[1]))
    return round(best[2], 4)


def main() -> None:
    """Train the requested routers and save them with their threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--router", choices=[*LEARNED, "all"], default="all")
    args = parser.parse_args()
    config = load_config(args.config)
    table = load_table(config)
    train, val = table.split("train"), table.split("val")
    for kind in LEARNED if args.router == "all" else [args.router]:
        set_seed(config["seed"])
        start = time.perf_counter()
        router = build_router(kind, config).fit(train.prompts, train.success, train.usages)
        seconds = time.perf_counter() - start
        threshold = tune_threshold(router.predict_success(val.prompts), val, config["policy"]["tolerance"])
        folder = resolve(config["gateway"]["artifacts"]) / kind
        router.save(folder)
        policy = {"threshold": threshold, "tiers": [t["name"] for t in config["tiers"]]}
        (folder / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
        print(f"{kind}: trained in {seconds:.1f}s, threshold {threshold}")


if __name__ == "__main__":
    main()
