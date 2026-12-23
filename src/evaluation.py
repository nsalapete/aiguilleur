"""Compare routers, run ablations and export routing errors: ``python -m src.evaluation``."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from models.baseline import FixedRouter, RandomRouter, RuleRouter
from models.utils import Router, choose_tier, set_seed
from src.config import DEFAULT_CONFIG, ROOT, load_config
from src.training import LEARNED, Table, build_router, load_table, tune_threshold


def bootstrap_interval(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    """95% percentile bootstrap interval of a mean."""
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(len(values), size=len(values))].mean() for _ in range(samples)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(first: np.ndarray, second: np.ndarray) -> float:
    """Exact two-sided McNemar p-value for two paired 0/1 vectors."""
    only_first = int(((first == 1) & (second == 0)).sum())
    only_second = int(((first == 0) & (second == 1)).sum())
    total = only_first + only_second
    return 1.0 if total == 0 else float(binomtest(only_first, total, 0.5).pvalue)


def error_kind(success: np.ndarray, choice: int) -> str:
    """Describe a decision given the 0/1 outcomes ordered from cheap to expensive.

    ``unsolvable``: no tier succeeds, so the router is not to blame.
    ``wrong_tier``: the chosen tier fails although another one succeeds.
    ``overspend``: correct answer, but a cheaper tier would have been enough.
    ``optimal``: the cheapest successful tier was chosen.
    """
    if not success.any():
        return "unsolvable"
    if not success[choice]:
        return "wrong_tier"
    return "optimal" if choice == int(success.argmax()) else "overspend"


def evaluate(
    name: str, router: Router, threshold: float, table: Table, config: dict[str, Any]
) -> tuple[dict, np.ndarray]:
    """Measure one router on one split. Returns the metrics and its decisions."""
    choice = choose_tier(router.predict_success(table.prompts), threshold)
    rows = np.arange(len(choice))
    correct, cost = table.success[rows, choice], table.cost[rows, choice]
    low, high = bootstrap_interval(correct, config["evaluation"]["bootstrap_samples"], config["seed"])
    # Reference: the single most accurate tier on this split.
    reference = int(table.success.mean(axis=0).argmax())
    usage = router.predict_usage(table.prompts)
    usage_f1 = None
    if usage:
        predicted = [usage[0][i] for i in usage[1].argmax(axis=1)]
        usage_f1 = round(float(f1_score(table.usages, predicted, average="macro")), 4)
    forgiving = {}
    if table.lenient is not None:
        # Same decisions, graded on content only. Routers are still trained on strict grades.
        values, best = table.lenient[rows, choice], int(table.lenient.mean(axis=0).argmax())
        forgiving = {"lenient_accuracy": round(float(values.mean()), 4),
                     "lenient_loss": round(float(table.lenient[:, best].mean() - values.mean()), 4),
                     "lenient_p_vs_best_tier": round(mcnemar(values, table.lenient[:, best]), 5)}
    return {
        "router": name,
        "threshold": threshold,
        "accuracy": round(float(correct.mean()), 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "cost": round(float(cost.mean()), 1),
        "cost_saved_vs_best_tier": round(1 - float(cost.mean() / table.cost[:, reference].mean()), 4),
        "p_vs_best_tier": round(mcnemar(correct, table.success[:, reference]), 5),
        "usage_macro_f1": usage_f1,
        **forgiving,
        "tier_share": np.bincount(choice, minlength=len(config["tiers"])).tolist(),
    }, choice


def oracle(table: Table) -> dict:
    """Upper bound: the cheapest successful tier, or the cheapest tier if all fail."""
    choice = np.where(table.success.any(axis=1), table.success.argmax(axis=1), 0)
    rows = np.arange(len(choice))
    reference = int(table.success.mean(axis=0).argmax())
    cost = float(table.cost[rows, choice].mean())
    return {"router": "oracle", "accuracy": round(float(table.success[rows, choice].mean()), 4), "cost": round(cost, 1),
            "cost_saved_vs_best_tier": round(1 - cost / float(table.cost[:, reference].mean()), 4),
            "tier_share": np.bincount(choice, minlength=table.success.shape[1]).tolist()}


ABLATIONS: list[tuple[str, str, dict[str, Any], float]] = [
    # label, router, overridden options, fraction of the training set
    ("tfidf: no character n-grams", "tfidf", {"char_ngrams": False}, 1.0),
    ("tfidf: 25% of training data", "tfidf", {}, 0.25),
    ("knn: k = 1", "knn", {"k": 1}, 1.0),
    ("knn: k = 50", "knn", {"k": 50}, 1.0),
    ("transformer: no usage loss", "transformer", {"usage_loss_weight": 0.0}, 1.0),
    ("transformer: frozen encoder", "transformer", {"freeze_encoder": True}, 1.0),
    ("transformer: 25% of training data", "transformer", {}, 0.25),
]


def markdown_tables(results: list[dict], ablations: list[dict]) -> str:
    """Format the measurements as Markdown tables."""
    titles = {"test": "Known phrasings (`test`)", "ood": "Unseen phrasings (`ood`)"}
    blocks = []
    for heading, rows in (("Results", results), ("Ablations", ablations)):
        for split, title in titles.items():
            lines = [f"### {heading}: {title}", "",
                     "| Router | Accuracy (95% CI) | McNemar p | Lenient accuracy | Lenient p | Cost "
                     "| Saved vs best tier | Usage F1 |",
                     "|---|---|---|---|---|---|---|---|"]
            for row in (r for r in rows if r["split"] == split):
                interval = f" ({row['ci_low']:.1%} to {row['ci_high']:.1%})" if "ci_low" in row else ""
                f1, lenient = row.get("usage_macro_f1"), row.get("lenient_accuracy")
                strict_p, lenient_p = (
                    "" if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"
                    for p in (row.get("p_vs_best_tier"), row.get("lenient_p_vs_best_tier")))
                lines.append(f"| {row['router']} | {row['accuracy']:.1%}{interval} | {strict_p} | "
                             f"{'' if lenient is None else f'{lenient:.1%}'} | {lenient_p} | {row['cost']:.0f} | "
                             f"{row['cost_saved_vs_best_tier']:.1%} | {'' if f1 is None else f'{f1:.3f}'} |")
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    """Run the full comparison and write everything under ``results/``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)
    table, n_tiers = load_table(config), len(config["tiers"])
    train, val = table.split("train"), table.split("val")
    tests = {"test": table.split("test"), "ood": table.split("ood")}
    names = [t["name"] for t in config["tiers"]]

    def fitted(kind: str, options: dict[str, Any], fraction: float = 1.0) -> tuple[Router, float]:
        """Train on (part of) the training split and tune on validation."""
        set_seed(config["seed"])
        order = np.random.default_rng(config["seed"]).permutation(len(train.examples))
        part = train.subset(np.sort(order[: max(1, int(len(order) * fraction))]))
        router = build_router(kind, config, **options).fit(part.prompts, part.success, part.usages)
        return router, tune_threshold(router.predict_success(val.prompts), val, config["policy"]["tolerance"])

    systems: list[tuple[str, Router, float]] = [
        (f"always {name}", FixedRouter(i, n_tiers), 0.5) for i, name in enumerate(names)
    ]
    systems += [("random", RandomRouter(n_tiers, config["seed"]), 0.5), ("rules", RuleRouter(n_tiers), 0.5)]
    systems += [(kind, *fitted(kind, {})) for kind in LEARNED]

    results, errors, curves = [], [], []
    for split, part in tests.items():
        rows = np.arange(len(part.examples))
        for name, router, threshold in systems:
            metrics, choice = evaluate(name, router, threshold, part, config)
            results.append({"split": split, **metrics})
            if name not in LEARNED:
                continue
            probabilities = router.predict_success(part.prompts)
            for step in np.linspace(0.02, 0.98, 49):
                picked = choose_tier(probabilities, step)
                curves.append({"split": split, "router": name, "threshold": round(float(step), 3),
                               "accuracy": part.success[rows, picked].mean(), "cost": part.cost[rows, picked].mean()})
            for i, example in enumerate(part.examples):
                kind = error_kind(part.success[i], int(choice[i]))
                if kind != "optimal":
                    errors.append({"split": split, "router": name, "error": kind, "chosen": names[choice[i]],
                                   "succeeding": "|".join(n for n, s in zip(names, part.success[i]) if s),
                                   "usage": example["usage"], "lang": example["lang"],
                                   "difficulty": example["difficulty"], "id": example["id"],
                                   "prompt": example["prompt"]})
        results.append({"split": split, **oracle(part)})

    ablations = []
    for label, kind, options, fraction in ABLATIONS:
        router, threshold = fitted(kind, options, fraction)
        for split, part in tests.items():
            ablations.append({"split": split, **evaluate(label, router, threshold, part, config)[0]})

    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    payload = {"sizes": {s: len(table.split(s).examples) for s in ("train", "val", "test", "ood")},
               "tiers": names, "results": results, "ablations": ablations}
    (folder / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (folder / "tables.md").write_text(markdown_tables(results, ablations), encoding="utf-8")
    pd.DataFrame(curves).to_csv(folder / "curves.csv", index=False)
    pd.DataFrame(errors).to_csv(folder / "routing_errors.csv", index=False)
    columns = ["split", "router", "accuracy", "ci_low", "ci_high", "cost", "cost_saved_vs_best_tier",
               "p_vs_best_tier", "lenient_accuracy", "lenient_p_vs_best_tier", "tier_share"]
    pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_rows", 100)
    print(pd.DataFrame(results)[columns].to_string(index=False))
    print(pd.DataFrame(ablations)[columns].to_string(index=False))


if __name__ == "__main__":
    main()
