"""Baseline routers: fixed, random, hand-written rules and TF-IDF."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from models.utils import Router


def _one_hot(choices: np.ndarray, n_tiers: int) -> np.ndarray:
    """Turn hard decisions into a probability-like matrix."""
    return np.eye(n_tiers)[choices]


class FixedRouter(Router):
    """Always uses the same tier."""

    def __init__(self, tier: int, n_tiers: int) -> None:
        self.tier, self.n_tiers, self.name = tier, n_tiers, f"always-{tier}"

    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Put all the mass on the configured tier."""
        return _one_hot(np.full(len(prompts), self.tier), self.n_tiers)


class RandomRouter(Router):
    """Draws a tier uniformly at random."""

    name = "random"

    def __init__(self, n_tiers: int, seed: int) -> None:
        self.n_tiers, self.seed = n_tiers, seed

    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Draw reproducible random decisions."""
        rng = np.random.default_rng(self.seed)
        return _one_hot(rng.integers(self.n_tiers, size=len(prompts)), self.n_tiers)


class RuleRouter(Router):
    """Hand-written heuristic based on keywords, digits and length."""

    name = "rules"

    def __init__(self, n_tiers: int) -> None:
        self.n_tiers = n_tiers

    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Send maths and code to the top tier, short prompts to the bottom one."""
        choices = []
        for prompt in prompts:
            if re.search(r"\d\s*[*+/-]\s*\(?\d|\bprint\(|\bfor \w+ in\b", prompt):
                choices.append(self.n_tiers - 1)
            elif len(prompt) < 110:
                choices.append(0)
            else:
                choices.append(self.n_tiers // 2)
        return _one_hot(np.array(choices, dtype=int), self.n_tiers)


class TfidfRouter(Router):
    """TF-IDF features with one logistic regression per tier, plus a usage head."""

    name = "tfidf"

    def __init__(self, C: float = 3.0, char_ngrams: bool = True, seed: int = 42) -> None:
        self.C, self.seed = C, seed
        parts = [("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True))]
        if char_ngrams:
            parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)))
        self.features = FeatureUnion(parts)
        self.success_models: list = []
        self.usage_model = LogisticRegression(C=C, max_iter=2000)

    def fit(self, prompts: Sequence[str], success: np.ndarray, usages: Sequence[str]) -> "TfidfRouter":
        """Fit the vectoriser, the per-tier success models and the usage model."""
        x = self.features.fit_transform(prompts)
        self.success_models = []
        for tier in range(success.shape[1]):
            target = success[:, tier].astype(int)
            # A tier that always (or never) succeeds has a single class.
            if len(set(target)) == 1:
                model = DummyClassifier(strategy="constant", constant=target[0])
            else:
                model = LogisticRegression(C=self.C, max_iter=2000)
            self.success_models.append(model.fit(x, target))
        self.usage_model.fit(x, list(usages))
        return self

    def predict_success(self, prompts: Sequence[str]) -> np.ndarray:
        """Probability of success for each tier."""
        x = self.features.transform(prompts)
        columns = []
        for model in self.success_models:
            if list(model.classes_) == [0, 1]:
                columns.append(model.predict_proba(x)[:, 1])
            else:
                columns.append(np.full(len(prompts), float(model.classes_[0])))
        return np.column_stack(columns)

    def predict_usage(self, prompts: Sequence[str]) -> tuple[list[str], np.ndarray]:
        """Usage probabilities from the dedicated classifier."""
        x = self.features.transform(prompts)
        return list(self.usage_model.classes_), self.usage_model.predict_proba(x)

    def save(self, folder: Path) -> None:
        """Save the fitted router with joblib."""
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, folder / "router.joblib")

    @staticmethod
    def load(folder: Path) -> "TfidfRouter":
        """Load a router saved by :meth:`save`. Only open files you trust."""
        return joblib.load(folder / "router.joblib")
