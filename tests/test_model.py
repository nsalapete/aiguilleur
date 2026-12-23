"""Tests for preprocessing, grading, routers and evaluation metrics."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from models.baseline import FixedRouter, RandomRouter, RuleRouter, TfidfRouter
from models.utils import choose_tier
from src.config import load_config
from src.evaluation import bootstrap_interval, error_kind, evaluate, mcnemar, oracle
from src.inference import RoutingEngine
from src.preprocessing import USAGES, generate_examples
from src.scoring import is_correct, is_correct_lenient, strip_reasoning
from src.training import Table, tune_threshold


@pytest.fixture(scope="module")
def examples():
    return generate_examples(60, seed=1, val=0.2, test=0.2)


@pytest.fixture(scope="module")
def table(examples):
    """The cheap tier only solves extraction; the expensive one solves everything."""
    rows = [vars(e) for e in examples]
    success = np.array([[int(e.usage == "extraction"), 1] for e in examples])
    return Table(rows, success, np.tile([1.0, 10.0], (len(rows), 1)))


def test_generation_is_reproducible_and_unique(examples):
    assert examples == generate_examples(60, seed=1, val=0.2, test=0.2)
    assert len({e.prompt for e in examples}) == len(examples) == 60 * len(USAGES)


def test_held_out_phrasings_only_appear_in_ood(examples):
    assert {e.template for e in examples if e.split == "ood"} == {3}
    assert 3 not in {e.template for e in examples if e.split != "ood"}


def test_reference_answers_pass_their_own_grader(examples):
    assert all(is_correct(e.answer, e.answer, e.scorer) for e in examples)


def test_generation_rejects_bad_fractions():
    with pytest.raises(ValueError):
        generate_examples(5, 1, 0.6, 0.6)


@pytest.mark.parametrize("output, answer, scorer, expected", [
    ("The result is 1,234.", "1234", "number", True),
    ("12 + 3 = 15", "15", "number", True),
    ("-4", "4", "number", False),
    ("no idea", "4", "number", False),
    ("Positive.", "positive", "label", True),
    ("positive or negative", "positive", "label", False),
    ('"Lyon".', "Lyon", "text", True),
    ("The city is Lyon", "Lyon", "text", False),
    ("<think>maybe 3</think> 5", "5", "number", True),
    ("<think>it is 5", "5", "number", False),
])
def test_grading(output, answer, scorer, expected):
    assert is_correct(output, answer, scorer) is expected


@pytest.mark.parametrize("output, answer, scorer, expected", [
    ("**Order Number:** 72347\n\nAnything else?", "72347", "text", True),
    ("It goes to Turin", "Austin", "text", False),
    ("example.com", "yanis7@example.com", "text", False),
    ("Hello, Awa here. My order 48213 should be delivered to Porto.", "Porto", "text", False),
    ("STONE TICKET RIVER", "STONE, TICKET, RIVER", "text", True),
    ("STONE TIKET RIVER", "STONE, TICKET, RIVER", "text", False),
    ("apple, apple, forest", "apple, forest", "text", False),
    ("It prints **`26`**, the max of [26, 22, 16].", "26", "number", True),
    ("It prints **`51`** because 27 + 4 = 31, no, 3", "31", "number", False),
    ("The customer left happy.", "positive", "label", True),
    ("The customer is not happy.", "positive", "label", False),
    ("The customer is not happy.", "negative", "label", True),
    ("<think>**7**</think>", "7", "number", False),
])
def test_lenient_grading(output, answer, scorer, expected):
    prompt = "Extract the city.\nHello, Awa here. My order 48213 should be delivered to Porto."
    assert is_correct_lenient(output, answer, scorer, prompt) is expected


def test_unknown_scorer_is_rejected():
    with pytest.raises(ValueError):
        is_correct("a", "a", "vibes")


def test_strip_reasoning():
    assert strip_reasoning("<think>a\nb</think>\n\nok") == "ok"


def test_policy_prefers_cheapest_confident_tier():
    probabilities = np.array([[0.9, 0.95], [0.2, 0.8], [0.3, 0.1]])
    assert choose_tier(probabilities, 0.7).tolist() == [0, 1, 0]


def test_simple_baselines():
    prompts = ["Compute 3 * 4", "Hi", "word " * 60]
    assert FixedRouter(1, 3).predict_success(prompts).argmax(1).tolist() == [1, 1, 1]
    assert RuleRouter(3).predict_success(prompts).argmax(1).tolist() == [2, 0, 1]
    random = RandomRouter(3, 0)
    assert np.array_equal(random.predict_success(prompts), random.predict_success(prompts))


def test_tfidf_learns_saves_and_loads(table, tmp_path):
    train, test = table.split("train"), table.split("test")
    router = TfidfRouter().fit(train.prompts, train.success, train.usages)
    probabilities = router.predict_success(test.prompts)
    assert probabilities.shape == (len(test.examples), 2)
    # The second tier always succeeds: single-class targets must be handled.
    assert np.all(probabilities[:, 1] == 1)
    assert ((probabilities[:, 0] > 0.5) == test.success[:, 0]).mean() > 0.9
    router.save(tmp_path)
    assert np.allclose(TfidfRouter.load(tmp_path).predict_success(test.prompts), probabilities)


def test_threshold_saves_money_without_losing_quality(table):
    probabilities = table.success * 0.9
    threshold = tune_threshold(probabilities, table, tolerance=0.0)
    choice = choose_tier(probabilities, threshold)
    rows = np.arange(len(choice))
    assert table.success[rows, choice].mean() == 1
    assert table.cost[rows, choice].mean() < 10


def test_statistics():
    a = np.array([1] * 20 + [0] * 5)
    assert mcnemar(a, a) == 1.0
    assert mcnemar(np.ones(20, int), np.zeros(20, int)) < 0.001
    low, high = bootstrap_interval(a, 500, 0)
    assert low < a.mean() < high


@pytest.mark.parametrize("success, choice, expected", [
    ([0, 0, 0], 1, "unsolvable"), ([0, 1, 1], 0, "wrong_tier"),
    ([0, 1, 1], 1, "optimal"), ([0, 1, 1], 2, "overspend"),
])
def test_error_kind(success, choice, expected):
    assert error_kind(np.array(success), choice) == expected


def test_evaluate_against_oracle(table):
    config = {"tiers": [{}, {}], "seed": 0, "evaluation": {"bootstrap_samples": 200}}
    metrics, _ = evaluate("top", FixedRouter(1, 2), 0.5, table, config)
    best = oracle(table)
    assert metrics["accuracy"] == best["accuracy"] == 1
    assert metrics["cost_saved_vs_best_tier"] == 0 < best["cost_saved_vs_best_tier"]
    assert metrics["p_vs_best_tier"] == 1


def test_engine_explains_and_validates(table):
    router = TfidfRouter().fit(table.prompts, table.success, table.usages)
    engine = RoutingEngine(router, ["small", "large"], 0.5)
    decision = engine.route("Compute 12 * 7. Answer with only the number.")
    assert (decision.tier, decision.usage) == ("large", "math")
    assert engine.route("Compute 12 * 7.", threshold=0.0).tier == "small"
    assert len(engine.word_influence("Compute 12 * 7 now", "small")) == 5
    with pytest.raises(ValueError):
        engine.route("   ")
    with pytest.raises(ValueError):
        engine.route("hello", threshold=2)


def test_config_requires_sorted_prices(tmp_path):
    import yaml

    config = copy.deepcopy(load_config())
    config["tiers"].reverse()
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_network_forward_and_padding():
    """The neural router works offline on a tiny randomly initialised encoder."""
    torch = pytest.importorskip("torch")
    from transformers import BertConfig, BertModel

    from models.advanced import RouterNetwork, mean_pool

    encoder = BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                                   num_attention_heads=2, intermediate_size=32))
    network = RouterNetwork(encoder, n_tiers=3, n_usages=5).eval()
    ids = torch.randint(0, 50, (2, 7))
    success, usage = network(ids, torch.ones_like(ids))
    assert success.shape == (2, 3) and usage.shape == (2, 5)
    success.sum().backward()
    assert network.success_head.weight.grad is not None
    hidden = torch.tensor([[[1.0], [3.0], [100.0]]])
    assert mean_pool(hidden, torch.tensor([[1, 1, 0]])).item() == 2
