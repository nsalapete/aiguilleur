"""Generate the prompt dataset: ``python -m data.scripts.build_dataset``."""

from __future__ import annotations

import argparse
from collections import Counter

from src.config import DEFAULT_CONFIG, load_config, resolve
from src.preprocessing import generate_examples, save_examples


def main() -> None:
    """Build the dataset described in the configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)
    data = config["data"]
    examples = generate_examples(
        data["per_usage"], config["seed"], data["val_fraction"], data["test_fraction"]
    )
    save_examples(examples, resolve(data["examples"]))
    print(f"{len(examples)} examples", dict(Counter(e.split for e in examples)))


if __name__ == "__main__":
    main()
