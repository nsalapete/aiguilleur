"""Run every tier on every prompt and grade it: ``python -m src.collect``.

The run is resumable: answers already in the output file are kept.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, TextIO

import torch

from src.config import DEFAULT_CONFIG, load_config, resolve
from src.gateway.backends import Backend, Completion, TransformersBackend, build_backend
from src.preprocessing import read_jsonl
from src.scoring import is_correct


def _answer(backend: Backend, batch: list[dict], limit: int) -> list[Completion]:
    """Answer a batch of prompts greedily."""
    messages = [[{"role": "user", "content": e["prompt"]}] for e in batch]
    if isinstance(backend, TransformersBackend):
        return backend.generate_batch(messages, limit)
    return [backend.complete(m, limit, 0.0) for m in messages]


def collect_tier(tier: dict[str, Any], todo: list[dict], handle: TextIO) -> int:
    """Answer and grade every prompt of ``todo`` with one tier.

    A batch lasts as long as its longest answer. A first pass therefore uses a
    short limit, and only unfinished answers are generated again in full.
    """
    backend, size, full = build_backend(tier), tier.get("batch_size", 32), tier["max_new_tokens"]
    correct = 0
    for limit in sorted({min(tier.get("first_pass_tokens", full), full), full}):
        todo, unfinished = sorted(todo, key=lambda e: len(e["prompt"])), []
        if limit > min(tier.get("first_pass_tokens", full), full):
            size = max(1, size // 2)  # longer answers need more memory per prompt
        for offset in range(0, len(todo), size):
            batch = todo[offset : offset + size]
            for example, answer in zip(batch, _answer(backend, batch, limit)):
                if limit < full and answer.completion_tokens >= limit:
                    unfinished.append(example)
                    continue
                ok = is_correct(answer.text, example["answer"], example["scorer"])
                correct += ok
                handle.write(json.dumps({
                    "id": example["id"], "tier": tier["name"], "correct": int(ok), "output": answer.text,
                    "prompt_tokens": answer.prompt_tokens, "completion_tokens": answer.completion_tokens,
                }, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"{tier['name']} (limit {limit}): {offset + len(batch)}/{len(todo)}", flush=True)
        todo = unfinished
    return correct


def main() -> None:
    """Collect one graded outcome per (prompt, tier) pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--limit", type=int, help="only use the first N prompts (smoke test)")
    args = parser.parse_args()
    config = load_config(args.config)
    if torch.cuda.is_available():
        # Fail loudly instead of spilling into system memory, which is far slower.
        torch.cuda.set_per_process_memory_fraction(0.85)
    examples = read_jsonl(resolve(config["data"]["examples"]))[: args.limit]
    path = resolve(config["data"]["outcomes"])
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(row["id"], row["tier"]) for row in read_jsonl(path)} if path.exists() else set()
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        for tier in config["tiers"]:
            todo = [e for e in examples if (e["id"], tier["name"]) not in done]
            if todo:
                start = time.perf_counter()
                correct = collect_tier(tier, todo, handle)
                seconds = time.perf_counter() - start
                print(f"{tier['name']}: {correct}/{len(todo)} correct in {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
