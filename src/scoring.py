"""Automatic grading of model answers."""

from __future__ import annotations

import re

from src.preprocessing import normalize_text


def strip_reasoning(text: str) -> str:
    """Remove a ``<think>`` block; an unfinished one means there is no answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.split("<think>")[0].strip()


def is_correct(output: str, answer: str, scorer: str) -> bool:
    """Grade an output against its reference.

    * ``number``: the last number of the output must equal the reference.
    * ``label``: exactly one of the two labels appears, and it is the right one.
    * ``text``: exact match, ignoring outer quotes, a final period and spacing.
    """
    output = strip_reasoning(output)
    if scorer == "number":
        numbers = re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", output))
        return bool(numbers) and float(numbers[-1]) == float(answer)
    if scorer == "label":
        found = set(re.findall(r"\b(positive|negative)\b", output.lower()))
        return found == {answer}
    if scorer == "text":
        cleaned = normalize_text(output).strip("\"'`*[]. ")
        return cleaned == answer
    raise ValueError(f"Unknown scorer: {scorer}")
