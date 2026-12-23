"""Automatic grading of model answers."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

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


HAPPY = r"\b(?:positive|positif|happy|satisfied|content)\b"
UNHAPPY = r"\b(?:negative|négatif|unhappy|dissatisfied|mécontent)\b|\b(?:not|pas) (?:happy|satisfied|content)\b"
COPY_LENGTH = 40  # characters copied from the prompt that no longer count as an extraction


def is_correct_lenient(output: str, answer: str, scorer: str, prompt: str) -> bool:
    """Grade the content of an answer and forgive its presentation.

    Everything accepted by :func:`is_correct` is accepted here, plus:

    * ``number``: a reference shown on its own in bold, code or a box, or opening the answer.
    * ``label``: a clear synonym, such as "the customer left happy".
    * ``text``: the reference inside a sentence, with other separators or markup,
      unless the model merely copied the prompt.
    """
    if is_correct(output, answer, scorer):
        return True
    output = strip_reasoning(output)
    if scorer == "number":
        shown = re.findall(r"(?:\*\*|`|boxed\{)[\s`*$]*(-?\d+)[\s`*$.]*(?:\*\*|`|\})", output)
        opening = re.match(r"\W*?(-?\d+)\s*(?:\n|$)", output)
        return bool(shown) and shown[0] == answer or bool(opening) and opening.group(1) == answer
    if scorer == "label":
        text = output.lower()
        negative = bool(re.search(UNHAPPY, text))
        positive = bool(re.search(HAPPY, re.sub(UNHAPPY, " ", text)))
        return positive != negative and answer == ("positive" if positive else "negative")
    if "," not in answer:
        match = SequenceMatcher(None, prompt, output, autojunk=False).find_longest_match()
        found = re.search(rf"(?<![\w.@-]){re.escape(answer)}(?!\w)", output)
        return bool(found) and match.size < COPY_LENGTH
    words, target = re.findall(r"[^\W\d_]+", output), answer.split(", ")
    for i in range(len(words)):
        neighbours = words[max(0, i - 1) : i] + words[i + len(target) : i + len(target) + 1]
        # A list word right before or after the match means that an item was repeated.
        if words[i : i + len(target)] == target and not set(neighbours) & set(target):
            return True
    return False
