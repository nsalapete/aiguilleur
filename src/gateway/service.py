"""Request handling shared by the HTTP API and the demo.

Flow: route -> cache -> first healthy tier -> fall back to another on failure
-> record usage.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from src.config import resolve
from src.gateway.backends import Backend, BackendError, Completion, Message, build_backend
from src.gateway.store import AnswerCache, Store
from src.inference import Decision, RoutingEngine
from src.scoring import strip_reasoning


class NoTierAvailable(RuntimeError):
    """Raised when every tier failed or is paused."""


@dataclass
class Result:
    """Everything known about a finished request."""

    text: str
    tier: str
    decision: Decision
    prompt_tokens: int
    completion_tokens: int
    cost: float
    latency_ms: float
    first_token_ms: float
    cached: bool = False
    finish_reason: str = "stop"  # "length" when the token limit cut the answer
    fallbacks: list[str] = field(default_factory=list)


class CircuitBreaker:
    """Pauses a tier after repeated failures so that requests stop waiting on it."""

    def __init__(self, failure_threshold: int, cooldown: float) -> None:
        self.failure_threshold, self.cooldown = failure_threshold, cooldown
        self._failures: dict[str, int] = {}
        self._paused_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def available(self, tier: str) -> bool:
        """Whether requests may be sent to the tier."""
        with self._lock:
            return time.monotonic() >= self._paused_until.get(tier, 0.0)

    def success(self, tier: str) -> None:
        """Forget previous failures."""
        with self._lock:
            self._failures.pop(tier, None)
            self._paused_until.pop(tier, None)

    def failure(self, tier: str) -> None:
        """Count a failure and pause the tier when there are too many."""
        with self._lock:
            self._failures[tier] = self._failures.get(tier, 0) + 1
            if self._failures[tier] >= self.failure_threshold:
                self._paused_until[tier] = time.monotonic() + self.cooldown


class GatewayService:
    """Routes, executes and records chat requests."""

    def __init__(self, config: dict[str, Any], engine: RoutingEngine | None = None,
                 store: Store | None = None, backends: dict[str, Backend] | None = None) -> None:
        settings = config["gateway"]
        self.config, self.settings = config, settings
        self.tiers = {tier["name"]: tier for tier in config["tiers"]}
        self.engine = engine or RoutingEngine.from_config(config)
        self.store = store or Store(resolve(settings["database"]))
        self.backends = backends or {name: build_backend(tier) for name, tier in self.tiers.items()}
        self.cache = AnswerCache(settings["cache_size"], settings["cache_ttl_seconds"])
        self.breaker = CircuitBreaker(settings["failure_threshold"], settings["cooldown_seconds"])

    def validate(self, messages: list[Message], model: str) -> None:
        """Reject requests that cannot be served, with a readable reason."""
        if model != "auto" and model not in self.tiers:
            raise ValueError(f"Unknown model '{model}'. Use 'auto' or one of {list(self.tiers)}.")
        if not any(m["role"] == "user" and m["content"].strip() for m in messages):
            raise ValueError("At least one non-empty user message is required.")
        limit = self.settings["max_prompt_chars"]
        if sum(len(m["content"]) for m in messages) > limit:
            raise ValueError(f"The conversation exceeds {limit} characters.")

    def decide(self, messages: list[Message], threshold: float | None = None) -> Decision:
        """Route on the latest user message."""
        prompt = next(m["content"] for m in reversed(messages) if m["role"] == "user" and m["content"].strip())
        return self.engine.route(prompt, threshold)

    def _candidates(self, first: str, pinned: bool) -> list[str]:
        """Order of attempts: chosen tier, stronger tiers, then weaker ones."""
        if pinned:
            return [first]
        names = list(self.tiers)
        index = names.index(first)
        return names[index:] + names[:index][::-1]

    def stream(self, messages: list[Message], client: str, model: str = "auto", temperature: float = 0.0,
               max_tokens: int | None = None, threshold: float | None = None) -> Iterator[str | Result]:
        """Yield text pieces, then the final :class:`Result`.

        Falling back is only possible before the first piece has been sent.
        """
        self.validate(messages, model)
        start = time.perf_counter()
        decision = self.decide(messages, threshold)
        target = decision.tier if model == "auto" else model
        # The client is part of the key: answers are never shared between clients.
        payload = json.dumps([client, target, model == "auto", max_tokens, messages], ensure_ascii=False)
        key = hashlib.sha256(payload.encode()).hexdigest()
        cached = self.cache.get(key) if temperature <= 0 else None
        if cached:
            tier, completion, reason = cached
            elapsed = (time.perf_counter() - start) * 1000
            yield completion.text
            yield self._finish(client, decision, tier, completion, elapsed, elapsed, True, [], reason)
            return

        failed: list[str] = []
        for tier in self._candidates(target, model != "auto"):
            if not self.breaker.available(tier):
                failed.append(tier)
                continue
            limit = min(max_tokens or self.tiers[tier]["max_new_tokens"], self.tiers[tier]["max_new_tokens"])
            first_token: float | None = None
            try:
                for item in self.backends[tier].stream(messages, limit, temperature):
                    if first_token is None:
                        first_token = (time.perf_counter() - start) * 1000
                    if isinstance(item, str):
                        yield item
                        continue
                    self.breaker.success(tier)
                    reason = "length" if item.completion_tokens >= limit else "stop"
                    if temperature <= 0:
                        self.cache.put(key, (tier, item, reason))
                    elapsed = (time.perf_counter() - start) * 1000
                    yield self._finish(client, decision, tier, item, elapsed, first_token, False, failed,
                                       reason)
                    return
                raise BackendError(f"{tier} stopped early")
            except BackendError:
                self.breaker.failure(tier)
                failed.append(tier)
                if first_token is not None:
                    break  # part of the answer was already sent
        elapsed = (time.perf_counter() - start) * 1000
        self.store.record(client=client, usage=decision.usage, tier=target, status="error", cached=0,
                          fallbacks=max(0, len(failed) - 1), prompt_tokens=0, completion_tokens=0, cost=0.0,
                          latency_ms=elapsed)
        raise NoTierAvailable("No model could answer this request. Try again later.")

    def _finish(self, client: str, decision: Decision, tier: str, completion: Completion, latency: float,
                first_token: float, cached: bool, failed: list[str], reason: str) -> Result:
        """Price the request, record it and build its result."""
        tokens = completion.prompt_tokens + completion.completion_tokens
        cost = 0.0 if cached else tokens * self.tiers[tier]["price"] / 1e6
        self.store.record(client=client, usage=decision.usage, tier=tier, status="ok", cached=int(cached),
                          fallbacks=len(failed), prompt_tokens=completion.prompt_tokens,
                          completion_tokens=completion.completion_tokens, cost=cost, latency_ms=latency)
        return Result(completion.text, tier, decision, completion.prompt_tokens, completion.completion_tokens,
                      cost, latency, first_token, cached, reason, list(failed))

    def complete(self, *args: Any, **kwargs: Any) -> Result:
        """Run a request to the end. Reasoning blocks are removed from the text."""
        for item in self.stream(*args, **kwargs):
            if isinstance(item, Result):
                item.text = strip_reasoning(item.text)
                return item
        raise NoTierAvailable("No answer was produced.")
