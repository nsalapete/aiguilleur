"""Model backends: local Transformers models, OpenAI-compatible servers, and a stub."""

from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterator

import httpx

Message = dict[str, str]


class BackendError(RuntimeError):
    """Raised when a backend cannot produce an answer."""


@dataclass
class Completion:
    """A generated answer with its token counts."""

    text: str
    prompt_tokens: int
    completion_tokens: int


class Backend(ABC):
    """Common interface. ``stream`` yields text pieces, then one Completion."""

    @abstractmethod
    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[str | Completion]:
        """Generate an answer piece by piece and finish with the full Completion."""

    def complete(self, messages: list[Message], max_tokens: int, temperature: float) -> Completion:
        """Generate a full answer."""
        for item in self.stream(messages, max_tokens, temperature):
            if isinstance(item, Completion):
                return item
        raise BackendError("The backend stopped without finishing its answer.")


class StubBackend(Backend):
    """Deterministic backend used by the tests; no model is involved."""

    def __init__(self, name: str = "stub", fail: bool = False) -> None:
        self.name, self.fail, self.calls = name, fail, 0

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[str | Completion]:
        """Echo the last message, or fail on demand."""
        self.calls += 1
        if self.fail:
            raise BackendError(f"{self.name} is down")
        words = f"[{self.name}] {messages[-1]['content']}".split()[:max_tokens]
        for position, word in enumerate(words):
            yield word if position == 0 else " " + word
        yield Completion(" ".join(words), sum(len(m["content"].split()) for m in messages), len(words))


class HttpBackend(Backend):
    """Any OpenAI-compatible server, such as vLLM or Ollama."""

    def __init__(self, model: str, base_url: str, api_key_env: str | None = None, timeout: float = 120.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        key = os.environ.get(api_key_env, "") if api_key_env else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                   transport=transport)

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[str | Completion]:
        """Relay server-sent events from the remote server."""
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
        pieces: list[str] = []
        usage: dict[str, int] = {}
        try:
            with self.client.stream("POST", "/chat/completions", json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    usage = event.get("usage") or usage
                    for choice in event.get("choices", []):
                        piece = choice.get("delta", {}).get("content")
                        if piece:
                            pieces.append(piece)
                            yield piece
        except (httpx.HTTPError, json.JSONDecodeError) as error:
            raise BackendError(f"{self.model}: {error}") from error
        # Servers that do not report usage get a rough 4-characters-per-token estimate.
        prompt_guess = sum(len(m["content"]) for m in messages) // 4
        yield Completion("".join(pieces), usage.get("prompt_tokens", prompt_guess),
                         usage.get("completion_tokens", max(1, len(pieces))))


class _SharedModel:
    """Weights shared by tiers that use the same model, loaded on first use."""

    _instances: dict[str, "_SharedModel"] = {}
    _guard = threading.Lock()

    def __init__(self, model: str) -> None:
        self.name = model
        self.lock = threading.Lock()  # one generation at a time per model
        self.model: Any = None
        self.tokenizer: Any = None

    @classmethod
    def get(cls, model: str) -> "_SharedModel":
        """Return the unique holder for a model name."""
        with cls._guard:
            return cls._instances.setdefault(model, cls(model))

    def load(self) -> None:
        """Load the weights. Must be called with ``lock`` held."""
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cuda = torch.cuda.is_available()
        tokenizer = AutoTokenizer.from_pretrained(self.name, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(self.name, dtype=torch.bfloat16 if cuda else torch.float32)
        self.tokenizer = tokenizer
        self.model = model.to("cuda" if cuda else "cpu").eval()


class TransformersBackend(Backend):
    """Local Hugging Face model, with optional reasoning mode."""

    def __init__(self, model: str, thinking: bool = False) -> None:
        self.shared = _SharedModel.get(model)
        self.thinking = thinking

    def _render(self, messages: list[Message]) -> str:
        """Apply the chat template. Templates ignore options they do not know."""
        return self.shared.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking
        )

    @staticmethod
    def _sampling(temperature: float) -> dict[str, Any]:
        """Greedy decoding at temperature 0, sampling otherwise."""
        if temperature <= 0:
            return {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        return {"do_sample": True, "temperature": temperature}

    def generate_batch(self, batch: list[list[Message]], max_tokens: int) -> list[Completion]:
        """Greedy batched generation, used to build the training data."""
        import torch

        with self.shared.lock, torch.inference_mode():
            self.shared.load()
            tokenizer, model = self.shared.tokenizer, self.shared.model
            inputs = tokenizer([self._render(m) for m in batch], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(model.device)
            output = model.generate(**inputs, max_new_tokens=max_tokens, pad_token_id=tokenizer.pad_token_id,
                                    **self._sampling(0))
        width = inputs["input_ids"].shape[1]
        ends = model.generation_config.eos_token_id
        ends = set(ends if isinstance(ends, list) else [ends])
        results = []
        for row, mask in zip(output, inputs["attention_mask"]):
            tokens = row[width:].tolist()
            stop = next((i + 1 for i, token in enumerate(tokens) if token in ends), len(tokens))
            text = tokenizer.decode(tokens[:stop], skip_special_tokens=True)
            results.append(Completion(text, int(mask.sum()), stop))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # avoids fragmentation between batches of different shapes
        return results

    def stream(self, messages: list[Message], max_tokens: int, temperature: float) -> Iterator[str | Completion]:
        """Generate in a worker thread and yield text as it is decoded."""
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        cancelled = threading.Event()
        failure: list[BaseException] = []
        generated: list[int] = []

        class _Stop(StoppingCriteria):
            """Counts tokens and stops early when the client has gone."""

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                generated.append(1)
                return torch.full((input_ids.shape[0],), cancelled.is_set(), device=input_ids.device)

        with self.shared.lock:
            try:
                self.shared.load()
            except Exception as error:  # download, disk or memory problems
                raise BackendError(f"{self.shared.name}: {error}") from error
            tokenizer, model = self.shared.tokenizer, self.shared.model
            inputs = tokenizer(self._render(messages), return_tensors="pt", add_special_tokens=False).to(model.device)
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

            def work() -> None:
                """Run the generation and always release the reader."""
                try:
                    with torch.inference_mode():
                        model.generate(**inputs, max_new_tokens=max_tokens, streamer=streamer,
                                       stopping_criteria=StoppingCriteriaList([_Stop()]),
                                       pad_token_id=tokenizer.pad_token_id, **self._sampling(temperature))
                except BaseException as error:  # noqa: BLE001 - reported to the reader below
                    failure.append(error)
                    streamer.end()

            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            pieces = []
            try:
                for piece in streamer:
                    if piece:
                        pieces.append(piece)
                        yield piece
            finally:
                cancelled.set()
                worker.join()
            if failure:
                raise BackendError(f"{self.shared.name}: {failure[0]}") from failure[0]
        yield Completion("".join(pieces), int(inputs["input_ids"].shape[1]), len(generated))


def build_backend(tier: dict[str, Any]) -> Backend:
    """Create the backend described by a tier of the configuration."""
    kind = tier["backend"]
    if kind == "transformers":
        return TransformersBackend(tier["model"], tier.get("thinking", False))
    if kind == "http":
        return HttpBackend(tier["model"], tier["base_url"], tier.get("api_key_env"))
    if kind == "stub":
        return StubBackend(tier["name"], tier.get("fail", False))
    raise ValueError(f"Unknown backend: {kind}")
