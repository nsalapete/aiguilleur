"""OpenAI-compatible HTTP API: ``uvicorn --factory src.gateway.api:create_app``."""

# No postponed annotations here: FastAPI must see the nested dependencies.
import hmac
import json
import os
import time
import uuid
from typing import Annotated, Any, Iterator, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.config import DEFAULT_CONFIG, load_config
from src.gateway.service import GatewayService, NoTierAvailable, Result


class ChatMessage(BaseModel):
    """One turn of the conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Subset of the OpenAI chat schema, plus an optional routing threshold."""

    messages: list[ChatMessage] = Field(min_length=1)
    model: str = "auto"
    temperature: float = Field(default=0.0, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    routing_threshold: float | None = Field(default=None, ge=0, le=1)


def _bearer(header: str | None) -> str:
    """Extract the token from an Authorization header."""
    scheme, _, token = (header or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Missing API key. Send 'Authorization: Bearer <key>'.")
    return token.strip()


def create_app(service: GatewayService | None = None) -> FastAPI:
    """Build the application. Tests inject their own service."""
    service = service or GatewayService(load_config(os.environ.get("AIGUILLEUR_CONFIG", DEFAULT_CONFIG)))
    app = FastAPI(title="Aiguilleur", description="Usage-aware LLM gateway")
    registry = CollectorRegistry()
    requests = Counter("aiguilleur_requests", "Finished requests", ["tier", "usage", "status"], registry=registry)
    tokens = Counter("aiguilleur_tokens", "Processed tokens", ["tier", "kind"], registry=registry)
    latency = Histogram("aiguilleur_latency_seconds", "End-to-end latency", ["tier"], registry=registry,
                        buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60))

    def client(authorization: Annotated[str | None, Header()] = None) -> str:
        """Authenticate a client by API key."""
        name = service.store.client_for(_bearer(authorization))
        if name is None:
            raise HTTPException(401, "Invalid or revoked API key.")
        return name

    def admin(authorization: Annotated[str | None, Header()] = None) -> None:
        """Authenticate the administrator. Disabled unless a key is configured."""
        expected = os.environ.get("AIGUILLEUR_ADMIN_KEY", "")
        if not expected or not hmac.compare_digest(_bearer(authorization).encode(), expected.encode()):
            raise HTTPException(403, "Administrator access denied.")

    def observe(result: Result) -> dict[str, Any]:
        """Update the metrics and describe the routing for the client."""
        requests.labels(result.tier, result.decision.usage or "unknown", "ok").inc()
        latency.labels(result.tier).observe(result.latency_ms / 1000)
        if not result.cached:
            tokens.labels(result.tier, "prompt").inc(result.prompt_tokens)
            tokens.labels(result.tier, "completion").inc(result.completion_tokens)
        return {"tier": result.tier, "usage": result.decision.usage, "threshold": result.decision.threshold,
                "probabilities": result.decision.probabilities, "cached": result.cached,
                "fallbacks": result.fallbacks, "cost": result.cost, "latency_ms": round(result.latency_ms, 1)}

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness, and which tiers are currently accepting requests."""
        return {"status": "ok", "tiers": {name: service.breaker.available(name) for name in service.tiers}}

    @app.get("/metrics")
    def metrics() -> Response:
        """Prometheus metrics. Contains no prompt and no client name."""
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    def models(_: Annotated[str, Depends(client)]) -> dict[str, Any]:
        """List the tiers and the automatic mode."""
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "aiguilleur"}
                                           for name in ["auto", *service.tiers]]}

    @app.get("/v1/usage")
    def own_usage(name: Annotated[str, Depends(client)], group: Literal["usage", "tier"] = "usage") -> list[dict]:
        """Usage of the calling client."""
        return service.store.summary(group, name)

    @app.get("/admin/usage", dependencies=[Depends(admin)])
    def all_usage(group: Literal["client", "usage", "tier"] = "client") -> list[dict]:
        """Usage of every client."""
        return service.store.summary(group)

    @app.post("/v1/chat/completions")
    def chat(body: ChatRequest, name: Annotated[str, Depends(client)]) -> Any:
        """Answer a conversation, in one piece or as server-sent events."""
        messages = [m.model_dump() for m in body.messages]
        options = {"model": body.model, "temperature": body.temperature, "max_tokens": body.max_tokens,
                   "threshold": body.routing_threshold}
        identity = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time())}
        try:
            service.validate(messages, body.model)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

        if body.stream:
            def events() -> Iterator[str]:
                """Convert pieces to OpenAI-style chunks."""
                def chunk(delta: dict, reason: str | None = None, **extra: Any) -> str:
                    """Serialise one event."""
                    choice = {"index": 0, "delta": delta, "finish_reason": reason}
                    return "data: " + json.dumps({**identity, "object": "chat.completion.chunk", "model": body.model,
                                                  "choices": [choice], **extra}) + "\n\n"

                yield chunk({"role": "assistant", "content": ""})
                try:
                    for item in service.stream(messages, name, **options):
                        if isinstance(item, str):
                            yield chunk({"content": item})
                        else:
                            yield chunk({}, item.finish_reason, routing=observe(item))
                except NoTierAvailable as error:
                    requests.labels("none", "unknown", "error").inc()
                    yield "data: " + json.dumps({"error": {"message": str(error)}}) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        try:
            result = service.complete(messages, name, **options)
        except NoTierAvailable as error:
            requests.labels("none", "unknown", "error").inc()
            raise HTTPException(503, str(error)) from error
        return {
            **identity, "object": "chat.completion", "model": result.tier,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text},
                         "finish_reason": result.finish_reason}],
            "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
                      "total_tokens": result.prompt_tokens + result.completion_tokens},
            "routing": observe(result),
        }

    return app
