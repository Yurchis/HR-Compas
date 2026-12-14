"""Async OpenRouter client: per-attempt timeout and retry with backoff (single model).

The one gateway to the external model provider, shared by the assistant (chat completions), knowledge (the /rerank
endpoint) and evaluation (the LLM judge). The API key is required only here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import ssl
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Any, Self, TypeVar

import httpx
import truststore

from hr_compass.shared.settings import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T")


class OpenRouterError(RuntimeError):
    """Non-retryable failure, or retries exhausted."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _UpstreamError(RuntimeError):
    """Malformed 2xx response or HTTP 200 carrying an `error`. Retryable unless `code` says otherwise."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class Completion:
    """A single model response with usage accounting."""

    text: str
    model: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    cached_tokens: int | None = None   # usage.prompt_tokens_details.cached_tokens: input read from the prompt cache

    def describe(self) -> str:
        return (
            f"input_tokens={self.prompt_tokens} output_tokens={self.completion_tokens} "
            f"cost={self.cost_usd} finish={self.finish_reason}"
        )


@dataclass(frozen=True, slots=True)
class ToolCompletion:
    """A model response that may ask for tool calls instead of (or besides) text: one step of an agent."""

    text: str | None
    tool_calls: tuple[tuple[str, str, str], ...]   # (call id, tool name, arguments: JSON exactly as the model wrote it)
    model: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    cached_tokens: int | None = None   # usage.prompt_tokens_details.cached_tokens: input read from the prompt cache

    def describe(self) -> str:
        return (
            f"tool_calls={len(self.tool_calls)} input_tokens={self.prompt_tokens} cached={self.cached_tokens} "
            f"output_tokens={self.completion_tokens} cost={self.cost_usd} finish={self.finish_reason}"
        )


@dataclass(frozen=True, slots=True)
class Ranking:
    """Rerank response: document indices, most relevant first."""

    indices: tuple[int, ...]
    scores: tuple[float, ...]
    model: str
    tokens: int | None
    cost_usd: float | None

    def describe(self) -> str:
        top = f"{self.scores[0]:.3f}" if self.scores else "-"
        # A reranker only reads (query + documents): all its tokens are input tokens.
        return f"results={len(self.indices)} top_score={top} input_tokens={self.tokens} cost={self.cost_usd}"


@dataclass(frozen=True, slots=True)
class Embeddings:
    """Embeddings response: one vector per input text, in input order."""

    vectors: tuple[tuple[float, ...], ...]
    model: str
    tokens: int | None
    cost_usd: float | None

    def describe(self) -> str:
        dim = len(self.vectors[0]) if self.vectors else 0
        return f"vectors={len(self.vectors)} dim={dim} input_tokens={self.tokens} cost={self.cost_usd}"


class OpenRouterClient:
    """Use as an async context manager."""

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._s = settings
        headers = {"Authorization": f"Bearer {settings.require_api_key()}", "Content-Type": "application/json"}
        if settings.app_url:
            headers["HTTP-Referer"] = settings.app_url
        if settings.app_title:
            headers["X-Title"] = settings.app_title
        t = settings.timeout
        self._http = httpx.AsyncClient(
            base_url=settings.base_url,
            headers=headers,
            timeout=httpx.Timeout(connect=t.connect_s, read=t.read_s, write=t.write_s, pool=t.pool_s),
            transport=transport,
            # OS trust store, so corporate TLS-inspecting proxies (CA installed in Windows) work.
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self._http.aclose()

    def _add_reasoning(self, payload: dict[str, Any], model: str) -> None:
        """A reasoning model spends max_tokens on thinking first: with the default effort it can use them all up and
        return an empty answer. [reasoning] caps the effort per model; a model not listed gets no parameter."""
        effort = self._s.reasoning.get(model)
        if effort:
            payload["reasoning"] = {"effort": effort}

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        response_format: dict[str, Any] | None = None,
    ) -> Completion:
        s = self._s
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": s.generation.temperature,
            "top_p": s.generation.top_p,
            "max_tokens": s.generation.max_tokens,
            "usage": {"include": True},  # ask OpenRouter to report cost
        }
        if response_format is not None:
            payload["response_format"] = response_format
        self._add_reasoning(payload, model)
        logger.debug(
            "llm request model=%s messages=%d chars=%d structured=%s",
            model,
            len(messages),
            sum(len(m["content"]) for m in messages),
            response_format is not None,
        )
        return await self._request("llm", "/chat/completions", payload, model=model, parse=_parse)

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        max_tokens: int | None = None,
    ) -> ToolCompletion:
        """POST /chat/completions with `tools` (OpenAI function calling): the reply is text or tool calls."""
        s = self._s
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": s.generation.temperature,
            "top_p": s.generation.top_p,
            "max_tokens": max_tokens or s.generation.max_tokens,
            "usage": {"include": True},
        }
        if tools:
            payload["tools"] = tools
        self._add_reasoning(payload, model)
        logger.debug("llm tools request model=%s messages=%d tools=%d", model, len(messages), len(tools))
        return await self._request("llm", "/chat/completions", payload, model=model, parse=_parse_tools)

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        model: str,
        on_token: Callable[[str], Awaitable[None]],
        max_tokens: int | None = None,
    ) -> ToolCompletion:
        """complete_with_tools with "stream": true: every piece of text goes to `on_token` as it arrives, the tool
        calls are assembled from their deltas. The same timeouts and retries, but only until the first piece of text
        went out: after that a broken stream is an error (the caller cannot take back what the user already saw).

        The stream format (OpenRouter, Chat Completions): lines "data: {json}", comments ": ..." (skipped), the end
        "data: [DONE]"; a failure in the middle keeps HTTP 200 and sends a chunk with `error`. Cancelling the caller
        (the client went away) leaves the `async with` and closes the connection, which stops the generation at the
        providers that support it."""
        s = self._s
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": s.generation.temperature,
            "top_p": s.generation.top_p,
            "max_tokens": max_tokens or s.generation.max_tokens,
            "usage": {"include": True},
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        self._add_reasoning(payload, model)
        logger.debug("llm stream request model=%s messages=%d tools=%d", model, len(messages), len(tools))
        retry = s.retry
        attempts = retry.max_retries + 1
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(attempts):
            retry_after: float | None = None
            attempt_started = time.perf_counter()
            emitted = False

            async def emit(text: str) -> None:
                nonlocal emitted
                emitted = True
                await on_token(text)

            try:
                async with asyncio.timeout(s.timeout.attempt_s), \
                        self._http.stream("POST", "/chat/completions", json=payload) as response:
                    status = response.status_code
                    if status in retry.retry_statuses:
                        await response.aread()
                        last_error = OpenRouterError(f"HTTP {status}: {_error_message(response)}", status_code=status)
                        retry_after = _retry_after(response) if retry.respect_retry_after else None
                        logger.warning("llm stream attempt failed model=%s attempt=%d/%d status=%d %s",
                                       model, attempt + 1, attempts, status, _timing(attempt_started, started))
                    elif status >= 400:
                        await response.aread()
                        logger.error("llm stream rejected model=%s status=%d (no retry) attempt=%d/%d %s",
                                     model, status, attempt + 1, attempts, _timing(attempt_started, started))
                        raise OpenRouterError(f"HTTP {status}: {_error_message(response)}", status_code=status)
                    else:
                        result = await _read_stream(response, emit)
                        logger.info("llm stream ok model=%s attempt=%d/%d %s %s", model, attempt + 1, attempts,
                                    result.describe(), _timing(attempt_started, started))
                        return result
            except (TimeoutError, httpx.TransportError) as exc:
                if emitted:
                    logger.error("llm stream broke after the first tokens model=%s error=%s %s", model,
                                 type(exc).__name__, _timing(attempt_started, started))
                    raise OpenRouterError(f"the stream broke after the first tokens: {exc!r}") from exc
                last_error = exc
                logger.warning("llm stream attempt failed model=%s attempt=%d/%d error=%s %s", model, attempt + 1,
                               attempts, type(exc).__name__, _timing(attempt_started, started))
            except _UpstreamError as exc:
                if emitted or (exc.code is not None and exc.code not in retry.retry_statuses):
                    logger.error("llm stream failed model=%s upstream=%s emitted=%s %s", model, exc, emitted,
                                 _timing(attempt_started, started))
                    raise OpenRouterError(str(exc), status_code=exc.code) from exc
                last_error = OpenRouterError(str(exc), status_code=exc.code)
                logger.warning("llm stream attempt failed model=%s attempt=%d/%d upstream: %s %s", model,
                               attempt + 1, attempts, exc, _timing(attempt_started, started))
            if attempt < retry.max_retries:
                delay = retry.delay(attempt, random.random())
                if retry_after is not None:
                    delay = min(retry_after, retry.max_delay_s)
                await asyncio.sleep(delay)

        logger.error("llm stream failed model=%s after %d attempts total=%.2fs: %r", model, attempts,
                     time.perf_counter() - started, last_error)
        raise OpenRouterError(f"gave up after {attempts} attempts: {last_error!r}",
                              status_code=getattr(last_error, "status_code", None)) from last_error

    async def embed(self, texts: list[str], *, model: str) -> Embeddings:
        """POST /embeddings: one vector per text (batched in one request), with the same timeouts and retries."""
        payload = {"model": model, "input": texts, "encoding_format": "float"}
        logger.debug("embed request model=%s texts=%d chars=%d", model, len(texts), sum(map(len, texts)))
        parse = partial(_parse_embeddings, texts=len(texts))
        return await self._request("embed", "/embeddings", payload, model=model, parse=parse)

    async def rerank(self, query: str, documents: list[str], *, model: str, top_n: int) -> Ranking:
        payload = {
            "model": model,
            "query": query,
            "documents": [{"text": d} for d in documents],
            "top_n": top_n,
        }
        logger.debug(
            "rerank request model=%s documents=%d chars=%d top_n=%d",
            model,
            len(documents),
            sum(map(len, documents)),
            top_n,
        )
        parse = partial(_parse_ranking, documents=len(documents))
        return await self._request("rerank", "/rerank", payload, model=model, parse=parse)

    async def _request(
        self,
        kind: str,
        path: str,
        payload: dict[str, Any],
        *,
        model: str,
        parse: Callable[[httpx.Response], T],
    ) -> T:
        """POST with per-attempt timeout and retries; `kind` prefixes the log lines (llm/rerank)."""
        s = self._s
        retry = s.retry
        last_error: Exception | None = None
        started = time.perf_counter()
        attempts = retry.max_retries + 1
        for attempt in range(attempts):
            retry_after: float | None = None
            attempt_started = time.perf_counter()
            try:
                async with asyncio.timeout(s.timeout.attempt_s):
                    response = await self._http.post(path, json=payload)
            except (TimeoutError, httpx.TransportError) as exc:  # httpx timeouts are TransportErrors
                last_error = exc
                logger.warning(
                    "%s attempt failed model=%s attempt=%d/%d error=%s %s",
                    kind, model, attempt + 1, attempts, type(exc).__name__, _timing(attempt_started, started),
                )
            else:
                status = response.status_code
                if status in retry.retry_statuses:
                    last_error = OpenRouterError(f"HTTP {status}: {_error_message(response)}", status_code=status)
                    retry_after = _retry_after(response) if retry.respect_retry_after else None
                    logger.warning(
                        "%s attempt failed model=%s attempt=%d/%d status=%d %s",
                        kind, model, attempt + 1, attempts, status, _timing(attempt_started, started),
                    )
                elif status >= 400:
                    logger.error(
                        "%s call rejected model=%s status=%d (no retry) attempt=%d/%d %s",
                        kind, model, status, attempt + 1, attempts, _timing(attempt_started, started),
                    )
                    raise OpenRouterError(f"HTTP {status}: {_error_message(response)}", status_code=status)
                else:
                    try:
                        result = parse(response)
                        logger.info(
                            "%s call ok model=%s attempt=%d/%d %s %s",
                            kind, model, attempt + 1, attempts, result.describe(), _timing(attempt_started, started),
                        )
                        return result
                    except _UpstreamError as exc:
                        if exc.code is not None and exc.code not in retry.retry_statuses:
                            logger.error(
                                "%s call rejected model=%s upstream code=%d (no retry) attempt=%d/%d %s",
                                kind, model, exc.code, attempt + 1, attempts, _timing(attempt_started, started),
                            )
                            raise OpenRouterError(str(exc), status_code=exc.code) from exc
                        last_error = OpenRouterError(str(exc), status_code=exc.code)
                        logger.warning(
                            "%s attempt failed model=%s attempt=%d/%d upstream glitch in 200 body: %s %s",
                            kind, model, attempt + 1, attempts, exc, _timing(attempt_started, started),
                        )

            if attempt < retry.max_retries:
                delay = retry.delay(attempt, random.random())
                if retry_after is not None:
                    delay = min(retry_after, retry.max_delay_s)
                await asyncio.sleep(delay)

        logger.error(
            "%s call failed model=%s after %d attempts total=%.2fs: %r",
            kind, model, attempts, time.perf_counter() - started, last_error,
        )
        raise OpenRouterError(
            f"gave up after {attempts} attempts: {last_error!r}",
            status_code=getattr(last_error, "status_code", None),
        ) from last_error


def _timing(attempt_started: float, started: float) -> str:
    # Attempt time is the HTTP round trip; total also counts earlier attempts and backoff sleeps.
    now = time.perf_counter()
    return f"attempt_time={now - attempt_started:.2f}s total={now - started:.2f}s"


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    try:
        return max(0.0, float(raw)) if raw else None
    except ValueError:
        return None


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return response.text[:200]
    if isinstance(error, dict):
        return str(error.get("message", error))[:200]
    return str(error or response.text)[:200]


def _body(response: httpx.Response) -> dict[str, Any]:
    # Anything malformed in a 2xx response is a provider glitch (truncated body, empty choices): retryable.
    try:
        body = response.json()
    except ValueError as exc:
        raise _UpstreamError("response is not valid JSON") from exc
    if not isinstance(body, dict):
        raise _UpstreamError(f"unexpected response shape: {str(body)[:200]}")
    if error := body.get("error"):
        code = error.get("code") if isinstance(error, dict) else None
        raise _UpstreamError(str(error)[:200], code=code if isinstance(code, int) else None)
    return body


def _cached(usage: dict[str, Any]) -> int | None:
    """Input tokens the provider read from its prompt cache (billed at the cached price); None when not reported."""
    details = usage.get("prompt_tokens_details")
    return details.get("cached_tokens") if isinstance(details, dict) else None


def _parse(response: httpx.Response) -> Completion:
    body = _body(response)
    try:
        choice = body["choices"][0]
        text = choice["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise _UpstreamError(f"unexpected response shape: {str(body)[:200]}") from exc
    usage = body.get("usage") or {}
    return Completion(
        text=text,
        model=body.get("model", ""),
        finish_reason=choice.get("finish_reason"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost_usd=usage.get("cost"),
        cached_tokens=_cached(usage),
    )


def _parse_tools(response: httpx.Response) -> ToolCompletion:
    body = _body(response)
    try:
        choice = body["choices"][0]
        message = choice["message"]
        calls = tuple((str(c["id"]), str(c["function"]["name"]), c["function"].get("arguments") or "{}")
                      for c in message.get("tool_calls") or [])
    except (KeyError, IndexError, TypeError) as exc:
        raise _UpstreamError(f"unexpected response shape: {str(body)[:200]}") from exc
    usage = body.get("usage") or {}
    return ToolCompletion(
        text=message.get("content"),
        tool_calls=calls,
        model=body.get("model", ""),
        finish_reason=choice.get("finish_reason"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost_usd=usage.get("cost"),
        cached_tokens=_cached(usage),
    )


async def _read_stream(response: httpx.Response, emit: Callable[[str], Awaitable[None]]) -> ToolCompletion:
    """The SSE body of a streamed chat completion -> a ToolCompletion; text pieces go to `emit` on the way."""
    text: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    model, finish, usage, done = "", None, {}, False
    async for line in response.aiter_lines():
        if not line.startswith("data:"):          # empty lines separate events, ": ..." lines are comments
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        try:
            chunk = json.loads(data)
        except ValueError as exc:
            raise _UpstreamError("a stream chunk is not valid JSON") from exc
        if not isinstance(chunk, dict):
            raise _UpstreamError(f"unexpected stream chunk: {data[:200]}")
        if error := chunk.get("error"):
            code = error.get("code") if isinstance(error, dict) else None
            raise _UpstreamError(str(error)[:200], code=code if isinstance(code, int) else None)
        model = chunk.get("model") or model
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if piece := delta.get("content"):
                text.append(piece)
                await emit(piece)
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(tc.get("index", 0)), {"id": "", "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                function = tc.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""
    if not done and finish is None:
        raise _UpstreamError("the stream ended before the answer was complete")
    return ToolCompletion(
        text="".join(text) or None,
        tool_calls=tuple((c["id"] or f"call_{i}", c["name"], c["arguments"] or "{}") for i, c in sorted(calls.items())),
        model=model,
        finish_reason=finish,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost_usd=usage.get("cost"),
        cached_tokens=_cached(usage),
    )


def _parse_ranking(response: httpx.Response, *, documents: int) -> Ranking:
    body = _body(response)
    try:
        pairs = [(int(r["index"]), float(r["relevance_score"])) for r in body["results"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise _UpstreamError(f"unexpected rerank response shape: {str(body)[:200]}") from exc
    if not pairs or any(not 0 <= i < documents for i, _ in pairs):
        raise _UpstreamError(f"rerank returned no or out-of-range indices: {[i for i, _ in pairs]}")
    pairs.sort(key=lambda p: p[1], reverse=True)  # don't rely on the provider's ordering
    usage = body.get("usage") or {}
    return Ranking(
        indices=tuple(i for i, _ in pairs),
        scores=tuple(s for _, s in pairs),
        model=body.get("model", ""),
        tokens=usage.get("total_tokens"),
        cost_usd=usage.get("cost"),
    )


def _parse_embeddings(response: httpx.Response, *, texts: int) -> Embeddings:
    body = _body(response)
    try:
        items = sorted(((int(d["index"]), tuple(float(x) for x in d["embedding"])) for d in body["data"]),
                       key=lambda item: item[0])   # don't rely on the provider's ordering
    except (KeyError, TypeError, ValueError) as exc:
        raise _UpstreamError(f"unexpected embeddings response shape: {str(body)[:200]}") from exc
    if [i for i, _ in items] != list(range(texts)):
        raise _UpstreamError(f"embeddings for {len(items)} of {texts} texts (indices {[i for i, _ in items][:10]})")
    usage = body.get("usage") or {}
    return Embeddings(vectors=tuple(v for _, v in items), model=body.get("model", ""),
                      tokens=usage.get("prompt_tokens") or usage.get("total_tokens"), cost_usd=usage.get("cost"))
