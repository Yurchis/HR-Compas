"""The agent loop: tool specs from a descriptions file, an executor that never raises,
the loop "model -> tools -> model -> answer" with a trace, limits, numbers no tool returned, and a guard that lets
a side effect happen only after a person said yes.

Nothing here knows about HR: team.py builds the agents from these pieces, tools.py holds the tools.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from hr_compass.agents import faults, tools
from hr_compass.shared.llm import LLMError
from hr_compass.shared.logging import kv
from hr_compass.shared.openrouter import OpenRouterClient, OpenRouterError, ToolCompletion
from hr_compass.shared.paths import PROMPTS_DIR
from hr_compass.shared.settings import Settings

logger = logging.getLogger(__name__)

AGENT_PROMPTS = PROMPTS_DIR / "agents"
TOOL_TIMEOUT = 10          # seconds for one leaf tool call
SMALL = 10                 # unverified_numbers ignores numbers below this: list items, "3 nights" in words
LIMITS = {"max_steps": 6,          # model calls per run
          "max_tokens": 20_000,    # input + output tokens per run (an orchestrator also counts its agents)
          "max_usd": 0.01,         # cost per run
          "max_seconds": 60,       # wall time per run
          "max_repeats": 2}        # the same tool with the same arguments
# The sentence the agentic prompt (rule 2) asks for, word for word, in the language of the question.
NOT_FOUND_SENTENCES = {"uk": "Я не знайшов цього в документах.", "en": "I could not find this in the documents.",
                       "ru": "Я не нашёл этого в документах."}
# What counts as "the documents do not have it": the sentences above, and the other ways a model says it.
NOT_FOUND = ("не знайш", "не знайд", "немає інформац", "немає даних", "не містять", "не міститься", "не вказан",
             "не нашел", "не нашёл", "не нашла", "не найден", "нет информац", "нет данных", "не содерж",
             "could not find", "couldn't find", "not find", "no information", "not found", "do not contain",
             "don't contain", "does not contain", "not covered", "not mentioned", "don't specify", "do not specify",
             "doesn't specify", "does not specify")
APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "‘": "'"})


def norm(text: str) -> str:
    """Lower case, one kind of space and apostrophe, decimal comma -> dot: '43,50 USD' and '43.50 usd' compare equal,
    and so do "couldn’t" and "couldn't"."""
    text = text.lower().replace("\xa0", " ").replace(" ", " ").translate(APOSTROPHES)
    return re.sub(r"\s+", " ", re.sub(r"(\d),(\d)", r"\1.\2", text))


# ---------------------------------------------------------------- the model

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str             # JSON text, exactly as the model wrote it: it may be broken


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    model: str = ""            # the model that answered (a fallback model when the main one failed)
    tokens_cached: int = 0     # of tokens_in, read from the provider's prompt cache (billed cheaper)


OnToken = Callable[[str], Awaitable[None]]


class LLM(Protocol):
    def chat(self, messages: list[dict], specs: list[dict] | None = None) -> Reply: ...


class AsyncLLM(Protocol):
    """The model of the agentic assistant. With `on_token` the text is streamed: every piece goes there as it arrives,
    the Reply still holds the whole text."""

    model: str

    async def chat(self, messages: list[dict], specs: list[dict] | None = None,
                   on_token: OnToken | None = None) -> Reply: ...


def _reply(c: ToolCompletion, model: str, prices: tuple[float, float] | None) -> Reply:
    tin, tout = c.prompt_tokens or 0, c.completion_tokens or 0
    usd = c.cost_usd if c.cost_usd is not None else (
        (tin * prices[0] + tout * prices[1]) / 1e6 if prices else 0.0)
    return Reply(c.text, [ToolCall(*call) for call in c.tool_calls], tin, tout, usd, c.model or model,
                 c.cached_tokens or 0)


class AsyncToolLLM:
    """The async chat-with-tools model over a shared OpenRouterClient (one httpx.AsyncClient: the API creates it once
    in its lifespan, the CLI once per command). Timeouts and retries are the client's; on top of them the fallback
    chain of [fallback]: when a model gave up before it streamed anything, the next model answers. A request error,
    the key or payment (fallback.skip_statuses) is not fallen back on, and neither is a stream that broke after the
    user saw its first words.

    A model that gave up is put aside for fallback.cooldown_s: without that every step of every turn would wait through
    its retries again before the backup answers. It is still tried last, if the others fail too. One object serves the
    whole process, so the pause holds for all requests."""

    def __init__(self, settings: Settings, client: OpenRouterClient, model: str | None = None,
                 max_tokens: int = 700, clock: Callable[[], float] = time.monotonic) -> None:
        self.model = model or settings.model
        fallbacks = settings.fallback.models if settings.fallback.enabled else ()
        self.chain = tuple(dict.fromkeys((self.model, *fallbacks)))
        self._skip = set(settings.fallback.skip_statuses)
        self._pricing = settings.pricing
        self._client, self._max_tokens = client, max_tokens
        self._cooldown, self._clock = settings.fallback.cooldown_s, clock
        # an outage: a timeout or a broken connection (no status), or a status worth a retry. A request the model cannot
        # take (404, 413 ...) says nothing about the next one.
        self._outage = {None, *settings.retry.retry_statuses}
        self._down_until: dict[str, float] = {}

    def _order(self) -> list[str]:
        """The chain, with the models put aside at its end."""
        now = self._clock()
        return sorted(self.chain, key=lambda m: self._down_until.get(m, now) > now)

    async def chat(self, messages: list[dict], specs: list[dict] | None = None,
                   on_token: OnToken | None = None) -> Reply:
        failures: list[str] = []
        for model in self._order():
            streamed = False

            async def emit(text: str) -> None:
                nonlocal streamed
                streamed = True
                await on_token(text)      # type: ignore[misc]  # only passed when on_token is set

            try:
                if on_token is None:
                    c = await self._client.complete_with_tools(messages, specs or [], model=model,
                                                               max_tokens=self._max_tokens)
                else:
                    c = await self._client.stream_with_tools(messages, specs or [], model=model, on_token=emit,
                                                             max_tokens=self._max_tokens)
            except OpenRouterError as e:
                failures.append(f"{model}: {e}")
                if streamed or e.status_code in self._skip:
                    raise LLMError(failures) from e
                if e.status_code in self._outage:
                    self._down_until[model] = self._clock() + self._cooldown
                logger.warning("model failed, trying the next one", extra=kv(model=model, status=e.status_code))
                continue
            self._down_until.pop(model, None)
            if model != self.chain[0]:
                logger.warning("fallback model answered", extra=kv(model=model, failed=len(failures)))
            return _reply(c, model, self._pricing.get(model))
        raise LLMError(failures)


class _SyncAsAsync:
    """A synchronous model (the scripted model of the tests) behind the async interface. It is called right in the
    event loop, so it must not do I/O: a real model is an AsyncToolLLM."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm
        self.model = str(getattr(llm, "model", ""))

    async def chat(self, messages: list[dict], specs: list[dict] | None = None,
                   on_token: OnToken | None = None) -> Reply:
        reply = self._llm.chat(messages, specs)
        if on_token is not None and reply.content:
            await on_token(reply.content)
        return reply


def as_async(llm: LLM | AsyncLLM) -> AsyncLLM:
    return llm if inspect.iscoroutinefunction(getattr(llm, "chat", None)) else _SyncAsAsync(llm)  # type: ignore[arg-type,return-value]


class ToolLLM:
    """A synchronous chat-with-tools model over the project's OpenRouterClient (timeouts, retries, cost from
    usage.cost; prices from [pricing] when the provider reports none). base_url may point at a local
    OpenAI-compatible server (Ollama: http://localhost:11434/v1, a model that calls tools, e.g. qwen2.5:7b)."""

    def __init__(self, settings: Settings, model: str | None = None, max_tokens: int = 700,
                 client: Any | None = None) -> None:
        self.model = model or settings.model
        self._max_tokens = max_tokens
        self._prices = settings.pricing.get(self.model)
        self._loop = asyncio.new_event_loop()
        self._client = client or OpenRouterClient(settings)

    def chat(self, messages: list[dict], specs: list[dict] | None = None) -> Reply:
        c = self._loop.run_until_complete(self._client.complete_with_tools(
            messages, specs or [], model=self.model, max_tokens=self._max_tokens))
        return _reply(c, self.model, self._prices)

    def close(self) -> None:
        if not self._loop.is_closed():
            self._loop.run_until_complete(self._client.__aexit__(None, None, None))
            self._loop.close()

    def __enter__(self) -> ToolLLM:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def assistant_message(reply: Reply) -> dict:
    """The model's reply in the format the API expects back in `messages`."""
    msg: dict[str, Any] = {"role": "assistant", "content": reply.content or ""}
    if reply.tool_calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                             for c in reply.tool_calls]
    return msg


# ---------------------------------------------------------------- prompts and descriptions (versioned files)

def load_prompt(version: str, agent: str, today: str) -> str:
    path = AGENT_PROMPTS / version / f"{agent}.txt"
    if not path.exists():
        raise FileNotFoundError(f"prompt not found: prompts/agents/{version}/{agent}.txt")
    return path.read_text(encoding="utf-8").strip().replace("{today}", today)


def load_descriptions(version: str) -> dict:
    path = AGENT_PROMPTS / f"tools-{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"tool descriptions not found: prompts/agents/tools-{version}.json")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- tool schemas

def _strip_titles(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def tool_specs(descriptions: dict, names: Iterable[str],
               args: dict[str, type[BaseModel]] | None = None) -> list[dict]:
    """OpenAI tool specs for `names`: the JSON schema of the arguments model, every description from the file."""
    args = tools.ARGS if args is None else args
    specs = []
    for name in names:
        d = descriptions.get(name)
        if not d or not d.get("description"):
            raise ValueError(f"{name}: no description")
        schema = _strip_titles(args[name].model_json_schema())
        props = schema.get("properties", {})
        for prop, body in props.items():
            text = (d.get("params") or {}).get(prop)
            if not text:
                raise ValueError(f"{name}.{prop}: no description")
            body["description"] = text
        parameters = {"type": "object", "properties": props, "additionalProperties": False}
        if schema.get("required"):
            parameters["required"] = schema["required"]
        specs.append({"type": "function", "function": {"name": name, "description": d["description"],
                                                       "parameters": parameters}})
    return specs


# ---------------------------------------------------------------- the executor

class StillRunning(TimeoutError):
    """call_with_timeout stopped waiting, but the call goes on in its thread: it may still finish, so its effect is
    unknown (unlike a service that refused at once with 429/503, where nothing was done)."""


def call_with_timeout(fn: Callable[[Any], Any], args: Any, timeout: float | None) -> Any:
    """Run fn(args) in a thread; raise StillRunning if it takes longer than `timeout` seconds. The thread runs in a
    copy of the caller's context, so the tool's log lines keep the caller's request_id. A Python thread cannot be
    stopped, so after a timeout the call may still complete. `timeout=None`: run fn in the caller's thread, no limit
    (for a call that bounds itself, e.g. a whole agent with its own max_seconds, or one that waits for the person)."""
    if timeout is None:
        return fn(args)
    box: dict[str, Any] = {}
    context = contextvars.copy_context()

    def target() -> None:
        try:
            box["result"] = context.run(fn, args)
        except Exception as e:
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise StillRunning(f"no result after {timeout} s")
    if "error" in box:
        raise box["error"]
    return box["result"]


def _validation_text(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}" for err in e.errors())


@dataclass(frozen=True)
class Retry:
    """Retries of a SAFE (read-only) tool on a transient failure: a timeout, 429 or 503. Exponential backoff with
    jitter, Retry-After when the service gives one. A side effect is never retried here: only an idempotency key makes
    a repeat safe, and the model decides about it with the employee."""

    attempts: int = 3
    base: float = 0.5
    cap: float = 4.0
    sleep: Callable[[float], None] = time.sleep

    def delay(self, n: int, retry_after: float | None = None) -> float:
        wait = retry_after if retry_after is not None else self.base * 2 ** n
        return min(self.cap, wait) * (0.5 + random.random() / 2)


NO_RETRY = Retry(attempts=1)
TRANSIENT = (TimeoutError, faults.ToolUnavailable)


def _failure(e: BaseException, timeout: float | None) -> str:
    if isinstance(e, faults.ToolUnavailable):
        return str(e)
    if isinstance(e, TimeoutError):
        return f"timeout after {timeout} s"
    return f"{type(e).__name__}: {e}"


@dataclass
class CallResult:
    """One tool call: the text for the model, its status and what happened on the way (for the trace)."""

    text: str
    status: str                        # ok | error | blocked | unavailable | schema_error | lost
    attempts: list[str] = field(default_factory=list)      # the failure of each attempt that failed
    schema_error: str | None = None


def run_call(name: str, raw_args: str, available: dict, guard: Callable[[str, dict], str | None] = lambda n, a: None,
             timeout: float | None = TOOL_TIMEOUT, args_models: dict[str, type[BaseModel]] | None = None,
             result_models: dict[str, type[BaseModel]] | None = None, retry: Retry | None = None) -> CallResult:
    """One tool call. Never raises: every failure goes back to the model as a text it can act on.

        invalid arguments, unknown tool, a refusal   -> "ERROR: ..."                          error
        the guard says no                            -> "NOT DONE: ..."                       blocked
        timeout / 429 / 503 on a safe tool           -> retried with backoff; then "UNAVAILABLE"  unavailable
        429 / 503 on a side effect                   -> not retried: "UNAVAILABLE", nothing was done
        a side effect still running at the timeout   -> "RESULT UNKNOWN": it may still finish; repeating is safe   lost
        the answer is lost after a side effect ran   -> "RESULT UNKNOWN": repeating is safe (idempotency)   lost
        the answer does not fit its schema           -> "ERROR: SCHEMA ...", never a silent None   schema_error
    """
    models = tools.ARGS if args_models is None else args_models
    results = tools.RESULTS if result_models is None else result_models
    if name not in available:
        return CallResult(f"ERROR: unknown tool {name!r}; available: {', '.join(available) or 'none'}", "error")
    try:
        parsed = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return CallResult(f"ERROR: the arguments are not valid JSON ({e.msg} at position {e.pos})", "error")
    if not isinstance(parsed, dict):
        return CallResult("ERROR: the arguments must be a JSON object", "error")
    try:
        args = models[name].model_validate(parsed)
    except ValidationError as e:
        return CallResult(f"ERROR: invalid arguments: {_validation_text(e)}", "error")
    if (message := guard(name, args.model_dump(mode="json"))) is not None:
        return CallResult(message, "blocked")

    side_effect = name in tools.SIDE_EFFECTS
    policy = NO_RETRY if side_effect or retry is None else retry
    failed: list[str] = []
    for n in range(policy.attempts):
        try:
            result = call_with_timeout(available[name], args, timeout)
            break
        except TRANSIENT as e:
            failed.append(_failure(e, timeout))
            if side_effect and isinstance(e, StillRunning):
                return CallResult(
                    f"RESULT UNKNOWN: {name} did not answer within {timeout} s and may still complete: do not tell "
                    "the employee it was not done. Calling it again with exactly the same arguments is safe: a repeat "
                    "never creates a duplicate, it returns the record if it was made.", "lost", failed)
            if n + 1 < policy.attempts:
                policy.sleep(policy.delay(n, getattr(e, "retry_after", None)))
        except ConnectionError as e:
            return CallResult(
                f"RESULT UNKNOWN: {name} was sent but its answer was lost ({e}). It may or may not have been done. "
                + ("Calling it again with exactly the same arguments is safe: a repeat never creates a duplicate, "
                   "it returns the record if it was made." if side_effect else "You may call it again."),
                "lost", [f"ConnectionError: {e}"])
        except Exception as e:
            return CallResult(f"ERROR: {type(e).__name__}: {e}", "error")
    else:
        what = "It changes data, so it was not retried automatically, and nothing was done." if side_effect else \
            f"Tried {len(failed)} times with backoff."
        return CallResult(f"UNAVAILABLE: {name} is not available right now ({failed[-1]}). {what} Tell the employee "
                          "the service is unavailable and to try again later. Do not answer this part from general "
                          "knowledge or memory, and do not call this tool again now.", "unavailable", failed)

    if (model := results.get(name)) is not None:
        try:
            model.model_validate(result)
        except ValidationError as e:
            problem = _validation_text(e)
            logger.warning("tool answer does not fit its schema", extra=kv(tool=name, problem=problem[:200]))
            return CallResult(f"ERROR: SCHEMA: {name} answered in an unexpected format ({problem}); its API may "
                              "have changed. Do not use or guess the missing values: tell the employee this part "
                              "could not be checked right now.", "schema_error", failed, problem)
    return CallResult(json.dumps(result, ensure_ascii=False), "ok", failed)


def execute(name: str, raw_args: str, available: dict, guard: Callable[[str, dict], str | None] = lambda n, a: None,
            timeout: float = TOOL_TIMEOUT, args_models: dict[str, type[BaseModel]] | None = None) -> tuple[str, str]:
    """One tool call -> (text for the model, status), without retries: run_call for callers that need no trace."""
    r = run_call(name, raw_args, available, guard, timeout, args_models)
    return r.text, r.status


# ---------------------------------------------------------------- the loop

def run_agent(llm: LLM, question: str, specs: list[dict], run_tool: Callable[[str, str], dict], system: str,
              limits: dict = LIMITS, name: str = "agent") -> dict:
    """model -> tool calls -> results -> model ... -> answer. run_tool(name, raw_args) returns a record
    {"name", "args", "status", "result", "ms"} and, for an agent used as a tool, "children": its traces, whose
    tokens and cost count towards this run's limits."""
    started = time.perf_counter()
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    trace: dict[str, Any] = {"agent": name, "question": question, "answer": None, "stop": None, "steps": [],
                             "tool_calls": [], "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "seconds": 0.0,
                             "messages": messages}
    while True:
        if reason := stop_reason(trace, limits, time.perf_counter() - started):
            trace["stop"] = reason
            break
        try:
            reply = llm.chat(messages, specs)
        except Exception as e:
            trace["stop"] = f"llm_error: {type(e).__name__}: {str(e)[:200]}"
            break
        trace["tokens_in"] += reply.tokens_in
        trace["tokens_out"] += reply.tokens_out
        trace["usd"] += reply.usd
        trace["steps"].append({"content": reply.content, "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
                               "tool_calls": [{"name": c.name, "args": c.arguments} for c in reply.tool_calls]})
        messages.append(assistant_message(reply))
        if not reply.tool_calls:
            trace["answer"], trace["stop"] = reply.content or "", "answer"
            break
        for call in reply.tool_calls:
            record = run_tool(call.name, call.arguments)
            record["step"] = len(trace["steps"])
            trace["tool_calls"].append(record)
            for child in record.get("children", ()):
                trace["tokens_in"] += child["tokens_in"]
                trace["tokens_out"] += child["tokens_out"]
                trace["usd"] += child["usd"]
            messages.append({"role": "tool", "tool_call_id": call.id, "content": record["result"]})
    if trace["answer"] is None:
        trace["answer"], trace["partial"] = partial_answer(trace), True
    trace["seconds"] = round(time.perf_counter() - started, 2)
    return trace


# ---------------------------------------------------------------- a stop on a limit: what was done so far

LIMIT_WORDS = {"max_steps": ("the step limit", "ліміт кроків"), "max_tokens": ("the token budget", "бюджет токенів"),
               "max_usd": ("the cost budget", "бюджет у $"), "max_seconds": ("the time limit", "ліміт часу"),
               "max_repeats": ("a repeated tool call", "повторний виклик інструмента")}
_CYRILLIC = re.compile(r"[а-яёіїєґ]", re.IGNORECASE)


def _seen_titles(trace: dict) -> list[str]:
    titles: list[str] = []
    for c in all_tool_calls(trace):
        if c["status"] != "ok":
            continue
        try:
            result = json.loads(c["result"])
        except (json.JSONDecodeError, TypeError):
            continue
        found = [r.get("title") for r in result.get("results", [])] if isinstance(result, dict) else []
        found += [result.get("title")] if isinstance(result, dict) and c["name"] == "read_document" else []
        titles += [t for t in found if t and t not in titles]
    return titles


def partial_answer(trace: dict) -> str:
    """The answer of a run stopped by a limit (or a failed model call): it says it is partial, why, what was checked
    and what the model had noted so far, instead of nothing, and instead of going on until the money runs out."""
    kind = (trace["stop"] or "").split(":")[0]
    ua = bool(_CYRILLIC.search(trace["question"] or ""))
    what = LIMIT_WORDS.get(kind, ("a failure of the model service", "збій сервісу моделі"))[ua]
    titles = _seen_titles(trace)
    notes = next((s["content"].strip() for s in reversed(trace["steps"]) if (s.get("content") or "").strip()), "")
    if ua:
        lines = [f"Відповідь неповна: я зупинився, бо досягнуто {what} ({trace['stop']}), і не продовжую, щоб не "
                 "витрачати більше."]
        lines += [f"Що встиг переглянути: {'; '.join(titles)}."] if titles else ["Документи переглянути не встиг."]
        lines += [f"Проміжні нотатки: {notes}"] if notes else []
        lines.append("Решту не перевірено: поставте вужче питання (одна тема або один документ).")
    else:
        lines = [f"This answer is partial: I stopped at {what} ({trace['stop']}) and do not go on, to spend no more."]
        lines += [f"Checked so far: {'; '.join(titles)}."] if titles else ["No documents were checked yet."]
        lines += [f"Notes so far: {notes}"] if notes else []
        lines.append("The rest was not checked: ask a narrower question (one topic or one document).")
    return "\n".join(lines)


# ---------------------------------------------------------------- limits

def _canonical(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), sort_keys=True)
    except (json.JSONDecodeError, TypeError):
        return raw


def check_limits(trace: dict, limits: dict, seconds: float) -> str | None:
    """One reason to stop (it starts with the limit's name), or None to continue."""
    if len(trace["steps"]) >= limits["max_steps"]:
        return f"max_steps: {len(trace['steps'])} model calls"
    if (tokens := trace["tokens_in"] + trace["tokens_out"]) >= limits["max_tokens"]:
        return f"max_tokens: {tokens}"
    if trace["usd"] >= limits["max_usd"]:
        return f"max_usd: {trace['usd']:.5f}"
    if seconds >= limits["max_seconds"]:
        return f"max_seconds: {seconds:.1f}"
    repeats = Counter((c["name"], _canonical(c["args"])) for c in trace["tool_calls"])
    if repeats and (worst := repeats.most_common(1)[0])[1] > limits["max_repeats"]:
        return f"max_repeats: {worst[0][0]} x{worst[1]} with the same arguments"
    return None


stop_reason = check_limits


# ---------------------------------------------------------------- numbers no tool returned

_NUM = re.compile(r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?")


def _numbers(text: str) -> list[tuple[str, set[float]]]:
    """(the number as written with a dot, the values it may mean): '3,100' is 3.1 or 3100, '20 900' is 20900."""
    out = []
    for m in _NUM.finditer(text):
        compact = re.sub(r"[   ]", "", m.group())
        values = {float(compact.replace(",", "."))} if compact.count(",") <= 1 else set()
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", compact):
            values.add(float(compact.replace(",", "")))
        if values:
            out.append((compact.replace(",", "."), values))
    return out


def unverified_numbers(answer: str, sources: list[str]) -> list[str]:
    """Numbers >= SMALL in `answer` that occur in none of `sources` (in order, once): computed in the head."""
    known = {v for s in sources for _, values in _numbers(s) for v in values}
    out: list[str] = []
    for shown, values in _numbers(answer):
        if max(values) >= SMALL and not values & known and not _rounded(shown, known) and shown not in out:
            out.append(shown)
    return out


def _rounded(shown: str, known: set[float]) -> bool:
    """'15.38' is calculate's 15.384615 rounded to what the answer shows (eval s10 on v6: the critic sent back a
    rounded tool result as invented). Only a number written with decimals: '15' is not 15.38."""
    decimals = len(shown.split(".")[1]) if "." in shown else 0
    return decimals > 0 and any(abs(round(k, decimals) - float(shown)) < 1e-9 for k in known)


def trace_sources(trace: dict) -> list[str]:
    return [m["content"] for m in trace["messages"] if m["role"] in ("system", "user", "tool") and m.get("content")]


def unverified_in_tree(trace: dict) -> list[str]:
    """unverified_numbers of every agent in the run: its answer against what it saw, and the tasks an orchestrator
    wrote for its agents (a limit it made up and passed to the calculator is caught here, not in the calculator)."""
    sources = trace_sources(trace)
    found = unverified_numbers(trace["answer"] or "", sources)
    for record in trace["tool_calls"]:
        if record.get("agent_tool"):
            found += unverified_numbers(record["args"], sources)
        for child in record.get("children", ()):
            found += unverified_in_tree(child)
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------- autonomy

PENDING = "pending"      # what `confirm` returns when the person answers later (the API: a confirm button in the UI)


def guard(name: str, args: dict, autonomy: str, confirm: Callable[[str, dict], bool | str]) -> str | None:
    """Decide in code, not in the prompt, whether a side effect may happen: None = go on, a message = blocked.
    `confirm` answers True (yes, now), False (no) or PENDING (the person decides later, outside this turn)."""
    if name not in tools.SIDE_EFFECTS or autonomy == "auto":
        return None
    decision = confirm(name, args) if autonomy == "confirm" else False
    if decision == PENDING:
        return (f"PENDING: {name} did not run yet: it waits for the employee to confirm it in the app, where they see "
                "exactly these details. Tell the employee what will be done and that it happens only after they "
                "confirm it; do not call it again.")
    if decision:
        return None
    who = "the system does not allow side effects (read-only mode)" if autonomy == "read_only" else \
        "the employee did not confirm it"
    return f"NOT DONE: {name} did not run because {who}. Tell the employee it was not done; do not call it again."


def make_runner(available: dict, autonomy: str, confirm: Callable[[str, dict], bool | str], *,
                args_models: dict[str, type[BaseModel]] | None = None, timeout: float | None = TOOL_TIMEOUT,
                children: list[dict] | None = None, result_models: dict[str, type[BaseModel]] | None = None,
                retry: Retry | None = None, injector: faults.FaultInjector | None = None,
                precheck: Callable[[str, dict], str | None] | None = None) -> Callable[[str, str], dict]:
    """run_tool(name, raw_args) -> a record for the trace. `children`: where agent tools leave their traces.

    retry      retries of safe tools on timeout / 429 / 503 (default: Retry(); NO_RETRY to switch off)
    injector   FAULTS: failures put between the executor and the tools
    precheck   a check in code before the person is asked (e.g. an amount nobody gave): a message = blocked
    A tool that came back UNAVAILABLE is not called again in this run: the record says so without calling it."""
    retry = Retry() if retry is None else retry
    tools_ = injector.wrap_all(available) if injector is not None else available
    down: dict[str, str] = {}

    def check(name: str, args: dict) -> str | None:
        if precheck is not None and (message := precheck(name, args)) is not None:
            return message
        return guard(name, args, autonomy, confirm)

    def run_tool(name: str, raw_args: str) -> dict:
        t0, before = time.perf_counter(), len(children) if children is not None else 0
        injected = len(injector.injected) if injector is not None else 0
        if name in down:
            r = CallResult(down[name], "unavailable")
        else:
            r = run_call(name, raw_args, tools_, guard=check, timeout=timeout, args_models=args_models,
                         result_models=result_models, retry=retry)
            if r.status == "unavailable":
                down[name] = r.text
        record = {"name": name, "args": raw_args, "status": r.status, "result": r.text,
                  "ms": round((time.perf_counter() - t0) * 1000)}
        if r.attempts:
            record["attempts"] = r.attempts
        if r.schema_error:
            record["schema_error"] = r.schema_error
        if injector is not None and len(injector.injected) > injected:
            record["faults"] = [f["fault"] for f in injector.injected[injected:]]
        if r.status in ("unavailable", "schema_error", "lost"):
            logger.warning("tool failed", extra=kv(tool=name, status=r.status, attempts=len(r.attempts)))
        if children is not None:   # an agent used as a tool: its own run(s) are in the record
            record["agent_tool"] = True
            record["children"] = children[before:]
        return record
    return run_tool


def all_tool_calls(trace: dict) -> list[dict]:
    """The leaf tool calls of a run in order: an agent tool is replaced by the calls of its agent."""
    out = []
    for record in trace["tool_calls"]:
        if record.get("agent_tool"):
            for child in record["children"]:
                out += all_tool_calls(child)
        else:
            out.append(record)
    return out
