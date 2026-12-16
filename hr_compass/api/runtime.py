"""What one API (or worker) process builds once, at start, and shares between all requests: the settings, the demo
HRIS, the search index with its models (loaded on the CPU in a worker thread, so the first request is not the slow
one), one OpenRouterClient (one httpx.AsyncClient: connections are reused), Redis, the arq pool.

    rt = await build_runtime()          # the lifespan of the app, the startup of the worker
    ...
    await rt.aclose()                   # the code after `yield`: closes the model client, Redis, the pool

The environment (not config/settings.toml, they are secrets or addresses):
    OPENROUTER_API_KEY   the model key, set at deploy (the only secret; the API itself is open)
    REDIS_URL    redis://localhost:6379/0 by default; redis://redis:6379/0 in compose
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from arq import create_pool
from arq.connections import RedisSettings
from redis.asyncio import Redis

from hr_compass.agentic.agent import REPLY_TOKENS, AgentConfig
from hr_compass.agentic.search import MIN_SCORE
from hr_compass.agents import loop, tools
from hr_compass.agents.documents import Document, all_documents, readable_documents
from hr_compass.api.state import ActionStore, ConversationStore, JobStore, RedisMemory
from hr_compass.cli.container import Container  # the CLI's composition root: the same wiring of the search
from hr_compass.knowledge.domain.chunk import ChunkRecord
from hr_compass.shared.logging import kv
from hr_compass.shared.openrouter import OpenRouterClient
from hr_compass.shared.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_REDIS_URL = "redis://localhost:6379/0"


@dataclass(frozen=True)
class ApiEnv:
    redis_url: str = DEFAULT_REDIS_URL

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ApiEnv:
        env = os.environ if env is None else env
        return cls(redis_url=env.get("REDIS_URL", "").strip() or DEFAULT_REDIS_URL)


def agent_config(settings: Settings) -> AgentConfig:
    """The final agent as `make run` runs it (CLI defaults); the relevance threshold only for the local
    cross-encoder, whose scores it is calibrated on."""
    search = settings.search
    graded = "rerank" in search.mode and search.reranker != "openrouter"
    return AgentConfig(min_score=MIN_SCORE if graded else None)


def index_version(output_dir: Path) -> str:
    """A hash of the prepared chunks: a re-index changes it, and the cache stops matching old answers."""
    for name in ("manifest.json", "chunks.jsonl"):
        path = output_dir / name
        if path.exists():
            return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return "none"


@dataclass
class Runtime:
    settings: Settings
    env: ApiEnv
    employees: dict[str, dict[str, Any]]
    fx_rates: dict[str, float]
    chunks: list[ChunkRecord]
    search: tools.Search | None
    expand_groups: Callable[[list[str]], list[str]]
    redis: Redis
    llm: loop.AsyncLLM
    agent_config: AgentConfig
    index_version: str
    client: OpenRouterClient | None = None      # owned: closed by aclose
    arq: Any | None = None                      # arq's ArqRedis pool; None in the worker and in tests
    tool_slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(4))
    confirm_lock: asyncio.Lock = field(default_factory=asyncio.Lock)   # the outbox ledger is one file
    _documents: dict[tuple, list[Document]] = field(default_factory=dict)
    _every: list[Document] | None = None

    def __post_init__(self) -> None:
        api = self.settings.api
        self.memory = RedisMemory(self.redis, lock_ttl_s=api.request_timeout_s + 30, lock_wait_s=api.lock_timeout_s)
        self.conversations = ConversationStore(self.redis, api.conversation_ttl_s)
        self.actions = ActionStore(self.redis, api.action_ttl_s)
        self.jobs = JobStore(self.redis, api.job_ttl_s)

    def today(self) -> date:
        return date.fromisoformat(self.settings.api.today) if self.settings.api.today else date.today()

    def documents(self, employee: dict) -> list[Document]:
        """The documents the employee may read (by groups and country), built once per (groups, country)."""
        groups = tuple(sorted(self.expand_groups(employee.get("groups") or ["all_employees"])))
        key = (groups, employee.get("country"))
        if key not in self._documents:
            self._documents[key] = readable_documents(self.chunks, list(groups), employee.get("country"))
        return self._documents[key]

    @property
    def every(self) -> list[Document]:
        if self._every is None:
            self._every = all_documents(self.chunks)
        return self._every

    async def aclose(self) -> None:
        if self.client is not None:
            await self.client.__aexit__(None, None, None)
        if self.arq is not None:
            await self.arq.aclose()
        await self.redis.aclose()


async def build_runtime(settings: Settings | None = None, env: ApiEnv | None = None, *,
                        with_queue: bool = True) -> Runtime:
    """Load everything once. The search index and its models load on the CPU, in a worker thread: the event loop
    stays free, and the first request does not pay for it."""
    settings = settings or Settings.load()
    settings.require_api_key()
    env = env or ApiEnv.from_env()
    employees = tools.load_employees()
    container = Container(settings)

    def warm_up() -> list[ChunkRecord]:
        chunks = container.chunks
        if chunks:
            container.search.search("paid vacation days", list(settings.access.default_groups), None, 1)
        return chunks

    chunks = await asyncio.to_thread(warm_up)
    client = OpenRouterClient(settings)
    redis = Redis.from_url(env.redis_url, decode_responses=True)
    arq = await create_pool(RedisSettings.from_dsn(env.redis_url)) if with_queue else None
    rt = Runtime(settings=settings, env=env, employees=employees, fx_rates=tools.load_fx_rates(),
                 chunks=chunks, search=container.search if chunks else None, expand_groups=container.policy.expand,
                 redis=redis, llm=loop.AsyncToolLLM(settings, client, max_tokens=REPLY_TOKENS),
                 agent_config=agent_config(settings), index_version=index_version(settings.ingest.output_dir),
                 client=client, arq=arq, tool_slots=asyncio.Semaphore(settings.api.tool_slots))
    logger.info("runtime ready", extra=kv(chunks=len(chunks), model=settings.model, index=rt.index_version,
                                          queue=arq is not None))
    return rt
