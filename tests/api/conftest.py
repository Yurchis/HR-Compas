"""The API under test: a Runtime built from fakes (no index, no network, no Redis server), the model swapped through
dependency_overrides[get_llm], Redis = fakeredis. httpx.AsyncClient over ASGITransport talks to the app in-process."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import fakeredis
import httpx
import pytest
import pytest_asyncio

from hr_compass.agentic.agent import AgentConfig
from hr_compass.agentic.search import MIN_SCORE
from hr_compass.agents.loop import Reply
from hr_compass.api.app import create_app
from hr_compass.api.deps import get_llm
from hr_compass.api.runtime import ApiEnv, Runtime
from hr_compass.shared.settings import ApiConfig, Settings
from tests.agentic.test_agent import CHUNKS, ScoredSearch
from tests.agents.scripted import CONTRACTOR, EMPLOYEE_UA, RATES

UA, CR = {"X-User-Id": "UA-001"}, {"X-User-Id": "CR-001"}


class FakeLLM:
    """The async model of the API tests: the replies in order (an Exception is raised), then `default`; the text is
    streamed in two pieces when the caller streams. Counts its calls."""

    model = "fake/model"

    def __init__(self, replies=(), default: Reply | None = None) -> None:
        self.replies, self.default, self.calls = list(replies), default, 0

    async def chat(self, messages, specs=None, on_token=None):
        self.calls += 1
        if self.replies:
            reply = self.replies.pop(0)
        elif self.default is not None:
            reply = self.default
        else:
            raise AssertionError("the model was called more often than scripted")
        if isinstance(reply, BaseException):
            raise reply
        if on_token is not None and reply.content:
            half = len(reply.content) // 2
            for piece in (reply.content[:half], reply.content[half:]):
                await on_token(piece)
        reply.model = reply.model or self.model
        return reply


class FakeQueue:
    def __init__(self) -> None:
        self.jobs: list[tuple] = []

    async def enqueue_job(self, name, *args, **kwargs):
        self.jobs.append((name, args, kwargs))


@dataclass
class Api:
    client: httpx.AsyncClient
    rt: Runtime
    llm: FakeLLM
    redis: fakeredis.FakeAsyncRedis
    queue: FakeQueue
    app: object = field(repr=False, default=None)

    def script(self, *replies: Reply | BaseException, default: Reply | None = None) -> FakeLLM:
        self.llm.replies, self.llm.default = list(replies), default
        return self.llm


def make_runtime(redis, llm, tmp_path, **api) -> Runtime:
    config = {"outbox_dir": tmp_path / "outbox", "today": "2026-12-01", "rate_per_minute": 100, **api}
    settings = Settings(api_key="test-key", api=ApiConfig(**config))
    return Runtime(settings=settings, env=ApiEnv(),
                   employees={"UA-001": EMPLOYEE_UA, "CR-001": CONTRACTOR}, fx_rates=RATES, chunks=list(CHUNKS),
                   search=ScoredSearch(), expand_groups=lambda groups: list(groups), redis=redis, llm=llm,
                   agent_config=AgentConfig(min_score=MIN_SCORE), index_version="test-index")


@pytest.fixture
def api_settings() -> dict:
    """Override in a test module (or with indirect parametrization) to change [api] values."""
    return {}


@pytest_asyncio.fixture
async def api(tmp_path, api_settings) -> AsyncIterator[Api]:
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    llm, queue = FakeLLM(), FakeQueue()
    rt = make_runtime(redis, llm, tmp_path, **api_settings)
    rt.arq = queue
    app = create_app(rt)
    app.state.runtime = rt                  # ASGITransport does not run the lifespan
    app.dependency_overrides[get_llm] = lambda: llm
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield Api(client=client, rt=rt, llm=llm, redis=redis, queue=queue, app=app)
    await redis.aclose()
