from __future__ import annotations

from datetime import date

import httpx
import openai
import pytest

from app.core.config import BudgetSettings, LLMRoutingConfig, RetryConfig
from app.core.exceptions import (
    AllProvidersFailedError,
    BudgetExceededError,
    ContentBlockedError,
    InvalidLLMRequestError,
    PermanentProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    QuotaExhaustedError,
    TransientProviderError,
)
from app.llm.base import LLMMessage, LLMRequest
from app.llm.circuit_breaker import BreakerState, CircuitBreaker
from app.llm.providers.openai_compatible import classify_openai_error
from app.llm.router import LLMRouter
from app.llm.token_manager import TokenManager
from tests.fakes import ScriptedProvider, provider_config


async def _no_sleep(_: float) -> None:
    return None


def make_router(*providers, budget: BudgetSettings | None = None, sink=None) -> LLMRouter:
    routing = LLMRoutingConfig(retry=RetryConfig(base_delay_seconds=0, max_delay_seconds=0, jitter=False))
    tm = TokenManager(budget or BudgetSettings(daily_usd_limit=100, monthly_usd_limit=1000), usage_sink=sink)
    return LLMRouter(list(providers), routing, tm, sleep=_no_sleep)


def req(task="answer_generation", max_out=100) -> LLMRequest:
    return LLMRequest(messages=[LLMMessage("user", "hello")], task=task, max_output_tokens=max_out)


async def test_primary_success_records_cost():
    usage = []

    async def sink(row):
        usage.append(row)

    p = ScriptedProvider(provider_config("primary"), ["ok"])
    resp = await make_router(p, sink=sink).generate(req())
    assert resp.text == "ok" and resp.provider == "primary"
    assert resp.cost_usd == pytest.approx((100 * 1.0 + 50 * 2.0) / 1e6)
    assert usage[-1]["success"] is True and usage[-1]["provider"] == "primary"


async def test_transient_errors_retry_then_fall_back():
    p1 = ScriptedProvider(provider_config("p1", 1, max_retries=1),
                          [ProviderRateLimitError("429"), ProviderTimeoutError("t")])
    p2 = ScriptedProvider(provider_config("p2", 2), ["from p2"])
    resp = await make_router(p1, p2).generate(req())
    assert resp.provider == "p2"
    assert resp.attempts == ["p1", "p1", "p2"]
    assert len(p1.requests) == 2


async def test_transient_then_success_on_retry():
    p1 = ScriptedProvider(provider_config("p1", 1, max_retries=2), [TransientProviderError("503"), "second try"])
    resp = await make_router(p1).generate(req())
    assert resp.text == "second try"


async def test_permanent_error_trips_breaker_and_skips_provider_next_time():
    p1 = ScriptedProvider(provider_config("p1", 1), [PermanentProviderError("401")], default="never")
    p2 = ScriptedProvider(provider_config("p2", 2), default="p2 ok")
    router = make_router(p1, p2)
    assert (await router.generate(req())).provider == "p2"
    assert router.breakers["p1"].state == BreakerState.OPEN
    assert (await router.generate(req())).provider == "p2"
    assert len(p1.requests) == 1  # not called again while the circuit is open


async def test_quota_exhausted_marks_provider_for_the_day():
    p1 = ScriptedProvider(provider_config("p1", 1), [QuotaExhaustedError("quota")], default="x")
    p2 = ScriptedProvider(provider_config("p2", 2), default="p2")
    router = make_router(p1, p2)
    await router.generate(req())
    await router.generate(req())
    assert len(p1.requests) == 1
    assert "p1" in router.tokens.snapshot()["exhausted"]


async def test_invalid_request_is_not_fallen_back():
    p1 = ScriptedProvider(provider_config("p1", 1), [InvalidLLMRequestError("bad schema")])
    p2 = ScriptedProvider(provider_config("p2", 2), default="p2")
    with pytest.raises(InvalidLLMRequestError):
        await make_router(p1, p2).generate(req())
    assert not p2.requests


async def test_context_overflow_falls_back_to_larger_window_only():
    p1 = ScriptedProvider(provider_config("small", 1, context_window=8000),
                          [InvalidLLMRequestError("too long", context_length_exceeded=True)])
    p2 = ScriptedProvider(provider_config("same", 2, context_window=8000), default="no")
    p3 = ScriptedProvider(provider_config("large", 3, context_window=200_000), default="large ok")
    resp = await make_router(p1, p2, p3).generate(req())
    assert resp.provider == "large" and not p2.requests


async def test_content_blocked_falls_back():
    p1 = ScriptedProvider(provider_config("p1", 1), [ContentBlockedError("safety")])
    p2 = ScriptedProvider(provider_config("p2", 2), default="ok")
    assert (await make_router(p1, p2).generate(req())).provider == "p2"


async def test_all_fail_raises_with_details():
    p1 = ScriptedProvider(provider_config("p1", 1, max_retries=0), [TransientProviderError("down")])
    with pytest.raises(AllProvidersFailedError) as ei:
        await make_router(p1).generate(req())
    assert ei.value.details["failures"][0]["provider"] == "p1"


async def test_task_restriction_and_budget():
    only_qu = ScriptedProvider(provider_config("qu", 1, tasks=["query_understanding"]), default="qu")
    general = ScriptedProvider(provider_config("gen", 2), default="gen")
    router = make_router(only_qu, general)
    assert (await router.generate(req("answer_generation"))).provider == "gen"
    assert (await router.generate(req("query_understanding"))).provider == "qu"

    pricey = ScriptedProvider(provider_config("pricey", 1, input_price_per_million=1e6), default="x")
    with pytest.raises(BudgetExceededError):
        await make_router(pricey, budget=BudgetSettings(daily_usd_limit=0.01)).generate(req())


def test_token_manager_limits_and_rollover():
    today = [date(2026, 1, 1)]
    tm = TokenManager(BudgetSettings(daily_usd_limit=1, monthly_usd_limit=10, max_tokens_per_request=1000),
                      today=lambda: today[0])
    cfg = provider_config("p", daily_token_limit=500)
    with pytest.raises(InvalidLLMRequestError):
        tm.check(cfg, 900, 200)
    tm.seed(daily_cost=0.0, monthly_cost=0.0, daily_tokens={"p": 450})
    with pytest.raises(QuotaExhaustedError):
        tm.check(cfg, 40, 20)
    today[0] = date(2026, 1, 2)
    tm.check(cfg, 40, 20)  # new day resets per-provider tokens


def test_circuit_breaker_half_open_cycle():
    now = [0.0]
    cb = CircuitBreaker("p", failure_threshold=2, recovery_timeout=10, clock=lambda: now[0])
    cb.record_failure()
    assert cb.allow()
    cb.record_failure()
    assert cb.state == BreakerState.OPEN and not cb.allow()
    now[0] = 11
    assert cb.state == BreakerState.HALF_OPEN and cb.allow() and not cb.allow()
    cb.record_failure()
    assert cb.state == BreakerState.OPEN
    now[0] = 30
    assert cb.allow()
    cb.record_success()
    assert cb.state == BreakerState.CLOSED


def _status_error(cls, status: int, body: str = "", headers: dict | None = None):
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    response = httpx.Response(status, request=request, headers=headers or {}, text=body)
    return cls(body or f"status {status}", response=response, body=None)


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (lambda: _status_error(openai.RateLimitError, 429, headers={"retry-after": "3"}), ProviderRateLimitError),
        (lambda: _status_error(openai.RateLimitError, 429, "You exceeded your current quota"), QuotaExhaustedError),
        (lambda: _status_error(openai.APIStatusError, 402, "Insufficient Balance"), QuotaExhaustedError),
        (lambda: _status_error(openai.AuthenticationError, 401), PermanentProviderError),
        (lambda: _status_error(openai.NotFoundError, 404), PermanentProviderError),
        (lambda: _status_error(openai.BadRequestError, 400, "maximum context length exceeded"), InvalidLLMRequestError),
        (lambda: _status_error(openai.InternalServerError, 503), TransientProviderError),
        (lambda: openai.APITimeoutError(request=httpx.Request("POST", "https://x.test")), ProviderTimeoutError),
    ],
)
def test_openai_error_classification(factory, expected):
    err = classify_openai_error(factory(), "p")
    assert isinstance(err, expected)
    if isinstance(err, InvalidLLMRequestError):
        assert err.context_length_exceeded
    if isinstance(err, ProviderRateLimitError) and not isinstance(err, QuotaExhaustedError):
        assert err.retry_after == 3.0
