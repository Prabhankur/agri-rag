"""Multi-provider LLM router: priority order, retries, circuit breakers, budgets, fallback.

Decision table per provider attempt
-----------------------------------
| Error                               | Retry same provider? | Fall back? | Breaker        |
|-------------------------------------|----------------------|------------|----------------|
| Rate limit / timeout / 5xx / network| yes (exp. backoff)   | yes        | failure count  |
| Vendor quota / balance exhausted    | no                   | yes        | — (skip today) |
| Local per-provider token limit      | no                   | yes        | —              |
| Auth / permission / model not found | no                   | yes        | trip (open)    |
| Context length exceeded             | no                   | yes*       | —              |
| Other invalid request (400/422)     | no                   | **no**     | —  (our bug)   |
| Content blocked by safety filter    | no                   | yes        | —              |
| Global spending limit reached       | no                   | **no**     | —              |
*only to providers with a larger context window.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

from app.core.config import LLMRoutingConfig
from app.core.exceptions import (
    AllProvidersFailedError,
    BudgetExceededError,
    ContentBlockedError,
    InvalidLLMRequestError,
    PermanentProviderError,
    QuotaExhaustedError,
    TransientProviderError,
)
from app.core.logging import get_logger
from app.core.observability import LLM_ERRORS, LLM_FALLBACKS, LLM_LATENCY
from app.llm.base import LLMProvider, LLMRequest, LLMResponse
from app.llm.circuit_breaker import CircuitBreaker
from app.llm.token_manager import TokenManager, estimate_tokens

log = get_logger(__name__)


class LLMRouter:
    def __init__(
        self,
        providers: list[LLMProvider],
        routing: LLMRoutingConfig,
        token_manager: TokenManager,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.providers = sorted(providers, key=lambda p: p.config.priority)
        self.routing = routing
        self.tokens = token_manager
        self._sleep = sleep
        cb = routing.circuit_breaker
        self.breakers = {
            p.name: CircuitBreaker(
                p.name,
                failure_threshold=cb.failure_threshold,
                recovery_timeout=cb.recovery_timeout_seconds,
                half_open_max_calls=cb.half_open_max_calls,
            )
            for p in self.providers
        }

    def available(self) -> bool:
        return bool(self.providers)

    def status(self) -> list[dict]:
        return [
            {
                "name": p.name,
                "model": p.config.model,
                "priority": p.config.priority,
                "circuit": self.breakers[p.name].state.value,
            }
            for p in self.providers
        ]

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        r = self.routing.retry
        delay = min(r.max_delay_seconds, r.base_delay_seconds * (2**attempt))
        if r.jitter:
            delay = random.uniform(delay / 2, delay)
        if retry_after is not None:
            delay = min(max(delay, retry_after), r.max_delay_seconds)
        return delay

    async def generate(self, request: LLMRequest) -> LLMResponse:
        candidates = [p for p in self.providers if not p.config.tasks or request.task in p.config.tasks]
        if not candidates:
            raise AllProvidersFailedError(f"No LLM provider configured for task '{request.task}'")
        est_input = sum(estimate_tokens(m.content) for m in request.messages)
        attempts: list[str] = []
        failures: list[dict] = []
        min_context_needed = 0

        for index, provider in enumerate(candidates):
            cfg = provider.config
            breaker = self.breakers[provider.name]
            max_out = min(request.max_output_tokens, cfg.max_output_tokens)
            if est_input + max_out > cfg.context_window or cfg.context_window < min_context_needed:
                failures.append({"provider": provider.name, "reason": "context_window"})
                continue
            try:
                self.tokens.check(cfg, est_input, max_out)
            except QuotaExhaustedError as exc:
                failures.append({"provider": provider.name, "reason": exc.message})
                continue
            if not breaker.allow():
                failures.append({"provider": provider.name, "reason": "circuit_open"})
                continue

            for attempt in range(cfg.max_retries + 1):
                attempts.append(provider.name)
                try:
                    response = await provider.generate(request)
                except TransientProviderError as exc:
                    await self._record_failure(provider, request, exc)
                    breaker.record_failure()
                    if attempt < cfg.max_retries and breaker.allow():
                        await self._sleep(self._backoff(attempt, exc.retry_after))
                        continue
                    failures.append({"provider": provider.name, "reason": exc.code})
                    break
                except QuotaExhaustedError as exc:
                    await self._record_failure(provider, request, exc)
                    self.tokens.mark_exhausted(provider.name)
                    failures.append({"provider": provider.name, "reason": exc.code})
                    break
                except PermanentProviderError as exc:
                    await self._record_failure(provider, request, exc)
                    breaker.trip()
                    log.error("llm_permanent_error", provider=provider.name, error=exc.message)
                    failures.append({"provider": provider.name, "reason": exc.code})
                    break
                except InvalidLLMRequestError as exc:
                    await self._record_failure(provider, request, exc)
                    if exc.context_length_exceeded:
                        min_context_needed = cfg.context_window + 1
                        failures.append({"provider": provider.name, "reason": "context_length"})
                        break
                    raise  # our request is malformed: other providers would reject it too
                except ContentBlockedError as exc:
                    await self._record_failure(provider, request, exc)
                    failures.append({"provider": provider.name, "reason": exc.code})
                    break
                else:
                    breaker.record_success()
                    response.cost_usd = await self.tokens.record(
                        cfg,
                        task=request.task,
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        latency_ms=response.latency_ms,
                        success=True,
                        request_id=request.request_id,
                    )
                    response.attempts = attempts
                    LLM_LATENCY.labels(provider.name, request.task).observe(response.latency_ms / 1000)
                    if index > 0:
                        LLM_FALLBACKS.labels(request.task).inc()
                        log.warning("llm_fallback_used", provider=provider.name, task=request.task,
                                    failures=failures)
                    return response

        raise AllProvidersFailedError(
            "All LLM providers failed or are unavailable", details={"failures": failures}
        )

    async def _record_failure(self, provider: LLMProvider, request: LLMRequest, exc: Exception) -> None:
        code = getattr(exc, "code", type(exc).__name__)
        LLM_ERRORS.labels(provider.name, code).inc()
        log.warning("llm_call_failed", provider=provider.name, task=request.task, error=code)
        await self.tokens.record(
            provider.config,
            task=request.task,
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            success=False,
            error_type=code,
            request_id=request.request_id,
        )

    async def aclose(self) -> None:
        for p in self.providers:
            await p.aclose()


__all__ = ["BudgetExceededError", "LLMRouter"]
