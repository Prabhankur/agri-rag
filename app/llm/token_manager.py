"""Token accounting, cost tracking and spending-limit enforcement.

* Global daily and monthly USD limits (hard stop → ``BudgetExceededError``).
* Per-provider daily token limits (soft → provider skipped, request falls back).
* Per-request token ceiling.
* Provider quota exhaustion reported by the vendor marks the provider unavailable until the
  next UTC day.
Counters live in memory for speed and are seeded from the ``llm_usage`` table on startup so a
restart does not reset spend. In multi-replica deployments each replica enforces its share;
see ARCHITECTURE.md for moving counters to Redis.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime

from app.core.config import BudgetSettings, ProviderConfig
from app.core.exceptions import BudgetExceededError, InvalidLLMRequestError, QuotaExhaustedError
from app.core.observability import LLM_COST, LLM_TOKENS
from app.ingestion.chunkers.text_utils import HeuristicTokenCounter

UsageSink = Callable[[dict], Awaitable[None]]
_counter = HeuristicTokenCounter()


def estimate_tokens(text: str) -> int:
    return _counter.count(text)


def cost_usd(cfg: ProviderConfig, input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * cfg.input_price_per_million + output_tokens * cfg.output_price_per_million) / 1e6


class TokenManager:
    def __init__(
        self,
        settings: BudgetSettings,
        *,
        usage_sink: UsageSink | None = None,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        self.settings = settings
        self._sink = usage_sink
        self._today = today
        self._lock = asyncio.Lock()
        self._day = today()
        self._month = (self._day.year, self._day.month)
        self._daily_cost = 0.0
        self._monthly_cost = 0.0
        self._daily_tokens: dict[str, int] = defaultdict(int)
        self._exhausted_until: dict[str, date] = {}

    def seed(self, *, daily_cost: float, monthly_cost: float, daily_tokens: dict[str, int]) -> None:
        self._daily_cost = daily_cost
        self._monthly_cost = monthly_cost
        self._daily_tokens = defaultdict(int, daily_tokens)

    def _roll(self) -> None:
        today = self._today()
        if today != self._day:
            self._day = today
            self._daily_cost = 0.0
            self._daily_tokens.clear()
            self._exhausted_until = {p: d for p, d in self._exhausted_until.items() if d > today}
        if (today.year, today.month) != self._month:
            self._month = (today.year, today.month)
            self._monthly_cost = 0.0

    def check(self, cfg: ProviderConfig, est_input: int, max_output: int) -> None:
        """Raise before a call that would violate a limit."""
        self._roll()
        if est_input + max_output > self.settings.max_tokens_per_request:
            raise InvalidLLMRequestError(
                f"Request needs ~{est_input + max_output} tokens > per-request limit "
                f"{self.settings.max_tokens_per_request}"
            )
        projected = cost_usd(cfg, est_input, max_output)
        if self._daily_cost + projected > self.settings.daily_usd_limit:
            raise BudgetExceededError("Daily LLM spending limit reached")
        if self._monthly_cost + projected > self.settings.monthly_usd_limit:
            raise BudgetExceededError("Monthly LLM spending limit reached")
        until = self._exhausted_until.get(cfg.name)
        if until and until > self._day:
            raise QuotaExhaustedError(f"{cfg.name} quota exhausted until {until}", provider=cfg.name)
        if cfg.daily_token_limit and self._daily_tokens[cfg.name] + est_input + max_output > cfg.daily_token_limit:
            raise QuotaExhaustedError(f"{cfg.name} daily token limit reached", provider=cfg.name)

    def mark_exhausted(self, provider: str) -> None:
        self._roll()
        self._exhausted_until[provider] = date.fromordinal(self._day.toordinal() + 1)

    async def record(
        self,
        cfg: ProviderConfig,
        *,
        task: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: int,
        success: bool,
        error_type: str | None = None,
        request_id: str | None = None,
    ) -> float:
        cost = cost_usd(cfg, input_tokens, output_tokens)
        async with self._lock:
            self._roll()
            self._daily_cost += cost
            self._monthly_cost += cost
            self._daily_tokens[cfg.name] += input_tokens + output_tokens
        LLM_TOKENS.labels(cfg.name, "input").inc(input_tokens)
        LLM_TOKENS.labels(cfg.name, "output").inc(output_tokens)
        LLM_COST.labels(cfg.name).inc(cost)
        if self._sink is not None:
            try:  # noqa: SIM105 - explicit for readability; usage logging must never fail a request
                await self._sink(
                    {
                        "request_id": request_id,
                        "provider": cfg.name,
                        "model": cfg.model,
                        "task": task,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cost_usd": cost,
                        "latency_ms": latency_ms,
                        "success": success,
                        "error_type": error_type,
                    }
                )
            except Exception:  # usage logging must never fail a user request
                pass
        return cost

    def snapshot(self) -> dict:
        self._roll()
        return {
            "daily_cost_usd": round(self._daily_cost, 6),
            "monthly_cost_usd": round(self._monthly_cost, 6),
            "daily_limit_usd": self.settings.daily_usd_limit,
            "monthly_limit_usd": self.settings.monthly_usd_limit,
            "daily_tokens": dict(self._daily_tokens),
            "exhausted": {k: v.isoformat() for k, v in self._exhausted_until.items()},
        }
