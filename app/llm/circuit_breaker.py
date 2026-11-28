"""Per-provider circuit breaker (closed → open → half-open → closed).

Stops hammering a provider that is down, so requests fail over immediately instead of waiting
for timeouts, and probes recovery with a limited number of trial calls.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum

from app.core.observability import CIRCUIT_STATE


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._open_for = recovery_timeout
        self._half_open_calls = 0

    @property
    def state(self) -> BreakerState:
        if self._state == BreakerState.OPEN and self._clock() - self._opened_at >= self._open_for:
            self._state = BreakerState.HALF_OPEN
            self._half_open_calls = 0
        return self._state

    def allow(self) -> bool:
        state = self.state
        if state == BreakerState.CLOSED:
            return True
        if state == BreakerState.HALF_OPEN and self._half_open_calls < self.half_open_max_calls:
            self._half_open_calls += 1
            return True
        return False

    def record_success(self) -> None:
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._open_for = self.recovery_timeout
        CIRCUIT_STATE.labels(self.name).set(0)

    def record_failure(self) -> None:
        if self.state == BreakerState.HALF_OPEN:
            self.trip()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self.trip()

    def trip(self, duration: float | None = None) -> None:
        self._state = BreakerState.OPEN
        self._opened_at = self._clock()
        self._open_for = duration if duration is not None else self.recovery_timeout
        self._failures = 0
        CIRCUIT_STATE.labels(self.name).set(1)
