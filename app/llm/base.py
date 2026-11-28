"""Provider-independent LLM interface.

Adapters translate this neutral request/response shape to each vendor's API and translate
vendor errors into the classified exceptions in ``app.core.exceptions`` (transient vs
permanent). Adapters never retry — retries, fallback and budgets are the router's job (SRP).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from app.core.config import ProviderConfig, TaskName


@dataclass(slots=True)
class LLMMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(slots=True)
class LLMRequest:
    messages: list[LLMMessage]
    task: TaskName
    temperature: float = 0.1
    max_output_tokens: int = 1024
    json_mode: bool = False
    json_schema: dict[str, Any] | None = None
    request_id: str | None = None

    @property
    def system(self) -> str:
        return "\n\n".join(m.content for m in self.messages if m.role == "system")

    @property
    def conversation(self) -> list[LLMMessage]:
        return [m for m in self.messages if m.role != "system"]


@dataclass(slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    finish_reason: str | None = None
    cost_usd: float = 0.0
    attempts: list[str] = field(default_factory=list)  # providers tried, in order


class LLMProvider(ABC):
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @property
    def name(self) -> str:
        return self.config.name

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Single attempt. Raise Transient/Permanent/Quota/InvalidRequest/ContentBlocked errors."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""
