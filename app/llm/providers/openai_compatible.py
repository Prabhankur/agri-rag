"""Adapter for OpenAI and OpenAI-compatible Chat Completions APIs (DeepSeek, Qwen/DashScope).

Differences handled through configuration rather than subclasses:
* ``base_url`` per vendor (DeepSeek: https://api.deepseek.com; Qwen: workspace-specific URL)
* ``max_tokens_param``: newer OpenAI models require ``max_completion_tokens``
* ``supports_json_mode``: whether ``response_format={"type": "json_object"}`` is accepted
"""

from __future__ import annotations

import time

import openai

from app.core.config import ProviderConfig
from app.core.exceptions import (
    ContentBlockedError,
    InvalidLLMRequestError,
    PermanentProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    QuotaExhaustedError,
    TransientProviderError,
)
from app.llm.base import LLMProvider, LLMRequest, LLMResponse

_CONTEXT_MARKERS = ("context_length", "maximum context", "context length", "too many tokens", "max_tokens")
_QUOTA_MARKERS = ("insufficient_quota", "insufficient balance", "quota", "billing", "arrearage")


def _retry_after(exc: openai.APIStatusError) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value else None
    except (AttributeError, ValueError):
        return None


def classify_openai_error(exc: Exception, provider: str) -> Exception:
    """Map SDK exceptions to the application's transient/permanent taxonomy."""
    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError(f"{provider} timed out", provider=provider)
    if isinstance(exc, openai.APIConnectionError):
        return TransientProviderError(f"{provider} connection error", provider=provider)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        msg = str(exc).lower()
        if status == 429:
            if any(m in msg for m in ("insufficient_quota", "billing", "exceeded your current quota")):
                return QuotaExhaustedError(f"{provider} quota exhausted", provider=provider)
            return ProviderRateLimitError(
                f"{provider} rate limited", provider=provider, retry_after=_retry_after(exc)
            )
        if status == 402 or (status in (400, 403) and any(m in msg for m in _QUOTA_MARKERS)):
            return QuotaExhaustedError(f"{provider} balance/quota exhausted", provider=provider)
        if status in (401, 403):
            return PermanentProviderError(f"{provider} authentication/permission error ({status})", provider=provider)
        if status == 404:
            return PermanentProviderError(f"{provider} model or endpoint not found", provider=provider)
        if status in (400, 413, 422):
            return InvalidLLMRequestError(
                f"{provider} rejected request ({status})",
                provider=provider,
                context_length_exceeded=status == 413 or any(m in msg for m in _CONTEXT_MARKERS),
            )
        if status >= 500 or status in (408, 409, 425, 529):
            return TransientProviderError(f"{provider} server error {status}", provider=provider)
        return PermanentProviderError(f"{provider} unexpected status {status}", provider=provider)
    return TransientProviderError(f"{provider} unexpected error: {type(exc).__name__}", provider=provider)


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, config: ProviderConfig, api_key: str, client: openai.AsyncOpenAI | None = None):
        super().__init__(config)
        self._client = client or openai.AsyncOpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=0,  # the router owns retries
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        messages = []
        system = request.system
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend({"role": m.role, "content": m.content} for m in request.conversation)
        kwargs: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": request.temperature,
            self.config.max_tokens_param: min(request.max_output_tokens, self.config.max_output_tokens),
        }
        if request.json_mode and self.config.supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise classify_openai_error(exc, self.name) from exc
        latency = int((time.perf_counter() - t0) * 1000)
        if not resp.choices:
            raise TransientProviderError(f"{self.name} returned no choices", provider=self.name)
        choice = resp.choices[0]
        if choice.finish_reason == "content_filter":
            raise ContentBlockedError(f"{self.name} content filter triggered", provider=self.name)
        text = (choice.message.content or "").strip()
        if not text:
            raise TransientProviderError(f"{self.name} returned empty content", provider=self.name)
        usage = resp.usage
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.config.model,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency_ms=latency,
            finish_reason=choice.finish_reason,
        )

    async def aclose(self) -> None:
        await self._client.close()
