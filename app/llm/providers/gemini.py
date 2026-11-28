"""Google Gemini adapter (google-genai SDK), e.g. ``gemini-3.1-flash-lite``.

Uses the native SDK rather than Gemini's OpenAI-compatibility layer so that system
instructions, JSON-schema constrained output and usage metadata map precisely.
"""

from __future__ import annotations

import asyncio
import time

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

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


def classify_gemini_error(exc: Exception, provider: str) -> Exception:
    if isinstance(exc, asyncio.TimeoutError | httpx.TimeoutException):
        return ProviderTimeoutError(f"{provider} timed out", provider=provider)
    if isinstance(exc, httpx.TransportError):
        return TransientProviderError(f"{provider} transport error", provider=provider)
    if isinstance(exc, genai_errors.APIError):
        code = int(exc.code or 0)
        detail = f"{exc.status} {exc.message}".lower()
        if code == 429:
            if "perday" in detail.replace(" ", "") or "billing" in detail:
                return QuotaExhaustedError(f"{provider} daily quota exhausted", provider=provider)
            return ProviderRateLimitError(f"{provider} rate limited", provider=provider)
        if code in (401, 403):
            return PermanentProviderError(f"{provider} auth/permission error ({code})", provider=provider)
        if code == 404:
            return PermanentProviderError(f"{provider} model not found", provider=provider)
        if code == 400:
            return InvalidLLMRequestError(
                f"{provider} invalid request",
                provider=provider,
                context_length_exceeded="token" in detail and ("exceed" in detail or "limit" in detail),
            )
        if code >= 500 or code == 408:
            return TransientProviderError(f"{provider} server error {code}", provider=provider)
        return PermanentProviderError(f"{provider} unexpected status {code}", provider=provider)
    return TransientProviderError(f"{provider} unexpected error: {type(exc).__name__}", provider=provider)


class GeminiProvider(LLMProvider):
    def __init__(self, config: ProviderConfig, api_key: str, client: genai.Client | None = None):
        super().__init__(config)
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(config.timeout_seconds * 1000)),
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        contents = [
            types.Content(role="model" if m.role == "assistant" else "user", parts=[types.Part(text=m.content)])
            for m in request.conversation
        ]
        cfg: dict = {
            "temperature": request.temperature,
            "max_output_tokens": min(request.max_output_tokens, self.config.max_output_tokens),
        }
        if request.system:
            cfg["system_instruction"] = request.system
        if request.json_mode:
            cfg["response_mime_type"] = "application/json"
            if request.json_schema:
                cfg["response_json_schema"] = request.json_schema
        t0 = time.perf_counter()
        try:
            resp = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=self.config.model,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg),
                ),
                timeout=self.config.timeout_seconds,
            )
        except Exception as exc:
            raise classify_gemini_error(exc, self.name) from exc
        latency = int((time.perf_counter() - t0) * 1000)

        feedback = getattr(resp, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise ContentBlockedError(f"{self.name} blocked prompt: {feedback.block_reason}", provider=self.name)
        candidate = resp.candidates[0] if resp.candidates else None
        finish = str(candidate.finish_reason) if candidate and candidate.finish_reason else None
        if finish and "SAFETY" in finish.upper():
            raise ContentBlockedError(f"{self.name} safety filter", provider=self.name)
        text = (resp.text or "").strip() if candidate else ""
        if not text:
            raise TransientProviderError(f"{self.name} returned empty content", provider=self.name)
        usage = resp.usage_metadata
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0) + int(
            getattr(usage, "thoughts_token_count", 0) or 0  # thinking tokens are billed as output
        )
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.config.model,
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=output_tokens,
            latency_ms=latency,
            finish_reason=finish,
        )
