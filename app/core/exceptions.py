"""Exception hierarchy.

Every error raised by the application derives from :class:`AgriRAGError` so the API layer can
map it to a stable error code and HTTP status without leaking internals.
LLM provider errors are split into *transient* (retry / fall back) and *permanent*
(do not retry this request on this provider) — the router relies on this distinction.
"""

from __future__ import annotations


class AgriRAGError(Exception):
    code: str = "internal_error"
    http_status: int = 500

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


# --- Generic ---------------------------------------------------------------
class ConfigurationError(AgriRAGError):
    code = "configuration_error"


class NotFoundError(AgriRAGError):
    code = "not_found"
    http_status = 404


class ValidationFailedError(AgriRAGError):
    code = "validation_failed"
    http_status = 422


class AuthenticationError(AgriRAGError):
    code = "unauthenticated"
    http_status = 401


class AuthorizationError(AgriRAGError):
    code = "forbidden"
    http_status = 403


class RateLimitExceededError(AgriRAGError):
    code = "rate_limited"
    http_status = 429

    def __init__(self, message: str, *, retry_after: float, details: dict | None = None) -> None:
        super().__init__(message, details=details)
        self.retry_after = retry_after


class ConflictError(AgriRAGError):
    code = "conflict"
    http_status = 409


# --- Ingestion ---------------------------------------------------------------
class IngestionError(AgriRAGError):
    code = "ingestion_error"


class UnsupportedDocumentError(IngestionError):
    code = "unsupported_document"
    http_status = 415


class DocumentParsingError(IngestionError):
    code = "document_parsing_failed"


class DocumentQualityError(IngestionError):
    code = "document_quality_failed"


class FetchError(IngestionError):
    code = "fetch_failed"


class UnsafeSourceError(IngestionError):
    code = "unsafe_source"
    http_status = 400


# --- Index / retrieval --------------------------------------------------------
class IndexError_(AgriRAGError):  # trailing underscore: avoid shadowing builtin IndexError
    code = "index_error"


class IndexNotReadyError(IndexError_):
    code = "index_not_ready"
    http_status = 503


class IndexCorruptedError(IndexError_):
    code = "index_corrupted"


class EmbeddingError(AgriRAGError):
    code = "embedding_error"


class RetrievalError(AgriRAGError):
    code = "retrieval_error"


# --- LLM ---------------------------------------------------------------------
class LLMError(AgriRAGError):
    code = "llm_error"
    http_status = 502

    def __init__(self, message: str, *, provider: str | None = None, details: dict | None = None):
        super().__init__(message, details=details)
        self.provider = provider


class TransientProviderError(LLMError):
    """Temporary failure: timeouts, 5xx, connection resets, rate limits. Retry then fall back."""

    code = "llm_transient_error"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        retry_after: float | None = None,
        details: dict | None = None,
    ):
        super().__init__(message, provider=provider, details=details)
        self.retry_after = retry_after


class ProviderRateLimitError(TransientProviderError):
    code = "llm_rate_limited"


class ProviderTimeoutError(TransientProviderError):
    code = "llm_timeout"


class PermanentProviderError(LLMError):
    """Will not succeed on retry with this provider (auth, unknown model, permission)."""

    code = "llm_permanent_error"


class QuotaExhaustedError(PermanentProviderError):
    """Provider-side quota / billing exhausted. Skip provider until quota resets; fall back."""

    code = "llm_quota_exhausted"


class InvalidLLMRequestError(LLMError):
    """The request itself is invalid. Do not retry; fall back only for context overflow."""

    code = "llm_invalid_request"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        context_length_exceeded: bool = False,
        details: dict | None = None,
    ):
        super().__init__(message, provider=provider, details=details)
        self.context_length_exceeded = context_length_exceeded


class ContentBlockedError(LLMError):
    """Provider safety filter blocked the output. Falling back is allowed but logged."""

    code = "llm_content_blocked"


class BudgetExceededError(LLMError):
    code = "budget_exceeded"
    http_status = 503


class AllProvidersFailedError(LLMError):
    code = "llm_unavailable"
    http_status = 503


class LLMOutputParseError(LLMError):
    code = "llm_output_invalid"
