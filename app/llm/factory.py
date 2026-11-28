from __future__ import annotations

import os

from app.core.config import LLMRoutingConfig, ProviderConfig
from app.core.logging import get_logger
from app.llm.base import LLMProvider

log = get_logger(__name__)


def build_provider(cfg: ProviderConfig, api_key: str) -> LLMProvider:
    # Imports are local so a missing optional SDK only affects that provider.
    if cfg.adapter == "gemini":
        from app.llm.providers.gemini import GeminiProvider

        return GeminiProvider(cfg, api_key)
    if cfg.adapter == "openai_compatible":
        from app.llm.providers.openai_compatible import OpenAICompatibleProvider

        return OpenAICompatibleProvider(cfg, api_key)
    raise ValueError(f"Unknown adapter {cfg.adapter}")


def build_providers(routing: LLMRoutingConfig) -> list[LLMProvider]:
    """Instantiate enabled providers that have credentials; skip (with a warning) the rest."""
    providers: list[LLMProvider] = []
    for cfg in routing.providers:
        if not cfg.enabled:
            continue
        key = os.environ.get(cfg.api_key_env, "").strip()
        if not key:
            log.warning("llm_provider_skipped", provider=cfg.name, reason=f"{cfg.api_key_env} not set")
            continue
        if "{" in (cfg.base_url or "") or cfg.model.startswith("SET-"):
            log.warning("llm_provider_skipped", provider=cfg.name, reason="placeholder base_url/model")
            continue
        if cfg.input_price_per_million == 0 and cfg.output_price_per_million == 0:
            log.warning(
                "llm_pricing_missing",
                provider=cfg.name,
                detail="prices are 0; spending limits cannot be enforced for this provider",
            )
        providers.append(build_provider(cfg, key))
    return providers
