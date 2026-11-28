"""FastAPI dependencies: container access, authentication, authorisation, rate limiting."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import Depends, Request

from app.core.config import Settings
from app.core.security import ANONYMOUS_DEV, Principal, require_role
from app.domain.enums import Role
from app.services.container import Container


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_settings_dep(container: Container = Depends(get_container)) -> Settings:
    return container.settings


async def get_principal(request: Request, container: Container = Depends(get_container)) -> Principal:
    settings = container.settings
    if not settings.security.auth_enabled:
        principal = ANONYMOUS_DEV
    else:
        key = request.headers.get(settings.security.api_key_header)
        principal = await container.authenticator.authenticate(key)
    request.state.principal = principal
    # Rate-limit per key; fall back to client IP for the dev principal.
    bucket = f"key:{principal.key_id}" if principal.key_id else f"ip:{request.client.host if request.client else '-'}"
    container.rate_limiter.check(bucket)
    return principal


def require(role: Role) -> Callable[..., Awaitable[Principal]]:
    async def _dep(principal: Principal = Depends(get_principal)) -> Principal:
        require_role(principal, role)
        return principal

    return _dep
