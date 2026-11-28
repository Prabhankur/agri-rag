"""API-key authentication, role-based authorisation and rate limiting.

* Keys are random 256-bit tokens shown once at creation; only an HMAC-SHA256 (keyed with a
  server-side pepper) is stored, so a database leak does not reveal usable keys.
* Roles: ``reader`` (query), ``ingestor`` (trigger ingestion), ``admin`` (everything + metrics).
* Rate limiting: in-process token bucket per principal. For multiple replicas put a shared
  limiter (Redis / API gateway) in front — see SECURITY.md.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.exceptions import AuthenticationError, AuthorizationError, RateLimitExceededError
from app.database.repositories import ApiKeyRepository
from app.database.session import Database
from app.domain.enums import Role

KEY_PREFIX = "agr_"


@dataclass(frozen=True, slots=True)
class Principal:
    key_id: int | None
    name: str
    roles: frozenset[str]

    def has(self, role: Role) -> bool:
        return Role.ADMIN.value in self.roles or role.value in self.roles


ANONYMOUS_DEV = Principal(key_id=None, name="anonymous-dev", roles=frozenset({r.value for r in Role}))


def hash_api_key(key: str, pepper: str) -> str:
    return hmac.new(pepper.encode(), key.encode(), hashlib.sha256).hexdigest()


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


class ApiKeyAuthenticator:
    def __init__(self, db: Database, pepper: str, cache_ttl: float = 60.0) -> None:
        self.db = db
        self.pepper = pepper
        self.cache_ttl = cache_ttl
        self._cache: dict[str, tuple[float, Principal]] = {}

    async def create_key(self, name: str, roles: list[Role], expires_at: datetime | None = None) -> tuple[str, int]:
        key = generate_api_key()
        async with self.db.session() as s:
            row = await ApiKeyRepository(s).create(
                name=name, key_prefix=key[:10], key_hash=hash_api_key(key, self.pepper),
                roles=[r.value for r in roles], expires_at=expires_at,
            )
            return key, row.id

    async def authenticate(self, key: str | None) -> Principal:
        if not key or not key.startswith(KEY_PREFIX) or len(key) > 200:
            raise AuthenticationError("Missing or malformed API key")
        digest = hash_api_key(key, self.pepper)
        now = time.monotonic()
        cached = self._cache.get(digest)
        if cached and now - cached[0] < self.cache_ttl:
            return cached[1]
        async with self.db.session() as s:
            repo = ApiKeyRepository(s)
            row = await repo.get_by_hash(digest)
            if row is None or (row.expires_at and row.expires_at < datetime.now(UTC)):
                raise AuthenticationError("Invalid or expired API key")
            await repo.touch(row.id)
            principal = Principal(key_id=row.id, name=row.name, roles=frozenset(row.roles))
        self._cache[digest] = (now, principal)
        return principal


def require_role(principal: Principal, role: Role) -> None:
    if not principal.has(role):
        raise AuthorizationError(f"Role '{role.value}' required")


class TokenBucketRateLimiter:
    def __init__(self, per_minute: int, burst: int, clock=time.monotonic) -> None:  # type: ignore[no-untyped-def]
        self.rate = per_minute / 60.0
        self.capacity = max(burst, 1)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}

    def check(self, key: str) -> None:
        now = self._clock()
        tokens, last = self._buckets.get(key, (float(self.capacity), now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1.0:
            retry = (1.0 - tokens) / self.rate if self.rate else 60.0
            self._buckets[key] = (tokens, now)
            raise RateLimitExceededError("Rate limit exceeded", retry_after=round(retry, 1))
        self._buckets[key] = (tokens - 1.0, now)
        if len(self._buckets) > 50_000:  # bound memory under key-spraying
            cutoff = now - 600
            self._buckets = {k: v for k, v in self._buckets.items() if v[1] > cutoff}
