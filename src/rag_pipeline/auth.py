"""API-key authentication and a per-tenant rate limiter.

Keys map to tenants: `RAG_API_KEYS="key-a:acme,key-b:globex"`. A request's tenant comes only from
its key, never from anything the client sends in the body, so a caller cannot ask for someone
else's data. With no keys configured the service runs open as a single "default" tenant (handy
for local demos); it logs a warning at startup.
"""

import hmac
import threading
import time

DEFAULT_TENANT = "default"


def parse_api_keys(raw: str) -> dict[str, str]:
    """Parse "key:tenant,key:tenant" into {key: tenant}. Rejects malformed or duplicate keys."""
    keys: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in raw.split(","))):
        key, sep, tenant = item.partition(":")
        key, tenant = key.strip(), tenant.strip()
        if not sep or not key or not tenant:
            raise ValueError("RAG_API_KEYS entries must look like 'key:tenant'")
        if key in keys:
            raise ValueError("RAG_API_KEYS contains a duplicate key")
        keys[key] = tenant
    return keys


class Authenticator:
    def __init__(self, keys: dict[str, str]):
        self._keys = keys

    @property
    def open(self) -> bool:
        """True when no keys are configured (single-tenant, unauthenticated)."""
        return not self._keys

    def tenant_for(self, token: str | None) -> str | None:
        """Return the tenant owning `token`, or None. Compares every key in constant time."""
        if self.open:
            return DEFAULT_TENANT
        if not token:
            return None
        found = None
        for key, tenant in self._keys.items():
            if hmac.compare_digest(key.encode(), token.encode()):
                found = tenant
        return found


class RateLimiter:
    """Fixed-window limiter, per tenant. In-memory, so the limit applies per replica."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute = per_minute
        self._clock = clock
        self._windows: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def retry_after(self, tenant: str) -> int | None:
        """Return None if the request is allowed, else seconds until the window resets."""
        if self.per_minute <= 0:
            return None
        now = self._clock()
        with self._lock:
            start, count = self._windows.get(tenant, (now, 0))
            if now - start >= 60:
                start, count = now, 0
            if count >= self.per_minute:
                return max(1, int(60 - (now - start)) + 1)
            self._windows[tenant] = (start, count + 1)
            return None
