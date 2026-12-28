"""Simple in-memory sliding-window rate limiter with proxy header support."""

import time
from collections import deque

from fastapi import Request


def get_client_ip(request: Request) -> str:
    """Resolve real visitor IP behind Nginx/reverse proxies (X-Real-IP / X-Forwarded-For)."""
    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_hop = forwarded.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Per-client sliding-window rate limiter (requests per 60 seconds)."""

    def __init__(self, limit_per_min: int = 20, prune_interval: int = 256) -> None:
        self._limit = limit_per_min
        self._prune_interval = max(1, prune_interval)
        self._checks = 0
        self._buckets: dict[str, deque[float]] = {}

    def _prune_stale(self, window_start: float) -> None:
        stale_keys = [k for k, b in self._buckets.items() if not b or b[-1] < window_start]
        for k in stale_keys:
            del self._buckets[k]

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if self._limit <= 0:
            return True, 0
        now = time.monotonic()
        window_start = now - 60.0

        self._checks += 1
        if self._checks % self._prune_interval == 0:
            self._prune_stale(window_start)

        bucket = self._buckets.setdefault(key, deque())
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= self._limit:
            retry_after = max(1, int(60.0 - (now - bucket[0])) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0
