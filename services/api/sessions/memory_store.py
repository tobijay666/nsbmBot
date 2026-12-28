"""In-memory TTL, turn-bounded, and token-budgeted session store (ADR-007)."""

import time
from collections import deque
from dataclasses import dataclass, field

from services.api.sessions.store import Turn


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class _SessionBucket:
    turns: deque[Turn] = field(default_factory=deque)
    last_access: float = field(default_factory=time.monotonic)


class InMemorySessionStore:
    """Thread-safe-enough single-process TTL session store for v1."""

    def __init__(
        self,
        ttl_seconds: int = 1800,
        max_turns: int = 6,
        token_budget: int = 1200,
        prune_interval: int = 128,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_turns = max_turns
        self._token_budget = token_budget
        self._prune_interval = max(1, prune_interval)
        self._ops = 0
        self._sessions: dict[str, _SessionBucket] = {}

    def _evict_if_expired(self, session_id: str, now: float) -> None:
        bucket = self._sessions.get(session_id)
        if bucket and (now - bucket.last_access) > self._ttl:
            del self._sessions[session_id]

    def _prune_expired(self, now: float) -> None:
        expired = [sid for sid, b in self._sessions.items() if (now - b.last_access) > self._ttl]
        for sid in expired:
            del self._sessions[sid]

    def get(self, session_id: str) -> list[Turn]:
        now = time.monotonic()
        self._evict_if_expired(session_id, now)
        bucket = self._sessions.get(session_id)
        if not bucket:
            return []
        bucket.last_access = now
        return list(bucket.turns)

    def append(self, session_id: str, turn: Turn) -> None:
        now = time.monotonic()
        self._ops += 1
        if self._ops % self._prune_interval == 0:
            self._prune_expired(now)

        self._evict_if_expired(session_id, now)
        bucket = self._sessions.setdefault(session_id, _SessionBucket())
        bucket.last_access = now
        bucket.turns.append(turn)

        while len(bucket.turns) > self._max_turns:
            bucket.turns.popleft()

        while len(bucket.turns) > 1 and sum(_approx_tokens(t.content) for t in bucket.turns) > self._token_budget:
            bucket.turns.popleft()

        # Never leave an orphan assistant reply as the first history turn after trimming
        while len(bucket.turns) > 1 and bucket.turns[0].role != "user":
            bucket.turns.popleft()

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
