"""Small shared limits for outbound work performed by worker pools."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from urllib.parse import urlsplit
from collections.abc import Iterator


class HostRequestLimiter:
    """Limit concurrent requests to each host without sharing SQLite state."""

    def __init__(self, per_host: int = 2):
        self.per_host = max(1, int(per_host))
        self._lock = threading.Lock()
        self._semaphores: dict[str, threading.BoundedSemaphore] = {}

    @contextmanager
    def request(self, url: str) -> Iterator[None]:
        host = (urlsplit(url).hostname or "").lower()
        with self._lock:
            semaphore = self._semaphores.setdefault(host, threading.BoundedSemaphore(self.per_host))
        semaphore.acquire()
        try:
            yield
        finally:
            semaphore.release()
