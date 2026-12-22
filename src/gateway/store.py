"""API keys and usage records in SQLite, and an in-memory answer cache."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, digest TEXT UNIQUE NOT NULL,
    active INTEGER NOT NULL DEFAULT 1, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY, created REAL NOT NULL, client TEXT NOT NULL, usage TEXT,
    tier TEXT NOT NULL, status TEXT NOT NULL, cached INTEGER NOT NULL, fallbacks INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
    cost REAL NOT NULL, latency_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS requests_created ON requests (created);
"""

GROUPS = ("client", "usage", "tier")


class Store:
    """Thread-safe SQLite storage. Prompts and answers are never written to disk."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    @staticmethod
    def _digest(key: str) -> str:
        """Hash a key. Keys are long random strings, so a plain hash is enough."""
        return hashlib.sha256(key.encode()).hexdigest()

    def create_key(self, name: str) -> str:
        """Create a key and return it. It cannot be read again afterwards."""
        key = "agl-" + secrets.token_urlsafe(32)
        with self._lock, self._db:
            self._db.execute("INSERT INTO api_keys (name, digest, created) VALUES (?, ?, ?)",
                             (name, self._digest(key), time.time()))
        return key

    def revoke_key(self, name: str) -> bool:
        """Disable a key by name."""
        with self._lock, self._db:
            return self._db.execute("UPDATE api_keys SET active = 0 WHERE name = ?", (name,)).rowcount > 0

    def client_for(self, key: str) -> str | None:
        """Return the client name behind an active key."""
        with self._lock:
            row = self._db.execute("SELECT name FROM api_keys WHERE digest = ? AND active = 1",
                                   (self._digest(key),)).fetchone()
        return row["name"] if row else None

    def record(self, **values: Any) -> None:
        """Insert one usage record; column names come from this code base only."""
        values = {"created": time.time(), **values}
        columns, marks = ", ".join(values), ", ".join("?" * len(values))
        with self._lock, self._db:
            self._db.execute(f"INSERT INTO requests ({columns}) VALUES ({marks})", tuple(values.values()))

    def summary(self, group: str, client: str | None = None) -> list[dict[str, Any]]:
        """Aggregate usage by client, usage or tier, optionally for one client."""
        if group not in GROUPS:
            raise ValueError(f"group must be one of {GROUPS}")
        where, args = ("WHERE client = ?", (client,)) if client else ("", ())
        query = f"""SELECT {group} AS name, COUNT(*) AS requests, SUM(status != 'ok') AS errors,
            SUM(cached) AS cache_hits, SUM(prompt_tokens) AS prompt_tokens,
            SUM(completion_tokens) AS completion_tokens, SUM(cost) AS cost, AVG(latency_ms) AS mean_latency_ms
            FROM requests {where} GROUP BY {group} ORDER BY requests DESC"""
        with self._lock:
            return [dict(row) for row in self._db.execute(query, args)]


class AnswerCache:
    """Least-recently-used cache whose entries expire."""

    def __init__(self, size: int, ttl: float) -> None:
        self.size, self.ttl = size, ttl
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        """Return a fresh entry or ``None``."""
        with self._lock:
            entry = self._items.get(key)
            if entry is None or time.monotonic() - entry[0] > self.ttl:
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return entry[1]

    def put(self, key: str, value: Any) -> None:
        """Store an entry and evict the oldest ones."""
        if self.size <= 0:
            return
        with self._lock:
            self._items[key] = (time.monotonic(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)
