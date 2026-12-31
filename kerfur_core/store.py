"""Memory store: SQLite. Same schema the ROS context_server created, so an
existing ~/.kerfur/memory.db opens as is.

Tiers: 1 is always in the prompt (core). 2 is archival, retrieved on demand
(not built yet). Memory rows are still inserted by hand; there is no automatic
write path for them in this version.

The `conversation` table is separate: every turn of the conversation is
written to it as it happens (see history.py). It is created on first open, so
an older memory.db gains it without any migration step.

Fails soft: an unopenable store leaves `ok` False and reads return nothing.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path

from .history import Turn

log = logging.getLogger("kerfur.store")

TIER_CORE = 1
TIER_ARCHIVAL = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory (
  id          INTEGER PRIMARY KEY,
  ts          INTEGER NOT NULL,
  kind        TEXT    NOT NULL,
  subject     TEXT,
  text        TEXT    NOT NULL,
  salience    REAL    NOT NULL,
  tier        INTEGER NOT NULL,
  last_seen   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_tier_sal ON memory(tier, salience DESC);

CREATE TABLE IF NOT EXISTS conversation (
  id          INTEGER PRIMARY KEY,
  ts          REAL    NOT NULL,
  speaker     TEXT    NOT NULL,
  source      TEXT    NOT NULL,
  kind        TEXT    NOT NULL,
  text        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversation_ts ON conversation(ts);
"""


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.db: sqlite3.Connection | None = None
        self.error = ""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.path), check_same_thread=False)
            db.execute("PRAGMA journal_mode=WAL")
            # FULL: this file is the only copy of her memory between backups.
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(SCHEMA)
            db.commit()
            self.db = db
            log.info("memory store open: %s", self.path)
        except (sqlite3.Error, OSError) as e:
            self.error = str(e)
            log.error("memory store unavailable: %s", e)

    @property
    def ok(self) -> bool:
        return self.db is not None

    def core_rows(self) -> list[str] | None:
        """Tier-1 texts, highest salience first. None if the read failed."""
        if self.db is None:
            return None
        try:
            rows = self.db.execute(
                "SELECT text FROM memory WHERE tier = ? "
                "ORDER BY salience DESC, last_seen DESC",
                (TIER_CORE,),
            ).fetchall()
        except sqlite3.Error as e:
            log.error("core read failed: %s", e)
            return None
        return [r[0] for r in rows]

    def add_turn(self, speaker: str, text: str, source: str = "", kind: str = "",
                 ts: float | None = None) -> bool:
        """Append one turn of the conversation. False if it could not be
        written; the caller carries on, she just will not remember it."""
        if self.db is None or not text:
            return False
        try:
            self.db.execute(
                "INSERT INTO conversation (ts, speaker, source, kind, text) "
                "VALUES (?, ?, ?, ?, ?)",
                (time.time() if ts is None else ts, speaker, source, kind, text),
            )
            self.db.commit()
        except sqlite3.Error as e:
            log.error("conversation write failed: %s", e)
            return False
        return True

    def recent_turns(self, limit: int) -> list[Turn] | None:
        """The last `limit` turns, oldest first. None if the read failed."""
        if self.db is None:
            return None
        if limit <= 0:
            return []
        try:
            rows = self.db.execute(
                "SELECT ts, speaker, source, kind, text FROM conversation "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        except sqlite3.Error as e:
            log.error("conversation read failed: %s", e)
            return None
        return [Turn(*r) for r in reversed(rows)]

    def conversation_counts(self) -> dict:
        if self.db is None:
            return {"turns": 0, "last_ts": None}
        try:
            turns, last = self.db.execute(
                "SELECT COUNT(*), MAX(ts) FROM conversation").fetchone()
        except sqlite3.Error:
            return {"turns": 0, "last_ts": None}
        return {"turns": turns, "last_ts": last}

    def counts(self) -> dict:
        if self.db is None:
            return {"total": 0, "core": 0}
        try:
            total = self.db.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
            core = self.db.execute(
                "SELECT COUNT(*) FROM memory WHERE tier = ?", (TIER_CORE,)
            ).fetchone()[0]
        except sqlite3.Error:
            return {"total": 0, "core": 0}
        return {"total": total, "core": core}

    def quick_check(self) -> str:
        """SQLite's own integrity check. "ok" when the file is sound."""
        if self.db is None:
            return "store not open"
        try:
            rows = self.db.execute("PRAGMA quick_check").fetchall()
        except sqlite3.Error as e:
            return f"check failed: {e}"
        return "; ".join(str(r[0]) for r in rows) or "ok"

    def checkpoint(self) -> None:
        """Fold the WAL back into the main file, so memory.db is complete
        on its own. Raises on failure; the caller decides what that means."""
        if self.db is not None:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
