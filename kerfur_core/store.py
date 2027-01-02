"""Memory store: SQLite. Same schema the ROS context_server created, so an
existing ~/.kerfur/memory.db opens as is.

Tiers: 1 is always in the prompt (core). 2 is archival: it is searched on
every wake and only what matches comes into the prompt (recall).

Tier-1 rows are inserted by hand. Tier-2 rows are written by the memory
writer (memory.py) from the conversation, with origin 'auto'; they can also
be inserted by hand. Nothing automatic ever edits or deletes a memory row.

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

-- Small key/value state that must live and die with the data it describes.
--   memory_cursor: id of the last conversation row the memory writer has read
CREATE TABLE IF NOT EXISTS meta (
  key         TEXT PRIMARY KEY,
  value       TEXT NOT NULL
);
"""

# Columns added after the first schema. An older memory.db gains them on open.
#   origin:    'hand' (typed in by a person) or 'auto' (written by the memory writer)
#   src_first, src_last: the conversation rows an auto memory was drawn from
MEMORY_COLUMNS = {
    "origin": "TEXT NOT NULL DEFAULT 'hand'",
    "src_first": "INTEGER",
    "src_last": "INTEGER",
}

# Full-text index over memory.text, kept in step by triggers, so rows typed
# in with the sqlite3 shell are searchable too.
FTS_SCHEMA = """
CREATE VIRTUAL TABLE memory_fts USING fts5(text, content='memory', content_rowid='id');
CREATE TRIGGER memory_fts_ai AFTER INSERT ON memory BEGIN
  INSERT INTO memory_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER memory_fts_ad AFTER DELETE ON memory BEGIN
  INSERT INTO memory_fts(memory_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER memory_fts_au AFTER UPDATE OF text ON memory BEGIN
  INSERT INTO memory_fts(memory_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO memory_fts(rowid, text) VALUES (new.id, new.text);
END;
INSERT INTO memory_fts(memory_fts) VALUES ('rebuild');
"""

CURSOR_KEY = "memory_cursor"


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.db: sqlite3.Connection | None = None
        self.error = ""
        self.fts = False   # full-text index available; recall needs it
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.path), check_same_thread=False)
            db.execute("PRAGMA journal_mode=WAL")
            # FULL: this file is the only copy of her memory between backups.
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(SCHEMA)
            have = {r[1] for r in db.execute("PRAGMA table_info(memory)")}
            for column, decl in MEMORY_COLUMNS.items():
                if column not in have:
                    db.execute(f"ALTER TABLE memory ADD COLUMN {column} {decl}")
            db.commit()
            self.db = db
            self.fts = self._ensure_fts(db)
            log.info("memory store open: %s (full-text search: %s)",
                     self.path, "yes" if self.fts else "NO")
        except (sqlite3.Error, OSError) as e:
            self.error = str(e)
            log.error("memory store unavailable: %s", e)

    @staticmethod
    def _ensure_fts(db: sqlite3.Connection) -> bool:
        """Create the full-text index on first open and fill it from the
        rows already there. False if this SQLite was built without FTS5;
        everything else still works, she just cannot recall tier-2 rows."""
        try:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'memory_fts'").fetchone()
            if not exists:
                db.executescript(FTS_SCHEMA)
                db.commit()
            return True
        except sqlite3.Error as e:
            log.error("full-text index unavailable: %s", e)
            return False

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

    # ------------------------------------------------------------------
    # Memory writer: cursor, batch, commit
    # ------------------------------------------------------------------

    def cursor(self) -> int:
        """Id of the last conversation row the memory writer has read."""
        if self.db is None:
            return 0
        try:
            row = self.db.execute(
                "SELECT value FROM meta WHERE key = ?", (CURSOR_KEY,)).fetchone()
            return int(row[0]) if row else 0
        except (sqlite3.Error, ValueError):
            return 0

    def unread(self) -> dict:
        """What is waiting for the memory writer: how many turns, and when
        the oldest and newest of them were said."""
        empty = {"turns": 0, "oldest_ts": None, "newest_ts": None}
        if self.db is None:
            return empty
        try:
            n, oldest, newest = self.db.execute(
                "SELECT COUNT(*), MIN(ts), MAX(ts) FROM conversation WHERE id > ?",
                (self.cursor(),)).fetchone()
        except sqlite3.Error:
            return empty
        return {"turns": n, "oldest_ts": oldest, "newest_ts": newest}

    def turns_after(self, after_id: int, limit: int) -> list[tuple[int, Turn]] | None:
        """Up to `limit` turns with id > after_id, oldest first, with ids."""
        return self._turn_rows("WHERE id > ? ORDER BY id ASC LIMIT ?", (after_id, limit))

    def turns_before(self, before_id: int, limit: int) -> list[tuple[int, Turn]] | None:
        """The `limit` turns up to and including before_id, oldest first."""
        rows = self._turn_rows("WHERE id <= ? ORDER BY id DESC LIMIT ?", (before_id, limit))
        return None if rows is None else list(reversed(rows))

    def _turn_rows(self, where: str, args: tuple) -> list[tuple[int, Turn]] | None:
        if self.db is None:
            return None
        try:
            rows = self.db.execute(
                "SELECT id, ts, speaker, source, kind, text FROM conversation " + where,
                args).fetchall()
        except sqlite3.Error as e:
            log.error("conversation read failed: %s", e)
            return None
        return [(r[0], Turn(*r[1:])) for r in rows]

    def commit_memories(self, memories: list[dict], src_first: int, src_last: int) -> int | None:
        """Write a batch of auto memories and move the cursor to src_last, in
        one transaction: either both happen or neither. Exact repeats of a
        text already stored are skipped. Returns how many rows were added,
        or None if nothing was written (the cursor has not moved)."""
        if self.db is None:
            return None
        now = int(time.time())
        added = 0
        try:
            with self.db:   # one transaction
                for m in memories:
                    dup = self.db.execute(
                        "SELECT 1 FROM memory WHERE text = ? COLLATE NOCASE",
                        (m["text"],)).fetchone()
                    if dup:
                        continue
                    self.db.execute(
                        "INSERT INTO memory (ts, kind, subject, text, salience, tier, "
                        "last_seen, origin, src_first, src_last) "
                        "VALUES (?, ?, NULL, ?, ?, ?, ?, 'auto', ?, ?)",
                        (now, m["kind"], m["text"], m["salience"], TIER_ARCHIVAL, now,
                         src_first, src_last))
                    added += 1
                self.db.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (CURSOR_KEY, str(src_last)))
        except sqlite3.Error as e:
            log.error("memory commit failed, cursor not moved: %s", e)
            return None
        return added

    # ------------------------------------------------------------------
    # Recall: full-text search over tier 2
    # ------------------------------------------------------------------

    def search(self, match: str, limit: int) -> list[dict] | None:
        """Tier-2 rows matching an FTS5 query, best first. None if the
        search could not run. Each row: id, text, salience, ts, rank
        (bm25: more negative is a better match)."""
        if self.db is None or not self.fts:
            return None
        if not match or limit <= 0:
            return []
        try:
            rows = self.db.execute(
                "SELECT m.id, m.text, m.salience, m.ts, bm25(memory_fts) AS rank "
                "FROM memory_fts JOIN memory m ON m.id = memory_fts.rowid "
                "WHERE memory_fts MATCH ? AND m.tier = ? ORDER BY rank LIMIT ?",
                (match, TIER_ARCHIVAL, limit)).fetchall()
        except sqlite3.Error as e:
            log.error("memory search failed: %s", e)
            return None
        return [{"id": r[0], "text": r[1], "salience": r[2], "ts": r[3], "rank": r[4]}
                for r in rows]

    def touch(self, ids: list[int]) -> None:
        """Mark rows as just recalled (last_seen = now)."""
        if self.db is None or not ids:
            return
        try:
            marks = ",".join("?" * len(ids))
            self.db.execute(f"UPDATE memory SET last_seen = ? WHERE id IN ({marks})",
                            (int(time.time()), *ids))
            self.db.commit()
        except sqlite3.Error as e:
            log.error("recall touch failed: %s", e)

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
        empty = {"total": 0, "core": 0, "auto": 0}
        if self.db is None:
            return empty
        try:
            total = self.db.execute("SELECT COUNT(*) FROM memory").fetchone()[0]
            core = self.db.execute(
                "SELECT COUNT(*) FROM memory WHERE tier = ?", (TIER_CORE,)
            ).fetchone()[0]
            auto = self.db.execute(
                "SELECT COUNT(*) FROM memory WHERE origin = 'auto'").fetchone()[0]
        except sqlite3.Error:
            return empty
        return {"total": total, "core": core, "auto": auto}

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
