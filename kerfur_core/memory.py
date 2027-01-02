"""Memory writer: turns conversation into long-term memories, in batches.

Conversation history (history.py) is her short-term memory: the last few
turns, verbatim, in every prompt. This is the step that keeps what matters
after those turns have scrolled out of view.

How it works
  - A cursor in memory.db marks the last conversation row already read.
  - The heartbeat asks due() every few seconds. A batch is due when the
    conversation has gone quiet AND there is enough new material, or when
    something has been waiting too long (see due()).
  - run() sends the unread turns to a model with an extraction prompt and
    gets back a list of short, self-contained memories.
  - They are written to tier 2 with origin 'auto', and the cursor moves,
    in one transaction. Recall (context.py) is what reads them back.

Rules this file keeps
  - ADD only. It never edits or deletes an existing memory. A model that
    rewrites memories is where these systems go wrong.
  - Tier 2 only. Nothing automatic enters core memory (tier 1).
  - If the model call fails, nothing is written and the cursor stays, so
    the same turns are tried again later. Nothing is lost by a restart.
  - Never during shutdown: the sequence makes no model calls.
"""

from __future__ import annotations

import asyncio
import logging
import time

from .context import fts_query
from .history import line
from .store import MemoryStore

log = logging.getLogger("kerfur.memory")

KINDS = ("fact", "preference", "event", "request")
MAX_TEXT_CHARS = 300

SYSTEM_PROMPT = """You keep the long-term memory of Kerfur, a cat-like robot companion.

You will be shown a stretch of conversation. Lines starting "Kerfur:" are what
she said. Other lines start with a tag such as [address via head]: the word
after "via" is only the device the line came from, not a person's name.

Pick out what is worth remembering weeks from now:
- facts about the people she talks to: names, relationships, work, belongings
- their preferences, habits and plans
- things that happened, or were decided
- anything she was asked to remember ("please remember", "don't forget",
  "keep in mind"): always keep these

Leave out small talk, greetings, her passing moods, and anything already
listed under "Already remembered".

Write each memory as one short sentence that makes sense on its own, in the
third person, naming who it is about when the conversation says who. Do not
invent details. If nothing is worth keeping, return an empty list.

Respond ONLY with a JSON object, no other text:
{"memories": [{"text": "...", "kind": "fact|preference|event|request", "salience": 0.5}]}
salience runs from 0.0 (trivial) to 1.0 (she must never forget this)."""


def build_prompt(context_turns, batch_turns, known: list[str]) -> str:
    parts = []
    if known:
        parts.append("Already remembered:\n" + "\n".join(f"- {k}" for k in known))
    if context_turns:
        parts.append("Earlier, for context only (already processed):\n"
                     + "\n".join(line(t) for _, t in context_turns))
    parts.append("Conversation to process:\n" + "\n".join(line(t) for _, t in batch_turns))
    return "\n\n".join(parts)


def clean(reply, limit: int) -> list[dict] | None:
    """The model's reply as a list of valid memories. Malformed items are
    dropped. None if the reply has no "memories" list at all: that is a
    failed call, not "nothing worth keeping", and the batch is retried."""
    items = reply.get("memories") if isinstance(reply, dict) else None
    if not isinstance(items, list):
        return None
    out, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text") or "").split())
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        kind = str(item.get("kind") or "fact").strip().lower()
        try:
            salience = float(item.get("salience", 0.5))
        except (TypeError, ValueError):
            salience = 0.5
        if salience != salience:   # NaN
            salience = 0.5
        out.append({
            "text": text[:MAX_TEXT_CHARS],
            "kind": kind if kind in KINDS else "fact",
            "salience": max(0.0, min(1.0, salience)),
        })
        if len(out) >= limit:
            break
    return out


class MemoryWriter:
    def __init__(self, store: MemoryStore, gateway, *,
                 min_turns: int = 6, quiet_sec: float = 300.0,
                 max_wait_sec: float = 3600.0, max_batch_turns: int = 40,
                 context_turns: int = 4, max_per_batch: int = 8,
                 retry_sec: float = 300.0, known_max: int = 30):
        self.store = store
        self.gateway = gateway          # None switches the writer off
        self.min_turns = min_turns
        self.quiet_sec = quiet_sec
        self.max_wait_sec = max_wait_sec
        self.max_batch_turns = max_batch_turns
        self.context_turns = context_turns
        self.max_per_batch = max_per_batch
        self.retry_sec = retry_sec
        self.known_max = known_max

        self.running = False
        self.not_before = 0.0           # time.time() before which no retry
        # Bookkeeping for /status.
        self.runs = 0
        self.failures = 0
        self.last_run_ts: float | None = None
        self.last_result = ""

    @property
    def enabled(self) -> bool:
        return self.gateway is not None and self.min_turns > 0

    def due(self, now: float | None = None) -> str:
        """Why a batch should run now, or "" if it should not.

          "enough"   at least min_turns unread and nobody has spoken for
                     quiet_sec: the normal case.
          "waiting"  fewer than min_turns, but the oldest unread turn is
                     older than max_wait_sec. Keeps a lone "please remember
                     X" from sitting unread for days. max_wait_sec = 0
                     turns this rule off.
        """
        if not self.enabled or self.running or not self.store.ok:
            return ""
        now = time.time() if now is None else now
        if now < self.not_before:
            return ""
        unread = self.store.unread()
        if unread["turns"] == 0:
            return ""
        if now - unread["newest_ts"] < self.quiet_sec:
            return ""   # still talking; wait for a pause
        if unread["turns"] >= self.min_turns:
            return "enough"
        if self.max_wait_sec > 0 and now - unread["oldest_ts"] >= self.max_wait_sec:
            return "waiting"
        return ""

    async def run(self, reason: str = "manual") -> dict:
        """Process one batch. Returns a small report; never raises, except
        CancelledError when shutdown cancels it (nothing is written then)."""
        if not self.enabled:
            return {"ok": False, "detail": "memory writer is switched off"}
        if self.running:
            return {"ok": False, "detail": "a batch is already running"}
        self.running = True
        try:
            report = await self._run(reason)
        finally:
            self.running = False
        self.runs += 1
        self.last_run_ts = time.time()
        self.last_result = report["detail"]
        if not report["ok"]:
            self.failures += 1
            self.not_before = time.time() + self.retry_sec
        log.log(logging.INFO if report["ok"] else logging.WARNING,
                "memory batch (%s): %s", reason, report["detail"])
        return report

    async def _run(self, reason: str) -> dict:
        cursor = self.store.cursor()
        batch = self.store.turns_after(cursor, self.max_batch_turns)
        if batch is None:
            return {"ok": False, "detail": "conversation could not be read"}
        if not batch:
            return {"ok": True, "detail": "nothing new to read", "added": 0, "turns": 0}
        first, last = batch[0][0], batch[-1][0]
        context = self.store.turns_before(cursor, self.context_turns) or []

        # What she already knows, so the model does not hand it back again:
        # core memory, plus whatever tier-2 rows this conversation touches.
        known = list(self.store.core_rows() or [])
        hits = self.store.search(fts_query(" ".join(t.text for _, t in batch)),
                                 self.known_max) or []
        known += [h["text"] for h in hits]
        known = known[: self.known_max]

        user_text = build_prompt(context, batch, known)
        try:
            reply = await asyncio.to_thread(self.gateway.call, SYSTEM_PROMPT, user_text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return {"ok": False, "detail": f"model call failed ({type(e).__name__}: {e}); "
                                           f"{len(batch)} turn(s) kept for a retry"}

        memories = clean(reply, self.max_per_batch)
        if memories is None:
            return {"ok": False, "detail": 'model reply had no "memories" list; '
                                           f"{len(batch)} turn(s) kept for a retry"}
        added = self.store.commit_memories(memories, first, last)
        if added is None:
            return {"ok": False, "detail": "could not write to the store; cursor not moved"}
        return {"ok": True, "added": added, "turns": len(batch),
                "detail": f"read {len(batch)} turn(s) (rows {first}-{last}), "
                          f"kept {added} memor{'y' if added == 1 else 'ies'}"}

    def status(self) -> dict:
        unread = self.store.unread()
        return {
            "enabled": self.enabled,
            "running": self.running,
            "cursor": self.store.cursor(),
            "unread_turns": unread["turns"],
            "due": self.due(),
            "runs": self.runs,
            "failures": self.failures,
            "last_run_ts": self.last_run_ts,
            "last_result": self.last_result,
        }
