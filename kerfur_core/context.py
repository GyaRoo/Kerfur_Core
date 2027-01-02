"""Context assembly: builds the prompt consciousness sends to the LLM.

Ported from kerfur_memory/context_server.py. Single owner of prompt text.

Six slots:
  identity  - who she is (persona/identity.md, cacheable)
  voice     - output contract (persona/voice.md, cacheable)
  core      - tier-1 memory rows (SQLite, cacheable, reloaded on a timer)
  snapshot  - live PAD state (volatile)
  history   - the recent conversation (SQLite, volatile, read on every call)
  recall    - tier-2 memories that match what woke her (SQLite full-text
              search, volatile, searched on every call)

The result is split at the cache boundary: cacheable_prefix changes only
when a file or a core row changes; volatile_suffix changes every call.

Fails soft: a missing file or an unreadable store sets `degraded` instead
of raising. There is no stale-PAD case any more: affect lives in this
process, so the snapshot is always current.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from .affect import AffectEngine
from .history import format_history
from .store import MemoryStore

log = logging.getLogger("kerfur.context")

HASH_LEN = 12
CORE_HEADER = "What Kerfur remembers:"
RECALL_HEADER = "Things you remember that may bear on this:"

# Words too common to search on. Not a linguistic list; just enough that
# "what is my name" searches for "name".
STOPWORDS = frozenset("""
a about after again all also am an and any are as at be because been before being
but by can could did do does doing done for from get got had has have having he her
here hers him his how i if in into is it its just like me more most my no not now of
off on once only or other our out over said say she so some such than that the their
them then there these they this those to too up us very was we were what when where
which who whom why will with would you your yours kerfur
""".split())
MAX_QUERY_TERMS = 12


def fts_query(text: str) -> str:
    """An FTS5 query from free text: the distinctive words, OR-ed together.
    Every term is quoted, so nothing a person types can be read as query
    syntax. Returns "" when no word is worth searching for."""
    terms, seen = [], set()
    for word in re.findall(r"[^\W_]+", text.lower()):
        if len(word) < 3 or word in STOPWORDS or word in seen:
            continue
        seen.add(word)
        terms.append(f'"{word}"')
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return " OR ".join(terms)


@dataclass
class Slot:
    name: str
    body: str
    hash: str
    max_tokens: int
    ok: bool


@dataclass
class Assembled:
    cacheable_prefix: str
    volatile_suffix: str
    slot_hashes: list[str]
    slot_tokens: list[int]
    degraded: bool


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:HASH_LEN]


def count_tokens(text: str) -> int:
    """Whitespace words. A budget estimate, not a real tokenizer."""
    return len(text.split())


def split_frontmatter(raw: str) -> tuple[dict, str]:
    stripped = raw.lstrip()
    if not stripped.startswith("---"):
        return {}, raw
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as e:
        log.warning("frontmatter unreadable, ignoring it: %s", e)
        meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, parts[2].strip()


def _cap(text: str, max_tokens: int, slot_name: str) -> tuple[str, bool]:
    words = text.split()
    if len(words) <= max_tokens:
        return text, False
    log.warning("slot '%s' truncated: %d > %d tokens", slot_name, len(words), max_tokens)
    return " ".join(words[:max_tokens]), True


class ContextAssembler:
    def __init__(self, persona_dir: Path, store: MemoryStore, affect: AffectEngine,
                 core_max_tokens: int = 500, log_full_prompt: bool = False,
                 history_max_turns: int = 20, history_max_tokens: int = 600,
                 history_gap_sec: float = 1800.0,
                 recall_max_items: int = 5, recall_max_tokens: int = 150):
        self.persona_dir = Path(persona_dir)
        self.store = store
        self.affect = affect
        self.core_max_tokens = core_max_tokens
        self.log_full_prompt = log_full_prompt
        self.history_max_turns = history_max_turns
        self.history_max_tokens = history_max_tokens
        self.history_gap_sec = history_gap_sec
        self.last_history_turns = 0   # for /status: how many went into the last prompt
        self.recall_max_items = recall_max_items
        self.recall_max_tokens = recall_max_tokens
        self.last_recall: list[int] = []   # for /status: memory ids in the last prompt

        self.identity = self._load_slot("identity", default_max=250)
        self.voice = self._load_slot("voice", default_max=150)
        self.core = self._load_core()
        log.info(
            "slots loaded: identity=%s (ok=%s) voice=%s (ok=%s) core=%s (ok=%s, %d tok)",
            self.identity.hash, self.identity.ok, self.voice.hash, self.voice.ok,
            self.core.hash, self.core.ok, count_tokens(self.core.body),
        )

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _load_slot(self, name: str, default_max: int) -> Slot:
        path = self.persona_dir / f"{name}.md"
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as e:
            log.error("slot '%s' unavailable: %s", name, e)
            return Slot(name, "", "missing", default_max, False)
        meta, body = split_frontmatter(raw)
        try:
            max_tokens = int(meta.get("max_tokens", default_max))
        except (TypeError, ValueError):
            max_tokens = default_max
        return Slot(name, body, short_hash(body), max_tokens, True)

    def _load_core(self) -> Slot:
        """Tier-1 rows, highest salience first, cut at core_max_tokens by
        whole rows. A row that does not fit is dropped, never cut mid-sentence."""
        if not self.store.ok:
            return Slot("core", "", "nostore", self.core_max_tokens, False)
        rows = self.store.core_rows()
        if rows is None:
            return Slot("core", "", "readfail", self.core_max_tokens, False)

        lines, used, dropped = [CORE_HEADER], count_tokens(CORE_HEADER), 0
        for text in rows:
            t = count_tokens(text)
            if used + t > self.core_max_tokens:
                dropped += 1
                continue
            lines.append(f"- {text}")
            used += t
        if dropped:
            log.warning("core truncated: %d row(s) over %d tokens",
                        dropped, self.core_max_tokens)
        # No rows is valid, not degraded: she just remembers nothing yet.
        body = "\n".join(lines) if len(lines) > 1 else ""
        return Slot("core", body, short_hash(body), self.core_max_tokens, dropped == 0)

    def reload_core(self) -> bool:
        """Re-read tier-1 rows. Returns True if the slot changed."""
        new = self._load_core()
        changed = new.hash != self.core.hash
        if changed:
            log.info("core changed: %s -> %s (%d tok)",
                     self.core.hash, new.hash, count_tokens(new.body))
        self.core = new
        return changed

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------

    def _snapshot(self) -> str:
        s = self.affect.snapshot()
        return (
            "Current state:\n"
            f"pleasure={s['pleasure']:+.2f} arousal={s['arousal']:+.2f} "
            f"dominance={s['dominance']:+.2f} mode={s['mode']}"
        )

    def _history(self) -> tuple[str, bool]:
        """The recent-conversation block and whether it could be read.
        Empty with ok=True is normal: nobody has spoken to her yet, or
        history is switched off (history_max_turns = 0)."""
        if self.history_max_turns <= 0:
            return "", True
        turns = self.store.recent_turns(self.history_max_turns)
        if turns is None:
            return "", False
        body, kept = format_history(turns, time.time(), self.history_max_tokens,
                                    self.history_gap_sec)
        self.last_history_turns = kept
        return body, True

    def _recall(self, query_text: str) -> tuple[str, bool]:
        """Tier-2 memories that match `query_text`, as a prompt block, and
        whether the search could run. Empty with ok=True is normal: nothing
        matched, or recall is switched off (recall_max_items = 0).

        Ranking: full-text relevance (bm25), weighted so that between two
        equally good matches the one she was told matters more comes first.
        Whole rows only, within recall_max_tokens.
        """
        self.last_recall = []
        if self.recall_max_items <= 0 or not query_text:
            return "", True
        match = fts_query(query_text)
        if not match:
            return "", True
        # Fetch a few extra so the salience weighting has something to reorder.
        rows = self.store.search(match, self.recall_max_items * 3)
        if rows is None:
            return "", False
        rows.sort(key=lambda r: r["rank"] * (0.5 + r["salience"]))   # rank is negative
        lines, used = [], count_tokens(RECALL_HEADER)
        for r in rows:
            t = count_tokens(r["text"])
            if used + t > self.recall_max_tokens:
                continue
            lines.append(f"- {r['text']}")
            self.last_recall.append(r["id"])
            used += t
            if len(lines) >= self.recall_max_items:
                break
        if not lines:
            return "", True
        self.store.touch(self.last_recall)
        return RECALL_HEADER + "\n" + "\n".join(lines), True

    def assemble(self, trigger_text: str, agent_result: str = "",
                 pass_type: str = "render", recall_query: str = "") -> Assembled:
        identity_body, t1 = _cap(self.identity.body, self.identity.max_tokens, "identity")
        voice_body, t2 = _cap(self.voice.body, self.voice.max_tokens, "voice")
        truncated = t1 or t2 or not self.core.ok

        prefix_parts = [identity_body, voice_body]
        if self.core.body:
            prefix_parts.append(self.core.body)
        prefix = "\n\n".join(prefix_parts)

        snapshot = self._snapshot()
        history, history_ok = self._history()
        recall, recall_ok = self._recall(recall_query)
        suffix_parts = [snapshot]
        if recall:
            suffix_parts.append(recall)
        if history:
            suffix_parts.append(history)
        if agent_result:
            suffix_parts.append("Facts:\n" + agent_result)
        suffix_parts.append(trigger_text)
        suffix = "\n\n".join(suffix_parts)

        out = Assembled(
            cacheable_prefix=prefix,
            volatile_suffix=suffix,
            slot_hashes=[self.identity.hash, self.voice.hash, self.core.hash,
                         short_hash(snapshot), short_hash(history), short_hash(recall)],
            slot_tokens=[count_tokens(identity_body), count_tokens(voice_body),
                         count_tokens(self.core.body), count_tokens(snapshot),
                         count_tokens(history), count_tokens(recall)],
            # A history that could not be read means she answers as if the
            # conversation never happened; that is worth flagging.
            degraded=(not self.identity.ok or not self.voice.ok or truncated
                      or not history_ok or not recall_ok),
        )
        log.info("assembled [%s] hashes=%s tokens=%s degraded=%s", pass_type,
                 "/".join(out.slot_hashes), out.slot_tokens, out.degraded)
        if self.log_full_prompt:
            log.info("--- PREFIX ---\n%s\n--- SUFFIX ---\n%s\n--- END ---", prefix, suffix)
        return out

    def status(self) -> dict:
        return {
            s.name: {"hash": s.hash, "ok": s.ok, "tokens": count_tokens(s.body)}
            for s in (self.identity, self.voice, self.core)
        }
