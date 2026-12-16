import sqlite3
import time

import pytest

from kerfur_core.config import Config
from kerfur_core.store import SCHEMA

IDENTITY = """---
version: 1
slot: identity
max_tokens: 250
---

## What she is
Kerfur is a test fixture cat.
"""

VOICE = """---
slot: voice
max_tokens: 150
---
Short lines. No speeches.
"""


class FakeGateway:
    """Stands in for LiteLLM. Records prompts, returns a canned reply."""

    def __init__(self, reply=None, error=None):
        self.reply = reply or {
            "thinking": "they said hi",
            "utterance": "mrrp.",
            "pleasure": 0.2,
            "arousal": 0.1,
            "dominance": 0.0,
        }
        self.error = error
        self.seen = []

    def call(self, system_text, user_text):
        self.seen.append((system_text, user_text))
        if self.error:
            raise self.error
        return dict(self.reply)

    def status(self):
        return {"fake": True, "calls": len(self.seen)}


@pytest.fixture
def home(tmp_path):
    persona = tmp_path / "persona"
    persona.mkdir()
    (persona / "identity.md").write_text(IDENTITY, encoding="utf-8")
    (persona / "voice.md").write_text(VOICE, encoding="utf-8")
    return tmp_path


@pytest.fixture
def cfg(home):
    return Config(
        home=home,
        persona_dir=home / "persona",
        memory_db_path=home / "memory.db",
        secrets_file=home / "secrets.env",
        tick_rate_hz=50.0,
        core_reload_sec=0.05,
    )


def insert_memory(db_path, text, salience=0.5, tier=1):
    db = sqlite3.connect(str(db_path))
    db.executescript(SCHEMA)
    now = int(time.time())
    db.execute(
        "INSERT INTO memory (ts, kind, subject, text, salience, tier, last_seen) "
        "VALUES (?, 'fact', NULL, ?, ?, ?, ?)",
        (now, text, salience, tier, now),
    )
    db.commit()
    db.close()
