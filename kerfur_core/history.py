"""Conversation history: what was said to her and what she said back.

Every wake is a turn from someone else; every reply is a turn of hers. Turns
are stored in memory.db (table `conversation`) and the most recent ones go
into the prompt, so she can follow a conversation instead of meeting every
message cold.

It is one stream across all peripherals: a line typed on the robot and a
line typed in a browser are the same conversation.

This file only formats. Storage is in store.py; the prompt slot is in
context.py; the writes happen in consciousness.py.
"""

from __future__ import annotations

from dataclasses import dataclass

SPEAKER_OTHER = "other"
SPEAKER_KERFUR = "kerfur"

HEADER = ('Recent conversation, oldest first. Lines starting "Kerfur:" are '
          "what you said.")


@dataclass
class Turn:
    ts: float
    speaker: str   # SPEAKER_OTHER or SPEAKER_KERFUR
    source: str    # peripheral id for someone else's turn; "" for hers
    kind: str      # trigger type (address, event, ...) or her utterance kind
    text: str


def count_tokens(text: str) -> int:
    """Whitespace words: the same estimate the other slots are budgeted with."""
    return len(text.split())


def humanize(seconds: float) -> str:
    """A rough duration a reader takes in at a glance: 'about 3 hours'."""
    minutes = seconds / 60.0
    if minutes < 1.5:
        return "about a minute"
    if minutes < 90:
        return f"about {round(minutes)} minutes"
    hours = minutes / 60.0
    if hours < 36:
        return f"about {round(hours)} hours"
    return f"about {round(hours / 24.0)} days"


def line(turn: Turn) -> str:
    if turn.speaker == SPEAKER_KERFUR:
        return f"Kerfur: {turn.text}"
    via = f" via {turn.source}" if turn.source else ""
    return f"[{turn.kind or 'event'}{via}] {turn.text}"


def format_history(turns: list[Turn], now: float, max_tokens: int,
                   gap_sec: float) -> tuple[str, int]:
    """The history block for the prompt, and how many turns it holds.

    `turns` is oldest first. Whole turns are kept from the newest backwards
    until max_tokens is used up; a turn is never cut in the middle. A pause
    longer than gap_sec between two turns, or between the last turn and now,
    gets a line saying how long, so she can tell a reply from a new day.
    Returns ("", 0) when there is nothing to show.
    """
    kept: list[Turn] = []
    used = 0
    for turn in reversed(turns):
        cost = count_tokens(line(turn))
        if used + cost > max_tokens:
            break
        kept.append(turn)
        used += cost
    kept.reverse()
    if not kept:
        return "", 0

    out = [HEADER]
    for prev, turn in zip([None] + kept[:-1], kept):
        if prev is not None and turn.ts - prev.ts > gap_sec:
            out.append(f"({humanize(turn.ts - prev.ts)} pass)")
        out.append(line(turn))
    since = now - kept[-1].ts
    if since > gap_sec:
        out.append(f"(that was {humanize(since)} ago)")
    return "\n".join(out), len(kept)
