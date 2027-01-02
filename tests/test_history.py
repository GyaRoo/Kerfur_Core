import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from kerfur_core.affect import AffectEngine
from kerfur_core.context import ContextAssembler
from kerfur_core.history import HEADER, Turn, format_history, humanize
from kerfur_core.server import create_app
from kerfur_core.store import MemoryStore

from conftest import FakeGateway
from test_server import until

NOW = 1_000_000.0


def other(text, ago, source="head", kind="address"):
    return Turn(NOW - ago, "other", source, kind, text)


def kerfur(text, ago):
    return Turn(NOW - ago, "kerfur", "", "lucid", text)


# ----------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------

def test_block_lists_turns_oldest_first_with_who_said_what():
    body, kept = format_history(
        [other("hello", 60), kerfur("mrrp.", 58),
         other("doorbell rang", 20, source="home_assistant", kind="event")],
        NOW, max_tokens=100, gap_sec=1800)
    assert kept == 3
    assert body.splitlines() == [
        HEADER,
        "[address via head] hello",
        "Kerfur: mrrp.",
        "[event via home_assistant] doorbell rang",
    ]


def test_nothing_said_yet_gives_no_block_at_all():
    assert format_history([], NOW, 100, 1800) == ("", 0)


def test_long_pauses_are_spelled_out_between_turns_and_before_now():
    body, _ = format_history(
        [other("good night", 3 * 3600 + 7200), kerfur("sleep well.", 3 * 3600 + 7190),
         other("morning", 7200), kerfur("mrrp.", 7190)],
        NOW, 100, gap_sec=1800)
    assert body.splitlines()[1:] == [
        "[address via head] good night",
        "Kerfur: sleep well.",
        "(about 3 hours pass)",
        "[address via head] morning",
        "Kerfur: mrrp.",
        "(that was about 2 hours ago)",
    ]


def test_a_quick_exchange_gets_no_pause_lines():
    body, _ = format_history([other("hi", 30), kerfur("hi.", 28)], NOW, 100, 1800)
    assert "pass)" not in body and "ago)" not in body


def test_budget_drops_the_oldest_whole_turns_never_part_of_one():
    turns = [other("one two three four five", 50), kerfur("six seven eight", 40),
             other("nine ten", 30), kerfur("eleven", 20)]
    body, kept = format_history(turns, NOW, max_tokens=11, gap_sec=1800)
    # Newest first: "Kerfur: eleven" (2) + "[address via head] nine ten" (5)
    # + "Kerfur: six seven eight" (4) = 11. The oldest (8 more) does not fit.
    assert kept == 3
    assert "one two three" not in body
    assert body.splitlines()[1] == "Kerfur: six seven eight"


def test_a_single_turn_over_budget_is_left_out_not_truncated():
    assert format_history([other("word " * 50, 10)], NOW, 10, 1800) == ("", 0)


@pytest.mark.parametrize("seconds, text", [
    (40, "about a minute"), (600, "about 10 minutes"), (5400, "about 2 hours"),
    (20 * 3600, "about 20 hours"), (3 * 86400, "about 3 days"),
])
def test_humanize(seconds, text):
    assert humanize(seconds) == text


# ----------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------

def test_turns_round_trip_oldest_first_and_limit_keeps_the_newest(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    for i in range(5):
        assert store.add_turn("other", f"line {i}", source="head", kind="address", ts=float(i))
    turns = store.recent_turns(3)
    assert [t.text for t in turns] == ["line 2", "line 3", "line 4"]
    assert turns[0] == Turn(2.0, "other", "head", "address", "line 2")
    assert store.conversation_counts() == {"turns": 5, "last_ts": 4.0}
    assert store.recent_turns(0) == []


def test_an_existing_database_without_the_table_gains_it(tmp_path):
    path = tmp_path / "memory.db"
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE memory (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, "
               "kind TEXT NOT NULL, subject TEXT, text TEXT NOT NULL, salience REAL NOT NULL, "
               "tier INTEGER NOT NULL, last_seen INTEGER NOT NULL)")
    db.execute("INSERT INTO memory VALUES (1, 1, 'fact', NULL, 'Rain built her', 0.9, 1, 1)")
    db.commit()
    db.close()
    store = MemoryStore(path)
    assert store.core_rows() == ["Rain built her"]        # old data untouched
    assert store.add_turn("other", "hello", source="head", kind="address")
    assert len(store.recent_turns(10)) == 1


def test_store_failures_are_soft(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    assert store.add_turn("other", "") is False            # nothing to record
    store.close()
    assert store.add_turn("other", "hello") is False
    assert store.recent_turns(5) is None
    assert store.conversation_counts() == {"turns": 0, "last_ts": None}


# ----------------------------------------------------------------------
# Prompt slot
# ----------------------------------------------------------------------

def make_ctx(home, **kw):
    store = MemoryStore(home / "memory.db")
    return ContextAssembler(home / "persona", store, AffectEngine(), **kw), store


def test_history_sits_in_the_suffix_between_state_and_trigger(home):
    ctx, store = make_ctx(home)
    store.add_turn("other", "what is your name", source="head", kind="address")
    store.add_turn("kerfur", "Kerfur.", kind="lucid")
    out = ctx.assemble("What woke you: [address] and mine?")
    assert "what is your name" not in out.cacheable_prefix
    s = out.volatile_suffix
    assert s.index("Current state:") < s.index(HEADER) < s.index("Kerfur: Kerfur.") \
        < s.index("What woke you:")
    assert len(out.slot_hashes) == 6 and out.slot_tokens[4] > 0
    assert out.degraded is False
    assert ctx.last_history_turns == 2


def test_no_history_leaves_the_prompt_exactly_as_before(home):
    ctx, _ = make_ctx(home)
    out = ctx.assemble("What woke you: [address] hi")
    assert HEADER not in out.volatile_suffix
    assert out.volatile_suffix.count("\n\n") == 1         # state, then trigger
    assert out.degraded is False


def test_history_can_be_switched_off(home):
    ctx, store = make_ctx(home, history_max_turns=0)
    store.add_turn("other", "remember this", source="head", kind="address")
    assert "remember this" not in ctx.assemble("x").volatile_suffix


def test_unreadable_history_degrades_but_still_builds_a_prompt(home, monkeypatch):
    ctx, store = make_ctx(home)
    monkeypatch.setattr(store, "recent_turns", lambda limit: None)
    out = ctx.assemble("What woke you: [address] hi")
    assert out.degraded is True
    assert "What woke you: [address] hi" in out.volatile_suffix


# ----------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------

def test_second_message_sees_the_first_exchange(cfg):
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "id": "head", "kind": "robot"})
            ws.send_json({"type": "address", "text": "my name is Rain"})
            until(ws, "say")
            ws.send_json({"type": "address", "text": "what is my name?"})
            until(ws, "say")
        status = client.get("/status").json()
    first, second = gw.seen[0][1], gw.seen[1][1]
    assert HEADER not in first                              # nothing before it
    assert "[address via head] my name is Rain" in second
    assert "Kerfur: mrrp." in second
    # The current message is the trigger, not a history line.
    assert "[address via head] what is my name?" not in second
    assert "What woke you: [address] what is my name?" in second
    assert status["conversation"]["turns"] == 4
    assert status["conversation"]["in_last_prompt"] == 2


def test_it_is_one_conversation_across_peripherals(cfg):
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as robot, client.websocket_connect("/ws") as web:
            robot.send_json({"type": "hello", "id": "head", "kind": "robot"})
            web.send_json({"type": "hello", "id": "browser", "kind": "web"})
            robot.send_json({"type": "address", "text": "said on the robot"})
            until(robot, "say")
            web.send_json({"type": "address", "text": "typed in the browser"})
            until(web, "say")
    assert "[address via head] said on the robot" in gw.seen[1][1]


def test_history_survives_a_restart(cfg):
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "before the restart"})
            until(ws, "say")
    gw2 = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw2)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "after the restart"})
            until(ws, "say")
    assert "before the restart" in gw2.seen[0][1]
    assert "Kerfur: mrrp." in gw2.seen[0][1]


def test_what_she_heard_is_kept_even_when_she_cannot_answer(cfg):
    gw = FakeGateway(error=TimeoutError("timed out"))
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "are you there?"})
            until(ws, "quiet")
            gw.error = None
            ws.send_json({"type": "address", "text": "hello again"})
            until(ws, "say")
        turns = client.get("/status").json()["conversation"]["turns"]
    assert "are you there?" in gw.seen[1][1]
    assert turns == 3                                       # two heard, one said


def test_other_wake_triggers_are_part_of_the_history_too(cfg):
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "wake", "trigger_type": "event",
                          "content": "doorbell rang", "source": "home_assistant"})
            until(ws, "say")
            ws.send_json({"type": "address", "text": "who was that?"})
            until(ws, "say")
    assert "[event via home_assistant] doorbell rang" in gw.seen[1][1]


def test_an_empty_reply_is_not_recorded_as_something_she_said(cfg):
    gw = FakeGateway(reply={"utterance": "", "pleasure": 0.0})
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "hm"})
            time.sleep(0.3)
        assert client.get("/status").json()["conversation"]["turns"] == 1
