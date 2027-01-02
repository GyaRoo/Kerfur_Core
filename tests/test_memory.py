import asyncio
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from kerfur_core import memory_cli
from kerfur_core.affect import AffectEngine
from kerfur_core.context import RECALL_HEADER, ContextAssembler, fts_query
from kerfur_core.history import HEADER
from kerfur_core.memory import MemoryWriter, build_prompt, clean
from kerfur_core.server import create_app
from kerfur_core.store import MemoryStore

from conftest import FakeGateway, insert_memory
from test_server import until
from test_shutdown import wait_done


class ExtractGateway:
    """Stands in for the extraction model."""

    def __init__(self, memories=None, error=None, delay=0.0, raw=None):
        self.memories = memories if memories is not None else [
            {"text": "Rain's favourite filament is PETG.", "kind": "preference",
             "salience": 0.7}]
        self.error, self.delay, self.raw = error, delay, raw
        self.seen = []

    def call(self, system_text, user_text):
        self.seen.append((system_text, user_text))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.raw if self.raw is not None else {"memories": list(self.memories)}

    def status(self):
        return {"fake": True}


def say(store, text, ago=1000.0, speaker="other"):
    store.add_turn(speaker, text, source="head" if speaker == "other" else "",
                   kind="address" if speaker == "other" else "lucid", ts=time.time() - ago)


def talk(store, n, ago=1000.0):
    for i in range(n):
        say(store, f"line {i}", ago=ago - i * 0.001, speaker="other" if i % 2 == 0 else "kerfur")


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "memory.db")


def tier2(store):
    return store.db.execute(
        "SELECT text, kind, salience, tier, origin, src_first, src_last FROM memory "
        "WHERE tier = 2 ORDER BY id").fetchall()


# ----------------------------------------------------------------------
# Reply cleaning and prompt
# ----------------------------------------------------------------------

def test_clean_keeps_valid_items_and_repairs_or_drops_the_rest():
    out = clean({"memories": [
        {"text": "  Rain   works nights. ", "kind": "FACT", "salience": 0.8},
        {"text": "Rain works nights."},                        # repeat
        {"text": "", "kind": "fact"},                          # empty
        "not a dict",
        {"text": "Odd kind", "kind": "gossip", "salience": "high"},
        {"text": "Over the top", "salience": 7},
        {"text": "x" * 400, "salience": float("nan")},
    ]}, limit=10)
    assert out == [
        {"text": "Rain works nights.", "kind": "fact", "salience": 0.8},
        {"text": "Odd kind", "kind": "fact", "salience": 0.5},
        {"text": "Over the top", "kind": "fact", "salience": 1.0},
        {"text": "x" * 300, "kind": "fact", "salience": 0.5},
    ]


def test_clean_caps_the_count_and_tells_empty_from_broken():
    many = {"memories": [{"text": f"fact {i}"} for i in range(20)]}
    assert len(clean(many, limit=8)) == 8
    assert clean({"memories": []}, 8) == []                    # nothing worth keeping
    assert clean({"utterance": "mrrp"}, 8) is None             # not an extraction reply
    assert clean("nonsense", 8) is None


def test_prompt_has_known_context_and_batch_sections_in_that_order(store):
    talk(store, 4)
    rows = store.turns_after(0, 10)
    text = build_prompt(rows[:2], rows[2:], ["Rain built her"])
    assert text.index("Already remembered:\n- Rain built her") \
        < text.index("Earlier, for context only") \
        < text.index("[address via head] line 0") \
        < text.index("Conversation to process:\n[address via head] line 2")
    assert "Already remembered" not in build_prompt([], rows, [])


def test_query_is_distinctive_words_quoted_so_input_cannot_be_syntax():
    assert fts_query("What is my name?") == '"name"'
    assert fts_query("the and of it") == ""
    assert fts_query('Rain\'s printer "PETG" OR NOT x* NEAR(') == \
        '"rain" OR "printer" OR "petg" OR "near"'
    assert len(fts_query(" ".join(f"word{i}" for i in range(40))).split(" OR ")) == 12


# ----------------------------------------------------------------------
# Store: migration, index, cursor
# ----------------------------------------------------------------------

def test_an_old_database_gains_columns_and_its_rows_become_searchable(tmp_path):
    path = tmp_path / "memory.db"
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE memory (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, "
               "kind TEXT NOT NULL, subject TEXT, text TEXT NOT NULL, salience REAL NOT NULL, "
               "tier INTEGER NOT NULL, last_seen INTEGER NOT NULL)")
    db.execute("INSERT INTO memory VALUES (1, 1, 'fact', NULL, 'Rain built her', 0.9, 1, 1)")
    db.execute("INSERT INTO memory VALUES (2, 1, 'fact', NULL, 'The workshop is in the basement', 0.5, 2, 1)")
    db.commit()
    db.close()

    store = MemoryStore(path)
    assert store.fts is True
    assert store.core_rows() == ["Rain built her"]
    assert store.counts() == {"total": 2, "core": 1, "auto": 0}     # old rows are 'hand'
    assert [r["text"] for r in store.search('"workshop"', 5)] == ["The workshop is in the basement"]
    assert store.search('"rain"', 5) == []                           # tier 1 is not recalled
    store.close()
    assert MemoryStore(path).search('"basement"', 5)[0]["id"] == 2   # reopening is harmless


def test_rows_typed_in_by_hand_are_indexed_and_deleted_rows_leave_the_index(store, tmp_path):
    other = sqlite3.connect(str(tmp_path / "memory.db"))
    other.execute("INSERT INTO memory (ts, kind, text, salience, tier, last_seen) "
                  "VALUES (1, 'fact', 'Mochi is the neighbour''s dog', 0.5, 2, 1)")
    other.commit()
    assert len(store.search('"mochi"', 5)) == 1
    other.execute("DELETE FROM memory WHERE text LIKE 'Mochi%'")
    other.commit()
    other.close()
    assert store.search('"mochi"', 5) == []


def test_commit_writes_rows_and_moves_the_cursor_together(store):
    talk(store, 4)
    added = store.commit_memories(
        [{"text": "Rain works nights.", "kind": "fact", "salience": 0.6},
         {"text": "rain works nights.", "kind": "fact", "salience": 0.6}], 1, 4)
    assert added == 1                                   # exact repeat skipped
    assert store.cursor() == 4
    assert tier2(store) == [("Rain works nights.", "fact", 0.6, 2, "auto", 1, 4)]
    assert store.unread()["turns"] == 0


def test_a_failed_commit_writes_nothing_and_leaves_the_cursor(store):
    talk(store, 4)
    added = store.commit_memories(
        [{"text": "good row", "kind": "fact", "salience": 0.5},
         {"text": None, "kind": "fact", "salience": 0.5}], 1, 4)   # violates NOT NULL
    assert added is None
    assert store.cursor() == 0 and tier2(store) == []


# ----------------------------------------------------------------------
# When a batch is due
# ----------------------------------------------------------------------

def writer(store, gw=None, **kw):
    kw.setdefault("min_turns", 6)
    kw.setdefault("quiet_sec", 300.0)
    kw.setdefault("max_wait_sec", 3600.0)
    return MemoryWriter(store, gw or ExtractGateway(), **kw)


def test_not_due_with_nothing_unread(store):
    assert writer(store).due() == ""


def test_not_due_while_the_conversation_is_still_going(store):
    talk(store, 10, ago=60)                            # last line a minute ago
    assert writer(store).due() == ""


def test_due_once_quiet_with_enough_new_turns(store):
    talk(store, 6, ago=400)
    assert writer(store).due() == "enough"


def test_too_few_turns_wait_until_they_are_old_enough(store):
    talk(store, 2, ago=400)                            # quiet, but only two turns
    assert writer(store).due() == ""
    store2 = store
    assert writer(store2, max_wait_sec=300.0).due() == "waiting"
    assert writer(store2, max_wait_sec=0).due() == ""  # rule switched off


def test_switched_off_without_a_gateway_or_with_min_turns_zero(store):
    talk(store, 10, ago=400)
    assert MemoryWriter(store, None).due() == ""
    assert writer(store, min_turns=0).due() == ""
    assert run(MemoryWriter(store, None).run())["ok"] is False


# ----------------------------------------------------------------------
# Running a batch
# ----------------------------------------------------------------------

def test_a_batch_writes_tier_two_auto_rows_and_moves_the_cursor(store):
    insert_memory(store.path, "Rain built her", tier=1)
    talk(store, 6, ago=400)
    gw = ExtractGateway()
    w = writer(store, gw)
    report = run(w.run("enough"))
    assert report["ok"] and report["added"] == 1 and report["turns"] == 6
    assert report["detail"] == "read 6 turn(s) (rows 1-6), kept 1 memory"
    assert tier2(store) == [("Rain's favourite filament is PETG.", "preference", 0.7,
                             2, "auto", 1, 6)]
    assert store.cursor() == 6 and w.due() == ""
    system, user = gw.seen[0]
    assert "long-term memory of Kerfur" in system and '"memories"' in system
    assert "Already remembered:\n- Rain built her" in user
    assert "Conversation to process:\n[address via head] line 0\nKerfur: line 1" in user
    assert store.core_rows() == ["Rain built her"]     # tier 1 untouched


def test_the_next_batch_gets_earlier_turns_as_context_and_known_memories(store):
    talk(store, 6, ago=900)
    w = writer(store, ExtractGateway())
    run(w.run())
    say(store, "my PETG filament arrived", ago=500)
    say(store, "nice.", ago=499, speaker="kerfur")
    gw2 = ExtractGateway(memories=[])
    run(writer(store, gw2).run())
    user = gw2.seen[0][1]
    assert "Earlier, for context only (already processed):" in user
    assert "line 5" in user.split("Conversation to process:")[0]
    assert "- Rain's favourite filament is PETG." in user      # found by search, not repeated
    assert user.split("Conversation to process:\n")[1].startswith(
        "[address via head] my PETG filament arrived")


def test_nothing_worth_keeping_still_moves_the_cursor(store):
    talk(store, 6, ago=400)
    w = writer(store, ExtractGateway(memories=[]))
    report = run(w.run())
    assert report["ok"] and report["added"] == 0
    assert store.cursor() == 6 and tier2(store) == []


@pytest.mark.parametrize("gw, why", [
    (ExtractGateway(error=TimeoutError("timed out")), "model call failed (TimeoutError: timed out)"),
    (ExtractGateway(raw={"utterance": "mrrp."}), 'model reply had no "memories" list'),
])
def test_a_failed_batch_writes_nothing_keeps_the_turns_and_backs_off(store, gw, why):
    talk(store, 6, ago=400)
    w = writer(store, gw, retry_sec=300.0)
    report = run(w.run())
    assert report["ok"] is False and why in report["detail"]
    assert "6 turn(s) kept for a retry" in report["detail"]
    assert store.cursor() == 0 and tier2(store) == []
    assert w.due() == ""                               # backing off
    assert w.due(now=time.time() + 301) == "enough"    # then tries the same turns again
    assert w.status()["failures"] == 1


def test_a_long_backlog_is_read_in_several_batches(store):
    talk(store, 25, ago=400)
    gw = ExtractGateway(memories=[])
    w = writer(store, gw, max_batch_turns=10)
    assert run(w.run())["turns"] == 10 and store.cursor() == 10
    assert w.due() == "enough"
    assert run(w.run())["turns"] == 10
    assert run(w.run())["turns"] == 5 and w.due() == ""


def test_existing_memories_are_never_edited_or_deleted(store):
    insert_memory(store.path, "Rain built her", tier=1)
    insert_memory(store.path, "The workshop is in the basement", tier=2)
    before = store.db.execute("SELECT id, text, salience, tier FROM memory ORDER BY id").fetchall()
    talk(store, 6, ago=400)
    run(writer(store, ExtractGateway(memories=[
        {"text": "The workshop is in the attic now.", "kind": "fact", "salience": 0.9}])).run())
    after = store.db.execute("SELECT id, text, salience, tier FROM memory ORDER BY id").fetchall()
    assert after[:2] == before and len(after) == 3


# ----------------------------------------------------------------------
# Recall
# ----------------------------------------------------------------------

def make_ctx(home, **kw):
    store = MemoryStore(home / "memory.db")
    return ContextAssembler(home / "persona", store, AffectEngine(), **kw), store


def test_a_matching_memory_is_recalled_into_the_suffix(home):
    ctx, store = make_ctx(home)
    insert_memory(store.path, "Rain's favourite filament is PETG.", tier=2)
    insert_memory(store.path, "The neighbour's dog is called Mochi.", tier=2)
    store.add_turn("other", "hello", source="head", kind="address")
    out = ctx.assemble("What woke you: [address] which filament should I order?",
                       recall_query="which filament should I order?")
    s = out.volatile_suffix
    assert RECALL_HEADER + "\n- Rain's favourite filament is PETG." in s
    assert "Mochi" not in s                            # did not match
    assert RECALL_HEADER not in out.cacheable_prefix
    assert s.index("Current state:") < s.index(RECALL_HEADER) < s.index(HEADER) \
        < s.index("What woke you:")
    assert len(out.slot_hashes) == 6 and out.slot_tokens[5] > 0 and not out.degraded
    assert ctx.last_recall == [1]


def test_nothing_matching_means_no_block(home):
    ctx, store = make_ctx(home)
    insert_memory(store.path, "Rain's favourite filament is PETG.", tier=2)
    out = ctx.assemble("x", recall_query="how was your day")
    assert RECALL_HEADER not in out.volatile_suffix and ctx.last_recall == []
    assert RECALL_HEADER not in ctx.assemble("x").volatile_suffix       # no query at all


def test_core_memory_is_not_repeated_in_recall(home):
    ctx, store = make_ctx(home)
    insert_memory(store.path, "Rain built her in the workshop", tier=1)
    ctx.reload_core()
    out = ctx.assemble("x", recall_query="who built the workshop")
    assert "- Rain built her in the workshop" in out.cacheable_prefix
    assert RECALL_HEADER not in out.volatile_suffix


def test_between_equal_matches_the_more_salient_comes_first_and_the_cap_holds(home):
    ctx, store = make_ctx(home, recall_max_items=2)
    insert_memory(store.path, "printer nozzle is brass", salience=0.1, tier=2)
    insert_memory(store.path, "printer bed is glass", salience=0.9, tier=2)
    insert_memory(store.path, "printer fan is loud", salience=0.5, tier=2)
    out = ctx.assemble("x", recall_query="printer")
    block = out.volatile_suffix.split(RECALL_HEADER + "\n")[1].split("\n\n")[0]
    assert block.splitlines() == ["- printer bed is glass", "- printer fan is loud"]


def test_recall_respects_its_token_budget_by_whole_rows(home):
    ctx, store = make_ctx(home, recall_max_tokens=14)
    insert_memory(store.path, "filament " + "word " * 30, salience=0.9, tier=2)   # too long
    insert_memory(store.path, "filament is PETG", salience=0.2, tier=2)
    s = ctx.assemble("x", recall_query="filament").volatile_suffix
    assert "- filament is PETG" in s and "word word" not in s


def test_recall_can_be_switched_off_and_marks_what_it_used(home):
    ctx, store = make_ctx(home)
    insert_memory(store.path, "filament is PETG", tier=2)
    store.db.execute("UPDATE memory SET last_seen = 5")
    store.db.commit()
    ctx.assemble("x", recall_query="filament")
    assert store.db.execute("SELECT last_seen FROM memory").fetchone()[0] > 5
    off, _ = make_ctx(home, recall_max_items=0)
    assert RECALL_HEADER not in off.assemble("x", recall_query="filament").volatile_suffix


def test_a_search_that_cannot_run_degrades_but_still_builds_the_prompt(home, monkeypatch):
    ctx, store = make_ctx(home)
    monkeypatch.setattr(store, "search", lambda match, limit: None)
    out = ctx.assemble("What woke you: [address] filament?", recall_query="filament?")
    assert out.degraded is True and "What woke you:" in out.volatile_suffix


# ----------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------

@pytest.fixture
def mcfg(cfg):
    cfg.shutdown_local_only = False
    cfg.memory_check_sec = 0.05
    return cfg


def chat(ws, text):
    ws.send_json({"type": "address", "text": text})
    return until(ws, "say")


def test_said_once_remembered_later_after_it_left_the_history(mcfg):
    mcfg.history_max_turns = 2                          # short-term memory is tiny
    gw, mgw = FakeGateway(), ExtractGateway()
    with TestClient(create_app(mcfg, gateway=gw, memory_gateway=mgw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "id": "head", "kind": "robot"})
            chat(ws, "please remember my favourite filament is PETG")
            chat(ws, "what a day")
            chat(ws, "the weather is grim")
            report = client.post("/memory/run").json()
            chat(ws, "which filament should I order?")
            status = client.get("/status").json()
    assert report == {"ok": True, "added": 1, "turns": 6,
                      "detail": "read 6 turn(s) (rows 1-6), kept 1 memory"}
    assert "please remember my favourite filament is PETG" in mgw.seen[0][1]
    last_prompt = gw.seen[-1][1]
    assert "please remember" not in last_prompt         # scrolled out of history
    assert RECALL_HEADER + "\n- Rain's favourite filament is PETG." in last_prompt
    assert status["memory"]["auto"] == 1 and status["memory"]["search"] is True
    assert status["memory_writer"]["cursor"] == 6
    assert status["recall"]["in_last_prompt"] == [1]


def test_the_heartbeat_runs_a_batch_on_its_own_once_it_is_quiet(mcfg):
    mcfg.memory_min_turns = 2
    mcfg.memory_quiet_sec = 0.2
    mgw = ExtractGateway()
    with TestClient(create_app(mcfg, gateway=FakeGateway(), memory_gateway=mgw)) as client:
        with client.websocket_connect("/ws") as ws:
            chat(ws, "my favourite filament is PETG")
        assert client.get("/status").json()["memory_writer"]["runs"] == 0   # not quiet yet
        end = time.time() + 3
        while time.time() < end and client.get("/status").json()["memory"]["auto"] == 0:
            time.sleep(0.05)
        status = client.get("/status").json()
    assert status["memory"]["auto"] == 1
    assert status["memory_writer"]["runs"] == 1 and len(mgw.seen) == 1     # once, not every tick
    assert "kept 1 memory" in status["memory_writer"]["last_result"]


def test_no_batch_with_too_little_new_material(mcfg):
    mcfg.memory_min_turns = 6
    mcfg.memory_quiet_sec = 0.05
    mgw = ExtractGateway()
    with TestClient(create_app(mcfg, gateway=FakeGateway(), memory_gateway=mgw)) as client:
        with client.websocket_connect("/ws") as ws:
            chat(ws, "hi")                              # two turns, minimum is six
        time.sleep(0.5)
        status = client.get("/status").json()["memory_writer"]
    assert mgw.seen == [] and status["unread_turns"] == 2 and status["due"] == ""


def test_the_writer_is_off_when_only_a_reply_gateway_is_injected(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        assert client.get("/status").json()["memory_writer"]["enabled"] is False


def test_run_endpoint_is_local_only_by_default(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway(),
                               memory_gateway=ExtractGateway())) as client:
        assert client.post("/memory/run").status_code == 403


def test_shutdown_cancels_a_running_batch_and_the_turns_are_kept(mcfg):
    mcfg.shutdown_inflight_sec = 0.3
    mgw = ExtractGateway(delay=1.5)
    app = create_app(mcfg, gateway=FakeGateway(), memory_gateway=mgw)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            chat(ws, "my favourite filament is PETG")
        core = app.state.core
        core.loop.call_soon_threadsafe(core.start_memory_batch, True)
        time.sleep(0.2)                                 # the model call is in flight
        assert client.get("/status").json()["memory_writer"]["running"] is True
        client.post("/shutdown", json={"mode": "service"})
        report = wait_done(client)
    drain = next(s for s in report["steps"] if s["name"] == "drain")
    assert drain["ok"] and "memory batch cancelled" in drain["detail"]
    assert app.state.core.memory_task.cancelled()
    db = sqlite3.connect(str(mcfg.memory_db_path))
    assert db.execute("SELECT COUNT(*) FROM memory").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM meta").fetchone()[0] == 0      # cursor never moved
    assert db.execute("SELECT COUNT(*) FROM conversation").fetchone()[0] == 2
    db.close()


def test_no_batch_starts_while_she_is_shutting_down(mcfg):
    app = create_app(mcfg, gateway=FakeGateway(), memory_gateway=ExtractGateway())
    with TestClient(app) as client:
        app.state.core.wake_state = "shutting_down"
        assert client.post("/memory/run").json()["ok"] is False


# ----------------------------------------------------------------------
# kerfurmemory
# ----------------------------------------------------------------------

@pytest.fixture
def cli_home(home, monkeypatch):
    monkeypatch.setenv("KERFUR_HOME", str(home))
    store = MemoryStore(home / "memory.db")
    insert_memory(store.path, "Rain built her", tier=1)
    talk(store, 6, ago=400)
    run(MemoryWriter(store, ExtractGateway()).run())
    store.close()
    return home


def test_list_shows_automatic_memories_and_all_shows_the_rest(cli_home, capsys):
    assert memory_cli.main([]) == 0
    out = capsys.readouterr().out
    assert "Rain's favourite filament is PETG." in out and "auto" in out
    assert "Rain built her" not in out
    assert memory_cli.main(["list", "--all"]) == 0
    out = capsys.readouterr().out
    assert "Rain built her" in out and "core" in out


def test_forget_deletes_the_row_and_it_is_no_longer_found(cli_home, capsys):
    assert memory_cli.main(["forget", "2", "99"]) == 1   # 99 does not exist
    captured = capsys.readouterr()
    assert "2: forgotten: Rain's favourite filament is PETG." in captured.out
    assert "99: no such memory" in captured.err
    store = MemoryStore(cli_home / "memory.db")
    assert store.search('"filament"', 5) == []
    assert store.core_rows() == ["Rain built her"]


def test_run_reports_an_unreachable_core(cli_home, capsys):
    (cli_home / "core.toml").write_text("port = 9\n")
    assert memory_cli.main(["run"]) == 1
    assert "core not reachable" in capsys.readouterr().err
