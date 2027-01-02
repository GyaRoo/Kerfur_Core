# kerfur-core

Kerfur's mind as a standalone service. It holds her affect (PAD), her memory
store, context assembly and consciousness. It has no ROS dependency: the robot
is a peripheral that connects to it, and so is a browser.

This is phase A of the restructure described in
`docs/architecture/kerfur-core-charter.md`. It is a port of three ROS nodes
from `kerfur_ws`, with behaviour kept the same:

| From `kerfur_ws` | Here |
|---|---|
| `kerfur_behavior/emotion_engine.py` | `kerfur_core/affect.py` |
| `kerfur_memory/context_server.py` | `kerfur_core/context.py`, `kerfur_core/store.py` |
| `kerfur_cognition/consciousness.py` | `kerfur_core/consciousness.py`, `kerfur_core/gateway.py` |

Nothing in `kerfur_ws` needs to change to run this. Until a bridge node is
added there, the core and the robot simply do not know about each other.

## What is different from the ROS nodes

- Context assembly is a function call, not a service, so the cross-thread
  service plumbing in the old consciousness node is gone.
- There is no stale-PAD case. Affect lives in the same process as the prompt.
- Consciousness's own PAD nudge is clamped per axis (`max_llm_nudge`, 0.5).
  Before, the prompt asked for small values and nothing enforced it.
- Non-finite numbers in a nudge are treated as zero.
- A failed wake tells the sender why (`quiet`) instead of only logging.
- Typed text is echoed to the other peripherals (`heard`), so every text view
  shows one conversation.
- SQLite runs with `synchronous=FULL`.

## Install

Python 3.11 or newer.

```
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## Set up her home

Everything persistent lives under `~/.kerfur` (override with `KERFUR_HOME`):

```
~/.kerfur/
  core.toml        optional settings; see core.example.toml
  secrets.env      LITELLM_MASTER_KEY=...
  memory.db        created on first start; an existing one opens as is and
                   gains new tables, columns and the search index on its own
  state.json       affect between runs (written by the service)
  shutdown.json    clean-shutdown marker (written by the service)
  backup.json      result of the last backup
  persona/
    identity.md
    voice.md
```

Copy the persona files from the workspace:

```
mkdir -p ~/.kerfur/persona
cp kerfur_ws/src/kerfur_bringup/config/identity.md ~/.kerfur/persona/
cp kerfur_ws/src/kerfur_bringup/config/voice.md ~/.kerfur/persona/
```

Point `llm_url` in `core.toml` at the LiteLLM proxy. The default is
`http://127.0.0.1:8400/v1/chat/completions`, which is right once the proxy
runs on the same box.

## Run

```
.venv/bin/kerfur-core
```

- `http://<host>:8500/` is the talk page.
- `http://<host>:8500/status` is the state of everything, as JSON.
- `ws://<host>:8500/ws` is the peripheral socket.

`systemd/kerfur-core.service` is an example unit.

## Conversation history

Every wake is recorded as a turn from someone else, and every reply as a turn
of hers, in the `conversation` table of `memory.db`. The most recent turns go
into the prompt between her current state and the new trigger:

```
Recent conversation, oldest first. Lines starting "Kerfur:" are what you said.
[address via head] good night
Kerfur: sleep well.
(about 8 hours pass)
[address via browser] morning
```

- It is one stream: turns from the robot and from a browser are the same
  conversation. The name after `via` is the peripheral's id.
- `history_max_turns` and `history_max_tokens` bound it. Whole turns are
  dropped from the oldest end; a turn is never cut.
- A pause longer than `history_gap_sec` is spelled out.
- What she heard is recorded even when she could not answer.
- Nothing is ever deleted from the table. It is plain text and small. The
  memory writer reads it but leaves it in place.
- An older `memory.db` gains the table on first start. No migration step.

`/status` shows the turn count under `conversation`. To read it directly:

```
sqlite3 ~/.kerfur/memory.db "SELECT datetime(ts,'unixepoch','localtime'), speaker, source, text FROM conversation ORDER BY id DESC LIMIT 20"
```

## Long-term memory

Conversation history is her short-term memory. Two more pieces carry things
past it.

**The memory writer** (`kerfur_core/memory.py`) turns conversation into
memories, in batches:

- A cursor in `memory.db` marks the last conversation row already read.
- A batch runs when nobody has spoken for `memory_quiet_sec` (5 minutes) and
  at least `memory_min_turns` (6) turns are unread. Fewer turns are still
  read once the oldest is `memory_max_wait_sec` (1 hour) old, so a lone
  "please remember X" does not sit unread for days.
- One model call per batch. It returns short, self-contained sentences,
  each with a kind (`fact`, `preference`, `event`, `request`) and a salience.
- They are written to tier 2 with `origin = 'auto'`, and the cursor moves,
  in one transaction.
- It only ever adds. It never edits or deletes a memory, and nothing it
  writes enters core memory (tier 1).
- A failed call writes nothing and leaves the cursor; the same turns are
  tried again after `memory_retry_sec`. A batch in flight is cancelled at
  shutdown for the same reason: no model calls there.
- The extraction uses `memory_model` if set, otherwise `llm_model`. Point it
  at a cheaper or local alias in LiteLLM when one exists.

**Recall** (`kerfur_core/context.py`) is the reader. On every wake the words
of what woke her are searched against tier 2 (SQLite FTS5), and up to
`recall_max_items` matches go into the prompt:

```
Things you remember that may bear on this:
- Rain's favourite filament is PETG.
```

Core memory (tier 1) is always in the prompt and is not searched. Rows typed
in by hand are indexed too.

Looking at it and correcting it:

```
kerfurmemory                 # newest automatic memories
kerfurmemory list --all      # hand-written rows and core memory too
kerfurmemory run             # read the unread conversation now
kerfurmemory forget 12       # delete a memory by id
```

`/status` has `memory_writer` (cursor, unread turns, last result) and
`recall` (which memory ids went into the last prompt).

Limits: recall matches on words, not meaning, so "my printer" will not find
a memory that only says "the Voron". Nothing merges near-duplicates or
resolves contradictions; a newer memory simply sits beside the older one.
There is no review step and no promotion to core memory yet.

## Shutdown

The core is meant to stay on. Stopping it goes through one sequence
(`kerfur_core/shutdown.py`), whatever started it:

| Step | What happens |
|---|---|
| admit | `wake_state` becomes `shutting_down`; new wakes get `quiet {reason: shutdown}` |
| notify | Every peripheral gets a last `state`, then `quiet {reason: shutdown}` |
| drain | A reply in progress may finish (`shutdown_inflight_sec`), then it is cancelled |
| persist | The heartbeat stops; affect goes to `~/.kerfur/state.json` |
| database | WAL checkpoint, store closed |
| marker | `~/.kerfur/shutdown.json` written with `clean: true`; sockets closed |
| backup | `~/.kerfur` copied to `backup_target`, with `backup_timeout_sec` |
| exit | Marker rewritten with the backup result; the process exits with status 0 |

A step that fails or times out is recorded and the next one still runs. There
are no model calls in the sequence. A failed or skipped backup never blocks it.

Triggers:

```
kerfurshutdown             # sequence, then power the host off
kerfurshutdown --reboot    # sequence, then reboot
kerfurshutdown --service   # sequence only; the host stays up
```

`systemctl stop kerfur-core` and a plain `systemctl poweroff` send SIGTERM,
which runs the same sequence (as mode `service`). `POST /shutdown
{"mode": "service|reboot|halt"}` is what the command uses; by default it
answers only to requests from the machine itself. `Core.request_shutdown()`
is the single entry point a future shutdown tool will call.

The service never powers the host off itself. The command does that, after
the service has exited, using `systemctl poweroff` (and `sudo` if needed).
After a halt the board stays powered until power is cut.

On start, the core restores affect from `state.json` and ages it by the time
she was off. If `state.json` exists but the marker does not, the last stop
was not clean: it runs SQLite's `quick_check` and reports the result under
`last_stop` in `/status`. Affect is also written every `state_persist_sec`,
so a power cut loses at most that much.

## Backup

Set `backup_target` in `core.toml` to an rsync destination on another machine.
Each backup is a dated directory there; unchanged files are hard links to the
previous snapshot. `secrets.env` is left out unless `backup_include_secrets`
is true. The database is snapshotted with `VACUUM INTO`, so backing up while
the service runs is safe.

One-time setup, from the core:

```
ssh-keygen -t ed25519 -f ~/.ssh/kerfur_backup -N ""
ssh-copy-id -i ~/.ssh/kerfur_backup.pub roo@<target-ip>
ssh -i ~/.ssh/kerfur_backup roo@<target-ip> mkdir -p kerfur-backups   # accepts the host key once, creates the target
kerfur-backup                                        # first snapshot, by hand
```

`kerfur-backup` is what `systemd/kerfur-backup.timer` runs (daily at 04:00).
The shutdown sequence calls the same code. The last result is in
`~/.kerfur/backup.json` and under `backup` in `/status`.

To restore: stop the service, copy a snapshot directory over `~/.kerfur`, put
`secrets.env` back, start the service.

Old snapshots are not pruned. Her home is small; prune on the target when it
matters.

## Peripheral protocol (v0)

JSON over `/ws`. A superset of what the Kerferface hub carries.

Up, peripheral to core:

| Message | Meaning |
|---|---|
| `{"type":"hello","id","kind","capabilities":[],"wants":["state"]}` | Optional. Names the peripheral and asks for the state stream. |
| `{"type":"address","text"}` | Words directed at her. Wakes consciousness. |
| `{"type":"wake","trigger_type","content","source"}` | Any other trigger. |
| `{"type":"nudge","d_pleasure","d_arousal","d_dominance","mode_change","reason"}` | A PAD delta from a body reflex. |

Down, core to peripheral:

| Message | Sent to | Meaning |
|---|---|---|
| `{"type":"say","text","kind","pleasure","arousal","dominance"}` | Everyone | Her reply. PAD is her state when she spoke. |
| `{"type":"heard","text","source"}` | Everyone but the sender | What someone typed. |
| `{"type":"quiet","reason"}` | The sender | She was woken but could not answer. |
| `{"type":"state","pleasure","arousal","dominance","mode","wake_state","ts"}` | Peripherals that asked | At `tick_rate_hz`. `wake_state` is `awake` or `shutting_down`. |

Unknown types are ignored both ways.

These map one to one onto the ROS side for a later bridge node:
`/kerfur/pad_nudge` → `nudge`, `/kerfur/wake` → `wake`,
`state` → `/kerfur/pad_state`, `say` → `/kerfur/utterance`.

## Not in this version

- Promotion to core memory: tier-1 rows are still inserted by hand.
- Mood (the slow layer), the appraisal table and LLM interpretation.
- The face and blabber score: `say` carries text only, so a browser gets chat
  but not her face. That is phase B.
- Authentication: the socket trusts the network it is on.
