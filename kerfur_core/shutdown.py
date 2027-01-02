"""Controlled shutdown, and its counterpart at start-up.

The sequence (charter section 4). Every step is fail-soft: a step that
fails or runs out of time is recorded and the next one still runs.

  1. admit     stop taking new wakes (wake_state = shutting_down)
  2. notify    final state + quiet{reason: shutdown} to every peripheral
  3. drain     let a reply in progress finish, then cancel it
  4. persist   stop the heartbeat, write affect to state.json
  5. database  checkpoint the WAL and close the store
  6. marker    write shutdown.json (clean = true), close the sockets
  7. backup    copy her home to the backup target, with a timeout
  8. exit      rewrite the marker with the backup result, stop the server

Steps 1 to 6 share shutdown_deadline_sec. The backup has its own timeout.
There are no model calls anywhere in here.

Not built yet, so not in the sequence: writing a pending memory buffer and
marking background jobs interrupted. Neither exists in the core today.

Halting or rebooting the host is not done here. The service has no rights
to do that; the kerfurshutdown command does it after this has finished.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from dataclasses import asdict

from . import __version__, backup
from .state import read_json, remove, write_json_atomic

log = logging.getLogger("kerfur.shutdown")

MODES = ("service", "reboot", "halt")
NOTIFY_LIMIT_SEC = 2.0
CLOSE_LIMIT_SEC = 2.0


# ----------------------------------------------------------------------
# Start-up
# ----------------------------------------------------------------------

def recover(core) -> dict:
    """Run once at start: decide how the last run ended, restore affect.

    Returns what goes into /status as "last_stop".
    """
    had_state = core.state_path.exists()
    state = read_json(core.state_path)
    marker = read_json(core.marker_path)
    now = time.time()

    if not had_state and marker is None:
        info = {"kind": "first_start"}
    elif marker is not None and marker.get("clean") is True:
        info = {"kind": "clean", "ts": marker.get("ts"), "mode": marker.get("mode"),
                "backup": marker.get("backup")}
    else:
        # She was running and there is no clean marker: power cut or crash.
        info = {"kind": "unclean", "quick_check": core.store.quick_check()}
        log.warning("last stop was not clean; database quick_check: %s",
                    info["quick_check"])

    if state is not None:
        ts = state.get("ts")
        elapsed = now - ts if isinstance(ts, (int, float)) else 0.0
        if elapsed < 0.0:
            # The clock went backwards (no RTC, NTP not in yet). Do not
            # guess how long she was off.
            log.warning("state.json is %.0f s in the future; restoring without decay",
                        -elapsed)
            elapsed = 0.0
        core.affect.restore(state, elapsed)
        info["off_sec"] = round(elapsed, 1)

    # From here until the next clean shutdown, a missing marker is the truth.
    remove(core.marker_path)
    log.info("start-up: last stop %s", info["kind"])
    return info


def persist_affect(core) -> None:
    write_json_atomic(core.state_path, {**core.affect.snapshot(), "ts": time.time()})


# ----------------------------------------------------------------------
# Shutdown
# ----------------------------------------------------------------------

def _marker(core) -> dict:
    r = core.shutdown_report
    return {
        "clean": True,
        "ts": time.time(),
        "version": __version__,
        "mode": r["mode"],
        "reason": r["reason"],
        "steps": r["steps"],
        "backup": r["backup"],
    }


async def _notify(core) -> str:
    state = {"type": "state", **core.affect.snapshot(),
             "wake_state": core.wake_state, "ts": time.time()}
    await core.broadcast(state, only_state_subscribers=True)
    n = len(core.peripherals)
    await core.broadcast({"type": "quiet", "reason": "shutdown"})
    return f"{n} peripheral(s) told"


async def _drain(core, limit: float) -> str:
    # A memory batch is a model call, and there are none during shutdown.
    # Cancelling it writes nothing and leaves the cursor, so the same turns
    # are read again after the next start.
    batch = getattr(core, "memory_task", None)
    note = ""
    if batch is not None and not batch.done():
        batch.cancel()
        await asyncio.wait([batch], timeout=1.0)
        note = ("; memory batch cancelled" if batch.cancelled()
                else "; memory batch did not stop")

    tasks = [t for t in core.wake_tasks if not t.done()]
    if not tasks:
        return "nothing in progress" + note
    done, pending = await asyncio.wait(tasks, timeout=limit)
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.wait(pending, timeout=1.0)
    return f"{len(done)} finished, {len(pending)} cancelled" + note


async def _persist(core) -> str:
    task = core.heartbeat_task
    if task is not None and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    persist_affect(core)
    return "state.json written"


async def _database(core) -> str:
    try:
        core.store.checkpoint()
    finally:
        core.store.close()
    return "checkpointed and closed"


async def _marker_and_sockets(core) -> str:
    write_json_atomic(core.marker_path, _marker(core))
    peripherals = list(core.peripherals.values())
    core.peripherals.clear()

    async def close(p):
        with suppress(Exception):
            await p.ws.close(code=1001, reason="shutdown")

    if peripherals:
        await asyncio.wait_for(asyncio.gather(*(close(p) for p in peripherals)),
                               CLOSE_LIMIT_SEC)
    return f"marker written, {len(peripherals)} socket(s) closed"


async def run(core, with_backup: bool = True) -> None:
    """The whole sequence. Started once, by Core.request_shutdown."""
    cfg = core.cfg
    report = core.shutdown_report
    loop = asyncio.get_running_loop()
    deadline = loop.time() + cfg.shutdown_deadline_sec

    async def step(name: str, make, limit: float) -> None:
        budget = max(0.1, min(limit, deadline - loop.time()))
        t0 = loop.time()
        entry = {"name": name, "ok": False, "detail": ""}
        report["phase"] = name
        try:
            entry["detail"] = await asyncio.wait_for(make(), budget)
            entry["ok"] = True
        except asyncio.TimeoutError:
            entry["detail"] = f"timed out after {budget:.1f} s"
        except Exception as e:
            entry["detail"] = f"{type(e).__name__}: {e}"
        entry["sec"] = round(loop.time() - t0, 2)
        report["steps"].append(entry)
        log.log(logging.INFO if entry["ok"] else logging.ERROR,
                "shutdown step %s: %s", name, entry["detail"])

    log.info("shutdown requested: mode=%s reason=%s", report["mode"], report["reason"])
    report["steps"].append({"name": "admit", "ok": True, "sec": 0.0,
                            "detail": "new wakes refused"})
    await step("notify", lambda: _notify(core), NOTIFY_LIMIT_SEC)
    # The drain step cancels what is left at its own limit; the extra 2 s
    # only keeps the outer timeout from cutting that cleanup short.
    await step("drain", lambda: _drain(core, cfg.shutdown_inflight_sec),
               cfg.shutdown_inflight_sec + 2.0)
    await step("persist", lambda: _persist(core), 5.0)
    await step("database", lambda: _database(core), 5.0)
    await step("marker", lambda: _marker_and_sockets(core), CLOSE_LIMIT_SEC + 1.0)

    if with_backup:
        report["phase"] = "backup"
        try:
            # The backup enforces backup_timeout_sec itself; the margin is
            # for the thread hand-off.
            result = await asyncio.wait_for(
                asyncio.to_thread(backup.run, cfg, "shutdown"),
                cfg.backup_timeout_sec + 5.0,
            )
            report["backup"] = asdict(result)
        except Exception as e:
            report["backup"] = {"ok": False, "skipped": False,
                                "detail": f"{type(e).__name__}: {e}"}
        b = report["backup"]
        report["steps"].append({
            "name": "backup", "ok": bool(b.get("ok")), "sec": b.get("sec", 0.0),
            "detail": b.get("snapshot") or b.get("detail", ""),
        })
        # Same marker, now with the backup's outcome in it.
        with suppress(OSError):
            write_json_atomic(core.marker_path, _marker(core))

    report["phase"] = "done"
    core.shutdown_done = True
    log.info("shutdown sequence finished")
    if core.on_exit is not None:
        core.on_exit()
