"""Small on-disk state next to the memory store: her affect between runs,
and the marker that says the last stop was a clean one.

    ~/.kerfur/
      state.json       PAD, mode and a timestamp. Rewritten every
                       state_persist_sec while running and once at shutdown.
      shutdown.json    Written at the end of a controlled shutdown, removed
                       on the next start. State present but marker missing
                       means the last stop was not clean.

Writes are atomic: a power cut leaves the old file or the new one, never half.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("kerfur.state")

STATE_FILE = "state.json"
MARKER_FILE = "shutdown.json"


def write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # The rename itself is only durable once the directory is synced.
    try:
        fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def read_json(path: Path) -> dict | None:
    """The file's contents, or None if it is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        log.warning("%s unreadable: %s", path, e)
        return None
    return data if isinstance(data, dict) else None


def remove(path: Path) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.warning("could not remove %s: %s", path, e)
