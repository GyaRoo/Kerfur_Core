"""kerfurshutdown: shut Kerfur's core down in a controlled way.

    kerfurshutdown             run the shutdown sequence, then power the host off
    kerfurshutdown --reboot    run the sequence, then reboot the host
    kerfurshutdown --service   run the sequence and stop only the core service

Run it on the core itself. It asks the service to shut down, prints each
step as it completes, shows the backup result, and only then touches the
host. If the service is not running there is nothing to save, and a halt
or reboot goes ahead anyway.

After a halt the board stays powered until you cut power; it boots again
when power returns.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .config import kerfur_home, load
from .state import MARKER_FILE, read_json

POLL_SEC = 0.5


def _http(method: str, url: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def _print_steps(steps: list, shown: int) -> int:
    for entry in steps[shown:]:
        mark = "ok  " if entry.get("ok") else "FAIL"
        print(f"  [{mark}] {entry.get('name', '?'):<9} {entry.get('detail', '')}"
              f"  ({entry.get('sec', 0)} s)")
    return len(steps)


def _host_action(action: str) -> int:
    """systemctl poweroff / reboot, with sudo if plain systemctl is refused."""
    print(f"host: systemctl {action}")
    rc = subprocess.run(["systemctl", action]).returncode
    if rc != 0 and os.geteuid() != 0:
        rc = subprocess.run(["sudo", "systemctl", action]).returncode
    if rc != 0:
        print(f"could not {action} the host (exit {rc}); "
              f"run 'sudo systemctl {action}' yourself", file=sys.stderr)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kerfurshutdown",
        description="Controlled shutdown of Kerfur's core. Default: full power-off.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--service", action="store_const", const="service", dest="mode",
                      help="stop the core service only; the host stays up")
    mode.add_argument("--reboot", action="store_const", const="reboot", dest="mode",
                      help="reboot the host afterwards")
    mode.add_argument("--halt", action="store_const", const="halt", dest="mode",
                      help="power the host off afterwards (the default)")
    ap.add_argument("--url", default="",
                    help="the core's address (default http://127.0.0.1:<port>)")
    args = ap.parse_args(argv)
    mode_name = args.mode or "halt"

    cfg = load()
    base = (args.url or f"http://127.0.0.1:{cfg.port}").rstrip("/")
    # Everything the sequence may take, plus slack for the process to exit.
    limit = (cfg.shutdown_deadline_sec + cfg.backup_timeout_sec
             + cfg.llm_timeout_sec + 15.0)

    running = True
    try:
        reply = _http("POST", base + "/shutdown",
                      {"mode": mode_name, "reason": "kerfurshutdown"})
    except urllib.error.HTTPError as e:
        print(f"the core refused: HTTP {e.code} {e.read().decode(errors='replace')}",
              file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as e:
        running = False
        print(f"core not reachable at {base} ({getattr(e, 'reason', e)}); nothing to save")

    if running:
        if reply.get("accepted"):
            print(f"shutdown started (mode: {reply.get('mode')})")
        else:
            print(f"a shutdown is already in progress (mode: {reply.get('mode')})")
        shown = 0
        started = time.monotonic()
        while time.monotonic() - started < limit:
            time.sleep(POLL_SEC)
            try:
                report = _http("GET", base + "/status", timeout=2.0).get("shutdown") or {}
            except (urllib.error.URLError, OSError, ValueError):
                break  # the service is gone: the sequence has finished
            shown = _print_steps(report.get("steps", []), shown)
        else:
            print(f"the core is still up after {limit:.0f} s; not touching the host",
                  file=sys.stderr)
            return 1

        # The marker has the full list, including steps that finished
        # between the last poll and the exit.
        marker = read_json(kerfur_home() / MARKER_FILE)
        if marker is None:
            print("no clean-shutdown marker was written", file=sys.stderr)
        else:
            _print_steps(marker.get("steps", []), shown)
            b = marker.get("backup") or {}
            if b.get("ok"):
                print(f"backup: ok, snapshot {b.get('snapshot')}")
            elif b.get("skipped"):
                print(f"backup: skipped ({b.get('detail')})")
            else:
                print(f"backup: FAILED ({b.get('detail', 'no result')})")
        print("core stopped")
    elif mode_name == "service":
        return 1

    if mode_name == "halt":
        return _host_action("poweroff")
    if mode_name == "reboot":
        return _host_action("reboot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
