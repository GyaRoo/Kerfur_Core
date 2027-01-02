"""kerfurmemory: look at, trigger and prune what Kerfur has remembered.

    kerfurmemory                 list the newest automatic memories
    kerfurmemory list -n 50      more of them
    kerfurmemory list --all      hand-written rows too, both tiers
    kerfurmemory run             read the unread conversation now, without
                                 waiting for the quiet period
    kerfurmemory forget 12 15    delete memory rows by id

`list` and `forget` open memory.db directly, so they work with the service
stopped. `run` asks the running service, because the model call is its job.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request

from .config import load


def _connect(path, readonly: bool) -> sqlite3.Connection:
    if not path.exists():
        sys.exit(f"no memory store at {path}")
    mode = "ro" if readonly else "rw"
    return sqlite3.connect(f"file:{path}?mode={mode}", uri=True, timeout=5.0)


def cmd_list(cfg, args) -> int:
    db = _connect(cfg.memory_db_path, readonly=True)
    where = "" if args.all else "WHERE origin = 'auto'"
    try:
        rows = db.execute(
            f"SELECT id, ts, tier, origin, kind, salience, text FROM memory {where} "
            "ORDER BY id DESC LIMIT ?", (args.n,)).fetchall()
    except sqlite3.OperationalError as e:
        sys.exit(f"cannot read memories ({e}); has the service run since the update?")
    finally:
        db.close()
    if not rows:
        print("no memories yet" if args.all else "no automatic memories yet")
        return 0
    for id_, ts, tier, origin, kind, salience, text in rows:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))
        tag = "core" if tier == 1 else origin
        print(f"{id_:>5}  {when}  {tag:<4}  {kind:<10} {salience:.2f}  {text}")
    return 0


def cmd_forget(cfg, args) -> int:
    db = _connect(cfg.memory_db_path, readonly=False)
    status = 0
    try:
        for id_ in args.ids:
            row = db.execute("SELECT text FROM memory WHERE id = ?", (id_,)).fetchone()
            if row is None:
                print(f"{id_}: no such memory", file=sys.stderr)
                status = 1
                continue
            db.execute("DELETE FROM memory WHERE id = ?", (id_,))
            db.commit()
            print(f"{id_}: forgotten: {row[0]}")
    finally:
        db.close()
    return status


def cmd_run(cfg, args) -> int:
    url = (args.url or f"http://127.0.0.1:{cfg.port}").rstrip("/") + "/memory/run"
    req = urllib.request.Request(url, data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        # The batch is a model call; give it the model's timeout and some.
        with urllib.request.urlopen(req, timeout=cfg.llm_timeout_sec + 15.0) as resp:
            report = json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        print(f"the core refused: HTTP {e.code} {e.read().decode(errors='replace')}",
              file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as e:
        print(f"core not reachable at {url} ({getattr(e, 'reason', e)})", file=sys.stderr)
        return 1
    print(report.get("detail", report))
    return 0 if report.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kerfurmemory",
        description="List, trigger and prune Kerfur's automatic memories.")
    sub = ap.add_subparsers(dest="cmd")
    p_list = sub.add_parser("list", help="show memories, newest first (the default)")
    p_list.add_argument("-n", type=int, default=20, help="how many (default 20)")
    p_list.add_argument("--all", action="store_true",
                        help="include hand-written rows and core memory")
    p_run = sub.add_parser("run", help="process the unread conversation now")
    p_run.add_argument("--url", default="", help="the core's address")
    p_forget = sub.add_parser("forget", help="delete memory rows by id")
    p_forget.add_argument("ids", type=int, nargs="+")
    args = ap.parse_args(argv)

    cfg = load()
    if args.cmd == "run":
        return cmd_run(cfg, args)
    if args.cmd == "forget":
        return cmd_forget(cfg, args)
    if args.cmd is None:
        args = p_list.parse_args([])
    return cmd_list(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
