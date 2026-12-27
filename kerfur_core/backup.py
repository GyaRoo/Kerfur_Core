"""Backup: a dated copy of her home on another machine.

One function, used two ways: by the shutdown sequence (database already
closed) and by the kerfur-backup timer (service running). Both go through
the same steps, so there is one path to trust.

  1. Stage a copy of ~/.kerfur in ~/.kerfur/.backup-staging. The database is
     not copied as a file: SQLite writes a consistent snapshot of it with
     VACUUM INTO, which is safe while the service has it open.
  2. rsync the staging directory to <backup_target>/<YYYYMMDD-HHMMSS>/.
     Files unchanged since the previous snapshot are hard links to it
     (--link-dest), so each snapshot is complete but costs little space.
  3. Record the result in ~/.kerfur/backup.json, and the snapshot name in
     ~/.kerfur/backup.last for the next run's --link-dest.

It never raises. The caller gets a BackupResult whatever happened.
Old snapshots are not pruned here; that is left to the target machine.
"""

from __future__ import annotations

import fnmatch
import logging
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Config, load
from .state import read_json, write_json_atomic

log = logging.getLogger("kerfur.backup")

STAGING_DIR = ".backup-staging"
LAST_FILE = "backup.last"
RESULT_FILE = "backup.json"
SSH_CONNECT_TIMEOUT_SEC = 5


@dataclass
class BackupResult:
    ok: bool
    skipped: bool          # True when it was never attempted (no target set)
    detail: str
    snapshot: str = ""
    sec: float = 0.0
    ts: float = 0.0
    reason: str = ""       # "shutdown" or "timer"


def _snapshot_db(src: Path, dst: Path) -> str:
    """A consistent copy of the database. Returns "" or a note for the result."""
    if not src.exists():
        return "no database yet"
    try:
        db = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=5.0)
        try:
            db.execute("VACUUM INTO ?", (str(dst),))
        finally:
            db.close()
        return ""
    except sqlite3.Error as e:
        # A damaged database is exactly when a copy matters. Take the raw
        # files and say so, rather than back up nothing.
        log.error("database snapshot failed (%s); copying the raw files", e)
        dst.unlink(missing_ok=True)
        for suffix in ("", "-wal", "-shm"):
            raw = src.with_name(src.name + suffix)
            if raw.exists():
                shutil.copy2(raw, dst.with_name(dst.name + suffix))
        return f"database copied raw, snapshot failed: {e}"


def _stage(cfg: Config, stage: Path) -> str:
    home = cfg.home
    db_names = {cfg.memory_db_path.name + s for s in ("", "-wal", "-shm")}
    db_in_home = cfg.memory_db_path.parent == home

    def ignore(directory: str, names: list[str]) -> set[str]:
        skip = {n for n in names if fnmatch.fnmatch(n, "*.tmp")}
        if Path(directory) == home:
            skip |= {STAGING_DIR, LAST_FILE, RESULT_FILE} & set(names)
            if db_in_home:
                skip |= db_names & set(names)
            if not cfg.backup_include_secrets:
                skip |= {cfg.secrets_file.name} & set(names)
        return skip

    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(home, stage, ignore=ignore)
    # A persona directory configured outside her home still belongs to her.
    if cfg.persona_dir.exists() and home not in cfg.persona_dir.parents:
        shutil.copytree(cfg.persona_dir, stage / "persona", dirs_exist_ok=True)
    return _snapshot_db(cfg.memory_db_path, stage / "memory.db")


def _rsync_command(cfg: Config, stage: Path, name: str, last: str, io_timeout: int) -> list[str]:
    target = cfg.backup_target.rstrip("/")
    cmd = ["rsync", "-a", f"--timeout={io_timeout}"]
    if ":" in target:  # remote; a plain path is a local directory
        ssh = f"ssh -o BatchMode=yes -o ConnectTimeout={SSH_CONNECT_TIMEOUT_SEC}"
        if cfg.backup_ssh_key:
            ssh += f" -i {Path(cfg.backup_ssh_key).expanduser()}"
        cmd += ["-e", ssh]
    if last:
        cmd.append(f"--link-dest=../{last}")
    cmd += [f"{stage}/", f"{target}/{name}/"]
    return cmd


def run(cfg: Config, reason: str = "timer", runner=subprocess.run) -> BackupResult:
    """Do one backup. `runner` is subprocess.run; tests pass a stand-in."""
    started = time.monotonic()
    result = BackupResult(ok=False, skipped=False, detail="", ts=time.time(), reason=reason)

    def remaining() -> float:
        return cfg.backup_timeout_sec - (time.monotonic() - started)

    stage = cfg.home / STAGING_DIR
    try:
        if not cfg.backup_target:
            result.skipped = True
            result.detail = "no backup_target configured"
            return result

        note = _stage(cfg, stage)
        if remaining() <= 1.0:
            result.detail = "timed out while staging"
            return result

        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(result.ts))
        try:
            last = (cfg.home / LAST_FILE).read_text(encoding="utf-8").strip()
        except OSError:
            last = ""
        if "/" in last or last.startswith("."):
            last = ""  # only ever a bare snapshot name

        cmd = _rsync_command(cfg, stage, name, last, io_timeout=max(1, int(remaining())))
        try:
            proc = runner(cmd, capture_output=True, text=True, timeout=remaining())
        except subprocess.TimeoutExpired:
            result.detail = f"timed out after {cfg.backup_timeout_sec:.0f} s"
            return result
        except FileNotFoundError:
            result.detail = "rsync is not installed"
            return result

        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()
            result.detail = f"rsync exit {proc.returncode}: {err[-1] if err else 'no message'}"
            return result

        result.ok = True
        result.snapshot = name
        result.detail = note or "ok"
        (cfg.home / LAST_FILE).write_text(name + "\n", encoding="utf-8")
        return result
    except Exception as e:  # a backup must never take the caller down
        result.detail = f"{type(e).__name__}: {e}"
        return result
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        result.sec = round(time.monotonic() - started, 2)
        level = logging.INFO if result.ok else logging.WARNING
        log.log(level, "backup (%s): %s %s", reason,
                "ok" if result.ok else "skipped" if result.skipped else "FAILED",
                result.snapshot or result.detail)
        try:
            write_json_atomic(cfg.home / RESULT_FILE, asdict(result))
        except OSError as e:
            log.warning("could not record the backup result: %s", e)


def last_result(cfg: Config) -> dict | None:
    return read_json(cfg.home / RESULT_FILE)


def main() -> None:
    """Entry point for the kerfur-backup timer."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    result = run(load(), reason="timer")
    sys.exit(0 if result.ok or result.skipped else 1)


if __name__ == "__main__":
    main()
