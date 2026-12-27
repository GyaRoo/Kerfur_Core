import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from kerfur_core import backup
from kerfur_core.server import create_app
from kerfur_core.state import MARKER_FILE, read_json

from conftest import FakeGateway, insert_memory
from test_shutdown import wait_done


class FakeRsync:
    """Stands in for subprocess.run. Copies source to destination the way
    rsync -a would for a local target, and records the command."""

    def __init__(self, returncode=0, stderr="", raises=None):
        self.returncode, self.stderr, self.raises = returncode, stderr, raises
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        if self.raises:
            raise self.raises
        if self.returncode == 0:
            src, dst = cmd[-2], cmd[-1]
            if ":" not in dst:
                shutil.copytree(src, dst)
        return SimpleNamespace(returncode=self.returncode, stdout="", stderr=self.stderr)


@pytest.fixture
def bcfg(cfg, tmp_path_factory):
    cfg.backup_target = str(tmp_path_factory.mktemp("target"))
    (cfg.home / "secrets.env").write_text("LITELLM_MASTER_KEY=sk-test\n")
    (cfg.home / "core.toml").write_text("port = 8500\n")
    return cfg


def test_snapshot_holds_her_home_with_a_consistent_database(bcfg):
    insert_memory(bcfg.memory_db_path, "Rain built her")
    # Leave a live WAL connection open, as the running service does.
    live = sqlite3.connect(str(bcfg.memory_db_path))
    live.execute("PRAGMA journal_mode=WAL")
    live.execute("INSERT INTO memory (ts, kind, text, salience, tier, last_seen) "
                 "VALUES (1, 'fact', 'only in the WAL', 0.5, 1, 1)")
    live.commit()

    rsync = FakeRsync()
    result = backup.run(bcfg, reason="timer", runner=rsync)
    live.close()

    assert result.ok and not result.skipped and result.detail == "ok"
    snap = Path(bcfg.backup_target) / result.snapshot
    assert sorted(p.name for p in snap.iterdir()) == ["core.toml", "memory.db", "persona"]
    assert (snap / "persona" / "identity.md").exists()
    db = sqlite3.connect(str(snap / "memory.db"))
    texts = {r[0] for r in db.execute("SELECT text FROM memory")}
    db.close()
    assert texts == {"Rain built her", "only in the WAL"}
    # Staging is cleaned up; the result and the snapshot name are recorded.
    assert not (bcfg.home / backup.STAGING_DIR).exists()
    assert (bcfg.home / backup.LAST_FILE).read_text().strip() == result.snapshot
    assert backup.last_result(bcfg)["snapshot"] == result.snapshot


def test_secrets_are_left_out_unless_asked_for(bcfg):
    r1 = backup.run(bcfg, runner=FakeRsync())
    assert not (Path(bcfg.backup_target) / r1.snapshot / "secrets.env").exists()
    time.sleep(1.1)                           # snapshot names are per second
    bcfg.backup_include_secrets = True
    r2 = backup.run(bcfg, runner=FakeRsync())
    assert (Path(bcfg.backup_target) / r2.snapshot / "secrets.env").exists()


def test_rsync_command_for_a_remote_target(bcfg):
    bcfg.backup_target = "roo@192.168.88.20:kerfur-backups/"
    bcfg.backup_ssh_key = "~/.ssh/kerfur_backup"
    (bcfg.home / backup.LAST_FILE).write_text("20261225-040000\n")
    rsync = FakeRsync()
    result = backup.run(bcfg, runner=rsync)
    cmd, kwargs = rsync.calls[0]
    assert result.ok
    assert cmd[:2] == ["rsync", "-a"]
    ssh = cmd[cmd.index("-e") + 1]
    assert "BatchMode=yes" in ssh and "ConnectTimeout=5" in ssh
    assert ssh.endswith(f"-i {Path('~/.ssh/kerfur_backup').expanduser()}")
    assert "--link-dest=../20261225-040000" in cmd
    assert cmd[-2] == f"{bcfg.home / backup.STAGING_DIR}/"
    assert cmd[-1] == f"roo@192.168.88.20:kerfur-backups/{result.snapshot}/"
    assert 0 < kwargs["timeout"] <= bcfg.backup_timeout_sec


def test_a_tampered_last_file_cannot_point_link_dest_elsewhere(bcfg):
    (bcfg.home / backup.LAST_FILE).write_text("../../etc\n")
    rsync = FakeRsync()
    backup.run(bcfg, runner=rsync)
    assert not any(a.startswith("--link-dest") for a in rsync.calls[0][0])


@pytest.mark.parametrize("rsync, expect", [
    (FakeRsync(returncode=255, stderr="noise\nssh: connect to host: No route to host"),
     "rsync exit 255: ssh: connect to host: No route to host"),
    (FakeRsync(raises=subprocess.TimeoutExpired("rsync", 60)), "timed out after 60 s"),
    (FakeRsync(raises=FileNotFoundError("rsync")), "rsync is not installed"),
])
def test_failures_are_reported_not_raised_and_do_not_move_the_last_pointer(bcfg, rsync, expect):
    (bcfg.home / backup.LAST_FILE).write_text("20261225-040000\n")
    result = backup.run(bcfg, runner=rsync)
    assert not result.ok and not result.skipped
    assert result.detail == expect
    assert (bcfg.home / backup.LAST_FILE).read_text().strip() == "20261225-040000"
    assert not (bcfg.home / backup.STAGING_DIR).exists()
    assert backup.last_result(bcfg)["ok"] is False


def test_no_target_is_a_skip(cfg):
    rsync = FakeRsync()
    result = backup.run(cfg, runner=rsync)
    assert result.skipped and not result.ok and rsync.calls == []


def test_damaged_database_is_still_backed_up_raw_and_flagged(bcfg):
    bcfg.memory_db_path.write_bytes(b"this is not a sqlite file" * 100)
    result = backup.run(bcfg, runner=FakeRsync())
    assert result.ok
    assert result.detail.startswith("database copied raw, snapshot failed")
    snap = Path(bcfg.backup_target) / result.snapshot
    assert (snap / "memory.db").read_bytes().startswith(b"this is not a sqlite file")


def test_shutdown_runs_the_backup_last_and_records_it_in_the_marker(bcfg, monkeypatch):
    bcfg.shutdown_local_only = False
    rsync = FakeRsync()
    real_run = backup.run
    monkeypatch.setattr(backup, "run", lambda cfg, reason: real_run(cfg, reason, runner=rsync))
    with TestClient(create_app(bcfg, gateway=FakeGateway())) as client:
        insert_memory(bcfg.memory_db_path, "Rain built her")
        client.post("/shutdown", json={"mode": "halt"})
        report = wait_done(client)
    assert report["steps"][-1]["name"] == "backup" and report["steps"][-1]["ok"]
    marker = read_json(bcfg.home / MARKER_FILE)
    assert marker["backup"]["ok"] and marker["backup"]["reason"] == "shutdown"
    snap = Path(bcfg.backup_target) / marker["backup"]["snapshot"]
    # The snapshot was taken after the affect was written and the marker set.
    assert (snap / "state.json").exists() and (snap / "shutdown.json").exists()
    db = sqlite3.connect(str(snap / "memory.db"))
    assert db.execute("SELECT text FROM memory").fetchall() == [("Rain built her",)]
    db.close()


def test_a_backup_that_fails_does_not_stop_the_shutdown(bcfg, monkeypatch):
    bcfg.shutdown_local_only = False
    rsync = FakeRsync(returncode=12, stderr="rsync: connection unexpectedly closed")
    real_run = backup.run
    monkeypatch.setattr(backup, "run", lambda cfg, reason: real_run(cfg, reason, runner=rsync))
    with TestClient(create_app(bcfg, gateway=FakeGateway())) as client:
        client.post("/shutdown", json={"mode": "halt"})
        report = wait_done(client)
    assert report["phase"] == "done"
    marker = read_json(bcfg.home / MARKER_FILE)
    assert marker["clean"] is True
    assert marker["backup"]["ok"] is False
    assert "connection unexpectedly closed" in marker["backup"]["detail"]
