import asyncio
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kerfur_core import cli
from kerfur_core.server import create_app
from kerfur_core.state import MARKER_FILE, STATE_FILE, read_json

from conftest import FakeGateway, insert_memory
from test_server import until


@pytest.fixture
def scfg(cfg):
    """Server config for shutdown tests: the test client is not loopback."""
    cfg.shutdown_local_only = False
    cfg.shutdown_inflight_sec = 0.3
    return cfg


def wait_done(client, limit=5.0):
    end = time.time() + limit
    while time.time() < end:
        report = client.get("/status").json()["shutdown"]
        if report and report["phase"] == "done":
            return report
        time.sleep(0.02)
    raise AssertionError("shutdown did not finish")


class SlowGateway(FakeGateway):
    def __init__(self, delay):
        super().__init__()
        self.delay = delay

    def call(self, system_text, user_text):
        time.sleep(self.delay)
        return super().call(system_text, user_text)


# ----------------------------------------------------------------------
# The sequence
# ----------------------------------------------------------------------

def test_sequence_runs_every_step_in_order_and_leaves_a_clean_marker(scfg):
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        r = client.post("/shutdown", json={"mode": "halt", "reason": "test"})
        assert r.status_code == 202 and r.json() == {"accepted": True, "mode": "halt"}
        report = wait_done(client)
    names = [s["name"] for s in report["steps"]]
    assert names == ["admit", "notify", "drain", "persist", "database", "marker", "backup"]
    assert all(s["ok"] for s in report["steps"][:-1])
    marker = read_json(scfg.home / MARKER_FILE)
    assert marker["clean"] is True and marker["mode"] == "halt"
    # No backup target in the test config: skipped, said so, did not block.
    assert marker["backup"]["skipped"] is True
    assert "backup_target" in marker["backup"]["detail"]


def test_peripherals_get_final_state_then_quiet_then_the_socket_closes(scfg):
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "id": "head", "kind": "robot", "wants": ["state"]})
            until(ws, "state")
            client.post("/shutdown", json={"mode": "service"})
            seen = []
            with pytest.raises(Exception):   # the server closes the socket
                for _ in range(200):
                    seen.append(ws.receive_json())
    quiet_at = next(i for i, m in enumerate(seen) if m["type"] == "quiet")
    assert seen[quiet_at] == {"type": "quiet", "reason": "shutdown"}
    last_state = [m for m in seen[:quiet_at] if m["type"] == "state"][-1]
    assert last_state["wake_state"] == "shutting_down"
    assert seen[quiet_at + 1:] == []         # nothing after the goodbye


def test_new_wakes_are_refused_while_shutting_down(scfg):
    gw = FakeGateway()
    app = create_app(scfg, gateway=gw)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            app.state.core.wake_state = "shutting_down"   # step 1, held open
            ws.send_json({"type": "nudge", "d_pleasure": 0.9})
            ws.send_json({"type": "address", "text": "hello?"})
            assert until(ws, "quiet") == {"type": "quiet", "reason": "shutdown"}
            affect = client.get("/status").json()["affect"]
    assert gw.seen == []
    assert affect["pleasure"] == 0.0


def test_a_reply_in_progress_is_allowed_to_finish(scfg):
    scfg.shutdown_inflight_sec = 2.0
    with TestClient(create_app(scfg, gateway=SlowGateway(0.3))) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "goodnight"})
            time.sleep(0.1)                   # she is mid-reply
            client.post("/shutdown", json={"mode": "service"})
            say = until(ws, "say")
        report = wait_done(client)
    assert say["text"] == "mrrp."
    drain = next(s for s in report["steps"] if s["name"] == "drain")
    assert drain["detail"] == "1 finished, 0 cancelled"


def test_a_reply_that_takes_too_long_is_cancelled_and_shutdown_continues(scfg):
    scfg.shutdown_inflight_sec = 0.2
    with TestClient(create_app(scfg, gateway=SlowGateway(1.5))) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "tell me a long story"})
            time.sleep(0.1)
            client.post("/shutdown", json={"mode": "service"})
            report = wait_done(client)
    drain = next(s for s in report["steps"] if s["name"] == "drain")
    assert drain["detail"] == "0 finished, 1 cancelled"
    assert read_json(scfg.home / MARKER_FILE)["clean"] is True


def test_second_request_does_not_restart_or_change_the_mode(scfg):
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        first = client.post("/shutdown", json={"mode": "reboot"}).json()
        second = client.post("/shutdown", json={"mode": "halt"}).json()
        wait_done(client)
    assert first == {"accepted": True, "mode": "reboot"}
    assert second == {"accepted": False, "mode": "reboot"}


def test_endpoint_rejects_remote_callers_and_unknown_modes(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        # Default config: the test client's address is not loopback.
        assert client.post("/shutdown", json={"mode": "halt"}).status_code == 403
        assert client.get("/status").json()["wake_state"] == "awake"
    cfg.shutdown_local_only = False
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        assert client.post("/shutdown", json={"mode": "explode"}).status_code == 400
        assert client.get("/status").json()["shutdown"] is None


def test_a_failing_step_is_recorded_and_the_rest_still_run(scfg, monkeypatch):
    app = create_app(scfg, gateway=FakeGateway())
    with TestClient(app) as client:
        def boom():
            raise sqlite3.OperationalError("disk I/O error")
        monkeypatch.setattr(app.state.core.store, "checkpoint", boom)
        client.post("/shutdown", json={"mode": "service"})
        report = wait_done(client)
    by_name = {s["name"]: s for s in report["steps"]}
    assert by_name["database"]["ok"] is False
    assert "disk I/O error" in by_name["database"]["detail"]
    assert by_name["marker"]["ok"] is True
    assert app.state.core.store.db is None       # closed even though the checkpoint failed


def test_database_is_checkpointed_so_the_file_stands_alone(scfg):
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        insert_memory(scfg.memory_db_path, "Rain built her")
        client.post("/shutdown", json={"mode": "service"})
        wait_done(client)
    wal = Path(str(scfg.memory_db_path) + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    db = sqlite3.connect(str(scfg.memory_db_path))
    assert db.execute("SELECT text FROM memory").fetchall() == [("Rain built her",)]
    db.close()


# ----------------------------------------------------------------------
# Start-up counterpart
# ----------------------------------------------------------------------

def test_first_start_then_clean_stop_then_clean_start(scfg):
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        assert client.get("/status").json()["last_stop"] == {"kind": "first_start"}
        assert not (scfg.home / MARKER_FILE).exists()
        client.post("/shutdown", json={"mode": "halt"})
        wait_done(client)
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        last = client.get("/status").json()["last_stop"]
        # Consumed on start, so a crash from here on reads as unclean.
        assert not (scfg.home / MARKER_FILE).exists()
    assert last["kind"] == "clean" and last["mode"] == "halt"
    assert last["backup"]["skipped"] is True


def test_missing_marker_means_unclean_and_the_database_is_checked(scfg):
    scfg.state_persist_sec = 0.05
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        time.sleep(0.3)                       # periodic persist has run
        assert (scfg.home / STATE_FILE).exists()
    os.remove(scfg.home / MARKER_FILE)        # what a power cut leaves behind
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        last = client.get("/status").json()["last_stop"]
    assert last["kind"] == "unclean"
    assert last["quick_check"] == "ok"


def test_affect_and_mode_survive_a_restart_and_age_by_the_time_off(scfg):
    scfg.decay_tau_sec = 100.0
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "nudge", "d_pleasure": 0.8, "mode_change": "bonding"})
            time.sleep(0.1)
        client.post("/shutdown", json={"mode": "service"})
        wait_done(client)
    saved = read_json(scfg.home / STATE_FILE)
    assert 0.75 < saved["pleasure"] <= 0.8 and saved["mode"] == "bonding"

    # Pretend she was off for one time constant.
    saved["ts"] -= 100.0
    (scfg.home / STATE_FILE).write_text(json.dumps(saved))
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        s = client.get("/status").json()
    assert s["affect"]["mode"] == "bonding"
    assert s["affect"]["pleasure"] == pytest.approx(saved["pleasure"] * 0.3679, rel=0.05)
    assert 99.0 < s["last_stop"]["off_sec"] < 110.0


def test_state_from_the_future_is_restored_without_decay(scfg):
    (scfg.home / STATE_FILE).write_text(json.dumps(
        {"pleasure": 0.5, "arousal": "junk", "dominance": 7, "mode": "", "ts": time.time() + 3600}))
    app = create_app(scfg, gateway=FakeGateway())
    with TestClient(app) as client:
        s = client.get("/status").json()
    assert s["last_stop"]["off_sec"] == 0.0
    assert 0.45 < s["affect"]["pleasure"] <= 0.5
    assert s["affect"]["arousal"] == 0.0
    assert s["affect"]["dominance"] <= 1.0
    assert s["affect"]["mode"] == "default"


def test_corrupt_state_file_starts_her_neutral_and_counts_as_unclean(scfg):
    (scfg.home / STATE_FILE).write_text("{not json")
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        s = client.get("/status").json()
    assert s["affect"]["pleasure"] == 0.0
    assert s["last_stop"]["kind"] == "unclean"


def test_exit_without_the_sequence_still_saves_state_and_marks_clean(scfg):
    with TestClient(create_app(scfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "nudge", "d_arousal": 0.6})
            time.sleep(0.1)
    marker = read_json(scfg.home / MARKER_FILE)
    assert marker["clean"] is True and marker["reason"] == "lifespan ended"
    assert read_json(scfg.home / STATE_FILE)["arousal"] > 0.4


# ----------------------------------------------------------------------
# The real process: SIGTERM and the kerfurshutdown command
# ----------------------------------------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live(home):
    """A real kerfur-core process on a free port."""
    port = free_port()
    (home / "core.toml").write_text(
        f'host = "127.0.0.1"\nport = {port}\n'
        'llm_url = "http://127.0.0.1:9/v1/chat/completions"\n'
        "shutdown_inflight_sec = 0.5\n")
    env = {**os.environ, "KERFUR_HOME": str(home)}
    proc = subprocess.Popen([sys.executable, "-m", "kerfur_core.server"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(base + "/status", timeout=0.5).read()
            break
        except OSError:
            time.sleep(0.05)
    else:
        proc.kill()
        raise AssertionError("server did not start:\n" + proc.stdout.read())
    yield proc, base, home, env
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=5)


def test_sigterm_runs_the_sequence_before_the_sockets_close(live):
    proc, base, home, _ = live
    from websockets.sync.client import connect
    with connect(base.replace("http", "ws") + "/ws") as ws:
        ws.send(json.dumps({"type": "hello", "id": "head", "kind": "robot"}))
        time.sleep(0.1)
        proc.send_signal(signal.SIGTERM)
        got = []
        try:
            while True:
                got.append(json.loads(ws.recv(timeout=5)))
        except Exception:
            pass
    assert {"type": "quiet", "reason": "shutdown"} in got
    assert proc.wait(timeout=10) == 0
    marker = read_json(home / MARKER_FILE)
    assert marker["clean"] is True and marker["reason"].startswith("signal")
    assert [s["name"] for s in marker["steps"]][-1] == "backup"


def test_kerfurshutdown_service_mode_stops_the_core_and_reports(live, monkeypatch, capsys):
    proc, base, home, env = live
    monkeypatch.setenv("KERFUR_HOME", str(home))
    called = []
    monkeypatch.setattr(cli, "_host_action", lambda a: called.append(a) or 0)
    assert cli.main(["--service"]) == 0
    out = capsys.readouterr().out
    assert proc.wait(timeout=10) == 0
    assert called == []                       # the host is left alone
    assert "shutdown started (mode: service)" in out
    for name in ("notify", "drain", "persist", "database", "marker"):
        assert f"[ok  ] {name}" in out
    assert "backup: skipped (no backup_target configured)" in out
    assert out.rstrip().endswith("core stopped")


def test_kerfurshutdown_default_is_halt_and_the_host_action_comes_last(live, monkeypatch, capsys):
    proc, base, home, env = live
    monkeypatch.setenv("KERFUR_HOME", str(home))
    order = []

    def host(action):
        order.append((action, proc.poll()))   # was the core already gone?
        return 0

    monkeypatch.setattr(cli, "_host_action", host)
    assert cli.main([]) == 0
    assert order and order[0][0] == "poweroff"
    assert read_json(home / MARKER_FILE)["mode"] == "halt"
    proc.wait(timeout=10)


def test_kerfurshutdown_when_the_core_is_not_running(home, monkeypatch, capsys):
    monkeypatch.setenv("KERFUR_HOME", str(home))
    (home / "core.toml").write_text(f"port = {free_port()}\n")
    called = []
    monkeypatch.setattr(cli, "_host_action", lambda a: called.append(a) or 0)
    assert cli.main(["--service"]) == 1
    assert cli.main(["--reboot"]) == 0
    assert called == ["reboot"]
    assert "nothing to save" in capsys.readouterr().out
