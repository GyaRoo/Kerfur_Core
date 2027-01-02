import time

import pytest
from fastapi.testclient import TestClient

from kerfur_core.server import create_app

from conftest import FakeGateway, insert_memory


def until(ws, wanted, limit=50):
    """Read messages until one of the wanted type arrives."""
    for _ in range(limit):
        msg = ws.receive_json()
        if msg.get("type") == wanted:
            return msg
    raise AssertionError(f"no '{wanted}' message within {limit} messages")


def test_address_wakes_her_and_the_reply_comes_back(cfg):
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "hello kerfur"})
            say = until(ws, "say")
    assert say["text"] == "mrrp."
    assert say["kind"] == "lucid"
    system_text, user_text = gw.seen[0]
    assert "test fixture cat" in system_text
    assert "What woke you: [address] hello kerfur" in user_text
    assert "Respond ONLY with a JSON object" in user_text


def test_hub_style_client_without_hello_works(cfg):
    """The existing talk page never sends hello; it must still get replies
    and must not be sent state."""
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "hi"})
            first = ws.receive_json()
    assert first["type"] == "say"


def test_reply_nudges_affect_and_the_nudge_is_clamped(cfg):
    gw = FakeGateway(reply={"utterance": "!", "pleasure": 9.0, "arousal": -9.0,
                            "dominance": "junk"})
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "boo"})
            say = until(ws, "say")
            affect = client.get("/status").json()["affect"]
    # PAD on the utterance is her state before her own nudge.
    assert say["pleasure"] == 0.0
    # 9.0 clamped to max_llm_nudge (0.5), then decaying.
    assert 0.3 < affect["pleasure"] <= 0.5
    assert -0.5 <= affect["arousal"] < -0.3
    assert affect["dominance"] == 0.0


def test_gateway_failure_is_soft_and_reported_to_the_sender(cfg):
    gw = FakeGateway(error=ConnectionError("litellm down"))
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "anyone?"})
            quiet = until(ws, "quiet")
            ok = client.get("/status").status_code
    assert "litellm down" in quiet["reason"]
    assert ok == 200


def test_body_nudge_moves_pad_and_mode(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "id": "head", "kind": "robot",
                          "capabilities": ["face", "touch"], "wants": ["state"]})
            ws.send_json({"type": "nudge", "d_pleasure": 0.4, "d_arousal": -0.2,
                          "mode_change": "bonding", "reason": "touch cheek_l"})
            for _ in range(50):
                state = until(ws, "state")
                if state["mode"] == "bonding":
                    break
            status = client.get("/status").json()
    assert state["pleasure"] > 0.2 and state["arousal"] < 0.0
    assert status["last_nudge_reason"] == "touch cheek_l"
    assert status["peripherals"][0]["id"] == "head"
    assert status["peripherals"][0]["wants_state"] is True


def test_affect_decays_while_nothing_happens(cfg):
    cfg.decay_tau_sec = 0.2
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "nudge", "d_pleasure": 0.5})
            time.sleep(0.1)
            early = client.get("/status").json()["affect"]["pleasure"]
            time.sleep(1.0)
            late = client.get("/status").json()["affect"]["pleasure"]
    assert 0.0 < late < early < 0.5
    assert late < 0.02


def test_one_stream_other_peripherals_see_what_was_typed_and_the_reply(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as web, client.websocket_connect("/ws") as robot:
            web.send_json({"type": "hello", "id": "web-1", "kind": "web"})
            robot.send_json({"type": "hello", "id": "head", "kind": "robot"})
            time.sleep(0.05)
            web.send_json({"type": "address", "text": "good girl"})
            heard = until(robot, "heard")
            say_robot = until(robot, "say")
            say_web = until(web, "say")
    assert heard == {"type": "heard", "text": "good girl", "source": "web-1"}
    assert say_robot["text"] == say_web["text"] == "mrrp."


def test_wake_message_and_input_cap(cfg):
    cfg.max_address_chars = 10
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "wake", "trigger_type": "event",
                          "content": "x" * 100, "source": "home_assistant"})
            until(ws, "say")
    assert "[event] " + "x" * 10 + "\n" in gw.seen[0][1]
    assert "x" * 11 not in gw.seen[0][1]


def test_garbage_is_ignored(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        with client.websocket_connect("/ws") as ws:
            ws.send_text("not json")
            ws.send_text("[1,2,3]")
            ws.send_json({"type": "lookAt", "x": 0.1, "y": 0.2})
            ws.send_json({"type": "nudge", "d_pleasure": "nan-ish"})
            ws.send_text('{"type": "nudge", "d_pleasure": NaN, "d_arousal": Infinity}')
            ws.send_json({"type": "address", "text": "   "})
            ws.send_json({"type": "address", "text": "still alive?"})
            assert until(ws, "say")["text"] == "mrrp."
            affect = client.get("/status").json()["affect"]
    assert affect["pleasure"] == affect["pleasure"]      # not NaN
    assert abs(affect["arousal"]) <= 1.0


def test_core_memory_row_reaches_the_prompt_after_reload(cfg):
    gw = FakeGateway()
    with TestClient(create_app(cfg, gateway=gw)) as client:
        insert_memory(cfg.memory_db_path, "Rain built her")
        time.sleep(0.3)            # core_reload_sec is 0.05 in the test config
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "address", "text": "who made you"})
            until(ws, "say")
        status = client.get("/status").json()
    assert "- Rain built her" in gw.seen[0][0]
    assert status["memory"] == {"ok": True, "path": str(cfg.memory_db_path),
                                "error": "", "total": 1, "core": 1, "auto": 0,
                                "search": True}


def test_status_shape_and_talk_page(cfg):
    with TestClient(create_app(cfg, gateway=FakeGateway())) as client:
        time.sleep(0.1)
        s = client.get("/status").json()
        page = client.get("/talk")
    assert set(s) >= {"version", "uptime_sec", "affect", "heartbeat", "peripherals",
                      "gateway", "wakes", "memory", "slots"}
    assert s["heartbeat"]["last_tick_ts"] is not None
    assert s["slots"]["identity"]["ok"] is True
    assert page.status_code == 200 and "Talk to Kerfur" in page.text
