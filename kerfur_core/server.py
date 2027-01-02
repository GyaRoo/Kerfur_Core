"""Core service: one WebSocket for peripherals, a status endpoint, a talk page.

Peripheral protocol v0 (JSON over /ws). It is a superset of what the
Kerferface hub already carries, so the existing talk page works unchanged.

  Up (peripheral -> core)
    {"type": "hello", "id": "...", "kind": "robot|web|...",
     "capabilities": ["text", "face", ...], "wants": ["state"]}
        Optional. Without it the peripheral is anonymous and gets no state.
    {"type": "address", "text": "..."}
        Typed or spoken words. Wakes consciousness.
    {"type": "wake", "trigger_type": "...", "content": "...", "source": "..."}
        Any other consciousness trigger.
    {"type": "nudge", "d_pleasure": 0.0, "d_arousal": 0.0, "d_dominance": 0.0,
     "mode_change": "", "reason": "..."}
        A PAD delta from a body reflex (touch and so on).

  Down (core -> peripheral)
    {"type": "say", "text": "...", "kind": "lucid",
     "pleasure": 0.0, "arousal": 0.0, "dominance": 0.0}
        To everyone. PAD is her state when she spoke.
    {"type": "heard", "text": "...", "source": "..."}
        To everyone except the sender, so all text views show one stream.
    {"type": "quiet", "reason": "..."}
        To the sender only: she was woken but could not answer.
    {"type": "state", "pleasure": 0.0, "arousal": 0.0, "dominance": 0.0,
     "mode": "default", "wake_state": "awake", "ts": 0.0}
        At tick rate, only to peripherals that asked for it in hello.
        wake_state is "awake" or "shutting_down".

Unknown message types are ignored in both directions.

Shutdown: POST /shutdown {"mode": "service|reboot|halt"} or SIGTERM starts
the sequence in shutdown.py. Peripherals get a last state and then
{"type": "quiet", "reason": "shutdown"} before their sockets close.
"""

from __future__ import annotations

import asyncio
import math
import json
import logging
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from . import __version__, backup, shutdown
from .affect import AffectEngine
from .config import Config, load
from .consciousness import Consciousness
from .context import ContextAssembler
from .gateway import Gateway
from .memory import MemoryWriter
from .state import MARKER_FILE, STATE_FILE, write_json_atomic
from .store import MemoryStore

log = logging.getLogger("kerfur.server")

STATIC_DIR = Path(__file__).parent / "static"
LOOPBACK = {"127.0.0.1", "::1"}


@dataclass
class Peripheral:
    ws: WebSocket
    id: str = "anonymous"
    kind: str = "unknown"
    capabilities: list[str] = field(default_factory=list)
    wants_state: bool = False
    connected_ts: float = field(default_factory=time.time)


def _num(value) -> float:
    """A finite float, or 0.0. NaN in PAD would never decay back out."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) else 0.0


class Core:
    """Everything the service holds. One instance per process."""

    def __init__(self, cfg: Config, gateway=None, memory_gateway=None):
        self.cfg = cfg
        self.started_ts = time.time()
        self.affect = AffectEngine(cfg.decay_tau_sec, cfg.initial_mode)
        self.store = MemoryStore(cfg.memory_db_path)
        self.context = ContextAssembler(
            cfg.persona_dir, self.store, self.affect,
            core_max_tokens=cfg.core_max_tokens,
            log_full_prompt=cfg.log_full_prompt,
            history_max_turns=cfg.history_max_turns,
            history_max_tokens=cfg.history_max_tokens,
            history_gap_sec=cfg.history_gap_sec,
            recall_max_items=cfg.recall_max_items,
            recall_max_tokens=cfg.recall_max_tokens,
        )
        self.gateway = gateway or Gateway(
            cfg.llm_url, cfg.llm_model, cfg.secrets_file,
            timeout_sec=cfg.llm_timeout_sec, max_tokens=cfg.llm_max_tokens,
        )
        self.consciousness = Consciousness(
            self.context, self.affect, self.gateway, max_nudge=cfg.max_llm_nudge
        )
        # The memory writer has its own gateway: its own model alias and a
        # larger reply budget. When a test injects only `gateway`, the
        # writer stays off rather than borrow a stand-in meant for replies.
        if memory_gateway is None and gateway is None:
            memory_gateway = Gateway(
                cfg.llm_url, cfg.memory_model or cfg.llm_model, cfg.secrets_file,
                timeout_sec=cfg.llm_timeout_sec, max_tokens=cfg.memory_max_tokens,
            )
        self.memory_gateway = memory_gateway
        self.memory = MemoryWriter(
            self.store, memory_gateway,
            min_turns=cfg.memory_min_turns, quiet_sec=cfg.memory_quiet_sec,
            max_wait_sec=cfg.memory_max_wait_sec,
            max_batch_turns=cfg.memory_max_batch_turns,
            max_per_batch=cfg.memory_max_per_batch, retry_sec=cfg.memory_retry_sec,
        )
        self.memory_task: asyncio.Task | None = None
        self.peripherals: dict[WebSocket, Peripheral] = {}
        # One wake at a time: a second trigger waits for the first reply.
        self.wake_lock = asyncio.Lock()
        self.last_tick_ts: float | None = None
        self.wakes = 0

        # Persistence and shutdown.
        self.state_path = cfg.home / STATE_FILE
        self.marker_path = cfg.home / MARKER_FILE
        self.wake_state = "awake"              # or "shutting_down"
        self.wake_tasks: set[asyncio.Task] = set()
        self.heartbeat_task: asyncio.Task | None = None
        self.shutdown_task: asyncio.Task | None = None
        self.shutdown_report: dict | None = None
        self.shutdown_done = False
        self.on_exit = None                    # called when the sequence is done
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_stop = shutdown.recover(self)

    # ------------------------------------------------------------------
    # Outbound
    # ------------------------------------------------------------------

    async def _send(self, p: Peripheral, payload: dict) -> None:
        try:
            await p.ws.send_text(json.dumps(payload))
        except Exception as e:
            log.info("dropping %s (%s): %s", p.id, p.kind, e)
            self.peripherals.pop(p.ws, None)

    async def broadcast(self, payload: dict, *, skip: Peripheral | None = None,
                        only_state_subscribers: bool = False) -> None:
        targets = [
            p for p in list(self.peripherals.values())
            if p is not skip and (p.wants_state or not only_state_subscribers)
        ]
        if targets:
            await asyncio.gather(*(self._send(p, payload) for p in targets))

    # ------------------------------------------------------------------
    # Heartbeat
    # ------------------------------------------------------------------

    async def heartbeat(self) -> None:
        """Decay affect and publish state at tick rate; reload core memory
        on its slower period. Runs for the life of the process."""
        period = 1.0 / self.cfg.tick_rate_hz
        last = time.monotonic()
        next_reload = last + self.cfg.core_reload_sec
        next_persist = last + self.cfg.state_persist_sec
        next_memory = last + self.cfg.memory_check_sec
        while True:
            await asyncio.sleep(period)
            now = time.monotonic()
            self.affect.tick(now - last)
            last = now
            self.last_tick_ts = time.time()

            state = {"type": "state", **self.affect.snapshot(),
                     "wake_state": self.wake_state, "ts": self.last_tick_ts}
            await self.broadcast(state, only_state_subscribers=True)

            if now >= next_reload:
                next_reload = now + self.cfg.core_reload_sec
                try:
                    self.context.reload_core()
                except Exception as e:  # never let a reload kill the heartbeat
                    log.error("core reload failed: %s", e)

            if now >= next_persist:
                # An unclean stop loses at most this much affect.
                next_persist = now + self.cfg.state_persist_sec
                try:
                    shutdown.persist_affect(self)
                except OSError as e:
                    log.error("affect persist failed: %s", e)

            if now >= next_memory:
                next_memory = now + self.cfg.memory_check_sec
                try:
                    self.start_memory_batch()
                except Exception as e:  # never let the writer kill the heartbeat
                    log.error("memory check failed: %s", e)

    # ------------------------------------------------------------------
    # Inbound
    # ------------------------------------------------------------------

    async def on_message(self, p: Peripheral, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")

        if self.wake_state != "awake":
            # Shutting down: nothing new is taken in. Someone still talking
            # to her is told why she does not answer.
            if kind in ("address", "wake"):
                await self._send(p, {"type": "quiet", "reason": "shutdown"})
            return

        if kind == "hello":
            p.id = str(msg.get("id") or p.id)[:64]
            p.kind = str(msg.get("kind") or p.kind)[:32]
            caps = msg.get("capabilities") or []
            p.capabilities = [str(c)[:32] for c in caps][:32] if isinstance(caps, list) else []
            wants = msg.get("wants") or []
            p.wants_state = isinstance(wants, list) and "state" in wants
            log.info("hello from %s (%s) caps=%s state=%s",
                     p.id, p.kind, p.capabilities, p.wants_state)

        elif kind == "address":
            text = str(msg.get("text", "")).strip()[: self.cfg.max_address_chars]
            if text:
                await self.broadcast({"type": "heard", "text": text, "source": p.id}, skip=p)
                await self._wake(p, "address", text, p.id if p.id != "anonymous" else "user")

        elif kind == "wake":
            content = str(msg.get("content", "")).strip()[: self.cfg.max_address_chars]
            if content:
                await self._wake(
                    p,
                    str(msg.get("trigger_type") or "event")[:32],
                    content,
                    str(msg.get("source") or p.id)[:64],
                )

        elif kind == "nudge":
            self.affect.nudge(
                _num(msg.get("d_pleasure")),
                _num(msg.get("d_arousal")),
                _num(msg.get("d_dominance")),
                mode_change=str(msg.get("mode_change") or "")[:32],
                reason=str(msg.get("reason") or p.id)[:120],
            )
        # Anything else is ignored.

    async def _wake(self, p: Peripheral, trigger_type: str, content: str, source: str) -> None:
        if self.wake_state != "awake":
            await self._send(p, {"type": "quiet", "reason": "shutdown"})
            return
        # Registered before the first await, so the shutdown sequence sees
        # every wake that got past the check above.
        task = asyncio.current_task()
        self.wake_tasks.add(task)
        try:
            async with self.wake_lock:
                self.wakes += 1
                lucid = await self.consciousness.wake(trigger_type, content, source)
        finally:
            self.wake_tasks.discard(task)
        if lucid is None:
            await self._send(p, {
                "type": "quiet",
                "reason": self.consciousness.last_failure or "no reply",
            })
            return
        if not lucid.utterance:
            return
        await self.broadcast({
            "type": "say",
            "text": lucid.utterance,
            "kind": "lucid",
            "pleasure": lucid.pleasure,
            "arousal": lucid.arousal,
            "dominance": lucid.dominance,
        })

    # ------------------------------------------------------------------
    # Memory writer
    # ------------------------------------------------------------------

    def start_memory_batch(self, force: bool = False) -> str:
        """Start a memory batch in the background if one is due (or if
        forced). Returns why it started, or "" if it did not.

        It never runs while she is mid-reply or shutting down: a wake takes
        priority over bookkeeping, and shutdown makes no model calls.
        """
        if self.wake_state != "awake" or self.wake_tasks or self.memory.running:
            return ""
        reason = "manual" if force else self.memory.due()
        if not reason or not self.memory.enabled:
            return ""
        self.memory_task = asyncio.create_task(self.memory.run(reason))
        return reason

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def request_shutdown(self, mode: str = "service", reason: str = "") -> bool:
        """Start the shutdown sequence. Returns False if it is already
        running; the first request's mode stands.

        This is the single entry point: POST /shutdown, SIGTERM and (later)
        her own shutdown tool all call it. Must run on the event loop.
        """
        if self.shutdown_report is not None:
            return False
        self.wake_state = "shutting_down"
        self.shutdown_report = {
            "mode": mode if mode in shutdown.MODES else "service",
            "reason": reason[:120],
            "requested_ts": time.time(),
            "phase": "admit",
            "steps": [],
            "backup": None,
        }
        self.shutdown_task = asyncio.create_task(shutdown.run(self))
        return True

    def finalize(self) -> None:
        """Last resort for an exit that did not go through the sequence
        (the lifespan ending on its own): keep her state, close the store,
        leave a clean marker. No peripherals are told and no backup runs."""
        if self.shutdown_done:
            return
        self.shutdown_done = True
        for name, action in (
            ("persist", lambda: shutdown.persist_affect(self)),
            ("checkpoint", self.store.checkpoint),
            ("close", self.store.close),
            ("marker", lambda: write_json_atomic(self.marker_path, {
                "clean": True, "ts": time.time(), "version": __version__,
                "mode": "service", "reason": "lifespan ended",
                "steps": [], "backup": None,
            })),
        ):
            try:
                action()
            except Exception as e:
                log.error("finalize %s failed: %s", name, e)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict:
        now = time.time()
        return {
            "version": __version__,
            "uptime_sec": round(now - self.started_ts, 1),
            "affect": self.affect.snapshot(),
            "wake_state": self.wake_state,
            "last_nudge_reason": self.affect.last_reason,
            "heartbeat": {
                "rate_hz": self.cfg.tick_rate_hz,
                "last_tick_ts": self.last_tick_ts,
            },
            "peripherals": [
                {"id": p.id, "kind": p.kind, "capabilities": p.capabilities,
                 "wants_state": p.wants_state,
                 "connected_sec": round(now - p.connected_ts, 1)}
                for p in self.peripherals.values()
            ],
            "gateway": self.gateway.status() if hasattr(self.gateway, "status") else {},
            "wakes": self.wakes,
            "memory": {"ok": self.store.ok, "path": str(self.store.path),
                       "error": self.store.error, **self.store.counts(),
                       "search": self.store.fts},
            "memory_writer": self.memory.status(),
            "recall": {"in_last_prompt": self.context.last_recall},
            "slots": self.context.status(),
            "conversation": {**self.store.conversation_counts(),
                             "in_last_prompt": self.context.last_history_turns},
            "last_stop": self.last_stop,
            "shutdown": self.shutdown_report,
            "backup": {"target": self.cfg.backup_target,
                       "last": backup.last_result(self.cfg)},
        }


def create_app(cfg: Config | None = None, gateway=None, on_exit=None,
               memory_gateway=None) -> FastAPI:
    """on_exit is called once the shutdown sequence has finished; main()
    passes the function that stops the server. gateway and memory_gateway
    are for tests: stand-ins for the reply model and the extraction model."""
    cfg = cfg or load()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        core = Core(cfg, gateway=gateway, memory_gateway=memory_gateway)
        app.state.core = core
        core.loop = asyncio.get_running_loop()
        core.on_exit = on_exit
        core.heartbeat_task = asyncio.create_task(core.heartbeat())
        log.info("kerfur-core %s up on %s:%s", __version__, cfg.host, cfg.port)
        try:
            yield
        finally:
            # Normally the shutdown sequence has already done all of this.
            if core.shutdown_task is not None:
                with suppress(asyncio.CancelledError, Exception):
                    await core.shutdown_task
            core.heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await core.heartbeat_task
            core.finalize()

    app = FastAPI(title="kerfur-core", version=__version__, lifespan=lifespan)

    @app.get("/status")
    def status():
        return app.state.core.status()

    @app.post("/shutdown")
    async def request_shutdown(request: Request):
        core: Core = app.state.core
        client = request.client.host if request.client else ""
        if cfg.shutdown_local_only and client not in LOOPBACK:
            return JSONResponse({"accepted": False, "error": "local requests only"},
                                status_code=403)
        try:
            body = await request.json()
        except Exception:
            body = {}
        mode = body.get("mode", "service") if isinstance(body, dict) else "service"
        if mode not in shutdown.MODES:
            return JSONResponse({"accepted": False, "error": f"unknown mode '{mode}'"},
                                status_code=400)
        reason = str(body.get("reason") or f"request from {client}") if isinstance(body, dict) else ""
        started = core.request_shutdown(mode, reason)
        return JSONResponse({"accepted": started, "mode": core.shutdown_report["mode"]},
                            status_code=202)

    @app.post("/memory/run")
    async def memory_run(request: Request):
        """Run a memory batch now, without waiting for the quiet period.
        Answers when the batch is done."""
        core: Core = app.state.core
        client = request.client.host if request.client else ""
        if cfg.shutdown_local_only and client not in LOOPBACK:
            return JSONResponse({"ok": False, "detail": "local requests only"},
                                status_code=403)
        if not core.memory.enabled:
            return JSONResponse({"ok": False, "detail": "memory writer is switched off"})
        if not core.start_memory_batch(force=True):
            return JSONResponse({"ok": False, "detail": "busy: mid-reply, shutting down, "
                                                        "or a batch is already running"})
        return JSONResponse(await core.memory_task)

    @app.get("/")
    @app.get("/talk")
    def talk():
        return FileResponse(STATIC_DIR / "talk.html")

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        core: Core = app.state.core
        await websocket.accept()
        p = Peripheral(ws=websocket)
        core.peripherals[websocket] = p
        log.info("peripheral connected, %d total", len(core.peripherals))
        # Each message is handled in its own task, so a wake waiting on the
        # LLM does not stop this socket's nudges from being read.
        pending: set[asyncio.Task] = set()
        try:
            while True:
                raw = await websocket.receive_text()
                t = asyncio.create_task(core.on_message(p, raw))
                pending.add(t)
                t.add_done_callback(pending.discard)
        except (WebSocketDisconnect, RuntimeError):
            # RuntimeError: the shutdown sequence closed this socket.
            pass
        finally:
            core.peripherals.pop(websocket, None)
            log.info("peripheral %s gone, %d remain", p.id, len(core.peripherals))

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load()
    server: uvicorn.Server | None = None

    def stop_server() -> None:
        if server is not None:
            server.should_exit = True

    app = create_app(cfg, on_exit=stop_server)

    class CoreServer(uvicorn.Server):
        """uvicorn would close every socket on SIGTERM before our code ran.
        The first signal starts the shutdown sequence instead, and the
        sequence stops the server when it is done. A second signal is
        uvicorn's own immediate exit."""

        def handle_exit(self, sig, frame):
            core = getattr(app.state, "core", None)
            if core is None or core.shutdown_report is not None:
                super().handle_exit(sig, frame)
                return
            core.loop.call_soon_threadsafe(
                core.request_shutdown, "service", f"signal {sig}")

    server = CoreServer(uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="info"))
    server.run()


if __name__ == "__main__":
    main()
