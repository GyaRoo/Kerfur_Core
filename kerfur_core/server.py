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
     "mode": "default", "ts": 0.0}
        At tick rate, only to peripherals that asked for it in hello.

Unknown message types are ignored in both directions.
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

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from . import __version__
from .affect import AffectEngine
from .config import Config, load
from .consciousness import Consciousness
from .context import ContextAssembler
from .gateway import Gateway
from .store import MemoryStore

log = logging.getLogger("kerfur.server")

STATIC_DIR = Path(__file__).parent / "static"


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

    def __init__(self, cfg: Config, gateway=None):
        self.cfg = cfg
        self.started_ts = time.time()
        self.affect = AffectEngine(cfg.decay_tau_sec, cfg.initial_mode)
        self.store = MemoryStore(cfg.memory_db_path)
        self.context = ContextAssembler(
            cfg.persona_dir, self.store, self.affect,
            core_max_tokens=cfg.core_max_tokens,
            log_full_prompt=cfg.log_full_prompt,
        )
        self.gateway = gateway or Gateway(
            cfg.llm_url, cfg.llm_model, cfg.secrets_file,
            timeout_sec=cfg.llm_timeout_sec, max_tokens=cfg.llm_max_tokens,
        )
        self.consciousness = Consciousness(
            self.context, self.affect, self.gateway, max_nudge=cfg.max_llm_nudge
        )
        self.peripherals: dict[WebSocket, Peripheral] = {}
        # One wake at a time: a second trigger waits for the first reply.
        self.wake_lock = asyncio.Lock()
        self.last_tick_ts: float | None = None
        self.wakes = 0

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
        while True:
            await asyncio.sleep(period)
            now = time.monotonic()
            self.affect.tick(now - last)
            last = now
            self.last_tick_ts = time.time()

            state = {"type": "state", **self.affect.snapshot(), "ts": self.last_tick_ts}
            await self.broadcast(state, only_state_subscribers=True)

            if now >= next_reload:
                next_reload = now + self.cfg.core_reload_sec
                try:
                    self.context.reload_core()
                except Exception as e:  # never let a reload kill the heartbeat
                    log.error("core reload failed: %s", e)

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
        async with self.wake_lock:
            self.wakes += 1
            lucid = await self.consciousness.wake(trigger_type, content, source)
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
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict:
        now = time.time()
        return {
            "version": __version__,
            "uptime_sec": round(now - self.started_ts, 1),
            "affect": self.affect.snapshot(),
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
                       "error": self.store.error, **self.store.counts()},
            "slots": self.context.status(),
        }


def create_app(cfg: Config | None = None, gateway=None) -> FastAPI:
    cfg = cfg or load()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        core = Core(cfg, gateway=gateway)
        app.state.core = core
        task = asyncio.create_task(core.heartbeat())
        log.info("kerfur-core %s up on %s:%s", __version__, cfg.host, cfg.port)
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            core.store.close()

    app = FastAPI(title="kerfur-core", version=__version__, lifespan=lifespan)

    @app.get("/status")
    def status():
        return app.state.core.status()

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
        except WebSocketDisconnect:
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
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
