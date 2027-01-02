"""Consciousness: rare, deliberate lucidity.

Ported from kerfur_cognition/consciousness.py. Wakes on a trigger, assembles
the prompt, sends it through the gateway, and returns an utterance plus a
mood nudge. Holds no prompt text beyond the output contract and no provider
knowledge. Fails soft: if the gateway is unreachable she stays an animal.

Context assembly and the nudge both run on the event loop; only the blocking
HTTP call goes to a worker thread, so affect is never touched from two
threads.
"""

from __future__ import annotations

import asyncio
import math
import logging
from dataclasses import dataclass

from .affect import AffectEngine, clamp
from .context import ContextAssembler
from .history import SPEAKER_KERFUR, SPEAKER_OTHER

log = logging.getLogger("kerfur.consciousness")

# Output contract. Kept here and not in voice.md because it is plumbing, not
# character: voice.md constrains what she says, this constrains how the reply
# is parsed.
FORMAT_INSTRUCTION = """Respond ONLY with a JSON object, no other text:
{
  "thinking": "brief private reasoning, not spoken",
  "utterance": "what Kerfur actually says",
  "pleasure": 0.0,
  "arousal": 0.0,
  "dominance": 0.0
}
pleasure/arousal/dominance are small nudges (deltas, roughly -0.4 to +0.4)
describing how this moment shifts her mood."""


@dataclass
class Lucid:
    utterance: str
    thinking: str
    # PAD at the moment she spoke, before her own nudge. Colours delivery.
    pleasure: float
    arousal: float
    dominance: float
    nudge: tuple[float, float, float]
    degraded: bool


def _num(value) -> float:
    """A finite float, or 0.0. NaN in PAD would never decay back out."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) else 0.0


class Consciousness:
    def __init__(self, context: ContextAssembler, affect: AffectEngine, gateway,
                 max_nudge: float = 0.5):
        self.context = context
        self.affect = affect
        self.gateway = gateway
        self.max_nudge = abs(max_nudge)
        self.last_failure = ""

    async def wake(self, trigger_type: str, content: str, source: str) -> Lucid | None:
        log.info("woken [%s] from %s: %s", trigger_type, source, content)

        ctx = self.context.assemble(f"What woke you: [{trigger_type}] {content}",
                                    recall_query=content)
        if ctx.degraded:
            # A degraded prompt is still a prompt; the log says why the
            # answer might be off.
            log.warning("context degraded (hashes=%s)", "/".join(ctx.slot_hashes))

        # Recorded after the prompt is built (the trigger is already in it as
        # "What woke you") and before the call, so what she heard is kept
        # even if she cannot answer.
        self.context.store.add_turn(SPEAKER_OTHER, content, source=source,
                                    kind=trigger_type)

        user_text = ctx.volatile_suffix + "\n\n" + FORMAT_INSTRUCTION
        try:
            result = await asyncio.to_thread(
                self.gateway.call, ctx.cacheable_prefix, user_text
            )
        except Exception as e:
            self.last_failure = f"{type(e).__name__}: {e}"
            log.warning("gateway call failed (%s); staying a creature", self.last_failure)
            return None
        self.last_failure = ""

        before = self.affect.snapshot()
        # The prompt asks for small deltas; nothing made the model comply
        # until this clamp.
        m = self.max_nudge
        nudge = tuple(
            clamp(_num(result.get(axis, 0.0)), -m, m)
            for axis in ("pleasure", "arousal", "dominance")
        )
        self.affect.nudge(*nudge, reason="consciousness (lucid)")

        utterance = str(result.get("utterance", "") or "")
        thinking = str(result.get("thinking", "") or "")
        log.info("[thinking: %s]", thinking)
        log.info('Kerfur says: "%s"', utterance)
        self.context.store.add_turn(SPEAKER_KERFUR, utterance, kind="lucid")
        return Lucid(
            utterance=utterance,
            thinking=thinking,
            pleasure=before["pleasure"],
            arousal=before["arousal"],
            dominance=before["dominance"],
            nudge=nudge,
            degraded=ctx.degraded,
        )
