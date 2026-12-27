"""Affect: canonical PAD state. Decays toward neutral, accepts nudges.

Ported from kerfur_behavior/emotion_engine.py with the maths unchanged. This
is the single owner of her affective state: peripherals send nudges and
render what comes back, they never set it.

No clock in here. The caller passes dt, so tests are deterministic.
"""

from __future__ import annotations

import math


def clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _saturate(current: float, nudge: float) -> float:
    """State-dependent nudge: the effect shrinks as the axis nears a rail."""
    headroom = (1.0 - current) if nudge > 0.0 else (current + 1.0)
    return clamp(current + nudge * headroom)


class AffectEngine:
    def __init__(self, decay_tau_sec: float = 25.0, mode: str = "default"):
        if decay_tau_sec <= 0:
            raise ValueError("decay_tau_sec must be positive")
        self.decay_tau = decay_tau_sec
        self.mode = mode
        self.pleasure = 0.0
        self.arousal = 0.0
        self.dominance = 0.0
        self.last_reason = ""

    def nudge(self, d_pleasure: float = 0.0, d_arousal: float = 0.0,
              d_dominance: float = 0.0, mode_change: str = "",
              reason: str = "") -> None:
        self.pleasure = _saturate(self.pleasure, float(d_pleasure))
        self.arousal = _saturate(self.arousal, float(d_arousal))
        self.dominance = _saturate(self.dominance, float(d_dominance))
        if mode_change:
            self.mode = mode_change
        self.last_reason = reason

    def tick(self, dt: float) -> None:
        """First-order decay toward neutral. Correct at any tick rate."""
        if dt <= 0.0:
            return
        k = math.exp(-dt / self.decay_tau)
        self.pleasure *= k
        self.arousal *= k
        self.dominance *= k

    def restore(self, state: dict, elapsed_sec: float = 0.0) -> None:
        """Load a persisted snapshot, then age it by the time she was off.
        Anything missing or non-finite in the snapshot becomes neutral."""
        def axis(name: str) -> float:
            try:
                x = float(state.get(name, 0.0))
            except (TypeError, ValueError):
                return 0.0
            return clamp(x) if math.isfinite(x) else 0.0

        self.pleasure = axis("pleasure")
        self.arousal = axis("arousal")
        self.dominance = axis("dominance")
        mode = state.get("mode")
        if isinstance(mode, str) and mode:
            self.mode = mode
        self.tick(elapsed_sec)

    def snapshot(self) -> dict:
        return {
            "pleasure": self.pleasure,
            "arousal": self.arousal,
            "dominance": self.dominance,
            "mode": self.mode,
        }
