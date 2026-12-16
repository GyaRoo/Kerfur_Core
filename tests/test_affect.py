import math

import pytest

from kerfur_core.affect import AffectEngine


def test_starts_neutral():
    a = AffectEngine()
    assert a.snapshot() == {"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0,
                            "mode": "default"}


def test_decay_reaches_37_percent_after_one_tau():
    a = AffectEngine(decay_tau_sec=8.0)
    a.nudge(0.5, 0.0, 0.0)
    start = a.pleasure
    a.tick(8.0)
    assert a.pleasure == pytest.approx(start * math.exp(-1))


def test_decay_is_independent_of_tick_rate():
    coarse, fine = AffectEngine(10.0), AffectEngine(10.0)
    for a in (coarse, fine):
        a.nudge(0.4, -0.3, 0.2)
    coarse.tick(5.0)
    for _ in range(500):
        fine.tick(0.01)
    assert fine.pleasure == pytest.approx(coarse.pleasure, rel=1e-9)
    assert fine.arousal == pytest.approx(coarse.arousal, rel=1e-9)


def test_nudge_saturates_near_the_rail():
    a = AffectEngine()
    a.nudge(0.5, 0.0, 0.0)
    assert a.pleasure == pytest.approx(0.5)
    a.nudge(0.5, 0.0, 0.0)          # half of the remaining headroom
    assert a.pleasure == pytest.approx(0.75)
    for _ in range(50):
        a.nudge(1.0, 0.0, 0.0)
    assert a.pleasure <= 1.0


def test_negative_nudge_uses_headroom_to_the_lower_rail():
    a = AffectEngine()
    a.nudge(0.0, -0.5, 0.0)
    assert a.arousal == pytest.approx(-0.5)
    a.nudge(0.0, -0.5, 0.0)
    assert a.arousal == pytest.approx(-0.75)


def test_oversized_nudge_is_clamped():
    a = AffectEngine()
    a.nudge(5.0, -5.0, 0.0)
    assert a.pleasure == 1.0 and a.arousal == -1.0


def test_mode_change_and_empty_mode_keeps_current():
    a = AffectEngine(mode="default")
    a.nudge(mode_change="bonding", reason="cheek")
    assert a.mode == "bonding" and a.last_reason == "cheek"
    a.nudge(0.1, 0.0, 0.0)
    assert a.mode == "bonding"


def test_non_positive_dt_is_a_no_op():
    a = AffectEngine()
    a.nudge(0.5, 0.0, 0.0)
    a.tick(0.0)
    a.tick(-1.0)
    assert a.pleasure == pytest.approx(0.5)


def test_rejects_bad_tau():
    with pytest.raises(ValueError):
        AffectEngine(decay_tau_sec=0.0)
