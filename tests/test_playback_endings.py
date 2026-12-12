"""CPU checks for the Gait and Climb player counters."""

from types import SimpleNamespace

import torch

from go2w_nav.terrain_free_loco.evaluation.playback_endings import PlaybackEndings


def record(stats, *, timeout=False, contact=False, tilt=None, other=False):
    # Climb disables bad_orientation entirely.
    terms = {"time_out": timeout, "base_contact": contact, "other": other}
    if tilt is not None:
        terms["bad_orientation"] = tilt
    manager = SimpleNamespace(
        active_terms=list(terms),
        get_term=lambda name: torch.tensor([terms[name]]),
        time_outs=torch.tensor([timeout]),
        terminated=torch.tensor([bool(contact or tilt or other)]),
    )
    return stats.record(torch.tensor([int(any(terms.values()))]), manager)


def test_climb_timeouts_and_platform_contact():
    stats = PlaybackEndings()
    assert not record(stats)
    for _ in range(6):
        assert record(stats, timeout=True)
    assert stats.timeouts == 6 and stats.falls == 0
    assert record(stats, contact=True)
    assert stats.metadata() == dict(
        terminations=7, timeouts=6, falls=1, other_terminations=0, base_contact=1, bad_orientation=0
    )
    assert "Timeouts 6" in stats.label()
    assert "terminations=7 timeouts=6 falls=1" in stats.summary()


def test_gait_overlapping_flags_count_one_end_and_prioritize_failure():
    stats = PlaybackEndings()
    record(stats, tilt=True)
    record(stats, timeout=True, contact=True, tilt=True)
    record(stats, timeout=True, other=True)
    record(stats, other=True)
    assert stats.metadata() == dict(
        terminations=4, timeouts=0, falls=2, other_terminations=2, base_contact=1, bad_orientation=2
    )
