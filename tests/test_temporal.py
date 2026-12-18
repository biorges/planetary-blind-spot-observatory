import datetime as dt
from planetary_audit.temporal_audit import windows_calendar, windows_original_sliding


def test_calendar_windows_non_overlapping_and_full():
    dates = [f"2025-{m:02d}-15" for m in range(1, 13)]
    usable = set(dates)
    wins = windows_calendar(dates, 14, usable)
    # Jan 1 to Dec 31 = 26 full 14-day windows
    assert len(wins) == 26
    starts = [dt.date.fromisoformat(w["start"]) for w in wins]
    for a, b in zip(starts, starts[1:]):
        assert (b - a).days == 14


def test_sliding_windows_count():
    dates = [f"2025-01-{d:02d}" for d in range(1, 31)]
    wins = windows_original_sliding(dates, 14, set(dates))
    # 30 dates, window of 14 -> last 14 cannot start a full window
    assert len(wins) == 16
    assert all(w["qualifying_obs"] == 1 for w in wins)


def test_blind_window_detected():
    dates = [f"2025-02-{d:02d}" for d in range(1, 29)]
    wins = windows_original_sliding(dates, 14, set())
    assert len(wins) == 14 and all(w["qualifying_obs"] == 0 for w in wins)
