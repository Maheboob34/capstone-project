import numpy as np
import pandas as pd

from logic import alert_stats, busiest_day, hourly_summary, pct, reliability, station_summary, window_events


def make_events():
    t = pd.to_datetime(
        ["2026-07-01 08:05", "2026-07-01 08:40", "2026-07-01 09:10", "2026-07-02 08:00", "2026-07-02 22:30"]
    )
    df = pd.DataFrame(
        {
            "event_id": range(5),
            "actual_time": t,
            "eva": ["a", "a", "b", "a", "b"],
            "station_name": ["A", "A", "B", "A", "B"],
            "lat": [52.0, 52.0, 51.0, 52.0, 51.0],
            "lon": [13.0, 13.0, 10.0, 13.0, 10.0],
            "p2": [0.9, 0.2, 0.7, 0.1, 0.4],
            "y2": [True, False, True, False, False],
        }
    )
    df["day"] = df["actual_time"].dt.date
    return df


def test_window_events_filters_day_and_hours():
    ev = make_events()
    w = window_events(ev, pd.Timestamp("2026-07-01").date(), (8, 8))
    assert list(w["event_id"]) == [0, 1]


def test_busiest_day():
    assert busiest_day(make_events()) == pd.Timestamp("2026-07-01").date()


def test_alert_stats_counts():
    ev = make_events()
    s = alert_stats(ev, "p2", "y2", 0.5)
    assert (s["events"], s["alerts"], s["cascades"], s["hits"]) == (5, 2, 2, 2)
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["base_rate"] == 0.4


def test_alert_stats_with_no_alerts_is_nan_not_error():
    s = alert_stats(make_events(), "p2", "y2", 0.99)
    assert s["alerts"] == 0 and np.isnan(s["precision"])


def test_station_summary_one_row_per_station():
    s = station_summary(make_events(), "p2", "y2")
    assert set(s["station_name"]) == {"A", "B"}
    assert s.loc[s["station_name"] == "A", "events"].iloc[0] == 3


def test_hourly_summary_has_24_hours():
    h = hourly_summary(make_events(), "y2")
    assert len(h) == 24 and h["events"].sum() == 5


def test_reliability_bins_are_ordered():
    rng = np.random.default_rng(1)
    p = rng.random(2000)
    df = pd.DataFrame({"p": p, "y": rng.random(2000) < p})
    r = reliability(df, "p", "y", bins=5)
    assert len(r) == 5 and r["predicted"].is_monotonic_increasing
    assert (r["predicted"] - r["actual"]).abs().max() < 0.1


def test_pct_formats_nan_as_dash():
    assert pct(0.456) == "46%" and pct(float("nan")) == "–"
