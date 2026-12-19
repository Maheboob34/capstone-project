import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predictor import NET_COLS, NUM_COLS, Predictor, add_derived, design_matrix, save_artifacts  # noqa: E402


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """A small model trained on synthetic data, saved the same way train_final.py saves the real one."""
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame(
        {
            "delay_min": rng.integers(10, 90, n),
            "hour": rng.integers(0, 24, n),
            "dow": rng.integers(0, 7, n),
            "is_long": rng.integers(0, 2, n),
            "n_sched_next30": rng.integers(0, 15, n),
            "n_prev30": rng.integers(0, 15, n),
            "n_late_prev30": rng.integers(0, 6, n),
            "n_nbr_late_prev30": rng.integers(0, 10, n),
            "n_nbr": rng.integers(1, 8, n),
            "st_stops_per_day": rng.uniform(20, 800, n),
            "st_mean_delay": rng.uniform(1, 8, n),
            "type_grp": rng.choice(["ICE", "RE", "RB", "other"], n),
        }
    )
    for c in NET_COLS:
        df[c] = rng.uniform(0, 1, n)
    df = pd.DataFrame([add_derived(r) for r in df.to_dict("records")]).assign(type_grp=df["type_grp"].values)
    p = 1 / (1 + np.exp(-(df["st_stops_per_day"] / 300 + df["n_sched_next30"] / 8 - 2.5)))
    groups = sorted(df["type_grp"].unique())
    X = design_matrix(df, groups)
    models = {}
    for k, shift in (("k2", 0.0), ("k4", -1.0)):
        y = rng.random(n) < 1 / (1 + np.exp(-(np.log(p / (1 - p)) + shift)))
        gb = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X, y)
        raw = gb.predict_proba(X)[:, 1]
        models[k] = {"model": gb, "iso": IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)}
    meta = {
        "type_groups": groups,
        "medians": {c: float(X[c].median()) for c in NUM_COLS + NET_COLS},
        "is_long_by_type": {"ICE": 1, "RE": 0, "RB": 0, "other": 0},
        "thresholds_k2": {"high": 0.6, "elevated": 0.3},
        "base_rate_k2": 0.16,
        "trained": "test",
    }
    stations = pd.DataFrame(
        {"eva": ["8011160", "8098160"], "station_name": ["Berlin Hbf", "Kleinstadt"],
         "n_nbr": [6, 2], "st_stops_per_day": [700.0, 40.0], "st_mean_delay": [4.0, 2.0]}
    )
    d = tmp_path_factory.mktemp("model")
    save_artifacts(models, meta, stations, d)
    return d


@pytest.fixture(scope="session")
def predictor(model_dir):
    return Predictor.load(model_dir)
