"""Shared prediction code for the API, the dashboard scenario page and the tests.

One place builds the feature row and applies the model, so the dashboard and the API can never disagree.
No Streamlit or FastAPI imports here, so it can be tested alone.

Model files (written by train_final.py) live in ./model:
    model.joblib   {"k2": {"model": ..., "iso": ...}, "k4": {...}}
    meta.json      feature names, training medians, train types, risk thresholds, scikit-learn version
    stations.csv   one row per station with the station-level features
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

NUM_COLS = [
    "delay_min", "hour", "hour_sin", "hour_cos", "dow", "is_weekend", "is_long",
    "n_sched_next30", "n_prev30", "n_late_prev30", "late_share_prev30", "n_nbr_late_prev30",
    "n_nbr", "st_stops_per_day", "st_mean_delay",
]
NET_COLS = ["net_late_share_30", "net_late_share_180", "net_primary_60", "net_primary_180"]
STATION_COLS = ["n_nbr", "st_stops_per_day", "st_mean_delay"]
TARGETS = {"k2": "cascade_k2", "k4": "cascade_k4"}
DEFAULT_MODEL_DIR = Path(__file__).parent / "model"


def design_matrix(df: pd.DataFrame, type_groups: list[str]) -> pd.DataFrame:
    """Feature matrix in the exact column order the model was trained on."""
    X = df[NUM_COLS + NET_COLS].astype(float).copy()
    for t in type_groups:
        X[f"type_{t}"] = (df["type_grp"] == t).astype(float)
    return X


def add_derived(row: dict) -> dict:
    """Features computed from other inputs: clock encoding, weekend flag, late share."""
    row = dict(row)
    row["hour_sin"] = float(np.sin(2 * np.pi * row["hour"] / 24))
    row["hour_cos"] = float(np.cos(2 * np.pi * row["hour"] / 24))
    row["is_weekend"] = int(row["dow"] >= 5)
    n_prev = row.get("n_prev30", 0) or 0
    row["late_share_prev30"] = (row.get("n_late_prev30", 0) / n_prev) if n_prev else 0.0
    return row


class Predictor:
    def __init__(self, models: dict, meta: dict, stations: pd.DataFrame):
        self.models, self.meta, self.stations = models, meta, stations
        self.type_groups: list[str] = meta["type_groups"]
        self.medians: dict = meta["medians"]
        self._by_eva = stations.set_index("eva") if len(stations) else stations

    @classmethod
    def load(cls, model_dir: Optional[Path | str] = None) -> "Predictor":
        d = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        meta = json.loads((d / "meta.json").read_text())
        models = joblib.load(d / "model.joblib")
        stations = pd.read_csv(d / "stations.csv", dtype={"eva": str})
        return cls(models, meta, stations)

    # -- inputs -> one feature row ------------------------------------------------------------
    def feature_row(self, inputs: dict) -> pd.DataFrame:
        """Fill everything the caller did not give with training medians, then derive the rest."""
        row = {c: self.medians[c] for c in NUM_COLS + NET_COLS if c in self.medians}
        eva = inputs.get("eva")
        if eva is not None and len(self.stations) and str(eva) in self._by_eva.index:
            for c in STATION_COLS:
                row[c] = float(self._by_eva.loc[str(eva), c])
        row.update({k: v for k, v in inputs.items() if k in NUM_COLS + NET_COLS and v is not None})
        for required in ("delay_min", "hour", "dow"):  # no median fallback for these three
            if inputs.get(required) is None:
                raise ValueError(f"missing input: {required}")
        ttype = inputs.get("train_type") or "other"
        if ttype not in self.type_groups:
            ttype = "other"
        row["type_grp"] = ttype
        if inputs.get("is_long") is None:
            row["is_long"] = int(self.meta.get("is_long_by_type", {}).get(ttype, 0))
        row = add_derived(row)
        return pd.DataFrame([row])

    # -- prediction ---------------------------------------------------------------------------
    def predict(self, inputs: dict) -> dict:
        X = design_matrix(self.feature_row(inputs), self.type_groups)
        out: dict = {}
        for k, pack in self.models.items():
            raw = float(pack["model"].predict_proba(X)[0, 1])
            cal = float(pack["iso"].predict([raw])[0])
            out[f"p_{k}_raw"], out[f"p_{k}"] = round(raw, 4), round(cal, 4)
        out["band"] = self.band(out["p_k2"])
        out["base_rate_k2"] = self.meta.get("base_rate_k2")
        return out

    def band(self, p_k2: float) -> str:
        t = self.meta.get("thresholds_k2", {})
        if p_k2 >= t.get("high", 1.1):
            return "high"
        if p_k2 >= t.get("elevated", 1.1):
            return "elevated"
        return "normal"


def save_artifacts(models: dict, meta: dict, stations: pd.DataFrame, out_dir: Path | str) -> None:
    """Write model.joblib, meta.json and stations.csv (used by train_final.py and by the tests)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, d / "model.joblib", compress=3)
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    stations.to_csv(d / "stations.csv", index=False)
