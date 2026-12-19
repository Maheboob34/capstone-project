"""Train the final model, log it with MLflow and save the files the API and the dashboard load.

Same model as in the progress reports: scikit-learn gradient boosting on the features known at the moment
of the delay (including the network stress features), isotonic calibration fitted on the validation period.
Splits: train to 30 April 2026, validation May and June, test July to September.

Input : events_features_v2.parquet (script 10)
Output: rail-cascade-monitor/model/ (model.joblib, meta.json, stations.csv) and ./mlruns (MLflow)
Run in Google Colab (one "# %%" block per cell), from the folder that contains rail-cascade-monitor/:
    !pip install -q mlflow
Then view the runs:  !mlflow ui  (locally) or read the printed table.
Paste the printed output of block 3 back into the chat.
"""

# %% 0. Load and build the feature matrix
import os
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, "rail-cascade-monitor")
from predictor import NET_COLS, NUM_COLS, STATION_COLS, TARGETS, design_matrix, save_artifacts  # noqa: E402

try:
    import mlflow
except ImportError:  # the script still trains and saves without MLflow
    mlflow = None
    print("mlflow is not installed: run  !pip install -q mlflow  to track the runs")

OUT = "rail-cascade-monitor/model"
df = pd.read_parquet("events_features_v2.parquet").sort_values("actual_time").reset_index(drop=True)
tr, va, te = (df["split"] == s for s in ("train", "val", "test"))
type_groups = sorted(df["type_grp"].unique())
X = design_matrix(df, type_groups)
medians = X[tr].median()
X = X.fillna(medians)
print(X.shape, "features;", int(tr.sum()), "train /", int(va.sum()), "val /", int(te.sum()), "test events")

# %% 1. Train, calibrate and evaluate (logged to MLflow)
PARAMS = dict(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
    l2_regularization=2.0, early_stopping=True, n_iter_no_change=20, random_state=0,
)
if mlflow:
    mlflow.set_experiment("rail-cascade-monitor")
    run = mlflow.start_run(run_name=time.strftime("final-%Y%m%d-%H%M"))
    mlflow.log_params({**PARAMS, "n_features": X.shape[1], "sklearn": sklearn.__version__,
                       "train_events": int(tr.sum()), "val_events": int(va.sum()), "test_events": int(te.sum())})

models, rows = {}, []
for k, target in TARGETS.items():
    y = df[target].astype(int)
    gb = HistGradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr])
    pv, pt = gb.predict_proba(X[va])[:, 1], gb.predict_proba(X[te])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, y[va])
    pc = iso.predict(pt)
    models[k] = {"model": gb, "iso": iso}
    for name, p in (("raw", pt), ("calibrated", pc)):
        m = {
            f"{k}_{name}_pr_auc": average_precision_score(y[te], p),
            f"{k}_{name}_roc_auc": roc_auc_score(y[te], p),
            f"{k}_{name}_brier": brier_score_loss(y[te], np.clip(p, 0, 1)),
        }
        rows.append({"target": k, "version": name, **{key.split(f"{k}_{name}_")[1]: v for key, v in m.items()}})
        if mlflow:
            mlflow.log_metrics(m)
print(pd.DataFrame(rows).round(4).to_string(index=False))

# %% 2. Risk bands: "high" = the 10% of validation delays with the highest calibrated risk, "elevated" = top 30%
pv2 = models["k2"]["iso"].predict(models["k2"]["model"].predict_proba(X[va])[:, 1])
thresholds = {"high": float(np.quantile(pv2, 0.90)), "elevated": float(np.quantile(pv2, 0.70))}
base_rate = float(df.loc[tr, "cascade_k2"].mean())
is_long_by_type = df.groupby("type_grp")["is_long"].agg(lambda s: int(s.mode().iloc[0])).to_dict()

meta = {
    "type_groups": type_groups,
    "feature_names": list(X.columns),
    "medians": {c: float(medians[c]) for c in NUM_COLS + NET_COLS if c in medians.index},
    "is_long_by_type": {k: int(v) for k, v in is_long_by_type.items()},
    "thresholds_k2": thresholds,
    "base_rate_k2": round(base_rate, 4),
    "sklearn_version": sklearn.__version__,
    "trained": time.strftime("%Y-%m-%d"),
}
stations = (
    df.groupby("eva")
    .agg(station_name=("station_name", "first"), **{c: (c, "median") for c in STATION_COLS})
    .reset_index()
)
try:  # coordinates for the map, if script 11 has been run
    geo = pd.read_parquet("stations_geo.parquet")[["eva", "lat", "lon"]]
    stations = stations.merge(geo, on="eva", how="left")
except FileNotFoundError:
    pass
save_artifacts(models, meta, stations, OUT)
if mlflow:
    mlflow.log_artifacts(OUT, artifact_path="model")
    mlflow.end_run()
print("saved", sorted(os.listdir(OUT)), "| thresholds:", {k: round(v, 3) for k, v in thresholds.items()})

# %% 3. Check: reload the saved files and predict one real test event
from predictor import Predictor  # noqa: E402

pred = Predictor.load(OUT)
i = df.index[te][0]
ex = df.loc[i]
print("event:", ex["station_name"], ex["actual_time"], "| delay", ex["delay_min"], "min")
print(pred.predict({"eva": str(ex["eva"]), "delay_min": float(ex["delay_min"]), "hour": int(ex["hour"]),
                    "dow": int(ex["dow"]), "train_type": ex["type_grp"],
                    **{c: float(ex[c]) for c in ("n_sched_next30", "n_prev30", "n_late_prev30", "n_nbr_late_prev30") + tuple(NET_COLS)}}))
direct = {k: float(models[k]["iso"].predict([models[k]["model"].predict_proba(X.loc[[i]])[0, 1]])[0]) for k in models}
print("direct model output (should match p_k2 and p_k4):", {k: round(v, 4) for k, v in direct.items()})
