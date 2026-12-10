# Input data: download from Google Drive (skipped when a verified copy is already in data/raw/)
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DRIVE_FILE_ID = "1XCsq8vA2_DoUWkLB-088ymQ6dglIOKAy"
DRIVE_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_FILE_ID}&export=download&confirm=t"
RAW_CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
EXPECTED_SHA256 = "749c90d720360a4215bb15345526073c079ba4cc95e3fa558796d083f85fce9e"

if RAW_CSV.exists():
    INPUT_SOURCE = "already in data/raw/, download skipped"
else:
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DRIVE_URL, timeout=120) as _response:
        _content = _response.read()
    if b"<html" in _content[:1000].lower():
        raise RuntimeError("Google Drive returned a web page, not the CSV. Share the file as 'Anyone with the link'.")
    RAW_CSV.write_bytes(_content)
    INPUT_SOURCE = "downloaded from Google Drive"

if hashlib.sha256(RAW_CSV.read_bytes()).hexdigest() != EXPECTED_SHA256:
    raise ValueError(f"Unexpected contents in {RAW_CSV.name}. Delete it and run again to download a fresh copy.")

raw_data = pd.read_csv(RAW_CSV, keep_default_na=False, na_values=[""])

DESCRIPTION = """Task 3: LSTM for next-hour traffic volume, with explainability.

Problem
    Given the last 24 hours of traffic (plus calendar and weather), predict the
    volume in the next hour. This is a short-term forecast, which is what a
    sequence model is good at, and it is different from Task 1 (which has no
    access to recent volume).

Windows
    A window is only used when its 25 timestamps (24 inputs + target) are
    consecutive hours. The raw data has gaps, including a 10-month hole in
    2014-15, and bridging them would teach the model nonsense.

Comparisons on the same test windows
    * persistence (next hour = this hour)
    * seasonal naive (next hour = same hour yesterday)
    * gradient boosting with lag features (also the SHAP surrogate)

Explainability
    SHAP's TreeExplainer cannot open an LSTM. So SHAP is applied to the
    gradient-boosting model trained on the SAME windows with the same
    information (lags 1-3, lag 24, 24-hour mean, next-hour calendar/weather).
    The LSTM itself is checked with permutation importance by feature, so we
    can see whether both models lean on the same inputs. SHAP is also run on
    the Task 1 champion-type models (volume and proxy risk).

    python 02_models/deep_learning.py [--epochs 60]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from torch import nn  # noqa: E402

from trafficml import config, data, evaluation, plotting, tracking  # noqa: E402
from trafficml.features import build_features  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

import mlflow  # noqa: E402

logger = logging.getLogger(__name__)

WINDOW = 24
SEQ_FEATURES = ["volume", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "weather_severity", "temp_z"]
NEXT_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend",
                 "weather_severity", "temp_z", "rain_log", "is_low_visibility"]


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def hourly_frame(table: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    feats = build_features(table)
    frame = pd.DataFrame({
        "date_time": table["date_time"].to_numpy(),
        "split": table["split"].to_numpy(),
        "traffic_volume": table["traffic_volume"].to_numpy(dtype=float),
    })
    for col in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend",
                "weather_severity", "rain_log", "is_low_visibility"):
        frame[col] = feats[col].to_numpy(dtype=float)
    frame["weather_severity"] = frame["weather_severity"] / 3.0
    frame["volume"] = (frame["traffic_volume"] - scaler["vol_mean"]) / scaler["vol_std"]
    frame["temp_z"] = ((table["temp"].to_numpy() - 273.15) - scaler["temp_mean"]) / scaler["temp_std"]
    frame["hour"] = feats["hour"].to_numpy()
    return frame


def make_windows(frame: pd.DataFrame):
    times = frame["date_time"].to_numpy()
    step = np.timedelta64(1, "h")
    contiguous = np.zeros(len(frame), dtype=bool)
    gaps_ok = np.r_[False, (times[1:] - times[:-1]) == step]
    # run length of consecutive hourly steps ending at each row
    run = np.zeros(len(frame), dtype=int)
    for i in range(1, len(frame)):
        run[i] = run[i - 1] + 1 if gaps_ok[i] else 0
    contiguous = run >= WINDOW
    targets = np.where(contiguous)[0]

    seq = frame[SEQ_FEATURES].to_numpy(dtype=np.float32)
    nxt = frame[NEXT_FEATURES].to_numpy(dtype=np.float32)
    X_seq = np.stack([seq[t - WINDOW:t] for t in targets])
    X_next = nxt[targets]
    y = frame["volume"].to_numpy(dtype=np.float32)[targets]
    meta = frame.iloc[targets][["date_time", "split", "traffic_volume", "hour"]].reset_index(drop=True)
    vol = frame["traffic_volume"].to_numpy()
    meta["lag1"] = vol[targets - 1]
    meta["lag2"] = vol[targets - 2]
    meta["lag3"] = vol[targets - 3]
    meta["lag24"] = vol[targets - 24]
    meta["mean24"] = np.array([vol[t - 24:t].mean() for t in targets])
    dropped = len(frame) - len(targets)
    logger.warning("Built %d windows; %d hours could not be targets (fewer than 24 unbroken hours before them)",
                   len(targets), dropped)
    return X_seq, X_next, y, meta


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class TrafficLSTM(nn.Module):
    def __init__(self, n_seq: int, n_next: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_next, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, seq, nxt):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], nxt], dim=1)).squeeze(1)


def predict(model, X_seq, X_next, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_seq), batch):
            out.append(model(torch.from_numpy(X_seq[i:i + batch]), torch.from_numpy(X_next[i:i + batch])).numpy())
    return np.concatenate(out)


def train_lstm(X_seq, X_next, y, masks, epochs: int, scaler: dict):
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    torch.set_num_threads(2)
    model = TrafficLSTM(X_seq.shape[2], X_next.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss(delta=1.0)

    tr = np.where(masks["train"])[0]
    va = masks["valid"]
    history, best_state, best_mae, patience = [], None, np.inf, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(tr)
        total = 0.0
        for i in range(0, len(order), 256):
            idx = order[i:i + 256]
            optimiser.zero_grad()
            loss = loss_fn(model(torch.from_numpy(X_seq[idx]), torch.from_numpy(X_next[idx])), torch.from_numpy(y[idx]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += loss.item() * len(idx)
        val_pred = predict(model, X_seq[va], X_next[va]) * scaler["vol_std"] + scaler["vol_mean"]
        val_mae = float(np.mean(np.abs(val_pred - (y[va] * scaler["vol_std"] + scaler["vol_mean"]))))
        sched.step(val_mae)
        history.append({"epoch": epoch, "train_loss": total / len(tr), "val_mae": val_mae})
        logger.info("epoch %2d: train loss %.4f, validation MAE %.1f", epoch, total / len(tr), val_mae)
        if val_mae < best_mae - 0.5:
            best_mae, best_state, patience = val_mae, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 5:
                logger.info("Early stopping after epoch %d (best validation MAE %.1f)", epoch, best_mae)
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), time.perf_counter() - start


# ---------------------------------------------------------------------------
# Surrogate and SHAP
# ---------------------------------------------------------------------------
def surrogate_frame(meta: pd.DataFrame, X_next: np.ndarray) -> pd.DataFrame:
    frame = meta[["lag1", "lag2", "lag3", "lag24", "mean24"]].copy()
    names = {"hour_sin": "next_hour_sin", "hour_cos": "next_hour_cos", "dow_sin": "next_dow_sin",
             "dow_cos": "next_dow_cos", "is_holiday": "next_is_holiday", "is_weekend": "next_is_weekend",
             "weather_severity": "next_weather_severity", "temp_z": "next_temp_z", "rain_log": "next_rain_log",
             "is_low_visibility": "next_low_visibility"}
    for i, col in enumerate(NEXT_FEATURES):
        frame[names[col]] = X_next[:, i]
    return frame


def shap_plots(model, X: pd.DataFrame, title: str, stem: str, max_display: int = 12) -> pd.DataFrame:
    sample = X.sample(min(1500, len(X)), random_state=config.SEED)
    explainer = shap.TreeExplainer(model)
    values = explainer(sample)
    if values.values.ndim == 3:  # some classifiers return one slice per class
        values = values[:, :, 1]

    plt.figure()
    shap.plots.beeswarm(values, max_display=max_display, show=False, plot_size=(8, 5))
    plt.title(title)
    plotting.save(plt.gcf(), config.FIGURE_DIR / f"{stem}_beeswarm.png")

    importance = pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(values.values).mean(axis=0)})
    importance = importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.to_csv(config.RESULTS_DIR / f"{stem}_importance.csv", index=False)
    return importance, explainer, values, sample


def waterfall(explainer, X_row: pd.DataFrame, title: str, stem: str) -> None:
    values = explainer(X_row)
    if values.values.ndim == 3:
        values = values[:, :, 1]
    plt.figure()
    shap.plots.waterfall(values[0], max_display=10, show=False)
    plt.title(title, fontsize=10)
    plotting.save(plt.gcf(), config.FIGURE_DIR / f"{stem}_waterfall.png")


def lstm_permutation_importance(model, X_seq, X_next, y_true, scaler, repeats: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    base = np.mean(np.abs(predict(model, X_seq, X_next) * scaler["vol_std"] + scaler["vol_mean"] - y_true))
    rows = []
    for j, name in enumerate(SEQ_FEATURES):
        rises = []
        for _ in range(repeats):
            shuffled = X_seq.copy()
            shuffled[:, :, j] = shuffled[rng.permutation(len(shuffled)), :, j]
            mae = np.mean(np.abs(predict(model, shuffled, X_next) * scaler["vol_std"] + scaler["vol_mean"] - y_true))
            rises.append(mae - base)
        rows.append({"feature": f"past_{name}", "mae_increase": float(np.mean(rises))})
    for j, name in enumerate(NEXT_FEATURES):
        rises = []
        for _ in range(repeats):
            shuffled = X_next.copy()
            shuffled[:, j] = shuffled[rng.permutation(len(shuffled)), j]
            mae = np.mean(np.abs(predict(model, X_seq, shuffled) * scaler["vol_std"] + scaler["vol_mean"] - y_true))
            rises.append(mae - base)
        rows.append({"feature": f"next_{name}", "mae_increase": float(np.mean(rises))})
    return pd.DataFrame(rows).sort_values("mae_increase", ascending=False).reset_index(drop=True)


def explain_task1_models(table: pd.DataFrame) -> dict:
    """SHAP on the Task 1 gradient-boosting models (volume and proxy risk)."""
    test = table[table["split"] == "test"]
    X = build_features(test)
    out = {}
    reg = joblib.load(config.ARTIFACT_DIR / "regressor_hist_gradient_boosting.joblib")
    imp, _, _, _ = shap_plots(reg, X, "Task 1 volume model (gradient boosting): SHAP", "t3_shap_task1_volume")
    out["task1_volume_top"] = imp.head(8).to_dict("records")

    clf = joblib.load(config.ARTIFACT_DIR / "classifier_hist_gradient_boosting.joblib")
    imp, explainer, _, _ = shap_plots(clf, X, "Task 1 proxy-risk model (gradient boosting): SHAP (log-odds)",
                                      "t3_shap_task1_risk")
    out["task1_risk_top"] = imp.head(8).to_dict("records")
    # One local explanation: a snowy weekday morning in the test year
    pick = test[(test["weather_main"] == "Snow") & (test["date_time"].dt.hour == 8)
                & (test["date_time"].dt.dayofweek < 5)].head(1)
    if len(pick):
        waterfall(explainer, build_features(pick),
                  f"Why {pick['date_time'].iloc[0]:%a %d %b %Y %H:%M} (snow) is flagged high-risk",
                  "t3_shap_task1_risk_example")
        out["risk_example"] = str(pick["date_time"].iloc[0])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    config.ensure_dirs()

    results = ResultsFile(HERE / "deep_learning_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    table = data.load_model_table(raw=raw_data)
    audit = json.loads((config.RESULTS_DIR / "data_audit.json").read_text())
    train_rows = table[table["split"] == "train"]
    scaler = {
        "vol_mean": float(train_rows["traffic_volume"].mean()),
        "vol_std": float(train_rows["traffic_volume"].std()),
        "temp_mean": float((train_rows["temp"] - 273.15).mean()),
        "temp_std": float((train_rows["temp"] - 273.15).std()),
        "window": WINDOW, "seq_features": SEQ_FEATURES, "next_features": NEXT_FEATURES,
    }
    frame = hourly_frame(table, scaler)
    X_seq, X_next, y, meta = make_windows(frame)
    masks = {s: (meta["split"] == s).to_numpy() for s in ("train", "valid", "test")}
    logger.info("Windows per split: %s", {k: int(v.sum()) for k, v in masks.items()})

    # LSTM
    model, history, lstm_seconds = train_lstm(X_seq, X_next, y, masks, args.epochs, scaler)
    te = masks["test"]
    actual = meta.loc[te, "traffic_volume"].to_numpy()
    lstm_pred = predict(model, X_seq[te], X_next[te]) * scaler["vol_std"] + scaler["vol_mean"]

    # Surrogate (same windows, trained on train+valid like Task 1)
    S = surrogate_frame(meta, X_next)
    trval = masks["train"] | masks["valid"]
    start = time.perf_counter()
    surrogate = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=config.SEED)
    surrogate.fit(S[trval], meta.loc[trval, "traffic_volume"])
    gbm_seconds = time.perf_counter() - start
    gbm_pred = surrogate.predict(S[te])

    comparison = pd.DataFrame([
        {"model": "persistence (last hour)", **evaluation.regression_metrics(actual, meta.loc[te, "lag1"])},
        {"model": "seasonal naive (same hour yesterday)", **evaluation.regression_metrics(actual, meta.loc[te, "lag24"])},
        {"model": "gradient boosting + lags (SHAP surrogate)", **evaluation.regression_metrics(actual, gbm_pred),
         "train_seconds": gbm_seconds},
        {"model": "LSTM (24-hour window)", **evaluation.regression_metrics(actual, lstm_pred),
         "train_seconds": lstm_seconds},
    ])
    comparison.to_csv(config.RESULTS_DIR / "t3_next_hour_comparison.csv", index=False)
    history.to_csv(config.RESULTS_DIR / "t3_lstm_history.csv", index=False)
    for _, r in comparison.iterrows():
        logger.info("Next-hour test: %-42s MAE %6.1f  R2 %.3f", r["model"], r["mae"], r["r2"])

    # Save model
    torch.save(model.state_dict(), config.ARTIFACT_DIR / "lstm_traffic.pt")
    (config.ARTIFACT_DIR / "lstm_scaler.json").write_text(json.dumps(scaler, indent=2))
    joblib.dump(surrogate, config.ARTIFACT_DIR / "next_hour_gbm_surrogate.joblib")
    logger.info("Saved LSTM weights, scaler and surrogate to 02_models/artifacts")

    # Figures
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(history["epoch"], history["val_mae"], marker="o", ms=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (veh/h)")
    ax.set_title("LSTM training curve")
    plotting.save(fig, config.FIGURE_DIR / "t3_lstm_training_curve.png")

    week = ((meta.loc[te, "date_time"] >= "2018-03-05") & (meta.loc[te, "date_time"] < "2018-03-12")).to_numpy()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    times = meta.loc[te, "date_time"].to_numpy()[week]
    ax.plot(times, actual[week], color="black", lw=1.4, label="actual")
    ax.plot(times, lstm_pred[week], lw=1.2, label="LSTM")
    ax.plot(times, meta.loc[te, "lag24"].to_numpy()[week], lw=1, ls="--", label="same hour yesterday")
    ax.set_title("Next-hour forecasts, 5-11 March 2018")
    ax.set_ylabel("Vehicles/hour")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    plotting.save(fig, config.FIGURE_DIR / "t3_lstm_sample_week.png")

    # Explainability
    surrogate_imp, explainer, _, _ = shap_plots(surrogate, S[te], "Next-hour surrogate (gradient boosting): SHAP",
                                                "t3_shap_next_hour")
    snowy = np.where(te)[0][np.argmax((meta.loc[te, "hour"].to_numpy() == 8) & (S.loc[te, "next_weather_severity"].to_numpy() == 1.0))]
    waterfall(explainer, S.iloc[[snowy]], f"Next-hour forecast for {meta.loc[snowy, 'date_time']:%a %d %b %Y %H:%M}",
              "t3_shap_next_hour_example")
    perm = lstm_permutation_importance(model, X_seq[te], X_next[te], actual, scaler)
    perm.to_csv(config.RESULTS_DIR / "t3_lstm_permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = perm.head(12)[::-1]
    ax.barh(top["feature"], top["mae_increase"], color=plotting.PALETTE[1])
    ax.set_xlabel("Rise in test MAE when the feature is shuffled (veh/h)")
    ax.set_title("LSTM permutation importance")
    plotting.save(fig, config.FIGURE_DIR / "t3_lstm_permutation_importance.png")
    task1 = explain_task1_models(table)

    summary = {
        "windows": {k: int(v.sum()) for k, v in masks.items()},
        "comparison": comparison.to_dict("records"),
        "epochs_run": int(len(history)),
        "surrogate_shap_top": surrogate_imp.head(8).to_dict("records"),
        "lstm_permutation_top": perm.head(8).to_dict("records"),
        **task1,
    }
    (config.RESULTS_DIR / "t3_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    tracking.init()
    with tracking.run(config.EXPERIMENT_DEEP, "lstm-next-hour-volume", tracking.standard_tags(audit["data_sha256"])):
        mlflow.set_tag("torch", torch.__version__)
        mlflow.log_params({"window": WINDOW, "hidden": 64, "lr": 2e-3, "batch": 256, "loss": "huber",
                           "max_epochs": args.epochs, "epochs_run": len(history)})
        lstm_row = comparison.iloc[3]
        mlflow.log_metrics({"test_mae": lstm_row["mae"], "test_rmse": lstm_row["rmse"], "test_r2": lstm_row["r2"],
                            "best_val_mae": float(history["val_mae"].min()), "train_seconds": lstm_seconds,
                            "baseline_seasonal_naive_mae": float(comparison.iloc[1]["mae"]),
                            "surrogate_gbm_mae": float(comparison.iloc[2]["mae"])})
        for step, r in history.iterrows():
            mlflow.log_metric("val_mae_by_epoch", r["val_mae"], step=int(r["epoch"]))
        mlflow.log_artifact(str(config.ARTIFACT_DIR / "lstm_traffic.pt"))
        mlflow.log_artifact(str(config.ARTIFACT_DIR / "lstm_scaler.json"))
        for name in ("t3_lstm_training_curve.png", "t3_shap_next_hour_beeswarm.png",
                     "t3_lstm_permutation_importance.png"):
            mlflow.log_artifact(str(config.FIGURE_DIR / name))
    logger.info("Task 3 complete")

    results.add("Windows per split (24 unbroken hours + target)",
                numbered(pd.DataFrame([{"split": k, "windows": int(v.sum())} for k, v in masks.items()])))
    results.add("LSTM training", f"{len(history)} epochs in {lstm_seconds:.0f} s; best validation MAE "
                f"{history['val_mae'].min():.1f} vehicles/hour (early stopping, patience 5)")
    results.add("Next-hour forecasts on the test year (MAE and RMSE in vehicles/hour)", numbered(comparison, 3))
    results.add("SHAP: next-hour surrogate, top 8 features", numbered(surrogate_imp.head(8), 1))
    results.add("LSTM permutation importance, top 8 (rise in test MAE when shuffled)", numbered(perm.head(8), 1))
    results.add("SHAP: Task 1 volume model, top 8 features", numbered(pd.DataFrame(task1["task1_volume_top"]), 1))
    results.add("SHAP: Task 1 proxy-risk model, top 8 features (log-odds)",
                numbered(pd.DataFrame(task1["task1_risk_top"]), 3))
    written = [p.relative_to(ROOT).as_posix() for p in [config.ARTIFACT_DIR / n for n in ("lstm_traffic.pt", "lstm_scaler.json", "next_hour_gbm_surrogate.joblib")] + [config.RESULTS_DIR / n for n in ("t3_next_hour_comparison.csv", "t3_lstm_history.csv", "t3_lstm_permutation_importance.csv", "t3_summary.json")] + sorted(config.FIGURE_DIR.glob("t3_*.png")) if p.exists()]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)



if __name__ == "__main__":
    main()
