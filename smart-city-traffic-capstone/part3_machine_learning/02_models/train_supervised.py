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

DESCRIPTION = """Task 1: supervised models (regression and proxy-risk classification).

For each task three algorithms are trained on the same feature set:
a linear baseline, a random forest and histogram gradient boosting.

Procedure
---------
1. Small hyper-parameter grid, fitted on train, scored on validation.
2. The best setting per algorithm is refitted on train + validation.
3. Each refitted model is scored ONCE on the test year.
4. The champion is chosen on the validation score only (MAE / ROC AUC).
   The classification threshold is also tuned on validation only.

Every run is logged to MLflow and each model is registered as a new version.

    python 02_models/train_supervised.py [--fresh]
"""

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from trafficml import config, data, evaluation, plotting, tracking  # noqa: E402
from trafficml.features import FEATURES, LEAKY_COLUMNS, build_features  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

import mlflow  # noqa: E402

logger = logging.getLogger(__name__)

REGRESSORS = {
    "linear_regression": (lambda p: make_pipeline(StandardScaler(), LinearRegression(**p)), [{}]),
    "random_forest": (
        lambda p: RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=config.SEED, **p),
        [{"min_samples_leaf": 3}, {"min_samples_leaf": 10}],
    ),
    "hist_gradient_boosting": (
        lambda p: HistGradientBoostingRegressor(max_iter=500, random_state=config.SEED, **p),
        [{"learning_rate": 0.05, "max_leaf_nodes": 31}, {"learning_rate": 0.1, "max_leaf_nodes": 63}],
    ),
}

CLASSIFIERS = {
    "logistic_regression": (
        lambda p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **p)),
        [{"C": 0.1}, {"C": 1.0}],
    ),
    "random_forest": (
        lambda p: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=config.SEED, **p),
        [{"min_samples_leaf": 2}, {"min_samples_leaf": 5}],
    ),
    "hist_gradient_boosting": (
        lambda p: HistGradientBoostingClassifier(max_iter=300, random_state=config.SEED, **p),
        [{"learning_rate": 0.05, "max_leaf_nodes": 31}, {"learning_rate": 0.1, "max_leaf_nodes": 31}],
    ),
}

BASELINES = {"linear_regression", "logistic_regression"}


def check_no_leakage() -> None:
    leaked = LEAKY_COLUMNS.intersection(FEATURES)
    if leaked:
        raise RuntimeError(f"Label columns found in the feature list: {leaked}")


def get_sets(table: pd.DataFrame, target: str):
    parts = {}
    for name in ("train", "valid", "test"):
        rows = table[table["split"] == name]
        parts[name] = (build_features(rows), rows[target].to_numpy(), rows)
    trval = table[table["split"].isin(["train", "valid"])]
    parts["train_valid"] = (build_features(trval), trval[target].to_numpy(), trval)
    return parts


def tune(builder, grid, X_tr, y_tr, X_va, y_va, kind: str):
    best = None
    for params in grid:
        model = builder(params)
        model.fit(X_tr, y_tr)
        if kind == "regression":
            score = evaluation.regression_metrics(y_va, model.predict(X_va))["mae"]
            better = best is None or score < best[1]
        else:
            score = evaluation.classification_metrics(y_va, model.predict_proba(X_va)[:, 1])["roc_auc"]
            better = best is None or score > best[1]
        logger.info("  %s -> validation %s %.4f", params or "defaults", "MAE" if kind == "regression" else "AUC", score)
        if better:
            best = (params, score, model)
    return best


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------
def run_regression(table: pd.DataFrame, tags: dict) -> pd.DataFrame:
    sets = get_sets(table, "traffic_volume")
    X_tr, y_tr, _ = sets["train"]
    X_va, y_va, _ = sets["valid"]
    X_tv, y_tv, _ = sets["train_valid"]
    X_te, y_te, test_rows = sets["test"]

    rows, versions, predictions, val_predictions = [], {}, {}, {}
    for algo, (builder, grid) in REGRESSORS.items():
        logger.info("Regression: tuning %s", algo)
        params, _, tuned_model = tune(builder, grid, X_tr, y_tr, X_va, y_va, "regression")
        val_predictions[algo] = tuned_model.predict(X_va)
        val = evaluation.regression_metrics(y_va, val_predictions[algo])

        start = time.perf_counter()
        final = builder(params).fit(X_tv, y_tv)
        fit_seconds = time.perf_counter() - start
        pred = final.predict(X_te)
        test = evaluation.regression_metrics(y_te, pred)
        predictions[algo] = pred

        with tracking.run(config.EXPERIMENT_REGRESSION, f"regression-{algo}", tags):
            mlflow.log_params({"algorithm": algo, "n_features": len(FEATURES), **params})
            mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
            mlflow.log_metric("fit_seconds", fit_seconds)
            mlflow.set_tag("role", "baseline" if algo in BASELINES else "candidate")
            version = tracking.log_sklearn_model(
                final, config.REGISTERED_REGRESSOR, X_te.head(3),
                f"{algo}; validation MAE {val['mae']:.1f}; settings {params or 'defaults'}",
            )
        versions[algo] = version
        joblib.dump(final, config.ARTIFACT_DIR / f"regressor_{algo}.joblib", compress=3)
        rows.append({"algorithm": algo, "version": version, "params": json.dumps(params),
                     **{f"val_{k}": v for k, v in val.items()},
                     **{f"test_{k}": v for k, v in test.items()}, "fit_seconds": fit_seconds})
        logger.info("Regression %s: test MAE %.1f, R2 %.3f", algo, test["mae"], test["r2"])

    results = pd.DataFrame(rows)
    champion = results.loc[results["val_mae"].idxmin(), "algorithm"]
    tracking.set_alias(config.REGISTERED_REGRESSOR, "baseline", versions["linear_regression"])
    tracking.set_alias(config.REGISTERED_REGRESSOR, "champion", versions[champion])
    shutil.copy(config.ARTIFACT_DIR / f"regressor_{champion}.joblib", config.ARTIFACT_DIR / "regressor_champion.joblib")
    results["champion"] = results["algorithm"] == champion
    logger.info("Regression champion (lowest validation MAE): %s", champion)

    regression_figures(test_rows, y_te, predictions, champion)
    # Validation predictions from the train-only models: the monitor uses these
    # to calibrate its error-drift limit on data the model had not seen.
    valid_rows = sets["valid"][2]
    pd.DataFrame({"date_time": valid_rows["date_time"].to_numpy(), "actual": y_va,
                  **{f"pred_{k}": v for k, v in val_predictions.items()}}).to_parquet(
        config.RESULTS_DIR / "regression_valid_predictions.parquet", index=False)
    pd.DataFrame({"date_time": test_rows["date_time"].to_numpy(), "actual": y_te,
                  **{f"pred_{k}": v for k, v in predictions.items()}}).to_parquet(
        config.RESULTS_DIR / "regression_test_predictions.parquet", index=False)
    return results


def regression_figures(test_rows, y_te, predictions, champion) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
    for ax, (algo, pred) in zip(axes, predictions.items()):
        ax.hexbin(y_te, pred, gridsize=45, cmap="Blues", mincnt=1)
        ax.plot([0, 7500], [0, 7500], color="#B5443B", lw=1)
        ax.set_title(algo.replace("_", " ") + (" (champion)" if algo == champion else ""))
        ax.set_xlabel("Actual vehicles/hour")
    axes[0].set_ylabel("Predicted vehicles/hour")
    plotting.save(fig, config.FIGURE_DIR / "t1_regression_pred_vs_actual.png")

    hours = test_rows["date_time"].dt.hour.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4))
    for algo, pred in predictions.items():
        err = pd.Series(np.abs(pred - y_te)).groupby(hours).mean()
        ax.plot(err.index, err.values, marker="o", ms=3, label=algo.replace("_", " "))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean absolute error (vehicles/hour)")
    ax.set_title("Test-year error by hour of day")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False)
    plotting.save(fig, config.FIGURE_DIR / "t1_regression_error_by_hour.png")

    week = (test_rows["date_time"] >= "2018-03-05") & (test_rows["date_time"] < "2018-03-12")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(test_rows.loc[week, "date_time"], y_te[week.to_numpy()], color="black", lw=1.4, label="actual")
    ax.plot(test_rows.loc[week, "date_time"], predictions[champion][week.to_numpy()], lw=1.2,
            label=f"{champion.replace('_', ' ')} prediction")
    ax.plot(test_rows.loc[week, "date_time"], predictions["linear_regression"][week.to_numpy()], lw=1,
            ls="--", label="linear baseline")
    ax.set_title("One test week (5-11 March 2018)")
    ax.set_ylabel("Vehicles/hour")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    plotting.save(fig, config.FIGURE_DIR / "t1_regression_sample_week.png")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def run_classification(table: pd.DataFrame, tags: dict) -> pd.DataFrame:
    sets = get_sets(table, "high_risk")
    X_tr, y_tr, _ = sets["train"]
    X_va, y_va, _ = sets["valid"]
    X_tv, y_tv, _ = sets["train_valid"]
    X_te, y_te, test_rows = sets["test"]
    logger.info("Positive rate: train %.3f, valid %.3f, test %.3f", y_tr.mean(), y_va.mean(), y_te.mean())

    rows, versions, probas, thresholds = [], {}, {}, {}
    for algo, (builder, grid) in CLASSIFIERS.items():
        logger.info("Classification: tuning %s", algo)
        params, _, tuned_model = tune(builder, grid, X_tr, y_tr, X_va, y_va, "classification")
        val_proba = tuned_model.predict_proba(X_va)[:, 1]
        threshold = evaluation.best_f1_threshold(y_va, val_proba)
        val = evaluation.classification_metrics(y_va, val_proba)

        start = time.perf_counter()
        final = builder(params).fit(X_tv, y_tv)
        fit_seconds = time.perf_counter() - start
        proba = final.predict_proba(X_te)[:, 1]
        test = evaluation.classification_metrics(y_te, proba, 0.5)
        tuned = evaluation.classification_metrics(y_te, proba, threshold)
        probas[algo], thresholds[algo] = proba, threshold

        with tracking.run(config.EXPERIMENT_CLASSIFICATION, f"classification-{algo}", tags):
            mlflow.log_params({"algorithm": algo, "n_features": len(FEATURES), "tuned_threshold": threshold, **params})
            mlflow.log_metrics({f"val_{k}": v for k, v in val.items() if k != "threshold"})
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items() if k != "threshold"})
            mlflow.log_metrics({f"test_tuned_{k}": tuned[k] for k in ("precision", "recall", "f1", "accuracy")})
            mlflow.log_metric("fit_seconds", fit_seconds)
            mlflow.set_tag("role", "baseline" if algo in BASELINES else "candidate")
            version = tracking.log_sklearn_model(
                final, config.REGISTERED_CLASSIFIER, X_te.head(3),
                f"{algo}; validation ROC AUC {val['roc_auc']:.4f}; threshold {threshold}; settings {params}",
            )
        versions[algo] = version
        joblib.dump(final, config.ARTIFACT_DIR / f"classifier_{algo}.joblib", compress=3)
        rows.append({"algorithm": algo, "version": version, "params": json.dumps(params), "threshold": threshold,
                     **{f"val_{k}": v for k, v in val.items() if k not in ("threshold",)},
                     **{f"test_{k}": v for k, v in test.items() if k not in ("threshold",)},
                     **{f"test_tuned_{k}": tuned[k] for k in ("accuracy", "precision", "recall", "f1")},
                     "fit_seconds": fit_seconds})
        logger.info("Classification %s: test AUC %.4f, F1 %.3f (0.5) / %.3f (tuned %.2f)",
                    algo, test["roc_auc"], test["f1"], tuned["f1"], threshold)

    results = pd.DataFrame(rows)
    champion = results.loc[results["val_roc_auc"].idxmax(), "algorithm"]
    tracking.set_alias(config.REGISTERED_CLASSIFIER, "baseline", versions["logistic_regression"])
    tracking.set_alias(config.REGISTERED_CLASSIFIER, "champion", versions[champion])
    shutil.copy(config.ARTIFACT_DIR / f"classifier_{champion}.joblib", config.ARTIFACT_DIR / "classifier_champion.joblib")
    (config.ARTIFACT_DIR / "classifier_threshold.json").write_text(
        json.dumps({"algorithm": champion, "threshold": thresholds[champion]}, indent=2))
    results["champion"] = results["algorithm"] == champion
    logger.info("Classification champion (highest validation ROC AUC): %s", champion)

    classification_figures(y_te, probas, champion, thresholds[champion])
    pd.DataFrame({"date_time": test_rows["date_time"].to_numpy(), "actual": y_te,
                  "weather_main": test_rows["weather_main"].to_numpy(),
                  **{f"proba_{k}": v for k, v in probas.items()}}).to_parquet(
        config.RESULTS_DIR / "classification_test_predictions.parquet", index=False)
    return results


def classification_figures(y_te, probas, champion, threshold) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for algo, proba in probas.items():
        RocCurveDisplay.from_predictions(y_te, proba, name=algo.replace("_", " "), ax=ax)
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax.set_title("ROC curves, test year (proxy label)")
    plotting.save(fig, config.FIGURE_DIR / "t1_classification_roc.png")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_te, (probas[champion] >= threshold).astype(int), display_labels=["normal", "high risk"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{champion.replace('_', ' ')} at threshold {threshold:.2f}")
    ax.grid(False)
    plotting.save(fig, config.FIGURE_DIR / "t1_classification_confusion.png")


def write_model_cards(reg: pd.DataFrame, clf: pd.DataFrame, audit: dict) -> None:
    for task, frame, metric in (("regressor", reg, "test_mae"), ("classifier", clf, "test_roc_auc")):
        champ = frame[frame["champion"]].iloc[0]
        card = {
            "task": task,
            "algorithm": champ["algorithm"],
            "mlflow_version": str(champ["version"]),
            "features": FEATURES,
            "trained_on": "2 Oct 2012 to 30 Sep 2017 (train + validation)",
            "tested_on": "1 Oct 2017 to 30 Sep 2018",
            "headline_metric": {metric: float(champ[metric])},
            "data_sha256": audit["data_sha256"],
            "intended_use": "Course demonstration on one I-94 detector. Not for operational decisions.",
            "caveat": "Classifier target is a PROXY built from volume and weather, not accident data."
            if task == "classifier" else "Single detector, westbound only; one-year data gap 2014-15.",
        }
        (config.ARTIFACT_DIR / f"model_card_{task}.json").write_text(json.dumps(card, indent=2))
    logger.info("Model cards written")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true", help="reset the MLflow store first")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    np.random.seed(config.SEED)
    config.ensure_dirs()
    check_no_leakage()

    if args.fresh:
        tracking.reset_store()
    tracking.init()

    results = ResultsFile(HERE / "train_supervised_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    table = data.load_model_table(raw=raw_data)
    audit = json.loads((config.RESULTS_DIR / "data_audit.json").read_text())
    tags = tracking.standard_tags(audit["data_sha256"])

    reg = run_regression(table, tags)
    clf = run_classification(table, tags)
    reg.to_csv(config.RESULTS_DIR / "t1_regression_results.csv", index=False)
    clf.to_csv(config.RESULTS_DIR / "t1_classification_results.csv", index=False)
    write_model_cards(reg, clf, audit)
    logger.info("Task 1 complete. Results in %s", config.RESULTS_DIR.relative_to(config.PROJECT_ROOT))

    results.add("Shared feature set", f"{len(FEATURES)} features: " + ", ".join(FEATURES))
    results.add("Volume regression: validation and test-year results (MAE and RMSE in vehicles/hour)",
                numbered(reg[["algorithm", "version", "params", "val_mae", "test_mae", "test_rmse", "test_r2",
                              "fit_seconds", "champion"]], 3))
    results.add("Proxy-risk classification: validation and test-year results",
                numbered(clf[["algorithm", "version", "threshold", "val_roc_auc", "test_accuracy", "test_precision",
                              "test_recall", "test_f1", "test_roc_auc", "test_tuned_f1", "champion"]], 4))
    reg_champ, clf_champ = reg[reg["champion"]].iloc[0], clf[clf["champion"]].iloc[0]
    results.add("Champions (chosen on validation) and MLflow registry", numbered(pd.DataFrame([
        {"task": "volume regression", "registered_model": config.REGISTERED_REGRESSOR,
         "champion": reg_champ["algorithm"], "version": reg_champ["version"],
         "baseline_version": reg.loc[reg["algorithm"] == "linear_regression", "version"].iloc[0]},
        {"task": "proxy-risk classification", "registered_model": config.REGISTERED_CLASSIFIER,
         "champion": clf_champ["algorithm"], "version": clf_champ["version"],
         "baseline_version": clf.loc[clf["algorithm"] == "logistic_regression", "version"].iloc[0]},
    ])))
    written = [p.relative_to(ROOT).as_posix() for p in sorted(config.ARTIFACT_DIR.glob("*.joblib")) + sorted(config.ARTIFACT_DIR.glob("model_card_*.json")) + [config.ARTIFACT_DIR / "classifier_threshold.json", config.RESULTS_DIR / "t1_regression_results.csv", config.RESULTS_DIR / "t1_classification_results.csv"] + sorted(config.FIGURE_DIR.glob("t1_*.png")) if p.exists()]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)



if __name__ == "__main__":
    main()
