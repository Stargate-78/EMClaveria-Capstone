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

DESCRIPTION = """Tasks 4, 6.1 and 6.2: export what MLflow recorded into portable files.

Reads 03_mlflow/mlflow.db and writes, next to it:
    runs_summary.csv       one row per training run (params, metrics, tags)
    registry_summary.csv   one row per registered model version, with aliases
    MODEL_VERSIONS.md      the model versioning document (generated, do not edit by hand)
    export_registry_results.txt   the same information as labelled plain-text results

    python 03_mlflow/export_registry.py
"""

import argparse
import logging
from datetime import datetime

sys.path.insert(0, str(ROOT / "02_models"))

from trafficml import config, tracking  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

import mlflow  # noqa: E402

logger = logging.getLogger(__name__)

METRIC_COLUMNS = ["val_mae", "test_mae", "test_r2", "val_roc_auc", "test_roc_auc", "test_f1",
                  "test_recall", "kmeans_silhouette", "fit_seconds", "train_seconds"]

RULES = [
    ("Every training run registers a NEW version. Old versions are never overwritten; only their "
     "description and tags may change.", "A version is a permanent record of what was trained."),
    ("Versions are integers (1, 2, 3...) per registered model, assigned by MLflow in training order.",
     "Simple and matches the registry."),
    ("Alias `baseline` = the linear/logistic reference. Alias `champion` = the model the API and "
     "recommender load.", "Promotion or rollback is an alias change, not a code change."),
    ("A version becomes champion only if it has the best VALIDATION score (MAE for volume, ROC AUC for "
     "risk). The test year is never used to choose.", "Stops us picking whatever happened to do well on test."),
    ("A model whose monitoring state is ALERT (Task 6.5) is not promoted until the alert is explained.",
     "Links versioning to how the model behaves in use."),
    ("Rollback: `MlflowClient().set_registered_model_alias(name, 'champion', '<old version>')` and copy "
     "that version's joblib into 02_models/artifacts/.", "One step, easy to audit."),
    ("Each run stores seed, library versions, data SHA-256 and git commit as tags. A commit ending in "
     "`+uncommitted-changes` (or `no-git`) should not be promoted.", "Every champion can be traced and rebuilt."),
]


def runs_table() -> pd.DataFrame:
    client = tracking.init()
    frames = []
    for exp in client.search_experiments():
        if exp.name == "Default":
            continue
        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], order_by=["attributes.start_time ASC"])
        if runs.empty:
            continue
        runs["experiment"] = exp.name
        frames.append(runs)
    runs = pd.concat(frames, ignore_index=True)
    keep = {"experiment": "experiment", "tags.mlflow.runName": "run_name", "run_id": "run_id",
            "status": "status", "start_time": "started", "params.algorithm": "algorithm",
            "tags.git_commit": "git_commit", "tags.data_sha256": "data_sha256"}
    out = runs[[c for c in keep if c in runs]].rename(columns=keep)
    for metric in METRIC_COLUMNS:
        if f"metrics.{metric}" in runs:
            out[metric] = runs[f"metrics.{metric}"].round(4)
    out["run_id"] = out["run_id"].str[:12]
    local_zone = datetime.now().astimezone().tzinfo  # same clock as the registry's "created" times
    out["started"] = pd.to_datetime(out["started"], utc=True).dt.tz_convert(local_zone).dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


def registry_table() -> pd.DataFrame:
    client = tracking.init()
    rows = []
    for model in client.search_registered_models():
        aliases = {}
        for alias, version in (model.aliases or {}).items():
            aliases.setdefault(str(version), []).append(alias)
        for mv in client.search_model_versions(f"name='{model.name}'"):
            run = client.get_run(mv.run_id)
            rows.append({
                "model": model.name,
                "version": int(mv.version),
                "aliases": ", ".join(sorted(aliases.get(str(mv.version), []))),
                "algorithm": run.data.params.get("algorithm", ""),
                "val_score": round(run.data.metrics.get("val_mae", run.data.metrics.get("val_roc_auc", float("nan"))), 4),
                "test_score": round(run.data.metrics.get("test_mae", run.data.metrics.get("test_roc_auc", float("nan"))), 4),
                "created": datetime.fromtimestamp(mv.creation_timestamp / 1000).strftime("%Y-%m-%d %H:%M:%S"),
                "run_id": mv.run_id[:12],
                "git_commit": run.data.tags.get("git_commit", ""),
                "description": mv.description or "",
            })
    return pd.DataFrame(rows).sort_values(["model", "version"]).reset_index(drop=True)


def markdown_table(frame: pd.DataFrame) -> str:
    frame = frame.fillna("")
    head = "| No. | " + " | ".join(frame.columns) + " |"
    sep = "|---|" + "---|" * len(frame.columns)
    body = ["| " + str(i) + " | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(frame.values, 1)]
    return "\n".join([head, sep, *body])


def write_markdown(runs: pd.DataFrame, registry: pd.DataFrame) -> None:
    rules = pd.DataFrame(RULES, columns=["Rule", "Why"])
    text = f"""# Model versioning (Task 6.1)

Generated by `03_mlflow/export_registry.py` on {datetime.now():%d %b %Y %H:%M} from `mlflow.db`.
Edit the script, not this file.

## What is versioned, and where

| No. | Item | Where | Identified by |
|---|---|---|---|
| 1 | Runs (parameters, metrics, tags, figures) | `03_mlflow/mlflow.db` + `03_mlflow/mlruns/` | experiment + run ID |
| 2 | Registered scikit-learn models | MLflow model registry (same database) | model name + version number |
| 3 | Files the API and recommender load | `02_models/artifacts/*.joblib` | `*_champion.joblib` = copy of the registry champion |
| 4 | LSTM weights and scaling | `02_models/artifacts/lstm_traffic.pt`, `lstm_scaler.json` (also logged to the run) | run ID |
| 5 | Congestion thresholds for the proxy label | `02_models/artifacts/congestion_thresholds.json` | recomputed from training rows only |
| 6 | Data | `data/raw/Metro_Interstate_Traffic_Volume.csv` | SHA-256 tag on every run |
| 7 | Code | Git | commit tag on every run |

## Rules

{markdown_table(rules)}

## Registered model versions

{markdown_table(registry.drop(columns=["description"]))}

`val_score` / `test_score` are MAE (vehicles/hour, lower is better) for the regressor and ROC AUC
(higher is better) for the classifier.

## Version notes

""" + "\n".join(f"{i}. **{r.model} v{r.version}**: {r.description}" for i, r in enumerate(registry.itertuples(), 1)) + f"""

## All training runs

{markdown_table(runs.drop(columns=["run_id", "data_sha256"]))}

## Opening the MLflow UI

```
mlflow ui --backend-store-uri sqlite:///03_mlflow/mlflow.db
```

Run it from the `part3_machine_learning` folder and open http://127.0.0.1:5000. MLflow stores absolute
file locations, so after moving or cloning the project run `python 03_mlflow/export_registry.py --relocate`
once. Model files are stored under `03_mlflow/mlruns/`, so keep the two together. The CSV files next to
this document are portable copies of the same information.
"""
    (config.MLFLOW_DIR / "MODEL_VERSIONS.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--relocate", action="store_true",
                        help="after moving or cloning the project, point mlflow.db at this folder")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    results = ResultsFile(HERE / "export_registry_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    relocated = tracking.relocate_store() if args.relocate else None
    if not config.MLFLOW_DB.exists():
        logger.error("No MLflow database at %s. Run 02_models/train_supervised.py first.", config.MLFLOW_DB)
        sys.exit(1)

    runs = runs_table()
    registry = registry_table()
    runs.to_csv(config.MLFLOW_DIR / "runs_summary.csv", index=False)
    registry.to_csv(config.MLFLOW_DIR / "registry_summary.csv", index=False)
    write_markdown(runs, registry)
    unclean = registry[~registry["git_commit"].str.fullmatch(r"[0-9a-f]{7,}")]
    if len(unclean):
        logger.warning("%d model version(s) were trained outside a clean git commit (%s); "
                       "commit and retrain before promoting for real use",
                       len(unclean), ", ".join(sorted(set(unclean["git_commit"]))))
    logger.info("Exported %d runs and %d model versions to 03_mlflow/", len(runs), len(registry))

    data_hash = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()[:16]
    same_data = runs["data_sha256"].eq(data_hash)
    if not same_data.all():
        logger.warning("%d run(s) were trained on a different input file than the one in data/raw/",
                       int((~same_data).sum()))
    results.add("Runs trained on this input data",
                f"{int(same_data.sum())} of {len(runs)} runs carry the data_sha256 tag {data_hash}, "
                "the fingerprint of the file loaded above" + ("" if same_data.all() else
                f"; {int((~same_data).sum())} run(s) used a different file"))
    if relocated is not None:
        results.add("Relocation", f"mlflow.db points at {ROOT.name}/03_mlflow ({relocated} stored paths updated)")
    experiments = (runs.groupby("experiment", sort=False).agg(runs=("run_name", "size"),
                                                              first_run=("started", "min"), last_run=("started", "max")))
    results.add("MLflow experiments (tracking store 03_mlflow/mlflow.db)", numbered(experiments.reset_index()))
    metric_cols = [c for c in ("val_mae", "test_mae", "test_r2", "val_roc_auc", "test_roc_auc", "test_f1",
                               "kmeans_silhouette") if c in runs]
    results.add("Training runs (MAE in vehicles/hour)",
                numbered(runs[["experiment", "run_name", "status", *metric_cols, "git_commit"]], 4))
    results.add("Registered model versions (validation/test score: MAE for the regressor, ROC AUC for the classifier)",
                numbered(registry[["model", "version", "aliases", "algorithm", "val_score", "test_score",
                                   "created", "git_commit"]], 4))
    aliases = registry[registry["aliases"] != ""][["model", "aliases", "version", "algorithm"]]
    results.add("Aliases used by the API and recommender", numbered(aliases))
    results.add("Version notes", "\n".join(f"{r.model} v{r.version}: {r.description}" for r in registry.itertuples()))
    if len(unclean):
        results.add("Before promoting for real use",
                    f"{len(unclean)} model version(s) were trained outside a clean git commit "
                    f"({', '.join(sorted(set(unclean['git_commit'])))}); commit the code and retrain first")
    written = [p.relative_to(ROOT).as_posix() for p in
               (config.MLFLOW_DIR / n for n in ("runs_summary.csv", "registry_summary.csv", "MODEL_VERSIONS.md"))]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)


if __name__ == "__main__":
    main()
