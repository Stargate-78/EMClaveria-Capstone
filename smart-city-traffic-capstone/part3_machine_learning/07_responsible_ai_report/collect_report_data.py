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

DESCRIPTION = """Gather every number the two Word reports quote into one JSON file.

The report builder (build_reports.js) reads only report_data.json, so the
reports can never quote a number that the code did not produce.

    python 07_responsible_ai_report/collect_report_data.py

Also writes collect_report_data_results.txt (labelled results).
"""

import argparse
import json
import logging
from datetime import date

sys.path.insert(0, str(ROOT / "02_models"))

from trafficml import config  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)


def clean(value):
    """Replace NaN with None so the JSON is valid for Node.js."""
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def records(path: Path) -> list[dict]:
    frame = pd.read_csv(path)
    return json.loads(frame.to_json(orient="records"))


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    results = ResultsFile(HERE / "collect_report_data_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))

    R = config.RESULTS_DIR
    out = {
        "generated": date.today().strftime("%d %B %Y"),
        "audit": json.loads((R / "data_audit.json").read_text()),
        "t1_regression": records(R / "t1_regression_results.csv"),
        "t1_classification": records(R / "t1_classification_results.csv"),
        "t2_kmeans": records(R / "t2_kmeans_profile.csv"),
        "t2_k_search": records(R / "t2_kmeans_k_search.csv"),
        "t2_rules_top": records(R / "t2_association_rules_top.csv"),
        "t2_rules_total": len(pd.read_csv(R / "t2_association_rules_all.csv")),
        "t3": json.loads((R / "t3_summary.json").read_text()),
        "t3_perm": records(R / "t3_lstm_permutation_importance.csv"),
        "t3_shap_volume": records(R / "t3_shap_task1_volume_importance.csv"),
        "t3_shap_risk": records(R / "t3_shap_task1_risk_importance.csv"),
        "t3_shap_next": records(R / "t3_shap_next_hour_importance.csv"),
        "mlflow_runs": records(config.MLFLOW_DIR / "runs_summary.csv"),
        "mlflow_registry": records(config.MLFLOW_DIR / "registry_summary.csv"),
        "backtest": json.loads((config.RECOMMENDER_DIR / "backtest_summary.json").read_text()),
        "monitoring": json.loads((config.MONITOR_DIR / "monitoring_report.json").read_text()),
        "monitoring_months": records(config.MONITOR_DIR / "monitoring_report.csv"),
        "faults": records(config.MONITOR_DIR / "fault_injection.csv"),
        "fairness": json.loads((HERE / "evidence" / "fairness_summary.json").read_text()),
        "simulation": (config.DEPLOY_DIR / "simulation_output.md").read_text(encoding="utf-8"),
        "cards": {t: json.loads((config.ARTIFACT_DIR / f"model_card_{t}.json").read_text())
                  for t in ("regressor", "classifier")},
        "threshold": json.loads((config.ARTIFACT_DIR / "classifier_threshold.json").read_text()),
    }
    sys.path.insert(0, str(config.RECOMMENDER_DIR))
    from recommender import TravelRecommender, TripRequest

    rec = TravelRecommender()
    out["recommender_examples"] = [
        {"label": label, "text": rec.recommend(req).text}
        for label, req in (
            ("Weekday in March, clear, 09:00-16:00", TripRequest("weekday", 3, "Clear", earliest=9, latest=16)),
            ("Weekday in January, snow, 06:00-21:00", TripRequest("weekday", 1, "Snow")),
            ("Saturday in July, clear, 2-hour trip", TripRequest("saturday", 7, "Clear", duration_hours=2)),
        )
    ]
    (HERE / "report_data.json").write_text(json.dumps(clean(out), indent=2, default=str), encoding="utf-8")
    logger.info("Wrote report_data.json (%d sections)", len(out))

    same = out["audit"]["data_sha256"] == hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
    if not same:
        logger.warning("The results were built from a different input file than the one in data/raw/")
    results.add("Reports built from this input data", "yes: the data audit's SHA-256 matches the file loaded above"
                if same else "NO: the results were built from a different input file; re-run run_all.py --fresh")
    sizes = [{"section": k, "items": len(v) if isinstance(v, (list, dict)) else 1} for k, v in out.items()]
    results.add("Sections gathered into report_data.json", numbered(pd.DataFrame(sizes)))
    reg = next(r for r in out["t1_regression"] if r["champion"])
    clf = next(r for r in out["t1_classification"] if r["champion"])
    lstm = next(r for r in out["t3"]["comparison"] if r["model"].startswith("LSTM"))
    naive = next(r for r in out["t3"]["comparison"] if r["model"].startswith("seasonal"))
    daytime = out["backtest"][1]
    group = {(g["dimension"], g["group"]): g for g in out["fairness"]["regression_error_by_group"]}
    results.add("Headline numbers quoted in the reports", numbered(pd.DataFrame([
        {"task": "1. Volume regression", "result": f"{reg['algorithm']}: test MAE {reg['test_mae']:.1f} vehicles/hour, "
                                                   f"R² {reg['test_r2']:.3f}"},
        {"task": "1. Proxy-risk classification", "result": f"{clf['algorithm']}: test ROC AUC {clf['test_roc_auc']:.3f}, "
                                                           f"F1 {clf['test_f1']:.3f}"},
        {"task": "2. K-means", "result": f"{len(out['t2_kmeans'])} clusters"},
        {"task": "2. Association rules", "result": f"{out['t2_rules_total']} rules, top lift {out['t2_rules_top'][0]['lift']:.2f}"},
        {"task": "3. LSTM", "result": f"next-hour MAE {lstm['mae']:.1f} vs {naive['mae']:.1f} for same hour yesterday"},
        {"task": "4. MLflow", "result": f"{len(out['mlflow_runs'])} runs, {len(out['mlflow_registry'])} model versions"},
        {"task": "5. Recommender", "result": f"daytime back-test {daytime['reduction_vs_random_pct']}% less traffic "
                                             "than a random hour"},
        {"task": "6. Monitoring", "result": f"latest month {out['monitoring']['latest_status']}; "
                                            f"{len(out['monitoring']['months_in_alert'])} of 12 months ALERT; "
                                            f"{out['monitoring']['faults_caught']} of {out['monitoring']['faults_total']} faults caught"},
        {"task": "7. Fairness", "result": f"relative error: holidays {group[('Day type', 'Holiday')]['relative_error_pct']}%, "
                                          f"snow {group[('Weather', 'Snow')]['relative_error_pct']}%, "
                                          f"weekdays {group[('Day type', 'Weekday')]['relative_error_pct']}%"},
    ])))
    results.add("Recommender examples used in the report",
                "\n".join(f"- {e['label']}: {e['text']}" for e in out["recommender_examples"]))
    results.add("Files written", numbered(pd.DataFrame({"file": [(HERE / "report_data.json").relative_to(ROOT).as_posix()]})))
    logger.info("Results written to %s", results.save().name)


if __name__ == "__main__":
    main()
