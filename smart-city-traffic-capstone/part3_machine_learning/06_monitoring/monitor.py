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

DESCRIPTION = """Tasks 6.4 and 6.5: monitoring and PASS/ALERT reporting.

The test year (Oct 2017 to Sep 2018) is replayed month by month as if the
champion volume model were live.

Error drift
    Monthly MAE is compared with a limit calibrated on the validation period
    (Jan to Sep 2017, predicted by the train-only model, i.e. unseen data):
        limit = max(1.25 x validation MAE, mean + 2 SD of validation monthly MAEs)

Feature drift
    Population Stability Index (PSI) of each monitored input against the SAME
    calendar month in the training years (comparing January with an all-year
    average would raise an alarm every winter). Per-feature limits are the
    95th percentile of PSI seen when each training year is compared with the
    others, never below 0.25 (the usual "significant shift" rule of thumb).
    Rain, snow and cloud amounts are reported but do not raise alerts: their
    recording changes between years in this data source.

Status
    PASS / Normal          no limit exceeded
    ALERT / Investigate    error drift or feature drift

Also: three injected faults on the latest month to prove the checks fire,
and an optional check of the inputs the API actually received.

Writes dashboard.html, monitoring_report.csv/.json, fault_injection.csv,
monthly_error.png and monitor_results.txt (labelled results).

    python 06_monitoring/monitor.py
    python 06_monitoring/monitor.py --production-log 04_deployment/logs/predictions.jsonl
"""

import argparse
import base64
import io
import json
import logging
from datetime import datetime

sys.path.insert(0, str(ROOT / "02_models"))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from trafficml import config, data, plotting  # noqa: E402
from trafficml.features import build_features, weather_group  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)

NUMERIC = ["temp_c", "hour", "clouds_all", "rain_1h"]
CATEGORICAL = ["weather_group", "is_holiday"]
ALERTING = {"temp_c", "hour", "weather_group", "is_holiday"}
MIN_PSI_LIMIT = 0.25
EPS = 1e-4


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------
def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([reference.min() - 1, reference.median(), reference.max() + 1])
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / max(len(reference), 1)
    cur = np.histogram(current, edges)[0] / max(len(current), 1)
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference.astype(str)) | set(current.astype(str)))
    ref = reference.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    cur = current.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def monitored(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "month": frame["date_time"].dt.month.to_numpy(),
        "temp_c": (frame["temp"] - 273.15).to_numpy(),
        "hour": frame["date_time"].dt.hour.to_numpy(),
        "clouds_all": frame["clouds_all"].to_numpy(),
        "rain_1h": frame["rain_1h"].to_numpy(),
        "weather_group": weather_group(frame["weather_main"]).to_numpy(),
        "is_holiday": frame["is_holiday"].astype(int).to_numpy(),
    })


def feature_psi(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    out = {}
    for col in NUMERIC:
        out[col] = psi_numeric(reference[col], current[col])
    for col in CATEGORICAL:
        out[col] = psi_categorical(reference[col], current[col])
    return out


def calibrate_psi_limits(train: pd.DataFrame) -> dict:
    """Compare each training year's month with the other years' same month."""
    feats = monitored(train).assign(year=train["date_time"].dt.year.to_numpy())
    samples = {c: [] for c in NUMERIC + CATEGORICAL}
    for (year, month), part in feats.groupby(["year", "month"]):
        if len(part) < 300:
            continue
        others = feats[(feats["month"] == month) & (feats["year"] != year)]
        if len(others) < 300:
            continue
        for col, value in feature_psi(others, part).items():
            samples[col].append(value)
    limits = {c: max(MIN_PSI_LIMIT, float(np.quantile(v, 0.95))) for c, v in samples.items()}
    logger.info("PSI limits (95th percentile of historical month-vs-month, floor %.2f): %s",
                MIN_PSI_LIMIT, {k: round(v, 3) for k, v in limits.items()})
    return limits


# ---------------------------------------------------------------------------
# Monthly replay
# ---------------------------------------------------------------------------
def error_limit(valid_pred: pd.DataFrame, column: str) -> tuple[float, float]:
    err = (valid_pred[column] - valid_pred["actual"]).abs()
    monthly = err.groupby(valid_pred["date_time"].dt.to_period("M")).mean()
    reference = float(err.mean())
    limit = max(1.25 * reference, float(monthly.mean() + 2 * monthly.std()))
    logger.info("Error reference MAE %.1f (validation), monthly alert limit %.1f", reference, limit)
    return reference, limit


def check_month(label: str, rows: pd.DataFrame, predictions: np.ndarray, reference_feats: pd.DataFrame,
                reference_mae: float, mae_limit: float, psi_limits: dict) -> dict:
    mae = float(np.mean(np.abs(predictions - rows["traffic_volume"].to_numpy())))
    current = monitored(rows)
    month = int(current["month"].mode().iloc[0])
    psi = feature_psi(reference_feats[reference_feats["month"] == month], current)
    reasons = []
    if mae > mae_limit:
        reasons.append(f"error drift: MAE {mae:.0f} > limit {mae_limit:.0f}")
    for col, value in psi.items():
        if col in ALERTING and value > psi_limits[col]:
            reasons.append(f"feature drift: {col} PSI {value:.2f} > {psi_limits[col]:.2f}")
    status = "ALERT" if reasons else "PASS"
    record = {"period": label, "hours": int(len(rows)), "mae": round(mae, 1),
              "mae_ratio": round(mae / reference_mae, 2), "status": status,
              "reasons": "; ".join(reasons) or "within limits",
              **{f"psi_{k}": round(v, 3) for k, v in psi.items()}}
    if status == "ALERT":
        logger.warning("ALERT %s: %s", label, record["reasons"])
    else:
        logger.info("PASS  %s: MAE %.0f (x%.2f of reference)", label, mae, mae / reference_mae)
    return record


def inject_faults(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    faults = {}
    f = rows.copy()
    f["temp"] = (f["temp"] - 273.15) * 9 / 5 + 32 + 273.15  # Celsius feed switched to Fahrenheit
    faults["temperature sent in Fahrenheit"] = f
    f = rows.copy()
    cut = f["date_time"] >= f["date_time"].min() + pd.Timedelta(days=20)
    f.loc[cut, "traffic_volume"] = 0  # detector stops counting for the last 10 days
    faults["detector stuck at zero for 10 days"] = f
    f = rows.copy()
    f["weather_main"] = "Clear"  # weather feed frozen
    faults["weather feed frozen on 'Clear'"] = f
    return faults


def production_check(log_path: Path, train: pd.DataFrame, psi_limits: dict) -> dict:
    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    inputs = [r["input"] for r in records if r["endpoint"] in ("volume", "risk")]
    if not inputs:
        logger.warning("Production log has no hourly prediction inputs")
        return {"requests": 0, "status": "NO DATA"}
    served = pd.DataFrame(inputs)
    served = pd.DataFrame({
        "date_time": pd.to_datetime(served["date_time"]), "temp": served["temp_c"] + 273.15,
        "clouds_all": served["clouds_all"], "rain_1h": served["rain_1h"],
        "weather_main": served["weather_main"], "is_holiday": served["is_holiday"].astype(int)})
    psi = feature_psi(monitored(train), monitored(served))
    reasons = [f"{c} PSI {v:.2f}" for c, v in psi.items() if c in ALERTING and v > psi_limits[c]]
    result = {"requests": len(served), "psi": {k: round(v, 3) for k, v in psi.items()},
              "status": "ALERT" if reasons else "PASS", "reasons": "; ".join(reasons) or "within limits"}
    if len(served) < 200:
        # A handful of hand-made test requests will never look like a year of traffic.
        result["status"] = "INSUFFICIENT DATA"
        result["reasons"] = "not assessed"
        result["note"] = (f"only {len(served)} requests; PSI needs a few hundred before it means anything, "
                          "so no PASS/ALERT is given")
        logger.warning("Production log has only %d requests; drift check reported as INSUFFICIENT DATA", len(served))
    elif reasons:
        logger.warning("ALERT on served inputs: %s", result["reasons"])
    return result


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def chart_png(report: pd.DataFrame, mae_limit: float, reference: float) -> str:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    colours = ["#B5443B" if s == "ALERT" else "#4C9A6A" for s in report["status"]]
    ax.bar(report["period"], report["mae"], color=colours)
    ax.axhline(mae_limit, color="#B5443B", ls="--", lw=1, label=f"alert limit {mae_limit:.0f}")
    ax.axhline(reference, color="grey", ls=":", lw=1, label=f"validation MAE {reference:.0f}")
    ax.set_ylabel("MAE (vehicles/hour)")
    ax.set_title("Monthly prediction error, test year")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, loc="upper right")
    path = HERE / "monthly_error.png"
    plotting.save(fig, path)
    return base64.b64encode(path.read_bytes()).decode()


def write_dashboard(report: pd.DataFrame, faults: pd.DataFrame, production: dict | None, meta: dict, png: str) -> None:
    latest = report.iloc[-1]
    ok = latest["status"] == "PASS"
    banner = ("PASS / Normal" if ok else "ALERT / Requires investigation")
    colour = "#2f7a4b" if ok else "#a33a32"

    def table(frame: pd.DataFrame, cols: list[str]) -> str:
        head = "<tr><th>No.</th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
        body = []
        for i, row in enumerate(frame[cols].itertuples(index=False), 1):
            cells = []
            for c, v in zip(cols, row):
                cls = ' class="alert"' if v == "ALERT" else ' class="pass"' if v == "PASS" else ""
                cells.append(f"<td{cls}>{v}</td>")
            body.append(f"<tr><td>{i}</td>{''.join(cells)}</tr>")
        return f"<table>{head}{''.join(body)}</table>"

    prod_html = "<p>Not run. Use <code>--production-log 04_deployment/logs/predictions.jsonl</code>.</p>"
    if production:
        prod_html = (f"<p><b>{production['status']}</b>: {production.get('requests', 0)} served requests, "
                     f"{production.get('reasons', '')}. {production.get('note', '')[:1].upper() + production.get('note', '')[1:]}.</p>")
    alerts = int((report["status"] == "ALERT").sum())
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>I-94 model monitor</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 28px auto; max-width: 1080px; color: #222; padding: 0 16px; }}
 h1 {{ font-size: 22px; margin-bottom: 4px; }} h2 {{ font-size: 16px; margin-top: 28px; }}
 .muted {{ color: #666; font-size: 13px; }}
 .banner {{ background: {colour}; color: #fff; padding: 16px 20px; border-radius: 8px; font-size: 20px; font-weight: 600; }}
 .banner span {{ display: block; font-size: 13px; font-weight: 400; margin-top: 4px; opacity: .9; }}
 .tiles {{ display: flex; gap: 12px; margin-top: 14px; flex-wrap: wrap; }}
 .tile {{ border: 1px solid #ddd; border-radius: 8px; padding: 10px 14px; min-width: 150px; }}
 .tile b {{ display: block; font-size: 20px; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
 th, td {{ border-bottom: 1px solid #e5e5e5; padding: 5px 8px; text-align: left; }}
 th {{ background: #f4f6f8; }}
 td.alert {{ color: #a33a32; font-weight: 700; }} td.pass {{ color: #2f7a4b; font-weight: 700; }}
 img {{ max-width: 100%; }}
</style></head><body>
<h1>I-94 traffic volume model: monitoring dashboard</h1>
<p class="muted">Generated {meta['generated']} by <code>06_monitoring/monitor.py</code>. Champion: {meta['model']}.
Replay of the test year (Oct 2017 to Sep 2018) as if live.</p>
<div class="banner">Current status ({latest['period']}): {banner}<span>{latest['reasons']}</span></div>
<div class="tiles">
 <div class="tile">Months checked<b>{len(report)}</b></div>
 <div class="tile">Months in ALERT<b>{alerts}</b></div>
 <div class="tile">Validation MAE<b>{meta['reference_mae']:.0f}</b></div>
 <div class="tile">Monthly MAE limit<b>{meta['mae_limit']:.0f}</b></div>
 <div class="tile">Injected faults caught<b>{int((faults['status'] == 'ALERT').sum())} / {len(faults)}</b></div>
</div>
<h2>Monthly error</h2>
<img alt="Monthly MAE against the alert limit" src="data:image/png;base64,{png}">
<h2>Month-by-month checks</h2>
{table(report, ['period', 'hours', 'mae', 'mae_ratio', 'psi_temp_c', 'psi_weather_group', 'psi_hour', 'status', 'reasons'])}
<h2>Fault injection on {latest['period']} (should all ALERT)</h2>
{table(faults, ['fault', 'mae', 'psi_temp_c', 'psi_weather_group', 'status', 'reasons'])}
<h2>Inputs served by the API</h2>
{prod_html}
<h2>What to do on ALERT</h2>
<p class="muted">1. Check the data feed first (units, stuck sensors, missing weather). 2. If the feed is fine, look at
what changed (holiday season, severe weather, roadworks). 3. Keep the current champion unless the error stays above
the limit for two months in a row; then retrain on recent data, register a new version and promote it only if it wins
on validation (see 03_mlflow/MODEL_VERSIONS.md). Rain, snow and cloud PSI are shown in the CSV but do not alert.</p>
</body></html>"""
    (HERE / "dashboard.html").write_text(html, encoding="utf-8")
    logger.info("Dashboard written to 06_monitoring/dashboard.html (status %s)", latest["status"])


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--production-log", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    results = ResultsFile(HERE / "monitor_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))

    table = data.load_model_table(raw=raw_data)
    train = table[table["split"] == "train"]
    test = table[table["split"] == "test"]
    card = json.loads((config.ARTIFACT_DIR / "model_card_regressor.json").read_text())
    model = joblib.load(config.ARTIFACT_DIR / "regressor_champion.joblib")
    valid_pred = pd.read_parquet(config.RESULTS_DIR / "regression_valid_predictions.parquet")
    reference_mae, mae_limit = error_limit(valid_pred, f"pred_{card['algorithm']}")
    psi_limits = calibrate_psi_limits(train)
    reference_feats = monitored(train)

    records = []
    for period, rows in test.groupby(test["date_time"].dt.to_period("M")):
        preds = model.predict(build_features(rows))
        records.append(check_month(str(period), rows, preds, reference_feats, reference_mae, mae_limit, psi_limits))
    report = pd.DataFrame(records)

    last_period = test["date_time"].dt.to_period("M").max()
    last_rows = test[test["date_time"].dt.to_period("M") == last_period]
    fault_records = []
    for name, rows in inject_faults(last_rows).items():
        preds = model.predict(build_features(rows))
        rec = check_month(f"{last_period} + {name}", rows, preds, reference_feats, reference_mae, mae_limit, psi_limits)
        fault_records.append({"fault": name, **rec})
    faults = pd.DataFrame(fault_records)
    missed = faults[faults["status"] != "ALERT"]
    if len(missed):
        logger.warning("%d injected fault(s) were NOT detected: %s", len(missed), list(missed["fault"]))

    production = production_check(args.production_log, train, psi_limits) if args.production_log else None

    report.to_csv(HERE / "monitoring_report.csv", index=False)
    faults.to_csv(HERE / "fault_injection.csv", index=False)
    summary = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
               "model": f"{config.REGISTERED_REGRESSOR} v{card['mlflow_version']} ({card['algorithm']})",
               "reference_mae": reference_mae, "mae_limit": mae_limit, "psi_limits": psi_limits,
               "latest_period": report.iloc[-1]["period"], "latest_status": report.iloc[-1]["status"],
               "months_in_alert": report.loc[report["status"] == "ALERT", "period"].tolist(),
               "faults_caught": int((faults["status"] == "ALERT").sum()), "faults_total": len(faults),
               "production_check": production}
    (HERE / "monitoring_report.json").write_text(json.dumps(summary, indent=2, default=str))
    write_dashboard(report, faults, production, summary, chart_png(report, mae_limit, reference_mae))
    level = logging.INFO if summary["latest_status"] == "PASS" else logging.WARNING
    logger.log(level, "Overall status for %s: %s (%d of %d months raised an ALERT)", summary["latest_period"],
               summary["latest_status"], len(summary["months_in_alert"]), len(report))

    status_text = "PASS / Normal" if summary["latest_status"] == "PASS" else "ALERT / Requires investigation"
    results.add("Current status", f"{summary['latest_period']}: {status_text} ({report.iloc[-1]['reasons']})")
    results.add("Model monitored", summary["model"])
    results.add("Alert limits", pd.Series({
        "Reference MAE (validation, vehicles/hour)": round(reference_mae, 1),
        "Monthly MAE alert limit (vehicles/hour)": round(mae_limit, 1),
        **{f"PSI limit, {k}" + ("" if k in ALERTING else " (reported only)"): round(v, 3) for k, v in psi_limits.items()},
    }, name="value"))
    results.add("Summary", f"{len(summary['months_in_alert'])} of {len(report)} test months raised an ALERT"
                + (f" ({', '.join(summary['months_in_alert'])})" if summary["months_in_alert"] else "")
                + f"; {summary['faults_caught']} of {summary['faults_total']} injected faults caught")
    results.add("Monthly checks, test year (MAE in vehicles/hour)",
                numbered(report[["period", "hours", "mae", "mae_ratio", "psi_temp_c", "psi_hour",
                                 "psi_weather_group", "psi_is_holiday", "status", "reasons"]], 3))
    results.add("Injected faults on the latest month (all should ALERT)",
                numbered(faults[["fault", "mae", "psi_temp_c", "psi_weather_group", "status", "reasons"]], 3))
    if production:
        results.add("Inputs served by the API (production log)",
                    pd.Series({"requests": production.get("requests"), "status": production.get("status"),
                               "reasons": production.get("reasons", ""), "note": production.get("note", "-")},
                              name="value"))
    written = [p.relative_to(ROOT).as_posix() for p in (HERE / "dashboard.html", HERE / "monitoring_report.csv",
               HERE / "monitoring_report.json", HERE / "fault_injection.csv", HERE / "monthly_error.png")]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)


if __name__ == "__main__":
    main()
