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

DESCRIPTION = """Task 6.3: simulate a short session of API traffic.

Uses FastAPI's TestClient (no server needed). Sends a mix of normal requests,
edge cases and deliberately bad inputs, checks each response against what we
expect, and writes 04_deployment/simulation_output.md and
simulate_requests_results.txt (labelled results).

    python 04_deployment/simulate_requests.py
"""

import argparse
import logging

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "02_models"))

from fastapi.testclient import TestClient  # noqa: E402

import app as api  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)

HOUR = {"is_holiday": False, "rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 40}

CASES = [
    ("GET", "/health", None, 200, "service is up"),
    ("POST", "/predict/volume", {**HOUR, "date_time": "2018-06-12T08:00:00", "temp_c": 18, "weather_main": "Clear"}, 200,
     "Tuesday 08:00, clear, June: expect Severe"),
    ("POST", "/predict/volume", {**HOUR, "date_time": "2018-06-12T03:00:00", "temp_c": 14, "weather_main": "Clear"}, 200,
     "Tuesday 03:00: expect Low"),
    ("POST", "/predict/volume", {**HOUR, "date_time": "2018-06-16T14:00:00", "temp_c": 25, "weather_main": "Clouds"}, 200,
     "Saturday 14:00: weekend afternoon"),
    ("POST", "/predict/volume", {**HOUR, "date_time": "2017-12-25T08:00:00", "is_holiday": True, "temp_c": -12,
                                 "weather_main": "Snow"}, 200, "Christmas Day 08:00 in snow: holiday, much lower"),
    ("POST", "/predict/risk", {**HOUR, "date_time": "2018-01-16T08:00:00", "temp_c": -8, "snow_1h": 0.2,
                               "weather_main": "Snow", "clouds_all": 90}, 200, "weekday peak in snow: expect high_risk true"),
    ("POST", "/predict/risk", {**HOUR, "date_time": "2018-01-16T08:00:00", "temp_c": -8, "weather_main": "Clear"}, 200,
     "same hour, clear: expect high_risk false"),
    ("POST", "/predict/risk", {**HOUR, "date_time": "2018-01-16T02:00:00", "temp_c": -12, "weather_main": "Fog"}, 200,
     "02:00 in fog: low traffic, expect false"),
    ("POST", "/recommend", {"day_type": "weekday", "month": 1, "weather": "Snow", "earliest": 7, "latest": 18}, 200,
     "weekday in January with snow, 07:00-18:00"),
    ("POST", "/recommend", {"day_type": "saturday", "month": 7, "weather": "Clear", "duration_hours": 2}, 200,
     "summer Saturday, 2-hour trip"),
    ("POST", "/predict/volume", {**HOUR, "date_time": "2018-06-12T08:00:00", "temp_c": 95, "weather_main": "Clear"}, 422,
     "temperature 95 C (Fahrenheit by mistake): reject"),
    ("POST", "/predict/risk", {**HOUR, "date_time": "2018-06-12T08:00:00", "temp_c": 20, "weather_main": "Tornado"}, 422,
     "unknown weather type: reject"),
    ("POST", "/recommend", {"day_type": "weekday", "earliest": 20, "latest": 23, "duration_hours": 3}, 422,
     "trip would run past midnight: reject"),
]


def summarise(body: dict) -> str:
    if "predicted_volume" in body:
        return f"{body['predicted_volume']:,} veh/h, {body['congestion_category']}"
    if "proxy_risk_probability" in body:
        return f"p={body['proxy_risk_probability']:.3f}, high_risk={body['high_risk']}"
    if "best_windows" in body:
        b = body["best_windows"][0]
        return f"best {b['start']}-{b['end']} (~{b['expected_volume']:,} veh/h)"
    if "status" in body:
        return f"{body['status']}; {body['regressor']}"
    if "detail" in body:
        detail = body["detail"]
        return ("validation error: " + detail[0]["loc"][-1]) if isinstance(detail, list) else str(detail)
    return str(body)[:80]


def show_results(rows: list[dict]) -> None:
    print()
    print(f"{'No.':>3}  {'Endpoint':<16} {'Code':>4}  {'OK':<3} Result")
    for i, r in enumerate(rows, 1):
        print(f"{i:>3}  {r['path']:<16} {r['status']:>4}  {'yes' if r['ok'] else 'NO':<3} {r['result']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    if api.PREDICTION_LOG.exists():
        api.PREDICTION_LOG.unlink()
        logger.info("Cleared previous prediction log")

    results = ResultsFile(HERE / "simulate_requests_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))

    client = TestClient(api.app)
    rows, health = [], None
    for method, path, payload, expected, purpose in CASES:
        response = client.get(path) if method == "GET" else client.post(path, json=payload)
        if path == "/health" and response.status_code == 200:
            health = response.json()
        rows.append({"path": path, "purpose": purpose, "status": response.status_code,
                     "expected": expected, "ok": response.status_code == expected,
                     "result": summarise(response.json())})
    failures = [r for r in rows if not r["ok"]]
    if failures:
        logger.warning("%d of %d requests did not return the expected status", len(failures), len(rows))
    else:
        logger.info("All %d simulated requests returned the expected status", len(rows))

    rec = client.post("/recommend", json=CASES[8][2]).json()
    lines = ["# Deployment simulation (Task 6.3)", "",
             "Generated by `04_deployment/simulate_requests.py` using FastAPI's TestClient against `app.py`.", "",
             "| No. | Endpoint | Purpose | Expected | Got | OK | Result |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | `{r['path']}` | {r['purpose']} | {r['expected']} | {r['status']} | "
                     f"{'yes' if r['ok'] else 'NO'} | {r['result']} |")
    lines += ["", "## Example `/recommend` answer", "", "> " + rec["recommendation"], "",
              f"Every successful prediction was appended to `04_deployment/logs/predictions.jsonl` "
              f"({sum(1 for _ in open(api.PREDICTION_LOG))} records), which "
              "`06_monitoring/monitor.py --production-log` can check for input drift.", ""]
    (HERE / "simulation_output.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote simulation_output.md")

    if health:
        flat = {k: v for k, v in health.items() if k != "input_data"}
        flat.update({f"input data {k}": v for k, v in health.get("input_data", {}).items()})
        results.add("Service health (GET /health)", pd.Series(flat, name="value"))
    accepted = sum(1 for r in rows if r["status"] == 200)
    rejected = sum(1 for r in rows if r["status"] == 422)
    results.add("Outcome", f"{len(rows) - len(failures)} of {len(rows)} requests returned the expected status code: "
                f"{accepted} answered (HTTP 200), {rejected} bad inputs rejected (HTTP 422)")
    results.add("Simulated API requests", numbered(pd.DataFrame(
        [{"endpoint": r["path"], "purpose": r["purpose"], "expected": r["expected"], "got": r["status"],
          "ok": "yes" if r["ok"] else "NO", "result": r["result"]} for r in rows])))
    results.add("Example /recommend answer (weekday in January with snow, 07:00-18:00)", rec["recommendation"])
    logged = pd.read_json(api.PREDICTION_LOG, lines=True)
    results.add("Prediction log (04_deployment/logs/predictions.jsonl)",
                numbered(logged["endpoint"].value_counts().rename_axis("endpoint").reset_index(name="records")))
    written = [p.relative_to(ROOT).as_posix() for p in (HERE / "simulation_output.md", api.PREDICTION_LOG)]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)
    show_results(rows)


if __name__ == "__main__":
    main()
