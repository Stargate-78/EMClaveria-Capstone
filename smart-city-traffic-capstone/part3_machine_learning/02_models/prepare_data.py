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

DESCRIPTION = """Build the hourly modelling table with the proxy label.

    python 02_models/prepare_data.py
"""

import argparse
import json
import logging

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trafficml import config, data  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    results = ResultsFile(HERE / "prepare_data_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    table = data.build_model_table(raw=raw_data)
    logger.info("Model table ready: %d hours from %s to %s",
                len(table), table["date_time"].min(), table["date_time"].max())

    audit = json.loads((config.RESULTS_DIR / "data_audit.json").read_text())
    results.add("Data cleaning audit",
                pd.Series({k: v for k, v in audit.items() if not isinstance(v, (dict, list))}, name="value"))
    results.add("Congestion thresholds (vehicles/hour): training period vs whole data",
                pd.DataFrame({"training period": audit["thresholds_train"],
                              "whole data": audit["thresholds_whole_data"]}).round(0))
    by_split = (table.groupby("split", sort=False)
                .agg(hours=("traffic_volume", "size"), start=("date_time", "min"), end=("date_time", "max"),
                     mean_volume=("traffic_volume", "mean"), high_risk_rate=("high_risk", "mean")))
    results.add("Modelling table by split (chronological)", numbered(by_split.reset_index(), 3))
    shares = pd.crosstab(table["split"], table["congestion_category"], normalize="index")
    results.add("Congestion category share by split",
                numbered(shares[list(config.CONGESTION_ORDER)].loc[["train", "valid", "test"]].reset_index(), 3))
    positives = table[table["high_risk"] == 1]["weather_main"].value_counts().rename_axis("weather_main")
    results.add("Proxy high-risk hours by weather type", numbered(positives.reset_index(name="high_risk_hours")))
    written = [p.relative_to(ROOT).as_posix() for p in [config.MODEL_TABLE, config.ARTIFACT_DIR / "congestion_thresholds.json", config.RESULTS_DIR / "data_audit.json"] if p.exists()]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)



if __name__ == "__main__":
    main()
