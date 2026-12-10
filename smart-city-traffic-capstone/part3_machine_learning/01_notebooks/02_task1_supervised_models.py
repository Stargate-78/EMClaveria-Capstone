# Input data: download from Google Drive (skipped when a verified copy is already in data/raw/)
import hashlib
import sys
import urllib.request
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 200)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DRIVE_FILE_ID = "1XCsq8vA2_DoUWkLB-088ymQ6dglIOKAy"
DRIVE_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_FILE_ID}&export=download&confirm=t"
RAW_CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
EXPECTED_SHA256 = "749c90d720360a4215bb15345526073c079ba4cc95e3fa558796d083f85fce9e"

if RAW_CSV.exists():
    source = "already in data/raw/, download skipped"
else:
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DRIVE_URL, timeout=120) as response:
        content = response.read()
    if b"<html" in content[:1000].lower():
        raise RuntimeError("Google Drive returned a web page, not the CSV. Share the file as 'Anyone with the link'.")
    RAW_CSV.write_bytes(content)
    source = "downloaded from Google Drive"

sha256 = hashlib.sha256(RAW_CSV.read_bytes()).hexdigest()
if sha256 != EXPECTED_SHA256:
    raise ValueError(f"Unexpected file contents (SHA-256 {sha256[:12]}...). Delete {RAW_CSV.name} and run again.")

raw_data = pd.read_csv(RAW_CSV)

sys.path.insert(0, str(ROOT / "02_models"))
from trafficml.script_output import show  # noqa: E402

show(pd.Series({
    "Google Drive file id": DRIVE_FILE_ID,
    "Local file": RAW_CSV.relative_to(ROOT).as_posix(),
    "Source": source,
    "SHA-256 check": "passed",
    "Rows": len(raw_data),
    "Columns": ", ".join(raw_data.columns),
    "First hour": raw_data["date_time"].min(),
    "Last hour": raw_data["date_time"].max(),
}, name="value"), "Input data loaded from Google Drive")
show(raw_data.head(), "First five rows of the input data")


import sys, json, logging, warnings
warnings.filterwarnings("ignore", message="IProgress not found")
from IPython.display import Image, Markdown, display

sys.path.insert(0, str(ROOT / "02_models"))
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(name)s | %(message)s")
pd.set_option("display.max_colwidth", 120)
FIG = ROOT / "02_models" / "figures"
RES = ROOT / "02_models" / "results"

def numbered(frame):
    frame = frame.reset_index(drop=True)
    frame.insert(0, "No.", range(1, len(frame) + 1))
    return frame.round(3)

from trafficml.features import FEATURES
show(numbered(pd.DataFrame({'feature': FEATURES})), 'Shared feature set')

reg = pd.read_csv(RES / 't1_regression_results.csv')
show(numbered(reg[['algorithm', 'version', 'val_mae', 'test_mae', 'test_rmse', 'test_r2', 'fit_seconds', 'champion']]), 'Task 1 volume regression results')

show(Image(FIG / 't1_regression_pred_vs_actual.png'), 'Chart: predicted vs actual volume, three algorithms (test year)')
show(Image(FIG / 't1_regression_sample_week.png'), 'Chart: one test week, actual vs predicted volume')
show(Image(FIG / 't1_regression_error_by_hour.png'), 'Chart: volume error by hour of day')

clf = pd.read_csv(RES / 't1_classification_results.csv')
show(numbered(clf[['algorithm', 'threshold', 'test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_roc_auc',
              'test_tuned_f1', 'champion']]), 'Task 1 proxy-risk classification results')

show(Image(FIG / 't1_classification_roc.png'), 'Chart: ROC curves, proxy-risk classifiers')
show(Image(FIG / 't1_classification_confusion.png'), 'Chart: confusion matrix, champion proxy-risk classifier')
