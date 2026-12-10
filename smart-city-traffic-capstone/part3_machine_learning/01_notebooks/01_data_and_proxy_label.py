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

from trafficml import data, config
show(Markdown(f'**Raw rows:** {len(raw_data):,}. **Distinct hours:** {raw_data.date_time.nunique():,}. '
         f'Some hours appear several times, once per weather type reported.'), 'Size of the raw input')

table = data.build_model_table(save=False)
audit = json.loads((RES / 'data_audit.json').read_text())
show(pd.Series({k: v for k, v in audit.items() if not isinstance(v, (dict, list))}, name='value').to_frame(), 'Data cleaning audit')

show(pd.DataFrame({'training period': audit['thresholds_train'], 'whole data': audit['thresholds_whole_data']}).round(0), 'Congestion thresholds (vehicles/hour): training period vs whole data')

summary = (table.groupby('split', sort=False)
    .agg(hours=('high_risk', 'size'), high_risk_rate=('high_risk', 'mean'),
         start=('date_time', 'min'), end=('date_time', 'max')))
show(numbered(summary.reset_index()), 'Hours and proxy high-risk rate by split')

show(pd.crosstab(table['weather_main'], table['congestion_category'])[['Low', 'Medium', 'High', 'Severe']]\
  .assign(high_risk_hours=table.groupby('weather_main')['high_risk'].sum()), 'Hours by weather type and congestion level, with proxy high-risk hours')
