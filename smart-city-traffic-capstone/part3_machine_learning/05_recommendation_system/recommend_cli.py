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

DESCRIPTION = """Command-line travel-time advice for the I-94 westbound corridor.

Each run also writes recommend_cli_results.txt (labelled results of that run).

Examples
    python 05_recommendation_system/recommend_cli.py --day-type weekday --month 1 --weather Snow
    python 05_recommendation_system/recommend_cli.py --date 2026-12-24 --weather Clear --earliest 8 --latest 18
    python 05_recommendation_system/recommend_cli.py --day-type saturday --month 7 --duration 2 --table
"""

import argparse
import logging
from datetime import date

sys.path.insert(0, str(ROOT / "02_models"))
sys.path.insert(0, str(HERE))

from recommender import DAY_TYPES, WEATHER_DEFAULTS, TravelRecommender, TripRequest  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)


def show_recommendation(rec) -> None:
    print()
    print(rec.text)
    print()
    print("Quietest windows:")
    for i, b in enumerate(rec.best, 1):
        flag = "  (proxy risk: allow extra time)" if b["proxy_risk"] else ""
        print(f"  {i}. {b['start']}-{b['end']}  ~{b['expected_volume']:,} vehicles/hour{flag}")
    if rec.daytime:
        d = rec.daytime
        print(f"Quietest daytime window (09:00-17:00): {d['start']}-{d['end']}  ~{d['expected_volume']:,} vehicles/hour")
    a = rec.avoid
    print(f"Busiest window to avoid: {a['start']}-{a['end']}  ~{a['expected_volume']:,} vehicles/hour")


def show_table(rec) -> None:
    print()
    print(f"{'No.':>3}  {'Hour':>5}  {'Expected':>8}  {'Typical range (IQR)':>20}  {'Risk p':>6}")
    for i, r in enumerate(rec.profile.itertuples(), 1):
        print(f"{i:>3}  {r.hour:02d}:00  {r.expected_volume:>8,.0f}  "
              f"{r.typical_low:>9,.0f} - {r.typical_high:<8,.0f}  {r.risk_probability:>6.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day-type", choices=DAY_TYPES, default="weekday")
    parser.add_argument("--month", type=int, default=date.today().month)
    parser.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD (sets day type and month)")
    parser.add_argument("--holiday", action="store_true", help="treat --date as a public holiday")
    parser.add_argument("--weather", choices=sorted(WEATHER_DEFAULTS), default="Clear")
    parser.add_argument("--temp", type=float, default=None, help="temperature in C (default: typical for month)")
    parser.add_argument("--earliest", type=int, default=6, help="earliest departure hour (0-23)")
    parser.add_argument("--latest", type=int, default=21, help="latest departure hour (0-23)")
    parser.add_argument("--duration", type=int, default=1, help="trip length in hours (1-4)")
    parser.add_argument("--table", action="store_true", help="also show the 24-hour profile")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)

    request = TripRequest(day_type=args.day_type, month=args.month, weather=args.weather, temp_c=args.temp,
                          earliest=args.earliest, latest=args.latest, duration_hours=args.duration,
                          travel_date=args.date)
    if args.date and args.holiday:
        request = TripRequest("holiday", args.date.month, args.weather, args.temp, args.earliest, args.latest,
                              args.duration, None)
    try:
        rec = TravelRecommender().recommend(request)
    except ValueError as error:
        parser.error(str(error))
    show_recommendation(rec)
    if args.table:
        show_table(rec)
    write_results(rec)


def write_results(rec) -> None:
    results = ResultsFile(HERE / "recommend_cli_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    request = {k: (str(v) if v is not None else "-") for k, v in rec.request.__dict__.items()}
    results.add("Trip request", pd.Series(request, name="value"))
    results.add("Recommendation", rec.text)
    results.add("Quietest windows", numbered(pd.DataFrame(rec.best).rename(columns={"proxy_risk": "proxy_risk_flag"})))
    if rec.daytime:
        results.add("Quietest daytime window (09:00-17:00)",
                    f"{rec.daytime['start']}-{rec.daytime['end']}, about {rec.daytime['expected_volume']:,} vehicles/hour")
    results.add("Busiest window to avoid",
                f"{rec.avoid['start']}-{rec.avoid['end']}, about {rec.avoid['expected_volume']:,} vehicles/hour")
    results.add("Hours meeting the proxy high-risk definition",
                ", ".join(f"{h:02d}:00" for h in rec.risk_hours) if rec.risk_hours else "none in the allowed hours")
    profile = rec.profile.assign(hour=rec.profile["hour"].map(lambda h: f"{h:02d}:00"))
    results.add("24-hour profile (expected volume, typical range from history, proxy-risk probability)",
                numbered(profile[["hour", "expected_volume", "typical_low", "typical_median", "typical_high",
                                  "risk_probability"]].round({"expected_volume": 0, "typical_low": 0,
                                                              "typical_median": 0, "typical_high": 0})
                         .astype({"expected_volume": int, "typical_low": int, "typical_median": int,
                                  "typical_high": int}), 3))
    logger.info("Results written to %s", results.save().name)


if __name__ == "__main__":
    main()
