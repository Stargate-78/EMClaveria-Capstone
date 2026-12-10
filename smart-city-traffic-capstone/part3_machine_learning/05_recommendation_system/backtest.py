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

DESCRIPTION = """Task 5: does following the recommender actually put you in lighter traffic?

For every complete day in the test year (1 Oct 2017 to 30 Sep 2018) the
recommender is asked for the quietest 1-hour departure between 06:00 and 21:00,
using only what would be known in advance: the date, whether it is a holiday,
and that day's most common weather. The ACTUAL volume in the recommended hour
is then compared with:

    * a random hour in the same 06:00-21:00 range (what you get without advice)
    * the actual quietest hour that day (the best possible, known only afterwards)

The same is done for a "daytime" traveller restricted to 09:00-16:00 departures.

Writes backtest_summary.json, the daily CSVs, backtest_chart.png and
backtest_results.txt (labelled results).

    python 05_recommendation_system/backtest.py
"""

import argparse
import json
import logging

sys.path.insert(0, str(ROOT / "02_models"))
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt  # noqa: E402

from recommender import TravelRecommender, TripRequest  # noqa: E402
from trafficml import config, data, plotting  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)
OUT_DIR = config.RECOMMENDER_DIR


def run_backtest(recommender: TravelRecommender, test: pd.DataFrame, earliest: int, latest: int) -> pd.DataFrame:
    test = test.assign(day=test["date_time"].dt.normalize(), hour=test["date_time"].dt.hour)
    rows, skipped = [], 0
    for day, part in test.groupby("day"):
        window = part[(part["hour"] >= earliest) & (part["hour"] <= latest)]
        if len(window) < (latest - earliest + 1):
            skipped += 1
            continue
        weather = part["weather_main"].mode().iloc[0]
        day_type = ("holiday" if part["is_holiday"].iloc[0] == 1 else
                    "saturday" if day.dayofweek == 5 else "sunday" if day.dayofweek == 6 else "weekday")
        req = TripRequest(day_type=day_type, month=day.month, weather=weather,
                          temp_c=float(part["temp"].mean() - 273.15), earliest=earliest, latest=latest)
        profile = recommender.hourly_profile(req)
        ranked = recommender.rank_windows(profile, earliest, latest, 1)
        chosen = int(ranked.iloc[0]["start"])
        actual = window.set_index("hour")["traffic_volume"]
        rows.append({
            "date": day.date(), "day_type": day_type, "weather": weather, "recommended_hour": chosen,
            "actual_at_recommended": int(actual[chosen]),
            "actual_random_hour_mean": float(actual.mean()),
            "actual_best_hour": int(actual.min()),
            "recommended_rank": int(actual.rank(method="min")[chosen]),
        })
    if skipped:
        logger.warning("Skipped %d test days with missing hours between %02d:00 and %02d:00", skipped, earliest, latest)
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame, label: str) -> dict:
    by_type = results.groupby(results["day_type"].replace({"saturday": "weekend", "sunday": "weekend"}))
    out = {
        "scenario": label,
        "days": int(len(results)),
        "mean_actual_at_recommended": round(results["actual_at_recommended"].mean()),
        "mean_actual_random_hour": round(results["actual_random_hour_mean"].mean()),
        "mean_actual_best_hour": round(results["actual_best_hour"].mean()),
        "reduction_vs_random_pct": round(100 * (1 - results["actual_at_recommended"].mean()
                                                / results["actual_random_hour_mean"].mean()), 1),
        "share_in_quietest_3_hours_pct": round(100 * (results["recommended_rank"] <= 3).mean(), 1),
        "by_day_type": {k: {"days": int(len(v)),
                            "reduction_vs_random_pct": round(100 * (1 - v["actual_at_recommended"].mean()
                                                                    / v["actual_random_hour_mean"].mean()), 1)}
                        for k, v in by_type},
    }
    logger.info("%s: %d days, recommended hour averaged %d veh/h vs %d for a random hour (%.1f%% lower); "
                "in the quietest 3 hours on %.1f%% of days", label, out["days"], out["mean_actual_at_recommended"],
                out["mean_actual_random_hour"], out["reduction_vs_random_pct"], out["share_in_quietest_3_hours_pct"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)

    results = ResultsFile(HERE / "backtest_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    table = data.load_model_table(raw=raw_data)
    test = table[table["split"] == "test"]
    recommender = TravelRecommender(history=table[table["split"].isin(["train", "valid"])])

    summaries = []
    frames = {}
    for label, (earliest, latest) in {"any time 06:00-21:00": (6, 21), "daytime 09:00-16:00 start": (9, 16)}.items():
        res = run_backtest(recommender, test, earliest, latest)
        frames[label] = res
        summaries.append(summarise(res, label))
    frames["any time 06:00-21:00"].to_csv(OUT_DIR / "backtest_daily_anytime.csv", index=False)
    frames["daytime 09:00-16:00 start"].to_csv(OUT_DIR / "backtest_daily_daytime.csv", index=False)
    (OUT_DIR / "backtest_summary.json").write_text(json.dumps(summaries, indent=2))

    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [s["scenario"] for s in summaries]
    x = range(len(labels))
    for i, (key, name) in enumerate([("mean_actual_random_hour", "random hour"),
                                     ("mean_actual_at_recommended", "recommended hour"),
                                     ("mean_actual_best_hour", "best hour (hindsight)")]):
        vals = [s[key] for s in summaries]
        ax.bar([p + (i - 1) * 0.26 for p in x], vals, width=0.26, label=name, color=plotting.PALETTE[i])
        for p, v in zip(x, vals):
            ax.text(p + (i - 1) * 0.26, v + 60, f"{v:,}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Actual vehicles/hour (test year average)")
    ax.set_title("Back-test: actual traffic in the recommended hour")
    ax.legend(frameon=False)
    plotting.save(fig, OUT_DIR / "backtest_chart.png")
    logger.info("Back-test complete")

    results.add("Method", "For every complete test-year day (1 Oct 2017 to 30 Sep 2018) the recommender picked the "
                "quietest 1-hour departure from the date, holiday flag and that day's main weather; the ACTUAL "
                "volume in that hour is compared with a random hour in the same range and with the best hour in hindsight")
    overview = pd.DataFrame(summaries).drop(columns="by_day_type")
    results.add("Back-test results (actual vehicles/hour, test-year average)", numbered(overview, 1))
    by_type = pd.DataFrame([{"scenario": s["scenario"], "day_type": k, **v}
                            for s in summaries for k, v in s["by_day_type"].items()])
    results.add("Reduction vs a random hour, by day type", numbered(by_type, 1))
    for label, res in frames.items():
        common = (res["recommended_hour"].value_counts().head(5).rename_axis("recommended_hour")
                  .reset_index(name="days"))
        common["recommended_hour"] = common["recommended_hour"].map(lambda h: f"{h:02d}:00")
        results.add(f"Most often recommended departure hours ({label})", numbered(common))
    written = [p.relative_to(ROOT).as_posix() for p in (OUT_DIR / "backtest_summary.json",
               OUT_DIR / "backtest_daily_anytime.csv", OUT_DIR / "backtest_daily_daytime.csv",
               OUT_DIR / "backtest_chart.png")]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)


if __name__ == "__main__":
    main()
