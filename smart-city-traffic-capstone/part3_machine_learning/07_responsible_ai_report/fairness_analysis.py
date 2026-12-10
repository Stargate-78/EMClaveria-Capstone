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

DESCRIPTION = """Task 7: evidence for the bias, fairness, governance and sustainability report.

Produces tables and figures in 07_responsible_ai_report/evidence/:

1. Coverage   hours per year, the 2014-15 gap, how rare each weather type is.
2. Proxy label   how much the label changes under other reasonable definitions,
                 and how much of the classifier's score comes from weather
                 being in both the features and the label (weather-blind test).
3. Uneven errors  test-year volume error by day type, holiday, weather, season,
                  time of day and temperature; classifier recall/precision by group.
4. Footprint   measured training time of every model turned into energy and CO2
               with stated assumptions.

    python 07_responsible_ai_report/fairness_analysis.py

Also writes fairness_analysis_results.txt (labelled results).
"""

import argparse
import json
import logging

sys.path.insert(0, str(ROOT / "02_models"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score  # noqa: E402

from trafficml import config, data, plotting  # noqa: E402
from trafficml.features import FEATURES, WEATHER_NUMERIC, WEATHER_ONEHOT, build_features  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

logger = logging.getLogger(__name__)
OUT = HERE / "evidence"

WATTS_PER_CORE = 12.0          # assumption: typical laptop/server core under load
CORES = 2                      # the machine used for the reference run
GRID_KG_CO2_PER_KWH = 0.41     # assumption: roughly Singapore's grid average (EMA)

SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def time_band(h: int) -> str:
    return ("Night 00-05" if h < 6 else "AM peak 06-09" if h < 10 else "Midday 10-14" if h < 15
            else "PM peak 15-18" if h < 19 else "Evening 19-23")


# ---------------------------------------------------------------------------
def coverage(table: pd.DataFrame) -> dict:
    per_year = table.groupby(table["date_time"].dt.year).size()
    expected = {y: (pd.Timestamp(f"{y + 1}-01-01") - max(pd.Timestamp(f"{y}-01-01"), table["date_time"].min()))
                / pd.Timedelta(hours=1) for y in per_year.index}
    expected[2018] = (pd.Timestamp("2018-10-01") - pd.Timestamp("2018-01-01")) / pd.Timedelta(hours=1)
    cov = pd.DataFrame({"hours_present": per_year,
                        "hours_in_period": pd.Series(expected).round().astype(int)})
    cov["coverage_pct"] = (100 * cov["hours_present"] / cov["hours_in_period"]).round(1)
    cov.index.name = "year"
    cov.to_csv(OUT / "coverage_by_year.csv")

    gaps = table["date_time"].diff()
    big = table.loc[gaps > pd.Timedelta(days=7), "date_time"]
    weather = table["weather_main"].value_counts().rename("hours").to_frame()
    weather["share_pct"] = (100 * weather["hours"] / len(table)).round(2)
    weather.index.name = "weather_main"
    weather.to_csv(OUT / "weather_counts.csv")
    holidays = int(table.loc[table["is_holiday"] == 1, "date_time"].dt.normalize().nunique())

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(cov.index.astype(str), cov["coverage_pct"], color=plotting.PALETTE[0])
    for x, v in zip(cov.index.astype(str), cov["coverage_pct"]):
        ax.text(x, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of hours present")
    ax.set_title("Data coverage by year (2012 from 2 Oct, 2018 to 30 Sep)")
    plotting.save(fig, OUT / "coverage_by_year.png")
    out = {"gaps_over_7_days": [{"resumes": str(t), "after_days": round(gaps[i].total_seconds() / 86400)}
                                for i, t in big.items()],
           "holiday_days": holidays,
           "never_risky_weather_share_pct": round(100 * float((~table["weather_main"].isin(
               config.SEVERE_WEATHER + config.LOW_VISIBILITY_WEATHER)).mean()), 1), "coverage": cov.reset_index().to_dict("records"),
           "rarest_weather": weather.tail(4).reset_index().to_dict("records")}
    logger.info("Coverage: %d gap(s) longer than a week; %d holiday days in 6 years", len(big), holidays)
    return out


# ---------------------------------------------------------------------------
def label_sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    base = table["high_risk"]
    train = table[table["split"] == "train"]
    whole_q = data.congestion_thresholds(table)
    variants = {
        "Project definition (Thunderstorm, Snow, Squall, Smoke + Fog/Mist/Haze)": (config.SEVERE_WEATHER, config.LOW_VISIBILITY_WEATHER, None),
        "Narrow: Thunderstorm and Squall only + Fog/Mist/Haze": (("Thunderstorm", "Squall"), config.LOW_VISIBILITY_WEATHER, None),
        "No snow: Thunderstorm, Squall, Smoke + Fog/Mist/Haze": (("Thunderstorm", "Squall", "Smoke"), config.LOW_VISIBILITY_WEATHER, None),
        "Wide: add Rain and Drizzle": (config.SEVERE_WEATHER + ("Rain", "Drizzle"), config.LOW_VISIBILITY_WEATHER, None),
        "Fog only as low visibility (no Mist/Haze)": (config.SEVERE_WEATHER, ("Fog", "Smoke"), None),
        "Quartiles from whole data (as the brief's code)": (config.SEVERE_WEATHER, config.LOW_VISIBILITY_WEATHER, whole_q),
    }
    rows = []
    for name, (severe, lowvis, q) in variants.items():
        cong = data.bucket_volume(table["traffic_volume"], q) if q else table["congestion_category"]
        label = data.proxy_high_risk(cong, table["weather_main"], severe, lowvis)
        both = int(((label == 1) & (base == 1)).sum())
        either = int(((label == 1) | (base == 1)).sum())
        rows.append({"definition": name, "positive_rate_pct": round(100 * label.mean(), 2),
                     "positives": int(label.sum()), "overlap_with_project_label_pct": round(100 * both / either, 1)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "label_sensitivity.csv", index=False)
    logger.info("Label sensitivity: positive rate ranges from %.1f%% to %.1f%% across definitions",
                out["positive_rate_pct"].min(), out["positive_rate_pct"].max())
    _ = train
    return out


def weather_blind_test(table: pd.DataFrame) -> pd.DataFrame:
    """How much of the classifier's skill is just re-reading its own label definition?"""
    trval = table[table["split"].isin(["train", "valid"])]
    test = table[table["split"] == "test"]
    blind = [f for f in FEATURES if f not in WEATHER_NUMERIC + WEATHER_ONEHOT]
    rows = []
    for name, cols in (("all features", FEATURES), ("time and holiday only (weather removed)", blind)):
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=config.SEED)
        model.fit(build_features(trval)[cols], trval["high_risk"])
        proba = model.predict_proba(build_features(test)[cols])[:, 1]
        rows.append({"features": name, "n_features": len(cols),
                     "test_roc_auc": round(roc_auc_score(test["high_risk"], proba), 4),
                     "test_f1_at_0.5": round(f1_score(test["high_risk"], proba >= 0.5), 4)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "weather_blind_test.csv", index=False)
    logger.info("Weather-blind test: ROC AUC %.3f with weather, %.3f without",
                out.iloc[0]["test_roc_auc"], out.iloc[1]["test_roc_auc"])
    return out


# ---------------------------------------------------------------------------
def group_errors(table: pd.DataFrame) -> pd.DataFrame:
    test = table[table["split"] == "test"].reset_index(drop=True)
    preds = pd.read_parquet(config.RESULTS_DIR / "regression_test_predictions.parquet")
    card = json.loads((config.ARTIFACT_DIR / "model_card_regressor.json").read_text())
    test["pred"] = preds[f"pred_{card['algorithm']}"].to_numpy()
    test["abs_err"] = (test["pred"] - test["traffic_volume"]).abs()
    test["signed_err"] = test["pred"] - test["traffic_volume"]
    dow = test["date_time"].dt.dayofweek
    groups = {
        "Day type": np.where(test["is_holiday"] == 1, "Holiday", np.where(dow >= 5, "Weekend", "Weekday")),
        "Weather": test["weather_main"].where(test["weather_main"].isin(
            ["Clear", "Clouds", "Rain", "Drizzle", "Snow", "Mist", "Fog", "Haze", "Thunderstorm"]), "Other"),
        "Season": test["date_time"].dt.month.map(SEASON),
        "Time of day": test["date_time"].dt.hour.map(time_band),
        "Temperature": pd.cut(test["temp"] - 273.15, [-60, -10, 0, 15, 60],
                              labels=["below -10C", "-10 to 0C", "0 to 15C", "above 15C"]).astype(str),
    }
    rows = []
    overall = test["abs_err"].mean()
    for dim, values in groups.items():
        for value, part in test.groupby(values):
            rows.append({"dimension": dim, "group": value, "hours": len(part),
                         "mae": round(part["abs_err"].mean(), 1),
                         "relative_error_pct": round(100 * part["abs_err"].sum() / max(part["traffic_volume"].sum(), 1), 1),
                         "bias_mean_pred_minus_actual": round(part["signed_err"].mean(), 1),
                         "mae_vs_overall": round(part["abs_err"].mean() / overall, 2)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "regression_error_by_group.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, dim in zip(axes, ["Day type", "Weather", "Time of day"]):
        part = out[out["dimension"] == dim].sort_values("relative_error_pct")
        colours = [plotting.PALETTE[3] if h < 150 else plotting.PALETTE[0] for h in part["hours"]]
        ax.barh(part["group"], part["relative_error_pct"], color=colours)
        for y, (v, h) in enumerate(zip(part["relative_error_pct"], part["hours"])):
            ax.text(v + 0.3, y, f"{v:.0f}%  (n={h:,})", va="center", fontsize=7.5)
        ax.set_title(dim)
        ax.set_xlabel("Error as % of actual volume")
        ax.set_xlim(0, part["relative_error_pct"].max() * 1.45)
    fig.suptitle("Where the volume model is less accurate (test year). Red = fewer than 150 hours.", fontsize=11)
    plotting.save(fig, OUT / "regression_error_by_group.png")
    worst = out.sort_values("relative_error_pct", ascending=False).head(3)
    logger.warning("Largest relative errors: %s", "; ".join(
        f"{r.group} {r.relative_error_pct}%" for r in worst.itertuples()))
    return out


def classifier_by_group(table: pd.DataFrame) -> pd.DataFrame:
    test = table[table["split"] == "test"].reset_index(drop=True)
    preds = pd.read_parquet(config.RESULTS_DIR / "classification_test_predictions.parquet")
    thr = json.loads((config.ARTIFACT_DIR / "classifier_threshold.json").read_text())
    test["pred"] = (preds[f"proba_{thr['algorithm']}"].to_numpy() >= thr["threshold"]).astype(int)
    rows = []
    for dim, values in (("Weather", test["weather_main"]), ("Time of day", test["date_time"].dt.hour.map(time_band))):
        for value, part in test.groupby(values):
            pos = int(part["high_risk"].sum())
            rows.append({"dimension": dim, "group": value, "hours": len(part), "proxy_positives": pos,
                         "recall": round(recall_score(part["high_risk"], part["pred"], zero_division=0), 3) if pos else None,
                         "precision": round(precision_score(part["high_risk"], part["pred"], zero_division=0), 3)
                         if part["pred"].sum() else None,
                         "note": ("" if pos else "label can never be 1 (weather not in the risk list)"
                                  if dim == "Weather" else "no proxy positives in the test year")})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "classifier_by_group.csv", index=False)
    return out


# ---------------------------------------------------------------------------
def footprint() -> pd.DataFrame:
    rows = []
    reg = pd.read_csv(config.RESULTS_DIR / "t1_regression_results.csv")
    clf = pd.read_csv(config.RESULTS_DIR / "t1_classification_results.csv")
    for frame, task in ((reg, "Volume regression"), (clf, "Proxy-risk classification")):
        for r in frame.itertuples():
            rows.append({"model": f"{task}: {r.algorithm}", "train_seconds": round(r.fit_seconds, 2)})
    comp = pd.read_csv(config.RESULTS_DIR / "t3_next_hour_comparison.csv")
    for r in comp.dropna(subset=["train_seconds"]).itertuples():
        rows.append({"model": f"Next hour: {r.model}", "train_seconds": round(r.train_seconds, 2)})
    out = pd.DataFrame(rows)
    out["energy_wh"] = (out["train_seconds"] * WATTS_PER_CORE * CORES / 3600).round(3)
    out["co2_g"] = (out["energy_wh"] / 1000 * GRID_KG_CO2_PER_KWH * 1000).round(3)
    out.loc[len(out)] = {"model": "TOTAL (one full training pass)", "train_seconds": round(out["train_seconds"].sum(), 1),
                         "energy_wh": round(out["energy_wh"].sum(), 2), "co2_g": round(out["co2_g"].sum(), 2)}
    out.to_csv(OUT / "training_footprint.csv", index=False)
    logger.info("Training footprint: %.1f s, %.2f Wh, %.2f g CO2 (assumptions: %d cores x %.0f W, %.2f kg/kWh)",
                out.iloc[-1]["train_seconds"], out.iloc[-1]["energy_wh"], out.iloc[-1]["co2_g"],
                CORES, WATTS_PER_CORE, GRID_KG_CO2_PER_KWH)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    OUT.mkdir(parents=True, exist_ok=True)
    results = ResultsFile(HERE / "fairness_analysis_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))

    table = data.load_model_table(raw=raw_data)
    summary = {
        "coverage": coverage(table),
        "label_sensitivity": label_sensitivity(table).to_dict("records"),
        "weather_blind_test": weather_blind_test(table).to_dict("records"),
        "regression_error_by_group": group_errors(table).to_dict("records"),
        "classifier_by_group": classifier_by_group(table).to_dict("records"),
        "footprint": footprint().to_dict("records"),
        "assumptions": {"watts_per_core": WATTS_PER_CORE, "cores": CORES, "grid_kg_co2_per_kwh": GRID_KG_CO2_PER_KWH},
    }
    (OUT / "fairness_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Task 7 evidence written to 07_responsible_ai_report/evidence/")

    cov = summary["coverage"]
    results.add("Coverage by year (share of hours present)", numbered(pd.DataFrame(cov["coverage"]), 1))
    results.add("Gaps longer than a week", "; ".join(f"data resumes {g['resumes']} after {g['after_days']} days"
                                                      for g in cov["gaps_over_7_days"]) or "none")
    results.add("Rare conditions", f"{cov['holiday_days']} holiday days in six years; rarest weather types: "
                + ", ".join(f"{w['weather_main']} ({w['hours']} hours)" for w in cov["rarest_weather"])
                + f"; {cov['never_risky_weather_share_pct']}% of hours have weather that can never be high-risk")
    results.add("Proxy label under other weather definitions", numbered(pd.DataFrame(summary["label_sensitivity"]), 2))
    results.add("Weather-blind test of the proxy classifier (test year)",
                numbered(pd.DataFrame(summary["weather_blind_test"]), 4))
    results.add("Volume model error by group (test year, MAE in vehicles/hour)",
                numbered(pd.DataFrame(summary["regression_error_by_group"]), 1))
    results.add("Proxy classifier by group (test year)", numbered(pd.DataFrame(summary["classifier_by_group"]), 3))
    results.add("Training time, energy and CO2 (one full training pass)", numbered(pd.DataFrame(summary["footprint"]), 3))
    a = summary["assumptions"]
    results.add("Footprint assumptions", f"{a['cores']} CPU cores at {a['watts_per_core']:.0f} W each; "
                f"grid intensity {a['grid_kg_co2_per_kwh']} kg CO2 per kWh (roughly Singapore's grid average)")
    written = [p.relative_to(ROOT).as_posix() for p in sorted(OUT.iterdir()) if p.is_file()]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)


if __name__ == "__main__":
    main()
