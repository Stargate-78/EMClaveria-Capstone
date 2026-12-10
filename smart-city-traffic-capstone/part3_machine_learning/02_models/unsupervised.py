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

DESCRIPTION = """Task 2: K-means clustering of traffic conditions and association rules.

K-means
    Each hour is described by time of day (as sine/cosine so 23:00 sits next
    to 00:00), whether it is a working day, a 0-3 weather severity score,
    temperature and traffic volume. All are standardised. k is chosen with
    the silhouette score (k = 3 to 8), or fixed with --k.

Association rules
    Each hour becomes a "basket" of items such as time=AM peak, day=Weekday,
    weather=Snow, season=Winter, plus its congestion level. Apriori finds
    frequent itemsets and only rules whose right-hand side is a congestion
    level are kept. Rules that add nothing over a shorter rule are pruned.

    python 02_models/unsupervised.py [--k 6]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlxtend.frequent_patterns import apriori, association_rules  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from trafficml import config, data, plotting, tracking  # noqa: E402
from trafficml.logging_setup import setup_logging  # noqa: E402
from trafficml.script_output import ResultsFile, input_data_summary, numbered  # noqa: E402

import mlflow  # noqa: E402

logger = logging.getLogger(__name__)

CLUSTER_FEATURES = ["hour_sin", "hour_cos", "working_day", "weather_severity", "temp_c", "traffic_volume"]


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
def cluster_frame(table: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(index=table.index)
    hour = table["date_time"].dt.hour
    frame["hour"] = hour
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["working_day"] = ((table["date_time"].dt.dayofweek < 5) & (table["is_holiday"] == 0)).astype(int)
    frame["weather_severity"] = table["weather_main"].map(config.WEATHER_SEVERITY_SCORE).fillna(1)
    frame["temp_c"] = table["temp"] - 273.15
    frame["traffic_volume"] = table["traffic_volume"]
    frame["weather_main"] = table["weather_main"]
    return frame


def choose_k(X: np.ndarray, k_values=range(2, 11)) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    sample = rng.choice(len(X), size=min(8000, len(X)), replace=False)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.SEED).fit(X)
        sil = silhouette_score(X[sample], km.labels_[sample])
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        logger.info("k=%d: inertia %.0f, silhouette %.3f", k, km.inertia_, sil)
    return pd.DataFrame(rows)


def hour_span(hours: pd.Series) -> str:
    """Describe the central 80% of the hours in a cluster, handling midnight wrap."""
    counts = hours.value_counts().reindex(range(24), fill_value=0)
    share = counts / counts.sum()
    # find the shortest circular window holding >= 80% of rows
    best = None
    for start in range(24):
        total, length = 0.0, 0
        while total < 0.8 and length < 24:
            total += share[(start + length) % 24]
            length += 1
        if best is None or length < best[1]:
            best = (start, length)
    start, length = best
    end = (start + length - 1) % 24
    return f"{start:02d}:00-{end:02d}:59"


def name_cluster(row: pd.Series, volume_cuts) -> str:
    vol = row["mean_volume"]
    # Fixed, readable bands (vehicles/hour) rather than quartiles of the cluster means
    level = ("light" if vol < 2000 else "moderate" if vol < 3500
             else "heavy" if vol < 4700 else "very heavy")
    day = "working-day" if row["working_day_share"] > 0.75 else "weekend/holiday" if row["working_day_share"] < 0.25 else "mixed-day"
    if row["bad_weather_share"] > 0.5:
        return f"{level} {day}, rain/snow/fog ({row['hours_80pct']})"
    return f"{level} {day} ({row['hours_80pct']})"


def run_kmeans(table: pd.DataFrame, k: int | None):
    frame = cluster_frame(table)
    scaler = StandardScaler()
    X = scaler.fit_transform(frame[CLUSTER_FEATURES])

    search = choose_k(X)
    if k is None:
        candidates = search[(search["k"] >= 3) & (search["k"] <= 8)]
        k = int(candidates.loc[candidates["silhouette"].idxmax(), "k"])
        logger.info("Chosen k=%d (best silhouette between 3 and 8)", k)

    km = KMeans(n_clusters=k, n_init=20, random_state=config.SEED).fit(X)
    frame["cluster"] = km.labels_
    sample = np.random.default_rng(config.SEED).choice(len(X), size=8000, replace=False)
    silhouette = float(silhouette_score(X[sample], km.labels_[sample]))

    profile = frame.groupby("cluster").agg(
        hours=("traffic_volume", "size"),
        mean_volume=("traffic_volume", "mean"),
        median_hour=("hour", "median"),
        working_day_share=("working_day", "mean"),
        mean_weather_severity=("weather_severity", "mean"),
        mean_temp_c=("temp_c", "mean"),
    )
    profile["bad_weather_share"] = frame.assign(bad=frame["weather_severity"] >= 2).groupby("cluster")["bad"].mean()
    profile["share_of_hours"] = profile["hours"] / profile["hours"].sum()
    profile["hours_80pct"] = frame.groupby("cluster")["hour"].apply(hour_span)
    profile["top_weather"] = frame.groupby("cluster")["weather_main"].agg(lambda s: s.value_counts().index[0])
    profile["description"] = profile.apply(name_cluster, axis=1, volume_cuts=None)
    profile = profile.sort_values("mean_volume", ascending=False)
    logger.info("K-means with k=%d, silhouette %.3f", k, silhouette)
    for cid, row in profile.iterrows():
        logger.info("  cluster %d: %s, mean %.0f veh/h, %.1f%% of hours",
                    cid, row["description"], row["mean_volume"], 100 * row["share_of_hours"])

    kmeans_figures(search, frame, profile, k)
    return profile, search, silhouette, k


def kmeans_figures(search, frame, profile, k) -> None:
    fig, ax1 = plt.subplots(figsize=(7.5, 3.8))
    ax1.plot(search["k"], search["inertia"], marker="o", color=plotting.PALETTE[0])
    ax1.set_xlabel("Number of clusters k")
    ax1.set_ylabel("Inertia", color=plotting.PALETTE[0])
    ax2 = ax1.twinx()
    ax2.plot(search["k"], search["silhouette"], marker="s", color=plotting.PALETTE[1])
    ax2.set_ylabel("Silhouette", color=plotting.PALETTE[1])
    ax2.grid(False)
    ax1.axvline(k, color="grey", ls=":")
    ax1.set_title("Choosing k: elbow and silhouette")
    plotting.save(fig, config.FIGURE_DIR / "t2_kmeans_choose_k.png")

    order = list(profile.index)
    rng = np.random.default_rng(config.SEED)
    sample = frame.iloc[rng.choice(len(frame), 6000, replace=False)]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, cid in enumerate(order):
        part = sample[sample["cluster"] == cid]
        ax.scatter(part["hour"] + rng.uniform(-0.35, 0.35, len(part)), part["traffic_volume"], s=5, alpha=0.5,
                   color=plotting.PALETTE[i % len(plotting.PALETTE)], label=f"{cid}: {profile.loc[cid, 'description']}")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Vehicles/hour")
    ax.set_xticks(range(0, 24, 2))
    ax.set_title(f"K-means clusters (k={k}), 6,000 sampled hours")
    ax.legend(markerscale=3, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plotting.save(fig, config.FIGURE_DIR / "t2_kmeans_clusters.png")


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------
def time_band(hour: int) -> str:
    if hour < 6:
        return "Night (00-05)"
    if hour < 10:
        return "AM peak (06-09)"
    if hour < 15:
        return "Midday (10-14)"
    if hour < 19:
        return "PM peak (15-18)"
    return "Evening (19-23)"


def weather_item(main: str) -> str:
    if main in ("Clear", "Clouds"):
        return "Clear/Cloudy"
    if main in ("Rain", "Drizzle"):
        return "Rain/Drizzle"
    if main in ("Fog", "Mist", "Haze", "Smoke"):
        return "Low visibility"
    if main in ("Snow",):
        return "Snow"
    return "Thunderstorm/Squall"


TIME_PHRASE = {
    "Night (00-05)": "at night (00:00-05:59)",
    "AM peak (06-09)": "during the morning peak (06:00-09:59)",
    "Midday (10-14)": "around midday (10:00-14:59)",
    "PM peak (15-18)": "during the afternoon peak (15:00-18:59)",
    "Evening (19-23)": "in the evening (19:00-23:59)",
}

SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def baskets(table: pd.DataFrame) -> pd.DataFrame:
    dt = table["date_time"]
    day = np.where(table["is_holiday"] == 1, "Holiday",
                   np.where(dt.dt.dayofweek >= 5, "Weekend", "Weekday"))
    items = pd.DataFrame({
        "time": dt.dt.hour.map(time_band),
        "day": day,
        "weather": table["weather_main"].map(weather_item),
        "season": dt.dt.month.map(SEASON),
        "temp": pd.cut(table["temp"] - 273.15, [-100, -10, 0, 15, 100],
                       labels=["Very cold (<-10C)", "Freezing (-10-0C)", "Mild (0-15C)", "Warm (>15C)"]).astype(str),
        "congestion": table["congestion_category"],
    })
    onehot = pd.get_dummies(items.astype(str), prefix_sep="=").astype(bool)
    return onehot


def describe_rule(row) -> str:
    parts = {}
    for item in row["antecedents"]:
        key, value = item.split("=", 1)
        parts[key] = value
    bits = []
    if "day" in parts:
        bits.append({"Weekday": "a weekday", "Weekend": "a weekend", "Holiday": "a public holiday"}[parts["day"]])
    if "time" in parts:
        bits.append(TIME_PHRASE[parts["time"]])
    if "weather" in parts:
        bits.append("with " + parts["weather"].lower() + " weather")
    if "season" in parts:
        bits.append("in " + parts["season"].lower())
    if "temp" in parts:
        bits.append("when it is " + parts["temp"].split(" (")[0].lower())
    level = next(iter(row["consequents"])).split("=", 1)[1]
    if not bits[0].startswith(("a ", "at ", "in ", "around", "during", "with", "when")):
        bits.insert(0, "any day")
    lead = " ".join(bits)
    lead = ("On " + lead) if lead.startswith(("a ", "any day")) else lead[0].upper() + lead[1:]
    return (f"{lead}, volume falls in the {level} band {row['confidence']:.0%} of the time. "
            f"That is {row['lift']:.1f}x the {level} rate for a random hour.")


def run_rules(table: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    onehot = baskets(table)
    logger.info("Association rules: %d baskets, %d distinct items", len(onehot), onehot.shape[1])
    frequent = apriori(onehot, min_support=0.01, use_colnames=True, max_len=4)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
    is_target = rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)).startswith("congestion="))
    no_target_in_lhs = rules["antecedents"].apply(lambda s: not any(i.startswith("congestion=") for i in s))
    rules = rules[is_target & no_target_in_lhs].copy()
    logger.info("Rules with a congestion consequent: %d", len(rules))

    # Prune: keep a rule only if it beats every shorter rule with the same consequent
    # by at least 2 confidence points; otherwise the extra condition adds nothing.
    rules = rules.sort_values("antecedents", key=lambda s: s.apply(len))
    kept = []
    for _, rule in rules.iterrows():
        parents = [r for r in kept if r["consequents"] == rule["consequents"] and r["antecedents"] < rule["antecedents"]]
        if all(rule["confidence"] >= p["confidence"] + 0.02 for p in parents):
            kept.append(rule)
    pruned = pd.DataFrame(kept)
    dropped = len(rules) - len(pruned)
    if dropped:
        logger.warning("Pruned %d redundant rules (extra condition added < 2 points of confidence)", dropped)

    pruned = pruned.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    pruned["rule"] = pruned.apply(
        lambda r: " AND ".join(sorted(r["antecedents"])) + "  =>  " + next(iter(r["consequents"])), axis=1)
    pruned["plain_language"] = pruned.apply(describe_rule, axis=1)
    out = pruned[["rule", "support", "confidence", "lift", "plain_language"]]
    out.to_csv(config.RESULTS_DIR / "t2_association_rules_all.csv", index=False)

    # Highest-lift rules for each congestion level, so the report is not all "Severe"
    per_level = (out.assign(level=out["rule"].str.extract(r"congestion=(\w+)")[0])
                 .groupby("level", group_keys=False).head(3))
    top = pd.concat([out.head(top_n), per_level]).drop_duplicates("rule").reset_index(drop=True)
    for _, r in out.head(5).iterrows():
        logger.info("  lift %.2f | %s", r["lift"], r["rule"])
    rules_figure(out.head(top_n))
    return out, top


def rules_figure(top: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(top) + 1))
    labels = [r.replace("  =>  ", "\n=> ") for r in top["rule"]][::-1]
    ax.barh(range(len(top)), top["lift"][::-1], color=plotting.PALETTE[0])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels, fontsize=7)
    for i, (lift, conf) in enumerate(zip(top["lift"][::-1], top["confidence"][::-1])):
        ax.text(lift + 0.03, i, f"lift {lift:.2f}, conf {conf:.0%}", va="center", fontsize=7)
    ax.set_xlabel("Lift")
    ax.set_title("Highest-lift rules predicting congestion level")
    plotting.save(fig, config.FIGURE_DIR / "t2_association_rules_top.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=None, help="fix the number of clusters")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(__file__, args.verbose)
    config.ensure_dirs()

    results = ResultsFile(HERE / "unsupervised_results.txt")
    results.add("Input data loaded from Google Drive",
                input_data_summary(raw_data, DRIVE_FILE_ID, RAW_CSV, ROOT, INPUT_SOURCE))
    table = data.load_model_table(raw=raw_data)
    audit = json.loads((config.RESULTS_DIR / "data_audit.json").read_text())

    profile, search, silhouette, k = run_kmeans(table, args.k)
    all_rules, top_rules = run_rules(table)

    profile.to_csv(config.RESULTS_DIR / "t2_kmeans_profile.csv")
    search.to_csv(config.RESULTS_DIR / "t2_kmeans_k_search.csv", index=False)
    top_rules.to_csv(config.RESULTS_DIR / "t2_association_rules_top.csv", index=False)

    tracking.init()
    with tracking.run(config.EXPERIMENT_UNSUPERVISED, "kmeans-and-association-rules",
                      tracking.standard_tags(audit["data_sha256"])):
        mlflow.log_params({"k": k, "cluster_features": ",".join(CLUSTER_FEATURES),
                           "apriori_min_support": 0.01, "rule_min_confidence": 0.5})
        mlflow.log_metrics({"kmeans_silhouette": silhouette, "rules_kept": len(all_rules),
                            "top_rule_lift": float(all_rules["lift"].iloc[0])})
        for name in ("t2_kmeans_choose_k.png", "t2_kmeans_clusters.png", "t2_association_rules_top.png"):
            mlflow.log_artifact(str(config.FIGURE_DIR / name))
        mlflow.log_artifact(str(config.RESULTS_DIR / "t2_kmeans_profile.csv"))
        mlflow.log_artifact(str(config.RESULTS_DIR / "t2_association_rules_top.csv"))
    logger.info("Task 2 complete")

    results.add("K-means: inertia and silhouette for k = 2 to 10", numbered(search, 3))
    results.add("Chosen number of clusters", f"k = {k} (silhouette {silhouette:.3f}), using "
                + ", ".join(CLUSTER_FEATURES))
    results.add("K-means cluster profiles", numbered(profile.reset_index()[
        ["cluster", "description", "hours", "share_of_hours", "mean_volume", "working_day_share",
         "bad_weather_share", "mean_temp_c", "top_weather"]], 3))
    results.add("Association rules kept", f"{len(all_rules)} rules predicting the congestion level "
                "(Apriori, minimum support 1%, minimum confidence 50%, redundant rules pruned)")
    results.add("Highest-lift association rules", numbered(top_rules[["rule", "support", "confidence", "lift"]], 3))
    results.add("Association rules in plain language", "\n".join("- " + t for t in top_rules["plain_language"].head(8)))
    written = [p.relative_to(ROOT).as_posix() for p in [config.RESULTS_DIR / n for n in ("t2_kmeans_profile.csv", "t2_kmeans_k_search.csv", "t2_association_rules_top.csv", "t2_association_rules_all.csv")] + sorted(config.FIGURE_DIR.glob("t2_*.png")) if p.exists()]
    results.add("Files written", numbered(pd.DataFrame({"file": written})))
    logger.info("Results written to %s", results.save().name)



if __name__ == "__main__":
    main()
