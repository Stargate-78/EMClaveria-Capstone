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

DESCRIPTION = """Task 5: travel-time recommendation engine for the I-94 corridor.

The data covers one detector on one road, so there is no route choice to make.
The useful question is WHEN to travel. For a given day and weather the engine:

1. Builds a 24-hour volume profile with the champion Task 1 regressor
   (it already knows hour, weekday, month, holiday and weather).
2. Adds the historical spread (25th-75th percentile) for the same day type
   and hour, so the user sees how reliable "typical" is.
3. Slides a window of the requested length across the user's allowed hours
   and ranks windows by expected volume.
4. Flags hours that would meet the proxy high-risk definition when the
   weather is severe or low-visibility (using the champion classifier).
5. Writes a short plain-language recommendation.

Nothing here is a live traffic feed: it is a historical/model estimate.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

sys.path.insert(0, str(ROOT / "02_models"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from trafficml import config, data  # noqa: E402
from trafficml.features import build_features  # noqa: E402

logger = logging.getLogger(__name__)

DAY_TYPES = ("weekday", "saturday", "sunday", "holiday")

# Typical weather values when the user only names the weather type
WEATHER_DEFAULTS = {
    "Clear": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 5},
    "Clouds": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 75},
    "Drizzle": {"rain_1h": 0.3, "snow_1h": 0.0, "clouds_all": 90},
    "Rain": {"rain_1h": 1.5, "snow_1h": 0.0, "clouds_all": 90},
    "Thunderstorm": {"rain_1h": 4.0, "snow_1h": 0.0, "clouds_all": 90},
    "Snow": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 90},
    "Mist": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 90},
    "Fog": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 90},
    "Haze": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 75},
    "Smoke": {"rain_1h": 0.0, "snow_1h": 0.0, "clouds_all": 40},
    "Squall": {"rain_1h": 2.0, "snow_1h": 0.0, "clouds_all": 90},
}
TYPICAL_TEMP_C = {1: -10, 2: -7, 3: 0, 4: 8, 5: 15, 6: 21, 7: 23, 8: 22, 9: 17, 10: 9, 11: 1, 12: -7}


@dataclass
class TripRequest:
    day_type: str = "weekday"           # weekday / saturday / sunday / holiday
    month: int = 6
    weather: str = "Clear"
    temp_c: float | None = None         # None = typical for the month
    earliest: int = 6                   # first allowed departure hour
    latest: int = 21                    # last allowed departure hour
    duration_hours: int = 1             # how long the trip occupies the road
    travel_date: date | None = None     # optional: overrides day_type and month

    def resolved(self) -> "TripRequest":
        if self.travel_date is not None:
            weekday = self.travel_date.weekday()
            day_type = "weekday" if weekday < 5 else "saturday" if weekday == 5 else "sunday"
            return TripRequest(day_type, self.travel_date.month, self.weather, self.temp_c,
                               self.earliest, self.latest, self.duration_hours, self.travel_date)
        return self

    def validate(self) -> None:
        if self.day_type not in DAY_TYPES:
            raise ValueError(f"day_type must be one of {DAY_TYPES}")
        if self.weather not in WEATHER_DEFAULTS:
            raise ValueError(f"weather must be one of {sorted(WEATHER_DEFAULTS)}")
        if not 1 <= self.month <= 12:
            raise ValueError("month must be 1-12")
        if not (0 <= self.earliest <= 23 and 0 <= self.latest <= 23 and self.earliest <= self.latest):
            raise ValueError("earliest/latest must be hours 0-23 with earliest <= latest")
        if not 1 <= self.duration_hours <= 4:
            raise ValueError("duration_hours must be 1-4")
        if self.latest + self.duration_hours > 24:
            raise ValueError("trip would run past midnight; lower latest or duration")


@dataclass
class Recommendation:
    request: TripRequest
    profile: pd.DataFrame
    windows: pd.DataFrame
    best: list = field(default_factory=list)
    avoid: dict = field(default_factory=dict)
    risk_hours: list = field(default_factory=list)
    daytime: dict | None = None
    text: str = ""

    def to_dict(self) -> dict:
        return {
            "request": {k: (str(v) if isinstance(v, date) else v) for k, v in self.request.__dict__.items()},
            "best_windows": self.best,
            "avoid_window": self.avoid,
            "best_daytime_window": self.daytime,
            "proxy_risk_hours": self.risk_hours,
            "recommendation": self.text,
            "hourly_profile": [
                {"hour": int(r.hour), "expected_volume": round(float(r.expected_volume)),
                 "typical_low": round(float(r.typical_low)), "typical_high": round(float(r.typical_high)),
                 "risk_probability": round(float(r.risk_probability), 3)}
                for r in self.profile.itertuples()
            ],
        }


class TravelRecommender:
    def __init__(self, regressor=None, classifier=None, threshold: float | None = None, history: pd.DataFrame | None = None):
        self.regressor = regressor or joblib.load(config.ARTIFACT_DIR / "regressor_champion.joblib")
        self.classifier = classifier or joblib.load(config.ARTIFACT_DIR / "classifier_champion.joblib")
        if threshold is None:
            threshold = json.loads((config.ARTIFACT_DIR / "classifier_threshold.json").read_text())["threshold"]
        self.threshold = threshold
        if history is None:
            table = data.load_model_table(raw=raw_data)  # built from the data loaded above if missing
            history = table[table["split"].isin(["train", "valid"])]
        self.spread = self._historical_spread(history)
        logger.info("Recommender ready (risk threshold %.2f, history %d hours)", self.threshold, len(history))

    @staticmethod
    def day_type_of(frame: pd.DataFrame) -> pd.Series:
        dow = frame["date_time"].dt.dayofweek
        return pd.Series(np.select([frame["is_holiday"] == 1, dow == 5, dow == 6], ["holiday", "saturday", "sunday"],
                                   default="weekday"), index=frame.index)

    def _historical_spread(self, history: pd.DataFrame) -> pd.DataFrame:
        frame = history.assign(day_type=self.day_type_of(history), hour=history["date_time"].dt.hour)
        return frame.groupby(["day_type", "hour"])["traffic_volume"].quantile([0.25, 0.5, 0.75]).unstack()

    def _day_rows(self, req: TripRequest) -> pd.DataFrame:
        if req.travel_date is not None:
            day = pd.Timestamp(req.travel_date)
        else:
            # A representative date in that month with the right weekday
            day = pd.Timestamp(2018, req.month, 1)
            target = {"weekday": 2, "saturday": 5, "sunday": 6, "holiday": 0}[req.day_type]
            day += pd.Timedelta(days=(target - day.dayofweek) % 7)
        temp_c = req.temp_c if req.temp_c is not None else TYPICAL_TEMP_C[req.month]
        w = WEATHER_DEFAULTS[req.weather]
        rows = pd.DataFrame({
            "date_time": [day + pd.Timedelta(hours=h) for h in range(24)],
            "is_holiday": int(req.day_type == "holiday"),
            "temp": temp_c + 273.15,
            "rain_1h": w["rain_1h"],
            "snow_1h": w["snow_1h"],
            "clouds_all": w["clouds_all"],
            "weather_main": req.weather,
        })
        return rows

    def hourly_profile(self, req: TripRequest) -> pd.DataFrame:
        rows = self._day_rows(req)
        X = build_features(rows)
        profile = pd.DataFrame({"hour": range(24)})
        profile["expected_volume"] = np.clip(self.regressor.predict(X), 0, None)
        profile["risk_probability"] = self.classifier.predict_proba(X)[:, 1]
        spread_day = req.day_type if req.day_type in self.spread.index.get_level_values(0) else "weekday"
        hist = self.spread.loc[spread_day].reindex(range(24))
        profile["typical_low"] = hist[0.25].to_numpy()
        profile["typical_median"] = hist[0.5].to_numpy()
        profile["typical_high"] = hist[0.75].to_numpy()
        return profile

    @staticmethod
    def rank_windows(profile: pd.DataFrame, earliest: int, latest: int, duration: int) -> pd.DataFrame:
        rows = []
        for start in range(earliest, latest + 1):
            hours = list(range(start, start + duration))
            part = profile.set_index("hour").loc[hours]
            rows.append({"start": start, "end": start + duration,
                         "expected_volume": float(part["expected_volume"].mean()),
                         "max_risk": float(part["risk_probability"].max())})
        return pd.DataFrame(rows).sort_values("expected_volume").reset_index(drop=True)

    def recommend(self, req: TripRequest, top: int = 3) -> Recommendation:
        req = req.resolved()
        req.validate()
        profile = self.hourly_profile(req)
        windows = self.rank_windows(profile, req.earliest, req.latest, req.duration_hours)

        best, used = [], set()
        for _, w in windows.iterrows():
            hours = set(range(int(w["start"]), int(w["end"])))
            if hours & used:
                continue
            best.append({"start": f"{int(w['start']):02d}:00", "end": f"{int(w['end']):02d}:00",
                         "expected_volume": round(w["expected_volume"]), "proxy_risk": bool(w["max_risk"] >= self.threshold)})
            used |= hours
            if len(best) == top:
                break
        worst = windows.iloc[-1]
        avoid = {"start": f"{int(worst['start']):02d}:00", "end": f"{int(worst['end']):02d}:00",
                 "expected_volume": round(worst["expected_volume"])}
        in_range = profile[(profile["hour"] >= req.earliest) & (profile["hour"] < req.latest + req.duration_hours)]
        risk_hours = [int(h) for h in in_range.loc[in_range["risk_probability"] >= self.threshold, "hour"]]
        # Most people travel in the day, so also offer the quietest 09:00-17:00 window
        # when the overall winner is early morning or late evening.
        daytime = None
        day_windows = windows[(windows["start"] >= 9) & (windows["end"] <= 17)]
        first_start = int(best[0]["start"][:2])
        if len(day_windows) and not (9 <= first_start and first_start + req.duration_hours <= 17):
            d = day_windows.iloc[0]
            daytime = {"start": f"{int(d['start']):02d}:00", "end": f"{int(d['end']):02d}:00",
                       "expected_volume": round(d["expected_volume"])}
        rec = Recommendation(req, profile, windows, best, avoid, risk_hours, daytime)
        rec.text = self.explain(rec)
        logger.info("Recommendation for %s/%s/%s: best %s-%s (%d veh/h)", req.day_type, req.month, req.weather,
                    best[0]["start"], best[0]["end"], best[0]["expected_volume"])
        return rec

    @staticmethod
    def explain(rec: Recommendation) -> str:
        req, best, avoid = rec.request, rec.best, rec.avoid
        month = datetime(2000, req.month, 1).strftime("%B")
        if req.travel_date is not None:
            when = f"your trip on {req.travel_date:%A %d %B %Y}"
        else:
            when = {"weekday": "a weekday", "saturday": "a Saturday", "sunday": "a Sunday",
                    "holiday": "a public holiday"}[req.day_type] + f" journey in {month}"
        weather = "" if req.weather in ("Clear", "Clouds") else f" with {req.weather.lower()}"
        first = best[0]
        saving = 1 - first["expected_volume"] / max(avoid["expected_volume"], 1)
        text = (f"For {when}{weather}, consider travelling between {first['start']} and {first['end']}, "
                f"when the corridor typically carries about {first['expected_volume']:,} vehicles an hour")
        if saving > 0.1:
            text += f", roughly {saving:.0%} less than the busiest option ({avoid['start']}-{avoid['end']}, about {avoid['expected_volume']:,})."
        else:
            text += ". Traffic is fairly even across your allowed hours, so timing makes little difference."
        if len(best) > 1:
            others = " or ".join(f"{b['start']}-{b['end']}" for b in best[1:])
            text += f" If that does not suit, {others} are the next quietest."
        if rec.daytime:
            d = rec.daytime
            text += (f" If you need to travel during the day, {d['start']}-{d['end']} is the quietest daytime slot "
                     f"(about {d['expected_volume']:,} vehicles an hour).")
        if rec.risk_hours:
            span = ", ".join(f"{h:02d}:00" for h in rec.risk_hours[:6]) + ("..." if len(rec.risk_hours) > 6 else "")
            text += (f" With {req.weather.lower()}, the busy hours ({span}) match our high-risk proxy "
                     f"(heavy traffic in poor weather), so allow extra time. This is not an accident forecast.")
        return text
