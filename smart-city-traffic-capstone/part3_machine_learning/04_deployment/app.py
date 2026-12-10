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

DESCRIPTION = """Task 6.3: FastAPI mock-up serving the champion models.

Endpoints
    GET  /health            liveness check and loaded model versions
    POST /predict/volume    expected vehicles/hour for one hour + congestion band
    POST /predict/risk      proxy high-risk probability for one hour (NOT an accident forecast)
    POST /recommend         quietest travel windows for a day (Task 5 engine)

Every prediction is appended to 04_deployment/logs/predictions.jsonl so the
monitor (Task 6.4) can check what the API has actually been asked.

Run:  python 04_deployment/app.py      then open http://127.0.0.1:8000/docs
"""

import json
import logging
import time
import uuid
from datetime import date, datetime, timezone
from typing import Literal

sys.path.insert(0, str(ROOT / "02_models"))
sys.path.insert(0, str(ROOT / "05_recommendation_system"))

import joblib  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from recommender import TravelRecommender, TripRequest  # noqa: E402
from trafficml import config  # noqa: E402
from trafficml.data import bucket_volume, load_thresholds  # noqa: E402
from trafficml.features import build_features  # noqa: E402

logger = logging.getLogger(__name__)

PREDICTION_LOG = HERE / "logs" / "predictions.jsonl"
# Which input file the service was started with (reported by /health)
INPUT_DATA = {"file": RAW_CSV.relative_to(ROOT).as_posix(), "rows": len(raw_data),
              "sha256": EXPECTED_SHA256[:16], "source": INPUT_SOURCE}
WeatherMain = Literal["Clear", "Clouds", "Drizzle", "Rain", "Thunderstorm", "Snow", "Mist", "Fog", "Haze", "Smoke", "Squall"]
DISCLAIMER = ("Proxy label: heavy traffic during severe or low-visibility weather. "
              "Built without accident data; it does not predict accidents.")


class HourInput(BaseModel):
    date_time: datetime = Field(..., examples=["2018-01-15T08:00:00"])
    is_holiday: bool = False
    temp_c: float = Field(..., ge=-45, le=45, description="air temperature in Celsius")
    rain_1h: float = Field(0.0, ge=0, le=60, description="rain in the hour, mm")
    snow_1h: float = Field(0.0, ge=0, le=10, description="snow in the hour, mm water equivalent")
    clouds_all: int = Field(50, ge=0, le=100, description="cloud cover, %")
    weather_main: WeatherMain = "Clear"


class RecommendInput(BaseModel):
    day_type: Literal["weekday", "saturday", "sunday", "holiday"] = "weekday"
    month: int = Field(6, ge=1, le=12)
    travel_date: date | None = None
    weather: WeatherMain = "Clear"
    temp_c: float | None = Field(None, ge=-45, le=45)
    earliest: int = Field(6, ge=0, le=23)
    latest: int = Field(21, ge=0, le=23)
    duration_hours: int = Field(1, ge=1, le=4)


class ModelStore:
    """Loads the champion models once at start-up."""

    def __init__(self) -> None:
        self.regressor = joblib.load(config.ARTIFACT_DIR / "regressor_champion.joblib")
        self.classifier = joblib.load(config.ARTIFACT_DIR / "classifier_champion.joblib")
        self.threshold = json.loads((config.ARTIFACT_DIR / "classifier_threshold.json").read_text())["threshold"]
        self.thresholds = load_thresholds()
        self.cards = {t: json.loads((config.ARTIFACT_DIR / f"model_card_{t}.json").read_text())
                      for t in ("regressor", "classifier")}
        self.recommender = TravelRecommender(self.regressor, self.classifier, self.threshold)
        logger.info("Loaded regressor %s v%s and classifier %s v%s",
                    self.cards["regressor"]["algorithm"], self.cards["regressor"]["mlflow_version"],
                    self.cards["classifier"]["algorithm"], self.cards["classifier"]["mlflow_version"])


def to_frame(item: HourInput) -> pd.DataFrame:
    return pd.DataFrame([{
        "date_time": item.date_time.replace(tzinfo=None),
        "is_holiday": int(item.is_holiday),
        "temp": item.temp_c + 273.15,
        "rain_1h": item.rain_1h,
        "snow_1h": item.snow_1h,
        "clouds_all": item.clouds_all,
        "weather_main": item.weather_main,
    }])


def log_prediction(endpoint: str, payload: dict, result: dict, model_version: str) -> None:
    PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {"id": str(uuid.uuid4())[:8], "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "endpoint": endpoint, "model_version": model_version, "input": payload, "output": result}
    with open(PREDICTION_LOG, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def create_app(store: ModelStore | None = None) -> FastAPI:
    app = FastAPI(title="I-94 Traffic Intelligence API (Part 3 mock-up)", version="1.0.0",
                  description="Course mock-up. Single detector, westbound I-94. Not for operational use.")
    state = {"store": store}

    def get_store() -> ModelStore:
        if state["store"] is None:
            state["store"] = ModelStore()
        return state["store"]

    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000
        level = logging.WARNING if response.status_code >= 400 else logging.INFO
        logger.log(level, "%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code, ms)
        return response

    @app.get("/health")
    def health():
        s = get_store()
        return {"status": "ok",
                "regressor": f"{config.REGISTERED_REGRESSOR} v{s.cards['regressor']['mlflow_version']} ({s.cards['regressor']['algorithm']})",
                "classifier": f"{config.REGISTERED_CLASSIFIER} v{s.cards['classifier']['mlflow_version']} ({s.cards['classifier']['algorithm']})",
                "input_data": INPUT_DATA}

    @app.post("/predict/volume")
    def predict_volume(item: HourInput):
        s = get_store()
        frame = to_frame(item)
        volume = float(max(0.0, s.regressor.predict(build_features(frame))[0]))
        band = bucket_volume(pd.Series([volume]), s.thresholds).iloc[0]
        result = {"predicted_volume": round(volume), "congestion_category": band, "unit": "vehicles/hour",
                  "typical_error": "about +/-235 vehicles/hour (test-year MAE)"}
        log_prediction("volume", item.model_dump(mode="json"), result, s.cards["regressor"]["mlflow_version"])
        return result

    @app.post("/predict/risk")
    def predict_risk(item: HourInput):
        s = get_store()
        proba = float(s.classifier.predict_proba(build_features(to_frame(item)))[0, 1])
        result = {"proxy_risk_probability": round(proba, 4), "high_risk": proba >= s.threshold,
                  "threshold": s.threshold, "note": DISCLAIMER}
        log_prediction("risk", item.model_dump(mode="json"), result, s.cards["classifier"]["mlflow_version"])
        return result

    @app.post("/recommend")
    def recommend(item: RecommendInput):
        s = get_store()
        try:
            rec = s.recommender.recommend(TripRequest(**item.model_dump()))
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        out = rec.to_dict()
        log_prediction("recommend", item.model_dump(mode="json"),
                       {"best": out["best_windows"][0], "text": out["recommendation"]},
                       s.cards["regressor"]["mlflow_version"])
        return out

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    from trafficml.logging_setup import setup_logging

    setup_logging(__file__)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_config=None)
