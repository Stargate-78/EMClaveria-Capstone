"""Feature engineering for the westbound I-94 traffic data (Part 2, Task 2).

The input is the cleaned data from pipeline.py. The output has the same rows
plus new columns that a machine-learning model can use directly.

New columns
-----------
Time
    hour, day_of_week (Monday = 0), is_weekend, month, is_holiday, and
    cyclical sine/cosine pairs for hour, day of week and month.
Weather
    temp_c (Celsius), is_raining, is_snowing, is_precipitation,
    is_low_visibility, is_freezing, weather_group (rare types combined) and
    one 0/1 column per weather group (weather_Clear, weather_Clouds, ...).
Scaled numbers
    temp_c_zscore, clouds_all_minmax and rain_1h_log_minmax.
Target
    congestion_level (Low, Medium, High), congestion_code (0, 1, 2) and
    is_high_congestion (0 or 1).

How the congestion target is defined
------------------------------------
The categories come from the data itself, using quartiles of traffic_volume:

    Low     : traffic_volume below the first quartile (Q1)
    Medium  : traffic_volume from Q1 up to and including the third quartile (Q3)
    High    : traffic_volume above Q3

So about 25% of hours are Low, 50% Medium and 25% High. The thresholds are
worked out from the whole dataset passed in. When a model is trained later,
work them out from the training rows only and reuse them for the test rows,
so no information leaks from test to training.

This module only logs. It never adds handlers, because the entry-point script
(pipeline.py) decides where log messages go.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineeringError(Exception):
    """The data cannot be turned into features."""


REQUIRED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "date_time",
    "traffic_volume",
]
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
KELVIN_OFFSET = 273.15
NO_HOLIDAY = "No Holiday"  # the label written by pipeline.py

# Weather types that reduce how far a driver can see
LOW_VISIBILITY_TYPES = ("Fog", "Mist", "Haze", "Smoke")
# Weather types with fewer rows than this are combined into "Other"
RARE_WEATHER_MIN_ROWS = 100

CONGESTION_LABELS = ("Low", "Medium", "High")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def check_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Make sure the needed columns exist and date_time holds real dates."""
    missing = [name for name in REQUIRED_COLUMNS if name not in data.columns]
    if missing:
        raise FeatureEngineeringError(f"Columns needed for features are missing: {missing}")
    if data.empty:
        raise FeatureEngineeringError("There are no rows to build features from")

    data = data.copy()
    if not pd.api.types.is_datetime64_any_dtype(data["date_time"]):
        try:
            data["date_time"] = pd.to_datetime(data["date_time"], format=DATE_FORMAT)
        except (ValueError, TypeError) as error:
            raise FeatureEngineeringError(
                f"date_time is not in the form {DATE_FORMAT}: {error}"
            ) from error
    return data


def add_cycle(data: pd.DataFrame, column: str, period: int) -> None:
    """Add <column>_sin and <column>_cos.

    A plain number such as the hour treats 23 and 0 as far apart. On a clock
    they are neighbours. Sine and cosine put the values on a circle, so the
    end of the cycle sits next to the start.
    """
    angle = 2 * np.pi * data[column] / period
    data[f"{column}_sin"] = np.sin(angle)
    data[f"{column}_cos"] = np.cos(angle)


def constant_column_as_zero(values: pd.Series, name: str, value: float) -> pd.Series:
    """A column with one repeated value cannot be scaled, so it becomes 0.

    This can happen when a small slice of the data is processed (for example
    a period without any rain). Stopping the whole pipeline would be too harsh.
    """
    logger.warning(
        "Scaled %s to 0 for %d rows: every value is %s, so scaling is not possible",
        name,
        len(values),
        value,
    )
    return pd.Series(0.0, index=values.index)


def minmax_scale(values: pd.Series, name: str) -> pd.Series:
    """Rescale to the range 0 to 1."""
    lowest, highest = float(values.min()), float(values.max())
    logger.debug("Min-max scaling %s: min=%.4f max=%.4f", name, lowest, highest)
    if highest == lowest:
        return constant_column_as_zero(values, name, lowest)
    return (values - lowest) / (highest - lowest)


def zscore_scale(values: pd.Series, name: str) -> pd.Series:
    """Rescale to mean 0 and standard deviation 1."""
    mean, spread = float(values.mean()), float(values.std(ddof=0))
    logger.debug("Z-score scaling %s: mean=%.4f std=%.4f", name, mean, spread)
    if spread == 0:
        return constant_column_as_zero(values, name, mean)
    return (values - mean) / spread


# ---------------------------------------------------------------------------
# Time features
# ---------------------------------------------------------------------------
def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    moment = data["date_time"].dt

    data["hour"] = moment.hour
    data["day_of_week"] = moment.dayofweek  # Monday = 0 ... Sunday = 6
    data["is_weekend"] = (data["day_of_week"] >= 5).astype("int64")
    data["month"] = moment.month

    # Cyclical encodings
    add_cycle(data, "hour", 24)
    add_cycle(data, "day_of_week", 7)
    add_cycle(data, "month", 12)

    # In the raw data a holiday name appears only on the midnight row.
    # A holiday lasts all day, so every row on that date is marked.
    labelled = data["holiday"].ne(NO_HOLIDAY)
    holiday_dates = moment.normalize()[labelled].unique()
    data["is_holiday"] = moment.normalize().isin(holiday_dates).astype("int64")
    logger.info(
        "Time features added: %d holiday labels were spread over %d holiday rows "
        "on %d dates",
        int(labelled.sum()),
        int(data["is_holiday"].sum()),
        len(holiday_dates),
    )
    logger.info(
        "Weekend rows: %d of %d", int(data["is_weekend"].sum()), len(data)
    )
    return data


# ---------------------------------------------------------------------------
# Weather features
# ---------------------------------------------------------------------------
def add_weather_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()

    data["temp_c"] = (data["temp"] - KELVIN_OFFSET).round(2)
    data["is_raining"] = (data["rain_1h"] > 0).astype("int64")
    data["is_snowing"] = (data["snow_1h"] > 0).astype("int64")
    data["is_precipitation"] = (data["is_raining"] | data["is_snowing"]).astype("int64")
    data["is_low_visibility"] = data["weather_main"].isin(LOW_VISIBILITY_TYPES).astype("int64")
    data["is_freezing"] = (data["temp_c"] <= 0).astype("int64")

    # Very rare weather types give a model too little to learn from, so they
    # are combined into one group. The original weather_main is kept.
    counts = data["weather_main"].value_counts()
    rare = sorted(counts[counts < RARE_WEATHER_MIN_ROWS].index)
    data["weather_group"] = data["weather_main"].where(
        ~data["weather_main"].isin(rare), "Other"
    )
    logger.debug("Weather type counts: %s", counts.to_dict())
    if rare:
        logger.info(
            "Combined %d rare weather types into 'Other' (fewer than %d rows each): %s",
            len(rare),
            RARE_WEATHER_MIN_ROWS,
            rare,
        )

    # One 0/1 column for each weather group
    dummies = pd.get_dummies(data["weather_group"], prefix="weather", dtype="int64")
    data = pd.concat([data, dummies[sorted(dummies.columns)]], axis=1)
    logger.info(
        "Weather features added: %d one-hot columns and 5 indicator columns",
        len(dummies.columns),
    )
    return data


# ---------------------------------------------------------------------------
# Scaled numbers
# ---------------------------------------------------------------------------
def add_scaled_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add scaled copies of three continuous columns.

    Rain is very uneven: most hours have none. Taking the logarithm of
    1 + rain first stops a few heavy downpours from squeezing the rest.
    """
    data = data.copy()
    data["temp_c_zscore"] = zscore_scale(data["temp_c"], "temp_c")
    data["clouds_all_minmax"] = minmax_scale(data["clouds_all"], "clouds_all")
    data["rain_1h_log_minmax"] = minmax_scale(np.log1p(data["rain_1h"]), "log1p(rain_1h)")
    logger.info(
        "Scaled features added: temp_c_zscore, clouds_all_minmax, rain_1h_log_minmax"
    )
    return data


# ---------------------------------------------------------------------------
# Traffic target
# ---------------------------------------------------------------------------
def add_congestion_target(data: pd.DataFrame) -> pd.DataFrame:
    """Add the congestion category made from quartiles of traffic volume."""
    data = data.copy()
    volume = data["traffic_volume"].to_numpy()

    q1, median, q3 = np.quantile(volume, [0.25, 0.5, 0.75])
    # These numbers are only used to build the category, so they are
    # logged at DEBUG level.
    logger.debug("Congestion thresholds: Q1=%.1f median=%.1f Q3=%.1f", q1, median, q3)

    codes = np.select([volume < q1, volume <= q3], [0, 1], default=2)
    data["congestion_code"] = codes.astype("int64")
    data["congestion_level"] = pd.Categorical.from_codes(
        codes, categories=list(CONGESTION_LABELS), ordered=True
    )
    data["is_high_congestion"] = (codes == 2).astype("int64")

    shares = data["congestion_level"].value_counts(normalize=True).reindex(CONGESTION_LABELS)
    logger.info(
        "Congestion target added (Low < Q1, Medium Q1 to Q3, High > Q3): "
        "Low %.1f%%, Medium %.1f%%, High %.1f%%",
        *(100 * shares),
    )
    return data


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
def engineer_features(clean: pd.DataFrame) -> pd.DataFrame:
    """Build all ML-ready features from the cleaned data."""
    data = check_columns(clean)
    logger.info(
        "Feature engineering started: input shape is %d rows x %d columns",
        *data.shape,
    )
    original_columns = set(data.columns)

    # Flags written by pipeline.py are True/False; models prefer 0/1
    flag_columns = [c for c in data.columns if data[c].dtype == bool]
    if flag_columns:
        data[flag_columns] = data[flag_columns].astype("int64")
        logger.info("Converted %d True/False columns to 0/1: %s", len(flag_columns), flag_columns)

    for step in (
        add_time_features,
        add_weather_features,
        add_scaled_features,
        add_congestion_target,
    ):
        logger.debug("Starting step '%s' with %d columns", step.__name__, data.shape[1])
        data = step(data)

    new_columns = [c for c in data.columns if c not in original_columns]
    numeric_new = [c for c in new_columns if pd.api.types.is_numeric_dtype(data[c])]
    if data[new_columns].isna().any().any() or not np.isfinite(data[numeric_new]).all().all():
        raise FeatureEngineeringError("Final check failed: new features contain missing values")

    logger.info(
        "Feature engineering finished: output shape is %d rows x %d columns "
        "(%d new columns)",
        *data.shape,
        len(new_columns),
    )
    return data


def save_features(data: pd.DataFrame, path: Path) -> None:
    """Save the feature table. A temporary file is renamed, so a failed run
    never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        data.to_csv(
            temporary,
            index=False,
            encoding="utf-8",
            date_format=DATE_FORMAT,
            lineterminator="\n",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    logger.info(
        "Saved features to %s: %d rows, %d columns", path.name, len(data), len(data.columns)
    )
