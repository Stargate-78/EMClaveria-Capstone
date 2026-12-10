"""Entry point for the westbound I-94 traffic pipeline (Part 2).

Stage 1 (this file) loads the raw CSV, checks its columns, cleans it and
saves the result. Stage 2 (feature_engineering.py) builds the ML-ready
features and Stage 3 (visualizations.py) draws the figures. Every important
event is written to the console and to a log file.

Run everything from the project folder:

    python 01_pipeline_py/pipeline.py

Add --clean-only to run Stage 1 alone.

The program asks where the raw CSV is and which folder should receive the
cleaned data and the log. Paths given as options are not asked for:

    python 01_pipeline_py/pipeline.py --input raw.csv --output out/clean.csv --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import logging.handlers
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging.
# Every module in this project gets its own logger with
# logging.getLogger(__name__) and never calls the root logger directly.
# Handlers (where the messages go) are attached here, in the entry-point
# script only. They sit on the root logger, so the messages of every module
# reach the same console and log file.
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(module)s | %(message)s"
_HANDLER_TAG = "_traffic_pipeline_handler"  # marks the handlers we add


def _own_handlers() -> list[logging.Handler]:
    return [
        h for h in logging.getLogger().handlers if getattr(h, _HANDLER_TAG, False)
    ]


def _remove_own_handlers() -> None:
    root = logging.getLogger()
    for handler in _own_handlers():
        root.removeHandler(handler)
        handler.close()


def start_console_logging(verbose: bool = False) -> None:
    """Show log messages on screen and hold a copy for the log file.

    The user may not have chosen the log folder yet, so every message is
    also kept in memory. add_log_file() writes those messages to the file
    first, which means nothing is missing from the log.
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # the handlers decide what is shown

    # Remove handlers from an earlier run so lines are not written twice
    _remove_own_handlers()

    # Third-party libraries are chatty at DEBUG level: keep only warnings
    for noisy in ("matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # The console handler goes first, so that a problem with the log file
    # can still be reported
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    setattr(console, _HANDLER_TAG, True)
    root.addHandler(console)

    # A very high flush level and large capacity: hold until we say so
    holding_area = logging.handlers.MemoryHandler(
        capacity=10_000, flushLevel=logging.CRITICAL + 1, flushOnClose=False
    )
    setattr(holding_area, _HANDLER_TAG, True)
    root.addHandler(holding_area)


def add_log_file(log_file: Path, verbose: bool = False) -> None:
    """Start writing to the log file, beginning with the held messages.

    The file gets INFO and above. DEBUG detail is written only in verbose
    (DEBUG) mode, the same rule as for the screen. The file is added to,
    not overwritten, so earlier runs stay available for review.
    """
    root = logging.getLogger()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    setattr(file_handler, _HANDLER_TAG, True)

    for handler in _own_handlers():
        if isinstance(handler, logging.handlers.MemoryHandler):
            # flush() does not check levels, so drop held messages the file should not get
            handler.buffer = [r for r in handler.buffer if r.levelno >= file_handler.level]
            handler.setTarget(file_handler)
            handler.flush()
            root.removeHandler(handler)
            handler.close()

    root.addHandler(file_handler)


def has_log_file() -> bool:
    return any(isinstance(h, logging.FileHandler) for h in _own_handlers())


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# This file lives in 01_pipeline_py/, so the project folder is one level up
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
DEFAULT_OUTPUT_FOLDER = PROJECT_DIR / "data" / "processed"
DEFAULT_LOG_FOLDER = PROJECT_DIR / "06_pipeline_log"
DEFAULT_FIGURES_FOLDER = PROJECT_DIR / "05_figures"
CLEAN_FILE_NAME = "traffic_clean.csv"
FEATURES_FILE_NAME = "traffic_features.csv"
LOG_FILE_NAME = "pipeline.log"

# The other stages live in their own numbered folders
STAGE_FOLDERS = ("02_feature_engineering_py", "03_visualizations_py")
MAX_ATTEMPTS = 3  # how many times a question can be answered wrongly

EXPECTED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]

TEXT_COLUMNS = ["holiday", "weather_main", "weather_description"]
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]

# Columns whose bad values are replaced with a monthly median.
# traffic_volume is left out on purpose: it is what we later want to predict,
# so we do not invent values for it.
IMPUTE_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all"]

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Lowest and highest values we accept (both ends included).
#   temp     : -60 to 60 degrees Celsius, written in kelvin. 0 K fails this.
#   rain_1h  : up to 305 mm, about the record rainfall for one hour in the USA.
#              The faulty reading of about 9,800 mm fails this by a wide margin.
#   snow_1h  : the same limit is used as a generous upper bound.
#   clouds_all : a percentage.
PLAUSIBLE_RANGES = {
    "temp": (213.15, 333.15),
    "rain_1h": (0.0, 305.0),
    "snow_1h": (0.0, 305.0),
    "clouds_all": (0.0, 100.0),
}

# Words that really mean "nothing was recorded"
MISSING_WORDS = {"", "nan", "null", "n/a", "na"}


class PipelineError(Exception):
    """A problem that means the pipeline cannot continue."""


class SchemaError(PipelineError):
    """The file does not have the columns we expect."""


# ---------------------------------------------------------------------------
# Step 1: load the raw file
# ---------------------------------------------------------------------------
def file_sha256(path: Path) -> str:
    """Return a fingerprint of a file, used to show which data was processed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw_data(path: Path) -> pd.DataFrame:
    """Read the CSV as text, checking each line as we go.

    Everything is read as text so that nothing is silently changed. This
    matters here: pandas would otherwise read the word "None" in the holiday
    column as a missing value.
    """
    records: list[list[str]] = []
    blank_lines = 0

    # utf-8-sig also copes with the hidden marker some spreadsheet apps add
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)

        header = next(reader, None)
        if header is None:
            raise PipelineError(f"The file is empty: {path}")
        header = [name.strip() for name in header]

        for row in reader:
            if not row:
                blank_lines += 1
                continue
            if len(row) != len(header):
                raise PipelineError(
                    f"Line {reader.line_num} has {len(row)} fields, "
                    f"but the header has {len(header)}"
                )
            records.append(row)

    data = pd.DataFrame(records, columns=header)
    logger.info(
        "Loaded raw file %s: %d rows, %d columns",
        path.name,
        len(data),
        len(data.columns),
    )
    if blank_lines:
        logger.warning("Dropped %d rows: the lines were blank", blank_lines)
    return data


# ---------------------------------------------------------------------------
# Step 2: check the columns before doing anything else with the data
# ---------------------------------------------------------------------------
def validate_schema(data: pd.DataFrame) -> pd.DataFrame:
    """Check that every expected column is present exactly once."""
    columns = list(data.columns)

    repeated = sorted({name for name in columns if columns.count(name) > 1})
    if repeated:
        raise SchemaError(f"Column names appear more than once: {repeated}")

    missing = [name for name in EXPECTED_COLUMNS if name not in columns]
    if missing:
        raise SchemaError(f"Expected columns are missing: {missing}")

    if data.empty:
        raise PipelineError("The file has column headings but no data rows")

    extra = [name for name in columns if name not in EXPECTED_COLUMNS]
    if extra:
        logger.warning(
            "Modified %d rows: removed unexpected columns %s", len(data), extra
        )

    logger.info(
        "Schema check passed: all %d expected columns are present",
        len(EXPECTED_COLUMNS),
    )
    return data[EXPECTED_COLUMNS].copy()


# ---------------------------------------------------------------------------
# Step 3: make text categories consistent
# ---------------------------------------------------------------------------
def report_change(count: int, step: str, reason: str) -> None:
    """Log a WARNING if rows changed, or an INFO line if none did.

    This way every cleaning check leaves a trace, even when it finds nothing.
    """
    if count:
        logger.warning("%s: %d rows affected. Reason: %s", step, count, reason)
    else:
        logger.info("%s: 0 rows affected", step)


def standardise_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Tidy spacing and capital letters, and name missing values clearly."""
    data = data.copy()

    for column in TEXT_COLUMNS:
        # Remove spaces at the ends and squeeze repeated spaces into one
        tidy = data[column].str.strip().str.replace(r"\s+", " ", regex=True)
        report_change(
            int((tidy != data[column]).sum()),
            f"Spacing in {column}",
            "removed extra spaces",
        )
        data[column] = tidy

    # The same description appears with different capitals,
    # for example "sky is clear" and "Sky is Clear"
    lowered = data["weather_description"].str.lower()
    report_change(
        int((lowered != data["weather_description"]).sum()),
        "Capitals in weather_description",
        "changed to lower case",
    )
    data["weather_description"] = lowered

    titled = data["weather_main"].str.title()
    report_change(
        int((titled != data["weather_main"]).sum()),
        "Capitals in weather_main",
        "changed to title case",
    )
    data["weather_main"] = titled

    # In holiday, the word "None" means the hour is not labelled as a holiday.
    # A clearer label also stops other tools reading it as a missing value.
    is_none = data["holiday"].str.lower() == "none"
    data.loc[is_none, "holiday"] = "No Holiday"
    report_change(int(is_none.sum()), "Holiday label", "'None' renamed to 'No Holiday'")

    blank_labels = {"holiday": "No Holiday", "weather_main": "Unknown",
                    "weather_description": "unknown"}
    for column, label in blank_labels.items():
        is_missing = data[column].str.lower().isin(MISSING_WORDS)
        data.loc[is_missing, column] = label
        report_change(
            int(is_missing.sum()),
            f"Missing text in {column}",
            f"filled with '{label}'",
        )
    return data


# ---------------------------------------------------------------------------
# Step 4: parse dates and numbers
# ---------------------------------------------------------------------------
def parse_datetimes(data: pd.DataFrame) -> pd.DataFrame:
    """Turn date_time into real dates. Rows with invalid dates are dropped."""
    data = data.copy()
    parsed = pd.to_datetime(
        data["date_time"].str.strip(), format=DATE_FORMAT, errors="coerce"
    )
    invalid = parsed.isna()
    report_change(
        int(invalid.sum()),
        "Date check (rows dropped)",
        f"date_time was missing, impossible or not in the form {DATE_FORMAT}",
    )
    data["date_time"] = parsed
    return data.loc[~invalid].copy()


def convert_numbers(data: pd.DataFrame) -> pd.DataFrame:
    """Turn the numeric columns into numbers.

    Bad weather values become missing and are filled in later.
    Rows without a usable traffic count are dropped.
    """
    data = data.copy()

    for column in NUMERIC_COLUMNS:
        numbers = pd.to_numeric(data[column].str.strip(), errors="coerce")
        numbers = numbers.astype("float64").replace([np.inf, -np.inf], np.nan)
        report_change(
            int(numbers.isna().sum()),
            f"Number check for {column}",
            "value was missing or not a finite number, so it is marked missing",
        )
        data[column] = numbers

    traffic = data["traffic_volume"]
    unusable = traffic.isna() | (traffic < 0) | (traffic % 1 != 0)
    report_change(
        int(unusable.sum()),
        "Traffic count check (rows dropped)",
        "traffic_volume must be a whole number of 0 or more, and is never imputed",
    )
    return data.loc[~unusable].copy()


# ---------------------------------------------------------------------------
# Step 5: remove duplicate rows
# ---------------------------------------------------------------------------
def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that match an earlier row in every original column.

    Different rows for the same hour are kept. They often carry different
    weather labels.
    """
    repeated = data.duplicated(subset=EXPECTED_COLUMNS, keep="first")
    report_change(
        int(repeated.sum()),
        "Exact duplicates (rows dropped)",
        "identical to an earlier row after the text was tidied",
    )
    data = data.loc[~repeated].copy()

    shared_hours = int(data["date_time"].duplicated().sum())
    if shared_hours:
        logger.warning(
            "Data issue: %d extra rows share a date_time with another row. "
            "Reason kept: they are not exact duplicates",
            shared_hours,
        )
    return data


# ---------------------------------------------------------------------------
# Step 6: find impossible and suspicious values
# ---------------------------------------------------------------------------
def mark_impossible_values(data: pd.DataFrame) -> pd.DataFrame:
    """Mark values outside the plausible ranges as missing."""
    data = data.copy()
    for column, (lowest, highest) in PLAUSIBLE_RANGES.items():
        impossible = data[column].notna() & ~data[column].between(lowest, highest)
        report_change(
            int(impossible.sum()),
            f"Impossible values in {column}",
            f"outside {lowest} to {highest}, so marked missing before imputing",
        )
        data.loc[impossible, column] = np.nan
    return data


def flag_zero_traffic(data: pd.DataFrame) -> pd.DataFrame:
    """Add a column that marks hours with no traffic, without changing them.

    A zero could be real (for example a closed road) or a recording fault.
    The data alone cannot tell us which, so a person should check.
    """
    data = data.copy()
    data["traffic_zero_flag"] = data["traffic_volume"] == 0
    report_change(
        int(data["traffic_zero_flag"].sum()),
        "Zero traffic (flagged, values kept)",
        "may be real or a fault, so review is needed",
    )
    return data


# ---------------------------------------------------------------------------
# Step 7: fill missing values using the median for that month
# ---------------------------------------------------------------------------
def choose_median(
    values: pd.Series, months: pd.Series, month: pd.Period
) -> tuple[float, str]:
    """Pick the best median available for one month.

    values holds only original readings (gaps are still empty), so filled-in
    numbers never feed into another median.
    """
    same_month = values[months == month].dropna()
    if not same_month.empty:
        return float(same_month.median()), "median of the same year and month"

    same_calendar_month = values[months.dt.month == month.month].dropna()
    if not same_calendar_month.empty:
        return (
            float(same_calendar_month.median()),
            "no valid value that month, so used this calendar month across all years",
        )

    everything = values.dropna()
    if not everything.empty:
        return (
            float(everything.median()),
            "no valid value for this calendar month, so used the whole dataset",
        )

    raise PipelineError(f"Cannot impute '{values.name}': it has no valid values")


def impute_by_month(data: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps one column and one month at a time, and flag filled rows."""
    data = data.copy()
    months = data["date_time"].dt.to_period("M")

    for column in IMPUTE_COLUMNS:
        original = data[column].copy()
        gaps = original.isna()
        data[f"{column}_imputed"] = gaps

        if not gaps.any():
            logger.info("Imputation of %s: 0 rows affected", column)
            continue

        for month in sorted(months[gaps].unique()):
            rows = gaps & (months == month)
            median, source = choose_median(original, months, month)
            if column == "clouds_all":
                median = float(round(median))  # keep percentages whole
            data.loc[rows, column] = median
            logger.warning(
                "Imputed %s for %s: %d rows affected, new value %.2f. "
                "Reason: missing or impossible reading, filled with %s",
                column,
                month,
                int(rows.sum()),
                median,
                source,
            )
    return data


# ---------------------------------------------------------------------------
# Step 8: final checks and saving
# ---------------------------------------------------------------------------
def finalise(data: pd.DataFrame) -> pd.DataFrame:
    """Sort by time, set final data types and confirm the data is clean."""
    if data.empty:
        raise PipelineError("No usable rows are left after cleaning")

    # Filling gaps could, in rare cases, make two rows identical
    data = data.copy()
    new_repeats = data.duplicated(subset=EXPECTED_COLUMNS, keep="first")
    report_change(
        int(new_repeats.sum()),
        "Duplicates after imputation (rows dropped)",
        "rows became identical once gaps were filled",
    )
    data = data.loc[~new_repeats]

    # A stable sort keeps the original order for rows in the same hour
    data = data.sort_values("date_time", kind="stable").reset_index(drop=True)
    data = data.astype({"clouds_all": "int64", "traffic_volume": "int64"})

    if data[EXPECTED_COLUMNS].isna().any().any():
        raise PipelineError("Final check failed: missing values remain")
    for column, (lowest, highest) in PLAUSIBLE_RANGES.items():
        if not data[column].between(lowest, highest).all():
            raise PipelineError(f"Final check failed: bad values remain in {column}")

    logger.info("Final validation passed: %d rows are ready to save", len(data))
    return data


def save_data(data: pd.DataFrame, path: Path) -> None:
    """Save the cleaned data.

    We write to a temporary file first and then rename it, so a failed run
    never leaves a half-written output file behind.
    """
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
        "Saved cleaned data to %s: %d rows, %d columns",
        path.name,
        len(data),
        len(data.columns),
    )
    logger.info("Output file SHA-256: %s", file_sha256(path))


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------
def run_pipeline(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Run the pipeline steps in order."""
    if input_path.resolve() == output_path.resolve():
        raise PipelineError("The output file must not overwrite the raw input file")

    data = load_raw_data(input_path)
    # The columns are checked before any other work on the data
    data = validate_schema(data)

    logger.info("Input file SHA-256: %s", file_sha256(input_path))
    logger.debug(
        "Python %s, pandas %s, numpy %s",
        platform.python_version(),
        pd.__version__,
        np.__version__,
    )

    # Each cleaning step takes the data and returns an improved copy
    cleaning_steps = [
        standardise_categories,
        parse_datetimes,
        convert_numbers,
        remove_duplicates,
        mark_impossible_values,
        flag_zero_traffic,
        impute_by_month,
        finalise,
    ]
    for step in cleaning_steps:
        logger.debug("Starting step '%s' with %d rows", step.__name__, len(data))
        data = step(data)

    save_data(data, output_path)
    return data


# ---------------------------------------------------------------------------
# Stages 2 and 3: features and figures
# ---------------------------------------------------------------------------
def load_stage_modules():
    """Import the feature and figure modules from their numbered folders.

    Folder names that start with a digit cannot be imported as packages, so
    each folder is added to the search path instead. The import happens only
    when these stages run, so --clean-only does not need matplotlib.
    """
    for folder in STAGE_FOLDERS:
        location = str(PROJECT_DIR / folder)
        if location not in sys.path:
            sys.path.insert(0, location)
    import feature_engineering  # noqa: PLC0415
    import visualizations  # noqa: PLC0415

    return feature_engineering, visualizations


def run_later_stages(
    clean: pd.DataFrame, features_path: Path, figures_folder: Path
) -> pd.DataFrame:
    """Build the features, save them and draw the figures."""
    feature_engineering, visualizations = load_stage_modules()
    try:
        features = feature_engineering.engineer_features(clean)
        feature_engineering.save_features(features, features_path)
        visualizations.make_all_figures(features, figures_folder)
    except (
        feature_engineering.FeatureEngineeringError,
        visualizations.VisualizationError,
    ) as error:
        raise PipelineError(str(error)) from error
    return features


# ---------------------------------------------------------------------------
# Asking the user for file locations
# ---------------------------------------------------------------------------
def ask(question: str) -> str:
    """Show a question and return what the user types."""
    try:
        answer = input(question)
    except EOFError:
        raise PipelineError(
            "No answer was received. To run without questions, use "
            "--input, --output and --overwrite"
        ) from None
    logger.debug("Question: %r Answer: %r", " ".join(question.split()), answer)
    return answer.strip()


def to_path(answer: str, default: Path) -> Path:
    """Turn typed text into a path. A blank answer means the default.

    Quotes around the whole answer are removed, because "Copy as path" and
    drag-and-drop often add them.
    """
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in "\"'":
        answer = answer[1:-1].strip()
    return Path(answer).expanduser() if answer else default


def is_same_file(first: Path, second: Path) -> bool:
    if first.exists() and second.exists():
        return first.samefile(second)
    return first.resolve() == second.resolve()


def find_input_problem(path: Path) -> str | None:
    """Say why a file cannot be used as input, or return None if it can."""
    if not path.exists():
        return "no file was found at this path"
    if not path.is_file():
        return "this is not a file (type the full path, including the file name)"
    with path.open("rb") as handle:  # raises OSError if it cannot be read
        handle.read(1)
    return None


def find_output_problem(input_path: Path, output_path: Path, log_path: Path) -> str | None:
    """Say why the output locations cannot be used, or return None."""
    temporary = output_path.with_name(output_path.name + ".tmp")
    features_path = output_path.with_name(FEATURES_FILE_NAME)
    for target in (output_path, temporary, features_path, log_path):
        if is_same_file(target, input_path):
            return "the output must not overwrite the raw input file"
    if log_path.suffix.lower() == ".csv":
        return "the log file must not be a CSV file"
    if is_same_file(output_path, log_path):
        return "the cleaned data and the log must be different files"

    for target in (output_path, log_path):
        folder = target.parent
        if folder.exists() and not folder.is_dir():
            return f"{folder} is a file, not a folder"
        if target.is_dir():
            return f"{target} is a folder, so a file cannot be saved there"
        folder.mkdir(parents=True, exist_ok=True)
        # Creating a throwaway file proves that we are allowed to write here
        with tempfile.TemporaryFile(dir=folder):
            pass
    return None


def confirm_replace(path: Path) -> bool:
    """Ask before replacing a file. Anything except a clear yes means no."""
    for _ in range(MAX_ATTEMPTS):
        answer = ask(f"\n{path} already exists. Replace it? [y/N]: ").lower()
        if answer in ("y", "yes"):
            logger.warning("The existing file %s will be replaced: user agreed", path)
            return True
        if answer in ("", "n", "no"):
            break
        logger.warning("Please answer y or n (you typed %r)", answer)
    logger.info("The existing file %s will be kept", path)
    return False


def ask_input_path() -> Path:
    question = (
        "\nWhere is the raw CSV file? Type the full path.\n"
        f"[Press Enter to use {DEFAULT_INPUT}]\n> "
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        answer = ask(question)
        try:
            path = to_path(answer, DEFAULT_INPUT)
            problem = find_input_problem(path)
        except (OSError, RuntimeError, ValueError) as error:
            problem = str(error)
        if problem is None:
            return path
        logger.warning(
            "Input path rejected (attempt %d of %d): %r: %s",
            attempt, MAX_ATTEMPTS, answer or str(DEFAULT_INPUT), problem,
        )
    raise PipelineError(f"No usable input file after {MAX_ATTEMPTS} attempts")


def ask_output_paths(
    input_path: Path, log_file: Path | None, overwrite: bool
) -> tuple[Path, Path]:
    """Ask for one folder and return the data path and the log path."""
    question = (
        f"\nWhich folder should receive the data files ({CLEAN_FILE_NAME}"
        f" and {FEATURES_FILE_NAME})?\n"
        f"[Press Enter to use {DEFAULT_OUTPUT_FOLDER}]\n> "
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        answer = ask(question)
        try:
            folder = to_path(answer, DEFAULT_OUTPUT_FOLDER)
            output_path = folder / CLEAN_FILE_NAME
            log_path = log_file or DEFAULT_LOG_FOLDER / LOG_FILE_NAME
            problem = find_output_problem(input_path, output_path, log_path)
        except (OSError, RuntimeError, ValueError) as error:
            problem = str(error)
        if problem is None:
            if overwrite or not output_path.exists() or confirm_replace(output_path):
                return output_path, log_path
            problem = "the existing file was not replaced; choose another folder"
        logger.warning(
            "Output folder rejected (attempt %d of %d): %r: %s",
            attempt, MAX_ATTEMPTS, answer or str(DEFAULT_OUTPUT_FOLDER), problem,
        )
    raise PipelineError(f"No usable output folder after {MAX_ATTEMPTS} attempts")


def choose_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Return the input, output and log paths, asking for any not given."""
    if args.input is None:
        args.input = ask_input_path()  # remembered for error handling
    input_path = args.input

    if args.output is None:
        output_path, log_path = ask_output_paths(
            input_path, args.log_file, args.overwrite
        )
    else:
        output_path = args.output
        log_path = args.log_file or DEFAULT_LOG_FOLDER / LOG_FILE_NAME
        problem = find_output_problem(input_path, output_path, log_path)
        if problem:
            raise PipelineError(f"Output path rejected: {problem}")
        if output_path.exists() and not args.overwrite:
            if not confirm_replace(output_path):
                raise PipelineError("Stopped: the existing output file was kept")

    logger.info("Input file: %s", input_path.resolve())
    logger.info("Cleaned data will be saved to: %s", output_path.resolve())
    logger.info("Log file: %s", log_path.resolve())
    return input_path, output_path, log_path


def save_log_after_failure(args: argparse.Namespace) -> None:
    """If we failed before the log was opened, still keep a written record."""
    if has_log_file():
        return
    for candidate in (args.log_file, DEFAULT_LOG_FOLDER / LOG_FILE_NAME):
        if candidate is None or candidate.suffix.lower() == ".csv":
            continue
        try:
            if args.input is not None and is_same_file(candidate, args.input):
                continue
            add_log_file(candidate, args.verbose)
        except OSError as error:
            logger.warning("Could not open the log file %s: %s", candidate, error)
            continue
        logger.info("This failed run is recorded in %s", candidate)
        return


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean the I-94 traffic data, build features and draw figures. "
        "You are asked for any file location not given as an option."
    )
    parser.add_argument("--input", type=Path, help="raw CSV file")
    parser.add_argument(
        "--output",
        type=Path,
        help="full file path for the clean data (features are saved beside it)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        help=f"log file (default: {LOG_FILE_NAME} in 06_pipeline_log)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_FOLDER,
        help="folder for the figures (default: 05_figures)",
    )
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="run the cleaning stage only (no features or figures)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output file without asking",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="debug mode: show DEBUG messages on screen and write them to the log file"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline. Returns 0 on success and 1 on failure."""
    args = parse_arguments(argv)
    start_console_logging(args.verbose)
    logger.info("Pipeline started")
    try:
        input_path, output_path, log_path = choose_paths(args)
        add_log_file(log_path, args.verbose)
        clean = run_pipeline(input_path, output_path)
        if args.clean_only:
            logger.info("Stages 2 and 3 skipped because --clean-only was given")
        else:
            run_later_stages(
                clean, output_path.with_name(FEATURES_FILE_NAME), args.figures_dir
            )
    except KeyboardInterrupt:
        save_log_after_failure(args)
        logger.error("Pipeline stopped by the user (Ctrl+C)", exc_info=True)
        return 1
    except (PipelineError, OSError, UnicodeError, csv.Error) as error:
        save_log_after_failure(args)
        logger.error("Pipeline failed: %s", error, exc_info=True)
        return 1
    except Exception as error:  # last safety net, so nothing goes unlogged
        save_log_after_failure(args)
        logger.error("Pipeline failed unexpectedly: %s", error, exc_info=True)
        return 1

    logger.info("Pipeline finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
