"""Mini command-line app for the I-94 traffic features (Part 2, Task 4).

It answers questions from the feature table that the pipeline saved
(data/processed/traffic_features.csv). Run the pipeline first.

Commands
--------
lookup   what happened in one hour, and what is usual for that hour
peaks    the busiest hours of the day for a day or a kind of day
weather  how traffic looks in one type of weather
range    a summary of traffic between two dates
plan     the quietest hours in a time window (when to travel)

Examples
--------
    python 04_cli_app/traffic_cli.py lookup --when "2017-06-14 08:00"
    python 04_cli_app/traffic_cli.py peaks --day weekday --top 5
    python 04_cli_app/traffic_cli.py weather --type Rain
    python 04_cli_app/traffic_cli.py range --start 2016-12-20 --end 2016-12-31
    python 04_cli_app/traffic_cli.py plan --day fri --from 6 --to 20

Logging
-------
Every run writes to the console and to 06_pipeline_log/cli.log. The console
shows WARNING and ERROR messages. The log file receives INFO and above. Add
--verbose (debug mode) to see INFO and DEBUG messages on screen and to write
DEBUG messages, such as the full trace of a crash, to the log file. The
command and its arguments are logged at INFO.

The answers themselves are printed to the screen. Nothing else is printed.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_DIR / "data" / "processed" / "traffic_features.csv"
DEFAULT_LOG_FILE = PROJECT_DIR / "06_pipeline_log" / "cli.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(module)s | %(message)s"

NEEDED_COLUMNS = [
    "date_time",
    "traffic_volume",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "holiday",
    "weather_main",
    "temp_c",
    "rain_1h",
    "snow_1h",
    "congestion_level",
    "is_high_congestion",
]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_CHOICES_TEXT = "mon, tue, wed, thu, fri, sat, sun, weekday, weekend or all"
DATETIME_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d %H", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S")
DATE_FORMAT = "%Y-%m-%d"
EXIT_OK, EXIT_PROBLEM, EXIT_BAD_ARGUMENTS = 0, 1, 2


class CliInputError(Exception):
    """The person gave something the app cannot use. The message is shown as is."""


# ---------------------------------------------------------------------------
# Logging (this script is an entry point, so it sets up the handlers)
# ---------------------------------------------------------------------------
def set_up_logging(log_file: Path | None, verbose: bool = False) -> None:
    """Send log messages to the console and, when a file is given, to that file."""
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.WARNING)
    console.setFormatter(formatter)
    root.addHandler(console)
    if log_file is None:
        return

    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
    except OSError as error:
        logger.warning("Cannot write the log file %s (%s); logging to the console only", log_file, error)
    else:
        file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


class QuietParser(argparse.ArgumentParser):
    """An argument parser that reports mistakes through the log, not a traceback."""

    def error(self, message: str):
        logger.error("Invalid command line: %s. Use --help to see the options", message)
        raise SystemExit(EXIT_BAD_ARGUMENTS)


# ---------------------------------------------------------------------------
# Reading the input values
# ---------------------------------------------------------------------------
def parse_moment(text: str) -> datetime:
    """Turn text such as '2017-06-14 08:00' into a date and time (minutes ignored)."""
    for date_format in DATETIME_FORMATS:
        try:
            return datetime.strptime(text.strip(), date_format).replace(minute=0, second=0)
        except ValueError:
            continue
    raise CliInputError(
        f"'{text}' is not a valid date and time. Use YYYY-MM-DD HH:MM, "
        f"for example 2017-06-14 08:00"
    )


def parse_date(text: str, option: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(datetime.strptime(text.strip(), DATE_FORMAT))
    except ValueError as error:
        raise CliInputError(
            f"{option} '{text}' is not a valid date. Use YYYY-MM-DD, for example 2016-12-25"
        ) from error


def parse_day(text: str) -> tuple[str, list[int]]:
    """Returns a label and the matching day_of_week numbers (Monday = 0)."""
    word = text.strip().lower()
    groups = {
        "weekday": ("weekdays (Mon-Fri)", [0, 1, 2, 3, 4]),
        "weekend": ("weekends (Sat-Sun)", [5, 6]),
        "all": ("all days", list(range(7))),
    }
    if word in groups:
        return groups[word]
    for number, name in enumerate(DAY_NAMES):
        if len(word) >= 3 and name.lower().startswith(word):
            return name + "s", [number]
    raise CliInputError(f"'{text}' is not a day. Use one of: {DAY_CHOICES_TEXT}")


def check_whole_number(value: int, name: str, lowest: int, highest: int) -> int:
    if not lowest <= value <= highest:
        raise CliInputError(f"{name} must be between {lowest} and {highest}, not {value}")
    return value


# ---------------------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------------------
def load_features(path: Path) -> pd.DataFrame:
    """Read the feature table made by the pipeline."""
    if not path.exists():
        raise CliInputError(
            f"The feature file {path} does not exist. "
            f"Run 'python 01_pipeline_py/pipeline.py' first, or give another file with --data"
        )
    try:
        data = pd.read_csv(path, keep_default_na=False)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise CliInputError(f"The feature file {path} cannot be read: {error}") from error
    missing = [name for name in NEEDED_COLUMNS if name not in data.columns]
    if missing:
        raise CliInputError(
            f"The feature file {path} lacks columns {missing}. "
            f"Run the pipeline again to rebuild it"
        )
    if data.empty:
        raise CliInputError(f"The feature file {path} has no rows")
    try:
        data["date_time"] = pd.to_datetime(data["date_time"], format="%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError) as error:
        raise CliInputError(f"The date_time column in {path} is not valid: {error}") from error
    logger.info("Loaded %d rows x %d columns from %s", *data.shape, path)
    return data


# ---------------------------------------------------------------------------
# Showing answers
# ---------------------------------------------------------------------------
def format_table(title: str, headers: list[str], rows: list[list]) -> str:
    """A plain-text table. The first column is always the running number."""
    full_headers = ["No."] + headers
    body = [[str(number)] + [str(cell) for cell in row] for number, row in enumerate(rows, start=1)]
    widths = [
        max(len(full_headers[i]), *(len(line[i]) for line in body)) if body else len(full_headers[i])
        for i in range(len(full_headers))
    ]

    def line(cells):
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip()

    rule = "  ".join("-" * width for width in widths)
    return "\n".join([title, "", line(full_headers), rule, *(line(row) for row in body)])


def show_answer(text: str) -> None:
    """The only place the app prints. It prints answers, never progress."""
    print(text)


def hour_label(hour: int) -> str:
    return f"{hour:02d}:00"


def percent(value: float) -> str:
    return f"{value:.1f}%"


# ---------------------------------------------------------------------------
# Commands: each checks its arguments first, then loads the data (so a typo
# is reported at once) and returns the answer text
# ---------------------------------------------------------------------------
Loader = Callable[[], pd.DataFrame]


def holiday_name(data: pd.DataFrame, moment: datetime) -> str:
    """The data names a holiday only on its midnight row, so look at the whole date."""
    same_date = data[data["date_time"].dt.date == moment.date()]
    names = same_date.loc[same_date["holiday"] != "No Holiday", "holiday"].unique()
    return ", ".join(names) if len(names) else "yes"


def command_lookup(load: Loader, args: argparse.Namespace) -> str:
    moment = parse_moment(args.when)
    data = load()
    first, last = data["date_time"].min(), data["date_time"].max()
    if not first <= pd.Timestamp(moment) <= last:
        raise CliInputError(
            f"{moment:%Y-%m-%d %H:%M} is outside the data, which runs from "
            f"{first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M}"
        )
    found = data[data["date_time"] == pd.Timestamp(moment)]
    if found.empty:
        logger.warning("There is no record for %s (the data has gaps)", f"{moment:%Y-%m-%d %H:%M}")
        return f"No record exists for {moment:%Y-%m-%d %H:%M}. The data has gaps; try a nearby hour."

    day_type = data[
        (data["hour"] == moment.hour) & (data["is_weekend"] == int(moment.weekday() >= 5))
    ]
    usual = day_type["traffic_volume"].mean()
    blocks = []
    for number, (_, row) in enumerate(found.iterrows(), start=1):
        holiday = holiday_name(data, moment) if row["is_holiday"] else "none"
        rows = [
            ["Time", f"{moment:%Y-%m-%d %H:%M} ({DAY_NAMES[moment.weekday()]})"],
            ["Traffic volume", f"{int(row['traffic_volume']):,} vehicles"],
            ["Congestion level", str(row["congestion_level"])],
            ["Weather", f"{row['weather_main']}, {row['temp_c']:.1f} C"],
            ["Rain / snow in the hour", f"{row['rain_1h']:.2f} mm / {row['snow_1h']:.2f} mm"],
            ["Holiday", holiday],
            [
                f"Usual at {hour_label(moment.hour)}",
                f"{usual:,.0f} vehicles ({'weekend' if moment.weekday() >= 5 else 'weekday'} average)",
            ],
        ]
        title = f"Traffic at {moment:%Y-%m-%d %H:%M}"
        if len(found) > 1:
            title += f" (record {number} of {len(found)}: the data holds several readings for this hour)"
        blocks.append(format_table(title, ["Measure", "Value"], rows))
    return "\n\n".join(blocks)


def command_peaks(load: Loader, args: argparse.Namespace) -> str:
    label, days = parse_day(args.day)
    top = check_whole_number(args.top, "--top", 1, 24)
    data = load()
    chosen = data[data["day_of_week"].isin(days)]
    by_hour = chosen.groupby("hour").agg(
        average=("traffic_volume", "mean"),
        high=("is_high_congestion", "mean"),
        rows=("traffic_volume", "size"),
    )
    busiest = by_hour.sort_values("average", ascending=False).head(top)
    rows = [
        [hour_label(hour), f"{row.average:,.0f}", percent(100 * row.high), f"{int(row.rows):,}"]
        for hour, row in busiest.iterrows()
    ]
    return format_table(
        f"Busiest {len(rows)} hours on {label}",
        ["Hour", "Average vehicles", "Hours rated High", "Records"],
        rows,
    )


def command_weather(load: Loader, args: argparse.Namespace) -> str:
    data = load()
    known = sorted(data["weather_main"].unique())
    matches = [name for name in known if name.lower() == args.type.strip().lower()]
    if not matches:
        raise CliInputError(f"'{args.type}' is not a weather type. Choose from: {', '.join(known)}")
    chosen = data[data["weather_main"] == matches[0]]
    overall = data["traffic_volume"].mean()
    average = chosen["traffic_volume"].mean()
    share = chosen["congestion_level"].value_counts(normalize=True) * 100
    rows = [
        ["Records", f"{len(chosen):,} ({100 * len(chosen) / len(data):.1f}% of all hours)"],
        ["Average traffic", f"{average:,.0f} vehicles per hour"],
        ["All-weather average", f"{overall:,.0f} vehicles per hour"],
        ["Difference", f"{average - overall:+,.0f} vehicles per hour"],
        ["Hours rated Low / Medium / High", " / ".join(percent(share.get(level, 0.0)) for level in ("Low", "Medium", "High"))],
        ["Average temperature", f"{chosen['temp_c'].mean():.1f} C"],
    ]
    note = ""
    if len(chosen) < 100:
        note = f"\n\nNote: only {len(chosen)} records, so treat these averages with care."
    note += "\nNote: weather types occur at different times of day, so this is not a weather effect."
    return format_table(f"Traffic in {matches[0]} weather", ["Measure", "Value"], rows) + note


def command_range(load: Loader, args: argparse.Namespace) -> str:
    start = parse_date(args.start, "--start")
    end = parse_date(args.end, "--end")
    if start > end:
        raise CliInputError(f"--start ({args.start}) is after --end ({args.end})")
    data = load()
    chosen = data[(data["date_time"] >= start) & (data["date_time"] < end + pd.Timedelta(days=1))]
    if chosen.empty:
        first, last = data["date_time"].min(), data["date_time"].max()
        raise CliInputError(
            f"No records between {args.start} and {args.end}. "
            f"The data runs from {first:%Y-%m-%d} to {last:%Y-%m-%d}"
        )
    busiest = chosen.loc[chosen["traffic_volume"].idxmax()]
    quietest = chosen.loc[chosen["traffic_volume"].idxmin()]
    share = chosen["congestion_level"].value_counts(normalize=True) * 100
    rows = [
        ["Records", f"{len(chosen):,}"],
        ["Average traffic", f"{chosen['traffic_volume'].mean():,.0f} vehicles per hour"],
        ["Busiest hour", f"{busiest['date_time']:%Y-%m-%d %H:%M} ({int(busiest['traffic_volume']):,} vehicles)"],
        ["Quietest hour", f"{quietest['date_time']:%Y-%m-%d %H:%M} ({int(quietest['traffic_volume']):,} vehicles)"],
        ["Hours rated Low / Medium / High", " / ".join(percent(share.get(level, 0.0)) for level in ("Low", "Medium", "High"))],
        ["Holiday records", f"{int(chosen['is_holiday'].sum()):,}"],
    ]
    return format_table(f"Traffic from {args.start} to {args.end}", ["Measure", "Value"], rows)


def command_plan(load: Loader, args: argparse.Namespace) -> str:
    label, days = parse_day(args.day)
    first = check_whole_number(args.from_hour, "--from", 0, 23)
    last = check_whole_number(args.to_hour, "--to", 0, 23)
    top = check_whole_number(args.top, "--top", 1, 24)
    if first >= last:
        raise CliInputError(f"--from ({first}) must be earlier than --to ({last})")
    data = load()
    chosen = data[data["day_of_week"].isin(days) & data["hour"].between(first, last)]
    by_hour = chosen.groupby("hour").agg(
        average=("traffic_volume", "mean"), high=("is_high_congestion", "mean")
    )
    quietest = by_hour.sort_values("average").head(top)
    rows = [
        [hour_label(hour), f"{row.average:,.0f}", percent(100 * row.high)]
        for hour, row in quietest.iterrows()
    ]
    return format_table(
        f"Quietest {len(rows)} hours between {hour_label(first)} and {hour_label(last)} on {label}",
        ["Hour", "Average vehicles", "Hours rated High"],
        rows,
    )


COMMANDS = {
    "lookup": command_lookup,
    "peaks": command_peaks,
    "weather": command_weather,
    "range": command_range,
    "plan": command_plan,
}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = QuietParser(
        prog="traffic_cli.py",
        description="Ask questions about I-94 traffic. Run the pipeline first to make the data.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="feature file (default: data/processed/traffic_features.csv)")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE, help="log file (default: 06_pipeline_log/cli.log)")
    parser.add_argument("--verbose", action="store_true", help="debug mode: show INFO and DEBUG messages on screen and write DEBUG to the log file")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command", parser_class=QuietParser)

    lookup = commands.add_parser("lookup", help="traffic in one hour")
    lookup.add_argument("--when", required=True, help='date and time, e.g. "2017-06-14 08:00"')

    peaks = commands.add_parser("peaks", help="busiest hours of the day")
    peaks.add_argument("--day", default="weekday", help=f"{DAY_CHOICES_TEXT} (default: weekday)")
    peaks.add_argument("--top", type=int, default=5, help="how many hours to show (default: 5)")

    weather = commands.add_parser("weather", help="traffic in one type of weather")
    weather.add_argument("--type", required=True, help="weather type, e.g. Rain, Snow, Clear")

    span = commands.add_parser("range", help="summary between two dates")
    span.add_argument("--start", required=True, help="first date, YYYY-MM-DD")
    span.add_argument("--end", required=True, help="last date, YYYY-MM-DD")

    plan = commands.add_parser("plan", help="quietest hours in a time window")
    plan.add_argument("--day", default="weekday", help=f"{DAY_CHOICES_TEXT} (default: weekday)")
    plan.add_argument("--from", dest="from_hour", type=int, default=6, help="first hour, 0-23 (default: 6)")
    plan.add_argument("--to", dest="to_hour", type=int, default=20, help="last hour, 0-23 (default: 20)")
    plan.add_argument("--top", type=int, default=3, help="how many hours to show (default: 3)")
    return parser


def describe_arguments(args: argparse.Namespace) -> str:
    skipped = {"command", "data", "log_file", "verbose"}
    return ", ".join(f"{key}={value}" for key, value in vars(args).items() if key not in skipped)


def main(argv: list[str] | None = None) -> int:
    """Run one command. Returns 0 when it worked, 1 for a problem, 2 for bad arguments."""
    # The log options are read first, so that even a mistake in the command
    # line is written to the right log file.
    set_up_logging(None)
    try:
        log_options = QuietParser(add_help=False)
        log_options.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
        log_options.add_argument("--verbose", action="store_true")
        known, _ = log_options.parse_known_args(argv)
        set_up_logging(known.log_file, known.verbose)
        args = build_parser().parse_args(argv)
    except SystemExit as stop:
        if stop.code in (0, None):  # --help
            return EXIT_OK
        return int(stop.code)

    logger.info("Command: %s | arguments: %s", args.command, describe_arguments(args) or "none")
    try:
        answer = COMMANDS[args.command](lambda: load_features(args.data), args)
    except CliInputError as error:
        logger.error("%s", error)
        return EXIT_PROBLEM
    except Exception as error:  # noqa: BLE001 - last safety net: report simply, keep the trace in the file
        logger.error("Something unexpected went wrong (%s: %s). Run again with --verbose to record the details in the log file", type(error).__name__, error)
        logger.debug("Details of the unexpected problem", exc_info=True)
        return EXIT_PROBLEM
    show_answer(answer)
    logger.info("Command %s finished", args.command)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
