"""Validate the raw Walmart M5 files in data/raw/.

Group 1: file shapes (rows, columns, column names, memory use).
Group 2: calendar checks (dates, day keys, week keys, SNAP, events, sales coverage).
Group 3: sales-file checks (product identity, hierarchy, quantities, zero
         patterns, unusual values), processed in blocks of rows to save memory.
Group 4: consistency between the two sales files (product-store match, day
         alignment, identical overlapping values, the extra days' units).
Group 5: sell prices (keys, price values, links to the calendar and to the
         primary sales file, price-history patterns).
Group 6: sales–calendar–price join (record and unit coverage, unmatched reasons,
         low listed prices, estimated product sales value with reconciliation).

Read-only: this script never modifies files in data/raw/.
Run from the project root:
    .venv/bin/python src/validate_data.py
    .venv/bin/python src/validate_data.py --verify-totals   # adds a slower, independent totals cross-check
"""

import csv
import functools
import gc
import hashlib
import math
import re
import sys
from collections import Counter
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, Context, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

EXPECTED_FILES = [
    "calendar.csv",
    "sell_prices.csv",
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "sample_submission.csv",
]

DAY_COLUMN = re.compile(r"^d_\d+$")

# PASS = check succeeded, INFO = measured fact (not pass/fail),
# FAIL = genuine validation problem.
PASS, INFO, FAIL = "PASS", "INFO", "FAIL"
results = []  # list of (level, filename, message)


def record(level, filename, message):
    results.append((level, filename, message))
    print(f"  [{level}] {message}")


def describe_columns(columns):
    """List columns in full, but summarise the long run of d_<n> day columns."""
    day_cols = [c for c in columns if DAY_COLUMN.match(c)]
    other_cols = [c for c in columns if not DAY_COLUMN.match(c)]
    text = ", ".join(other_cols) if other_cols else "(none)"
    if day_cols:
        text += (
            f" + {len(day_cols):,} day columns matching d_<n> "
            f"(first in file: {day_cols[0]}, last in file: {day_cols[-1]})"
        )
    return text


def check_shape(filename):
    path = RAW_DIR / filename
    print(f"\n{filename}")

    if not path.exists():
        record(FAIL, filename, f"file not found at {path}")
        return

    # Read the header line directly: pandas silently renames duplicate
    # column names (x, x.1, ...), which would hide a real problem.
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    duplicates = sorted(name for name, n in Counter(header).items() if n > 1)

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # malformed rows, encoding problems, etc.
        record(FAIL, filename, f"could not be read by pandas: {exc}")
        return

    rows, cols = df.shape
    size_mb = path.stat().st_size / 1_000_000
    memory_mb = df.memory_usage(deep=True).sum() / 1_000_000

    record(INFO, filename, f"size on disk: {size_mb:,.1f} MB")
    record(INFO, filename, f"rows: {rows:,} (excluding header)")
    record(INFO, filename, f"columns: {cols:,}")
    record(INFO, filename, f"column names: {describe_columns(list(df.columns))}")
    record(INFO, filename, f"memory once loaded: {memory_mb:,.1f} MB (pandas default types)")

    if rows == 0:
        record(FAIL, filename, "file has a header but no data rows")
    else:
        record(PASS, filename, "file contains data rows")

    if duplicates:
        record(FAIL, filename, f"duplicate column names: {', '.join(duplicates)}")
    else:
        record(PASS, filename, "column names are unique")

    if len(header) != cols:
        record(FAIL, filename, f"header has {len(header):,} names but pandas loaded {cols:,} columns")
    else:
        record(PASS, filename, "header and loaded column count match")

    # Free this file's memory before loading the next one.
    del df
    gc.collect()


# ---------------------------------------------------------------------------
# Group 2 — calendar.csv
# Each check takes the calendar DataFrame and returns a list of results:
#   {"level": PASS | INFO | FAIL, "check": <short name>, "message": <text>}
# Checks never print or modify data, so their results can be displayed as tables.
# Problems produce FAIL results instead of raising errors.
# ---------------------------------------------------------------------------

SALES_FILES = ["sales_train_validation.csv", "sales_train_evaluation.csv"]
SALES_ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
SNAP_COLUMNS = ["snap_CA", "snap_TX", "snap_WI"]
EVENT_PAIRS = [("event_name_1", "event_type_1"), ("event_name_2", "event_type_2")]


def result(level, check, message):
    return {"level": level, "check": check, "message": message}


def as_table(results):
    """Turn a list of results into a DataFrame for display."""
    return pd.DataFrame(results, columns=["level", "check", "message"])


def missing_columns(calendar, columns, name):
    """FAIL result listing required columns that are absent, or [] if all are present."""
    absent = [c for c in columns if c not in calendar.columns]
    if absent:
        return [result(FAIL, name, f"required column(s) missing: {', '.join(absent)}; check skipped")]
    return []


def parsed_dates(calendar):
    """`date` parsed strictly as YYYY-MM-DD; anything else becomes NaT."""
    return pd.to_datetime(calendar["date"], format="%Y-%m-%d", errors="coerce")


def fmt_date(value):
    """YYYY-MM-DD, or 'invalid date' for NaT/None — never raises."""
    return "invalid date" if pd.isna(value) else f"{value:%Y-%m-%d}"


def file_lines(mask, limit=3):
    """First few CSV line numbers where `mask` is True (header = line 1)."""
    lines = [str(i + 2) for i in mask[mask].index[:limit]]
    more = " …" if int(mask.sum()) > limit else ""
    return ", ".join(lines) + more


def preview(items, limit=3):
    """First few items as text, with … if there are more."""
    items = list(items)
    return ", ".join(map(str, items[:limit])) + (" …" if len(items) > limit else "")


def load_calendar():
    """Load calendar.csv in memory; parse `date` if the column exists. File is not changed."""
    calendar = pd.read_csv(RAW_DIR / "calendar.csv")
    if "date" in calendar.columns:
        calendar["date"] = parsed_dates(calendar)
    return calendar


def read_header(filename, raw_dir=RAW_DIR):
    """Column names from a CSV's first line ([] if the file is empty).

    Raises OSError if the file cannot be opened; callers turn that into FAIL.
    """
    with (raw_dir / filename).open(newline="", encoding="utf-8") as f:
        return next(csv.reader(f), [])


# --- 2.1 Unique dates ------------------------------------------------------
def check_unique_dates(calendar):
    name = "unique dates"
    if fail := missing_columns(calendar, ["date"], name):
        return fail
    dates = parsed_dates(calendar)
    bad = dates.isna()
    valid = dates[~bad]
    out = []

    if bad.any():
        out.append(result(FAIL, name, f"{int(bad.sum()):,} of {len(dates):,} dates are missing "
                                      f"or not YYYY-MM-DD (file lines {file_lines(bad)})"))
    else:
        out.append(result(PASS, name, "all dates parse as YYYY-MM-DD"))

    if valid.empty:
        out.append(result(FAIL, name, "no valid dates: duplicate check and date range not possible"))
        return out

    dupes = valid.duplicated()
    if dupes.any():
        out.append(result(FAIL, name, f"{int(dupes.sum()):,} duplicate dates (file lines {file_lines(dupes)})"))
    else:
        out.append(result(PASS, name, "every valid date appears exactly once"))

    out.append(result(INFO, name, f"range of valid dates: {fmt_date(valid.min())} to {fmt_date(valid.max())}"))
    return out


# --- 2.2 Date continuity ---------------------------------------------------
def check_date_continuity(calendar):
    name = "date continuity"
    if fail := missing_columns(calendar, ["date"], name):
        return fail
    dates = parsed_dates(calendar)
    if dates.empty:
        return [result(FAIL, name, "calendar has no rows")]
    invalid = int(dates.isna().sum())
    if invalid:
        return [result(FAIL, name, f"not checked: {invalid:,} dates are missing or invalid "
                                   f"(see 'unique dates')")]
    out = []
    if dates.is_monotonic_increasing:
        out.append(result(PASS, name, "dates are in ascending order in the file"))
    else:
        out.append(result(FAIL, name, "dates are not in ascending order in the file"))
    breaks = int((dates.diff().dropna() != pd.Timedelta(days=1)).sum())
    days_in_range = (dates.max() - dates.min()).days + 1
    if breaks == 0 and days_in_range == len(dates):
        out.append(result(PASS, name, f"{len(dates):,} consecutive daily dates, no gaps"))
    else:
        out.append(result(FAIL, name, f"{breaks:,} breaks in the daily sequence; "
                                      f"{days_in_range:,} days in range vs {len(dates):,} rows"))
    return out


# --- 2.3 Day-key sequence --------------------------------------------------
def check_day_keys(calendar):
    name = "day keys"
    if fail := missing_columns(calendar, ["d"], name):
        return fail
    actual = calendar["d"].tolist()
    expected = [f"d_{i}" for i in range(1, len(actual) + 1)]
    out = []
    dupes = int(calendar["d"].duplicated().sum())
    if dupes:
        out.append(result(FAIL, name, f"{dupes:,} duplicate day keys"))
    else:
        out.append(result(PASS, name, "every day key is unique"))
    mismatches = [i for i, (a, e) in enumerate(zip(actual, expected)) if a != e]
    if mismatches:
        i = mismatches[0]
        out.append(result(FAIL, name, f"{len(mismatches):,} rows break the d_1..d_N sequence; "
                                      f"first at file line {i + 2}: found {actual[i]}, expected {expected[i]}"))
    else:
        out.append(result(PASS, name, f"day keys run d_1 to d_{len(actual)} in date order"))
    return out


# --- 2.4 Week-key completeness ---------------------------------------------
def check_week_keys(calendar):
    name = "week keys"
    if fail := missing_columns(calendar, ["wm_yr_wk"], name):
        return fail
    raw = calendar["wm_yr_wk"]
    if raw.empty:
        return [result(FAIL, name, "calendar has no rows")]

    numeric = pd.to_numeric(raw, errors="coerce")
    missing = raw.isna()
    non_numeric = raw.notna() & numeric.isna()
    non_integer = numeric.notna() & (numeric % 1 != 0)
    out = []

    if missing.any():
        out.append(result(FAIL, name, f"{int(missing.sum()):,} days have no week key "
                                      f"(file lines {file_lines(missing)})"))
    if non_numeric.any():
        out.append(result(FAIL, name, f"{int(non_numeric.sum()):,} week keys are not numbers, "
                                      f"e.g. {preview(raw[non_numeric].map(repr))} "
                                      f"(file lines {file_lines(non_numeric)})"))
    if non_integer.any():
        out.append(result(FAIL, name, f"{int(non_integer.sum()):,} week keys are not whole numbers, "
                                      f"e.g. {preview(numeric[non_integer])} "
                                      f"(file lines {file_lines(non_integer)})"))
    if (missing | non_numeric | non_integer).any():
        out.append(result(INFO, name, "order, run and week-length checks skipped until week keys are valid"))
        return out

    out.append(result(PASS, name, "every day has a whole-number week key"))
    wk = numeric.astype("int64")

    if wk.is_monotonic_increasing:
        out.append(result(PASS, name, "week keys never decrease over time"))
    else:
        out.append(result(FAIL, name, "week keys decrease at some point in file order"))

    runs = int((wk != wk.shift()).sum())
    if runs == wk.nunique():
        out.append(result(PASS, name, "each week key covers one unbroken run of days"))
    else:
        out.append(result(FAIL, name, f"{wk.nunique():,} week keys appear in {runs:,} separate runs"))

    sizes = wk.groupby(wk, sort=True).size()
    first, last = sizes.index[0], sizes.index[-1]
    interior = [k for k in sizes.index[sizes != 7] if k not in (first, last)]
    out.append(result(INFO, name, f"{len(sizes):,} week keys; {int((sizes == 7).sum()):,} have 7 days"))
    if interior:
        out.append(result(FAIL, name, f"{len(interior):,} weeks inside the range do not have 7 days, "
                                      f"e.g. {preview(interior)}"))
    else:
        out.append(result(PASS, name, "all weeks inside the range have 7 days"))
    for k, position in [(first, "first"), (last, "last")]:
        if sizes[k] != 7:
            out.append(result(INFO, name, f"{position} week ({k}) is partial: {int(sizes[k])} days"))
        if first == last:
            break  # a single week is both first and last; report it once
    return out


# --- 2.5 SNAP values -------------------------------------------------------
def check_snap(calendar):
    name = "SNAP values"
    out = []
    for col in SNAP_COLUMNS:
        if col not in calendar.columns:
            out.append(result(FAIL, name, f"{col}: column missing; check skipped"))
            continue
        values = calendar[col]
        missing = int(values.isna().sum())
        invalid = int((values.notna() & ~values.isin([0, 1])).sum())
        if missing or invalid:
            out.append(result(FAIL, name, f"{col}: {missing:,} missing, {invalid:,} values other than 0/1"))
        else:
            out.append(result(PASS, name, f"{col}: only 0 or 1, none missing"))
            out.append(result(INFO, name, f"{col}: {int(values.sum()):,} SNAP days of {len(values):,}"))
    return out


# --- 2.6 Missing event values ----------------------------------------------
def check_events(calendar):
    name = "event values"
    event_cols = [c for pair in EVENT_PAIRS for c in pair]
    if fail := missing_columns(calendar, event_cols, name):
        return fail
    out = []
    for name_col, type_col in EVENT_PAIRS:
        no_name = calendar[name_col].isna()
        no_type = calendar[type_col].isna()
        out.append(result(INFO, name, f"{name_col}: blank on {int(no_name.sum()):,} of "
                                      f"{len(calendar):,} days ({no_name.mean():.1%}); blank = no event"))
        mismatch = int((no_name != no_type).sum())
        if mismatch:
            out.append(result(FAIL, name, f"{mismatch:,} days have {name_col} without {type_col}, or the reverse"))
        else:
            out.append(result(PASS, name, f"{name_col} and {type_col} are always filled together"))
    orphan = int((calendar["event_name_2"].notna() & calendar["event_name_1"].isna()).sum())
    if orphan:
        out.append(result(FAIL, name, f"{orphan:,} days have a second event but no first event"))
    else:
        out.append(result(PASS, name, "a second event only appears when a first event exists"))
    types = sorted(set(calendar["event_type_1"].dropna()) | set(calendar["event_type_2"].dropna()))
    names = set(calendar["event_name_1"].dropna()) | set(calendar["event_name_2"].dropna())
    out.append(result(INFO, name, f"{len(names):,} distinct event names; types: {', '.join(types)}"))
    return out


# --- 2.7 Calendar vs. sales day coverage -----------------------------------
def check_sales_day_coverage(calendar, raw_dir=RAW_DIR, files=SALES_FILES):
    name = "sales coverage"
    if fail := missing_columns(calendar, ["d", "date"], name):
        return fail
    cal_days = calendar["d"].tolist()
    cal_set = set(cal_days)
    date_of = dict(zip(calendar["d"], parsed_dates(calendar)))
    out = []

    for filename in files:
        try:
            header = read_header(filename, raw_dir)
        except OSError as exc:
            out.append(result(FAIL, name, f"{filename}: header could not be read ({type(exc).__name__})"))
            continue
        if not header:
            out.append(result(FAIL, name, f"{filename}: file is empty (no header line)"))
            continue

        day_cols = [c for c in header if DAY_COLUMN.match(c)]
        other_cols = [c for c in header if not DAY_COLUMN.match(c)]

        missing_ids = [c for c in SALES_ID_COLUMNS if c not in other_cols]
        if missing_ids:
            out.append(result(FAIL, name, f"{filename}: missing ID column(s): {preview(missing_ids, 6)}"))
        unexpected = [c for c in other_cols if c not in SALES_ID_COLUMNS]
        if unexpected:
            out.append(result(FAIL, name, f"{filename}: unexpected non-day column(s): {preview(unexpected)}"))

        if not day_cols:
            out.append(result(FAIL, name, f"{filename}: no day columns (d_<n>) found"))
            continue

        dup_days = sorted(c for c, n in Counter(day_cols).items() if n > 1)
        if dup_days:
            out.append(result(FAIL, name, f"{filename}: duplicate day columns: {preview(dup_days)}"))

        unknown = [c for c in day_cols if c not in cal_set]
        if unknown:
            out.append(result(FAIL, name, f"{filename}: {len(unknown):,} day columns not in calendar, "
                                          f"e.g. {preview(unknown)}"))
        else:
            out.append(result(PASS, name, f"{filename}: every sales day column has a calendar date"))

        n = len(day_cols)
        if n > len(cal_days):
            out.append(result(FAIL, name, f"{filename}: {n:,} day columns but calendar has "
                                          f"only {len(cal_days):,} days"))
        elif day_cols == cal_days[:n]:
            out.append(result(PASS, name, f"{filename}: day columns match the first {n:,} "
                                          f"calendar days in order"))
        else:
            out.append(result(FAIL, name, f"{filename}: day columns are not the first {n:,} "
                                          f"calendar days in order"))

        if not unknown and not dup_days and n <= len(cal_days):
            first, last = day_cols[0], day_cols[-1]
            out.append(result(INFO, name, f"{filename}: sales cover {fmt_date(date_of.get(first))} to "
                                          f"{fmt_date(date_of.get(last))}; {len(cal_days) - n:,} "
                                          f"calendar days after {last} have no sales"))
    return out


CALENDAR_CHECKS = [
    check_unique_dates,
    check_date_continuity,
    check_day_keys,
    check_week_keys,
    check_snap,
    check_events,
    check_sales_day_coverage,
]


# --- Small summary tables for interactive use ------------------------------------
def calendar_missing_summary(calendar):
    """Missing values per column."""
    missing = calendar.isna().sum()
    return pd.DataFrame({"missing": missing, "missing_pct": (missing / len(calendar) * 100).round(1)})


def calendar_week_sizes(calendar):
    """How many week keys have 1, 2, ... 7 days."""
    sizes = calendar.groupby("wm_yr_wk").size()
    return sizes.value_counts().sort_index().rename_axis("days_in_week").reset_index(name="weeks")


def calendar_event_types(calendar):
    """Number of event occurrences per event type, across both event columns."""
    types = pd.concat([calendar["event_type_1"], calendar["event_type_2"]]).dropna()
    return types.value_counts().rename_axis("event_type").reset_index(name="occurrences")


def calendar_days_without_sales(calendar, filename="sales_train_evaluation.csv", raw_dir=RAW_DIR):
    """Calendar rows whose day key is not a column in the sales file.

    Runs the sales-coverage check for this file first and raises ValueError
    if it has any FAIL, so an invalid header can never produce a misleading
    table. The FAIL details are included in the error message.
    """
    coverage = check_sales_day_coverage(calendar, raw_dir=raw_dir, files=[filename])
    fails = [r["message"] for r in coverage if r["level"] == FAIL]
    if fails:
        raise ValueError(f"cannot list days without sales until coverage checks pass: {'; '.join(fails)}")
    sales_days = {c for c in read_header(filename, raw_dir) if DAY_COLUMN.match(c)}
    cols = [c for c in ["d", "date", "weekday", "wm_yr_wk", "event_name_1", "event_name_2"]
            if c in calendar.columns]
    return calendar.loc[~calendar["d"].isin(sales_days), cols]


def run_calendar_group():
    """Command-line runner: print Group 2 results in the same format as Group 1."""
    print("\nGroup 2 — calendar.csv")
    calendar = load_calendar()
    for check in CALENDAR_CHECKS:
        for r in check(calendar):
            record(r["level"], "calendar.csv", f"{r['check']}: {r['message']}")


# ---------------------------------------------------------------------------
# Group 3 — sales files
# A sales file is never loaded whole. profile_sales_file() reads the 6 ID
# columns on their own and the day columns in blocks of CHUNK_ROWS rows,
# building a small "profile". Check functions read only that profile and
# return PASS/INFO/FAIL results. Zero-sales and spike results are INFO only:
# they describe patterns, they do not explain them.
# ---------------------------------------------------------------------------

CHUNK_ROWS = 500        # rows per processing block (affects memory and speed, not results)
SPIKE_MULTIPLE = 10     # screening rule: units >= 10 x the row's median on days with sales ...
SPIKE_MIN_UNITS = 10    # ... and >= 10 units. INFO only — a flag to look at, not a judgement.
TOP_N = 10              # length of the "largest values" lists
EXAMPLES_PER_PROBLEM = 3
QUANTITY_PROBLEMS = ["missing", "non_numeric", "negative", "fractional"]
QUANTITY_LABELS = {
    "missing": "missing",
    "non_numeric": "non-numeric",
    "negative": "negative",
    "fractional": "fractional (not whole-number)",
}
HIERARCHY_RULES = [("item_id", "dept_id"), ("item_id", "cat_id"),
                   ("dept_id", "cat_id"), ("store_id", "state_id")]
NAMING_RULES = [("item_id", "dept_id"), ("dept_id", "cat_id"), ("store_id", "state_id")]
ROW_STAT_COLUMNS = [
    "id", "store_id", "never_sold", "valid_days", "invalid_values",
    "days_before_first_sale", "leading_zeros", "days_after_last_sale", "trailing_zeros",
    "zero_days", "active_days", "zero_days_in_active_span",
    "longest_zero_run_in_active_span", "max_units", "median_nonzero_units", "spike_days",
]
PROVISIONAL = "provisional — diagnostic only, quantity validation failed; not a validated KPI"


def fmt_units(value):
    """Whole numbers without decimals, others with two."""
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,.2f}"


def day_dates(calendar):
    """Map day key -> date (NaT if invalid), for readable reports."""
    return dict(zip(calendar["d"], parsed_dates(calendar)))


def _row_label(ids, position):
    """The id at a row position, or its CSV line number if the id is blank."""
    if position < len(ids) and pd.notna(ids["id"].iat[position]):
        return str(ids["id"].iat[position])
    return f"line {position + 2}"


def _top_cells(scores, k):
    """(row, col) positions of the k largest finite scores, largest first.

    Ties are broken by position — earlier row, then earlier column (day) —
    so the result does not depend on how rows are split into blocks. Exactly
    k cells are kept: among values equal to the k-th largest, only the
    earliest positions are retained.
    """
    flat = scores.ravel()
    candidates = np.flatnonzero(np.isfinite(flat))      # ascending = row, then column
    k = min(k, len(candidates))
    if k == 0:
        return []
    values = flat[candidates]
    kth = np.partition(values, -k)[-k]                    # the k-th largest value
    above = candidates[values > kth]
    tied = candidates[values == kth][: k - len(above)]    # earliest tied positions only
    chosen = np.concatenate([above, tied])
    order = np.lexsort((chosen, -flat[chosen]))           # value desc, then position asc
    return [divmod(int(i), scores.shape[1]) for i in chosen[order]]


def _longest_run(mask):
    """Longest run of consecutive True values in each row of a 2-D boolean array."""
    mask = np.asfortranarray(mask)  # fast column access
    current = np.zeros(mask.shape[0], dtype=np.int32)
    longest = np.zeros(mask.shape[0], dtype=np.int32)
    for col in range(mask.shape[1]):
        current = np.where(mask[:, col], current + 1, 0)
        np.maximum(longest, current, out=longest)
    return longest


def profile_sales_file(filename, raw_dir=RAW_DIR, chunk_rows=CHUNK_ROWS, calendar=None):
    """Read one sales file in blocks of rows and return a small profile (dict).

    Runs only if Group 2's sales-coverage check has no FAIL for this file;
    otherwise raises ValueError, so a broken header cannot produce a
    misleading profile. Missing, non-numeric, negative and fractional values
    are counted (reported as FAIL by check_quantities). Missing, non-numeric
    and negative values are left out of the sales statistics.
    """
    if calendar is None:
        calendar = load_calendar()
    coverage = check_sales_day_coverage(calendar, raw_dir=raw_dir, files=[filename])
    fails = [r["message"] for r in coverage if r["level"] == FAIL]
    if fails:
        raise ValueError(f"not profiled until coverage checks pass: {'; '.join(fails)}")

    path = raw_dir / filename
    day_cols = [c for c in read_header(filename, raw_dir) if DAY_COLUMN.match(c)]
    n_days = len(day_cols)
    day_index = np.arange(n_days)

    # ID columns only: 6 text columns, small. Only empty fields count as blank.
    ids = pd.read_csv(path, usecols=SALES_ID_COLUMNS, dtype=str,
                      keep_default_na=False, na_values=[""])[SALES_ID_COLUMNS]

    counts = dict.fromkeys(QUANTITY_PROBLEMS, 0)
    examples = {p: [] for p in QUANTITY_PROBLEMS}
    cells = valid_cells = zero_cells = spike_cells = rows_seen = chunks = 0
    total_units = 0.0
    day_units = np.zeros(n_days)
    day_invalid = np.zeros(n_days, dtype=np.int64)   # invalid values per day
    store_day_units, store_day_invalid = {}, {}
    row_parts, top_values, top_spikes = [], [], []

    for chunk in pd.read_csv(path, usecols=day_cols, chunksize=chunk_rows):
        start, n = rows_seen, len(chunk)
        rows_seen += n
        chunks += 1
        if rows_seen > len(ids):
            raise ValueError("ID columns and day columns were read with different row counts")
        chunk = chunk[day_cols]

        # 1. Values that are not usable quantities.
        non_numeric = np.zeros(chunk.shape, dtype=bool)
        for j, col in enumerate(day_cols):
            if not pd.api.types.is_numeric_dtype(chunk[col]):
                coerced = pd.to_numeric(chunk[col], errors="coerce")
                non_numeric[:, j] = (chunk[col].notna() & coerced.isna()).to_numpy()
                chunk[col] = coerced
        values = chunk.to_numpy(dtype="float64")
        non_numeric |= np.isinf(values)
        values[non_numeric] = np.nan
        missing = np.isnan(values) & ~non_numeric
        negative = values < 0
        fractional = np.isfinite(values) & (values != np.floor(values))
        for problem, mask in (("missing", missing), ("non_numeric", non_numeric),
                              ("negative", negative), ("fractional", fractional)):
            found = int(mask.sum())
            if found:
                counts[problem] += found
                room = EXAMPLES_PER_PROBLEM - len(examples[problem])
                for r, c in np.argwhere(mask)[:max(room, 0)]:
                    examples[problem].append(f"{_row_label(ids, start + r)} {day_cols[c]}")

        # A value is "invalid" if it has any of the four problems. Invalid values
        # are tracked per day and per store-day, so a day whose values are
        # missing or invalid is never mistaken for a genuine zero-sales day.
        invalid = missing | non_numeric | negative | fractional
        day_invalid += invalid.sum(axis=0)

        # 2. Usable quantities: present, numeric, not negative. Fractions are
        #    kept here (they are FAIL above) so totals match the streaming check.
        #    Only valid zeros (a recorded 0) count as zero observations.
        clean = np.where(negative, np.nan, values)
        positive = clean > 0
        zero = clean == 0
        cells += values.size
        valid_cells += int((~invalid).sum())
        zero_cells += int(zero.sum())
        total_units += float(np.nansum(clean))
        day_units += np.nansum(clean, axis=0)

        stores = ids["store_id"].iloc[start:start + n].fillna("(blank)").to_numpy()
        for store in pd.unique(stores):
            in_store = stores == store
            store_day_units.setdefault(store, np.zeros(n_days))
            store_day_invalid.setdefault(store, np.zeros(n_days, dtype=np.int64))
            store_day_units[store] += np.nansum(clean[in_store], axis=0)
            store_day_invalid[store] += invalid[in_store].sum(axis=0)

        # 3. Per-row statistics. Rows that never record a positive sale are
        #    handled separately: no first/last sale, no median, no spike ratio.
        has_sale = positive.any(axis=1)
        first = np.where(has_sale, positive.argmax(axis=1), -1)
        last = np.where(has_sale, n_days - 1 - positive[:, ::-1].argmax(axis=1), -1)
        in_span = ((day_index >= first[:, None]) & (day_index <= last[:, None])
                   & has_sale[:, None])
        zero_in_span = zero & in_span
        # Recorded zeros before the first / after the last sale — counted
        # separately from the elapsed days, which may include invalid values.
        leading_zeros = (zero & (day_index < first[:, None])).sum(axis=1)
        trailing_zeros = (zero & (day_index > last[:, None])).sum(axis=1)
        invalid_per_row = invalid.sum(axis=1)
        filled = np.where(np.isnan(clean), -np.inf, clean)
        max_units = filled.max(axis=1) if n_days else np.full(n, -np.inf)

        median_nonzero = np.full(n, np.nan)
        if has_sale.any():
            sold = clean[has_sale]
            median_nonzero[has_sale] = np.nanmedian(np.where(sold > 0, sold, np.nan), axis=1)

        # Spike screening rule; NaN threshold (rows that never sell) never flags.
        threshold = np.maximum(SPIKE_MULTIPLE * median_nonzero, SPIKE_MIN_UNITS)
        spikes = clean >= threshold[:, None]
        spike_cells += int(spikes.sum())

        row_parts.append(pd.DataFrame({
            "id": ids["id"].iloc[start:start + n].to_numpy(),
            "store_id": stores,
            "never_sold": ~has_sale,
            "valid_days": n_days - invalid_per_row,
            "invalid_values": invalid_per_row,
            "days_before_first_sale": np.where(has_sale, first, np.nan),
            "leading_zeros": np.where(has_sale, leading_zeros, np.nan),
            "days_after_last_sale": np.where(has_sale, n_days - 1 - last, np.nan),
            "trailing_zeros": np.where(has_sale, trailing_zeros, np.nan),
            "zero_days": zero.sum(axis=1),
            "active_days": np.where(has_sale, last - first + 1, 0),
            "zero_days_in_active_span": zero_in_span.sum(axis=1),
            "longest_zero_run_in_active_span": _longest_run(zero_in_span),
            "max_units": np.where(np.isfinite(max_units), max_units, np.nan),
            "median_nonzero_units": median_nonzero,
            "spike_days": spikes.sum(axis=1),
        }))

        for r, c in _top_cells(filled, TOP_N):
            top_values.append((float(clean[r, c]), start + r, c))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(spikes, clean / median_nonzero[:, None], -np.inf)
        for r, c in _top_cells(ratio, TOP_N):
            top_spikes.append((float(ratio[r, c]), float(clean[r, c]),
                               float(median_nonzero[r]), start + r, c))

    if rows_seen != len(ids):
        raise ValueError("ID columns and day columns were read with different row counts")

    def cell_rows(entries):
        return [{"id": _row_label(ids, r), "store_id": ids["store_id"].iat[r], "d": day_cols[c]}
                for *_, r, c in entries]

    # Merge the per-block candidates: largest first, ties by file row then day.
    top_values = sorted(top_values, key=lambda e: (-e[0], e[-2], e[-1]))[:TOP_N]
    top_spikes = sorted(top_spikes, key=lambda e: (-e[0], e[-2], e[-1]))[:TOP_N]
    top_values_df = pd.DataFrame(cell_rows(top_values), columns=["id", "store_id", "d"])
    top_values_df["units"] = [e[0] for e in top_values]
    top_spikes_df = pd.DataFrame(cell_rows(top_spikes), columns=["id", "store_id", "d"])
    top_spikes_df["units"] = [e[1] for e in top_spikes]
    top_spikes_df["median_on_sale_days"] = [e[2] for e in top_spikes]
    top_spikes_df["ratio_to_median"] = [round(e[0], 1) for e in top_spikes]

    return {
        "file": filename,
        "rows": rows_seen,
        "day_columns": day_cols,
        "chunk_rows": chunk_rows,
        "chunks": chunks,
        "ids": ids,
        "cells": cells,
        "valid_cells": valid_cells,
        "total_units": total_units,
        "zero_cells": zero_cells,
        "counts": counts,
        "quantities_valid": rows_seen > 0 and not any(counts.values()),
        "examples": examples,
        "spike_cells": spike_cells,
        "row_stats": (pd.concat(row_parts, ignore_index=True) if row_parts
                      else pd.DataFrame(columns=ROW_STAT_COLUMNS)),
        "day_units": pd.Series(day_units, index=day_cols),
        "day_invalid": pd.Series(day_invalid, index=day_cols),
        "store_day_units": pd.DataFrame(store_day_units, index=day_cols),
        "store_day_invalid": pd.DataFrame(store_day_invalid, index=day_cols),
        "top_values": top_values_df,
        "top_spikes": top_spikes_df,
    }


# --- 3.1 Product identity --------------------------------------------------
def check_product_identity(profile, calendar=None):
    name = "product identity"
    f, ids = profile["file"], profile["ids"]
    out = []

    blank_found = False
    for col in SALES_ID_COLUMNS:
        blank = ids[col].isna()
        if blank.any():
            blank_found = True
            out.append(result(FAIL, name, f"{f}: {int(blank.sum()):,} blank {col} values "
                                          f"(file lines {file_lines(blank)})"))
    if not blank_found:
        out.append(result(PASS, name, f"{f}: no blank ID values"))

    dup_id = ids["id"].notna() & ids["id"].duplicated(keep=False)
    if dup_id.any():
        out.append(result(FAIL, name, f"{f}: {int(dup_id.sum()):,} rows share an id with another row, "
                                      f"e.g. {preview(ids.loc[dup_id, 'id'].unique())} "
                                      f"(file lines {file_lines(dup_id)})"))
    else:
        out.append(result(PASS, name, f"{f}: every id is unique"))

    pair_cols = ["item_id", "store_id"]
    dup_pair = ids[pair_cols].notna().all(axis=1) & ids.duplicated(pair_cols, keep=False)
    if dup_pair.any():
        out.append(result(FAIL, name, f"{f}: {int(dup_pair.sum()):,} rows repeat an item-store pair "
                                      f"(file lines {file_lines(dup_pair)})"))
    else:
        out.append(result(PASS, name, f"{f}: every item-store pair appears once"))

    complete = ids.notna().all(axis=1)
    prefixes = ids["item_id"] + "_" + ids["store_id"] + "_"
    mismatch = pd.Series(False, index=ids.index)
    suffixes = set()
    for i in ids.index[complete]:
        row_id, prefix = ids.at[i, "id"], prefixes.at[i]
        if row_id.startswith(prefix):
            suffixes.add(row_id[len(prefix):])
        else:
            mismatch.at[i] = True
    if mismatch.any():
        out.append(result(FAIL, name, f"{f}: {int(mismatch.sum()):,} ids do not start with "
                                      f"<item_id>_<store_id>_, e.g. {preview(ids.loc[mismatch, 'id'])} "
                                      f"(file lines {file_lines(mismatch)})"))
    else:
        out.append(result(PASS, name, f"{f}: every complete id starts with <item_id>_<store_id>_"))
    out.append(result(INFO, name, f"{f}: id suffix(es) after <item_id>_<store_id>_: "
                                  f"{preview(sorted(suffixes)) or '(none)'}"))

    n = {c: ids[c].nunique() for c in SALES_ID_COLUMNS}
    out.append(result(INFO, name, f"{f}: {len(ids):,} rows; {n['item_id']:,} items, {n['dept_id']:,} "
                                  f"departments, {n['cat_id']:,} categories, {n['store_id']:,} stores, "
                                  f"{n['state_id']:,} states"))
    pairs = len(ids[pair_cols].dropna().drop_duplicates())
    possible = n["item_id"] * n["store_id"]
    grid = " (every item appears in every store)" if pairs == possible else ""
    out.append(result(INFO, name, f"{f}: {pairs:,} of {possible:,} possible item-store pairs present{grid}"))
    return out


# --- 3.2 Hierarchy consistency ---------------------------------------------
def check_hierarchy(profile, calendar=None):
    name = "hierarchy"
    f, ids = profile["file"], profile["ids"]
    out = []
    for child, parent in HIERARCHY_RULES:
        pairs = ids[[child, parent]].dropna().drop_duplicates()
        parents = pairs.groupby(child)[parent].nunique()
        multi = parents[parents > 1]
        if len(multi):
            out.append(result(FAIL, name, f"{f}: {len(multi):,} {child} values map to more than one "
                                          f"{parent}, e.g. {preview(multi.index)}"))
        else:
            out.append(result(PASS, name, f"{f}: each {child} maps to exactly one {parent}"))
    for child, parent in NAMING_RULES:
        pairs = ids[[child, parent]].dropna().drop_duplicates()
        odd = [c for c, p in zip(pairs[child], pairs[parent]) if not c.startswith(p + "_")]
        if odd:
            out.append(result(INFO, name, f"{f}: naming — {len(odd):,} of {len(pairs):,} {child} values "
                                          f"do not start with their {parent} + '_', e.g. {preview(odd)}"))
        else:
            out.append(result(INFO, name, f"{f}: naming — every {child} starts with its {parent} + '_' "
                                          f"({len(pairs):,} combinations)"))
    return out


# --- 3.3 Quantities --------------------------------------------------------
def check_quantities(profile, calendar=None):
    name = "quantities"
    f = profile["file"]
    if profile["rows"] == 0:
        return [result(FAIL, name, f"{f}: no data rows")]
    out = []
    for problem in QUANTITY_PROBLEMS:
        found = profile["counts"][problem]
        if found:
            out.append(result(FAIL, name, f"{f}: {found:,} {QUANTITY_LABELS[problem]} values, "
                                          f"e.g. {preview(profile['examples'][problem])}"))
    if not any(profile["counts"].values()):
        out.append(result(PASS, name, f"{f}: all {profile['cells']:,} day values are present, "
                                      f"numeric, non-negative whole numbers"))
    out.append(result(INFO, name, f"{f}: {profile['rows']:,} rows × {len(profile['day_columns']):,} days "
                                  f"= {profile['cells']:,} values, checked in {profile['chunks']:,} "
                                  f"blocks of up to {profile['chunk_rows']:,} rows"))
    label = "validated" if profile["quantities_valid"] else PROVISIONAL
    out.append(result(INFO, name, f"{f}: total units ({label}): {fmt_units(profile['total_units'])}"))
    return out


# --- 3.4 Zero-sales patterns (INFO only) -----------------------------------
def check_zero_patterns(profile, calendar):
    name = "zero patterns"
    f, rs = profile["file"], profile["row_stats"]
    out = []
    # Zero share uses valid values only: missing or invalid values are neither zeros nor sales.
    share = profile["zero_cells"] / profile["valid_cells"] if profile["valid_cells"] else 0
    out.append(result(INFO, name, f"{f}: {profile['zero_cells']:,} of {profile['valid_cells']:,} "
                                  f"valid day values are recorded zeros ({share:.1%})"))
    unavailable = profile["cells"] - profile["valid_cells"]
    if unavailable:
        out.append(result(INFO, name, f"{f}: {unavailable:,} values are missing or invalid; they are "
                                      f"not counted as zeros or as sales"))
    if rs.empty:
        return out

    never = rs["never_sold"].astype(bool)
    never_invalid = int((never & (rs["invalid_values"] > 0)).sum())
    sold = rs[~never]
    out.append(result(INFO, name, f"{f}: {int(never.sum()):,} of {len(rs):,} rows never record a "
                                  f"positive sale ({never_invalid:,} of these contain missing or invalid "
                                  f"values); they are excluded from the row statistics below"))
    if not sold.empty:
        before, lead = sold["days_before_first_sale"], sold["leading_zeros"]
        out.append(result(INFO, name, f"{f}: {int((before > 0).sum()):,} rows have days before their "
                                      f"first sale — elapsed days: median {before.median():,.0f}, "
                                      f"max {before.max():,.0f}; recorded zeros in that period: "
                                      f"median {lead.median():,.0f}, max {lead.max():,.0f}"))
        after, trail = sold["days_after_last_sale"], sold["trailing_zeros"]
        out.append(result(INFO, name, f"{f}: {int((after > 0).sum()):,} rows have days after their "
                                      f"last sale — elapsed days: median {after.median():,.0f}, "
                                      f"max {after.max():,.0f}; recorded zeros in that period: "
                                      f"median {trail.median():,.0f}, max {trail.max():,.0f}"))
        span_share = sold["zero_days_in_active_span"] / sold["active_days"]
        out.append(result(INFO, name, f"{f}: between each row's first and last sale, the median "
                                      f"share of days that are recorded zeros is {span_share.median():.1%}"))
        longest = sold["longest_zero_run_in_active_span"]
        worst = sold.loc[longest.idxmax()]
        out.append(result(INFO, name, f"{f}: longest run of consecutive recorded zeros between first "
                                      f"and last sale: median {longest.median():,.0f} days, "
                                      f"max {int(longest.max()):,} days ({worst['id']})"))

    dates = day_dates(calendar)
    units, invalid = profile["day_units"], profile["day_invalid"]
    confirmed = units.index[(units == 0) & (invalid == 0)]
    unconfirmed = units.index[(units == 0) & (invalid > 0)]
    listed = f": {preview([fmt_date(dates.get(d)) for d in confirmed], 5)}" if len(confirmed) else ""
    out.append(result(INFO, name, f"{f}: {len(confirmed):,} days where every row records a valid 0 "
                                  f"(0 total units){listed}"))
    if len(unconfirmed):
        out.append(result(INFO, name, f"{f}: {len(unconfirmed):,} days have 0 usable units but contain "
                                      f"missing or invalid values; not counted as zero-sales days"))
    days_with_invalid = int((invalid > 0).sum())
    if days_with_invalid:
        out.append(result(INFO, name, f"{f}: {days_with_invalid:,} days contain at least one missing "
                                      f"or invalid value"))

    store_units, store_invalid = profile["store_day_units"], profile["store_day_invalid"]
    store_confirmed = int(((store_units == 0) & (store_invalid == 0)).to_numpy().sum())
    store_unconfirmed = int(((store_units == 0) & (store_invalid > 0)).to_numpy().sum())
    out.append(result(INFO, name, f"{f}: {store_confirmed:,} store-days where every row records a "
                                  f"valid 0 (across {store_units.shape[1]:,} stores × "
                                  f"{store_units.shape[0]:,} days)"))
    if store_unconfirmed:
        out.append(result(INFO, name, f"{f}: {store_unconfirmed:,} store-days have 0 usable units but "
                                      f"contain missing or invalid values; not counted as zero-sales "
                                      f"store-days"))
    return out


# --- 3.5 Unusual sales values (INFO only) ----------------------------------
def check_unusual_values(profile, calendar):
    name = "unusual values"
    f, rs = profile["file"], profile["row_stats"]
    out = []
    top = profile["top_values"]
    if top.empty:
        return [result(INFO, name, f"{f}: no usable sales values to screen")]
    dates = day_dates(calendar)
    best = top.iloc[0]
    out.append(result(INFO, name, f"{f}: largest single-day value: {fmt_units(best['units'])} units "
                                  f"({best['id']}, {best['d']}, {fmt_date(dates.get(best['d']))})"))
    never = rs["never_sold"].astype(bool)
    screened = rs[~never]
    flagged_rows = int((screened["spike_days"] > 0).sum())
    row_share = flagged_rows / len(screened) if len(screened) else 0
    out.append(result(INFO, name, f"{f}: screening rule — units ≥ {SPIKE_MULTIPLE}× the row's median "
                                  f"on days with sales and ≥ {SPIKE_MIN_UNITS} units; applied to "
                                  f"{len(screened):,} rows with sales ({int(never.sum()):,} rows that "
                                  f"never sell are not screened)"))
    out.append(result(INFO, name, f"{f}: {profile['spike_cells']:,} values flagged in {flagged_rows:,} "
                                  f"rows ({row_share:.1%} of screened rows)"))
    return out


SALES_CHECKS = [
    check_product_identity,
    check_hierarchy,
    check_quantities,
    check_zero_patterns,
    check_unusual_values,
]


# --- 3.6 Independent totals cross-check ------------------------------------
def stream_totals(filename, raw_dir=RAW_DIR):
    """Second, independent pass over a sales file using Python's csv module.

    No pandas and no blocks: one row at a time, so memory stays tiny. It is
    slower than profile_sales_file() and is used only to confirm its totals.
    "unusable" = values that are blank or not finite numbers.
    """
    rows = cells = zero = unusable = 0
    total = 0.0
    with (raw_dir / filename).open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        day_idx = [i for i, c in enumerate(header) if DAY_COLUMN.match(c)]
        for row in reader:
            rows += 1
            for i in day_idx:
                cells += 1
                try:
                    x = float(row[i]) if i < len(row) else math.nan
                except ValueError:
                    unusable += 1
                    continue
                if not math.isfinite(x):
                    unusable += 1
                elif x == 0:
                    zero += 1
                elif x > 0:
                    total += x
    return {"rows": rows, "cells": cells, "total_units": total,
            "zero_cells": zero, "unusable": unusable}


def check_streaming_totals(profile, raw_dir=RAW_DIR):
    """Compare the block-by-block profile with stream_totals()."""
    name = "totals cross-check"
    f = profile["file"]
    streamed = stream_totals(f, raw_dir)
    profiled = {
        "rows": profile["rows"],
        "cells": profile["cells"],
        "total_units": profile["total_units"],
        "zero_cells": profile["zero_cells"],
        "unusable": profile["counts"]["missing"] + profile["counts"]["non_numeric"],
    }
    differences = [f"{k}: profile {profiled[k]:,} vs stream {streamed[k]:,}"
                   for k in profiled
                   if not math.isclose(profiled[k], streamed[k], rel_tol=0, abs_tol=1e-6)]
    if differences:
        return [result(FAIL, name, f"{f}: totals differ — {'; '.join(differences)}")]
    # PASS means the two calculations agree; it does not validate the data itself.
    label = "validated" if profile["quantities_valid"] else PROVISIONAL
    return [result(PASS, name, f"{f}: block-by-block profile matches an independent csv-module "
                               f"pass (rows {streamed['rows']:,}, values {streamed['cells']:,}, "
                               f"total units ({label}) {fmt_units(streamed['total_units'])}, "
                               f"zero values {streamed['zero_cells']:,}, "
                               f"unusable values {streamed['unusable']:,})")]


# --- Small summary tables for interactive use ------------------------------------
def sales_hierarchy_counts(profile):
    """Items per department (with category) and stores per state."""
    ids = profile["ids"].dropna()
    depts = (ids.groupby(["cat_id", "dept_id"])["item_id"].nunique()
             .reset_index(name="items"))
    states = ids.groupby("state_id")["store_id"].nunique().reset_index(name="stores")
    return depts, states


def zero_share_percentiles(profile):
    """Percentiles of per-row zero shares, for rows with at least one sale."""
    rs = profile["row_stats"]
    sold = rs[~rs["never_sold"].astype(bool)]
    measures = pd.DataFrame({
        "zero share (valid days)": sold["zero_days"] / sold["valid_days"],
        "zero share (first to last sale)": sold["zero_days_in_active_span"] / sold["active_days"],
        "elapsed days before first sale": sold["days_before_first_sale"],
        "recorded zeros before first sale": sold["leading_zeros"],
        "longest run of recorded zeros (first to last sale)": sold["longest_zero_run_in_active_span"],
    })
    return measures.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).rename_axis("percentile")


def zero_sales_days(profile, calendar):
    """Days with 0 usable units across all rows, with calendar details.

    status = "valid zero" when every value that day is a recorded 0;
    "contains invalid data" when some values are missing or invalid, so the
    day is NOT a confirmed zero-sales day.
    """
    units, invalid = profile["day_units"], profile["day_invalid"]
    zero = units.index[units == 0]
    cols = [c for c in ["d", "date", "weekday", "event_name_1"] if c in calendar.columns]
    table = calendar.loc[calendar["d"].isin(zero), cols].copy()
    bad = table["d"].map(invalid)
    table["invalid_values"] = bad.to_numpy()
    table["status"] = np.where(bad > 0, "contains invalid data", "valid zero")
    return table


def store_zero_days_summary(profile, calendar):
    """Per store: confirmed zero-sales days (every value a recorded 0) and
    days with 0 usable units that contain invalid data (not confirmed)."""
    dates = day_dates(calendar)
    invalid_all = profile["store_day_invalid"]
    rows = []
    for store, units in profile["store_day_units"].items():
        invalid = invalid_all[store]
        confirmed = units.index[(units == 0) & (invalid == 0)]
        unconfirmed = units.index[(units == 0) & (invalid > 0)]
        rows.append({"store_id": store,
                     "valid_zero_days": len(confirmed),
                     "first": fmt_date(dates.get(confirmed[0])) if len(confirmed) else "",
                     "last": fmt_date(dates.get(confirmed[-1])) if len(confirmed) else "",
                     "zero_days_with_invalid_data": len(unconfirmed)})
    return pd.DataFrame(rows)


def top_values_table(profile, calendar, kind="values"):
    """Largest single-day values ('values') or largest flagged ratios ('spikes'), with dates."""
    table = profile["top_spikes" if kind == "spikes" else "top_values"].copy()
    dates = day_dates(calendar)
    table.insert(3, "date", [fmt_date(dates.get(d)) for d in table["d"]])
    return table


def run_sales_group(verify_totals=False):
    """Command-line runner: print Group 3 results, one sales file at a time."""
    print("\nGroup 3 — sales files")
    calendar = load_calendar()
    for filename in SALES_FILES:
        print(f"\n{filename}")
        try:
            profile = profile_sales_file(filename, calendar=calendar)
        except ValueError as exc:
            record(FAIL, filename, f"sales profile: {exc}")
            continue
        for check in SALES_CHECKS:
            for r in check(profile, calendar):
                record(r["level"], filename, f"{r['check']}: {r['message']}")
        if verify_totals:
            for r in check_streaming_totals(profile):
                record(r["level"], filename, f"{r['check']}: {r['message']}")
        # Free this file's profile before profiling the next one.
        del profile
        gc.collect()


# ---------------------------------------------------------------------------
# Group 4 — consistency between the two sales files
# Rows are matched by product-store key (<item_id>_<store_id>), so the
# different id suffixes and any difference in row order do not matter.
# Each file is read in blocks of CHUNK_ROWS rows. For every row, a BLAKE2b
# fingerprint of its overlapping daily values is kept (16 bytes), plus daily
# totals — never both files' full values. Daily totals are compared as an
# independent second check.
# ---------------------------------------------------------------------------

EXPECTED_EXTRA_DAYS = 28    # measured in Group 2: calendar days d_1914..d_1941
MAX_LOCATED = 20            # differing rows to locate (key, first differing day, both values)
MAX_EXACT_UNITS = 2 ** 53   # largest whole number a float64 is guaranteed to hold exactly
INT64_MAX = np.iinfo(np.int64).max
FINGERPRINT_VERSION = b"retailiq-sales-fingerprint-v1"
STATUS_NUMERIC, STATUS_MISSING, STATUS_TEXT, STATUS_TOO_LARGE = 0, 1, 2, 3
HIERARCHY_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def sales_keys(ids):
    """Product-store key '<item_id>_<store_id>' per row (NaN if either part is blank)."""
    return ids["item_id"] + "_" + ids["store_id"]


def _encode_block(chunk, day_cols):
    """Encode a block of day columns consistently for fingerprinting.

    Returns (values, status, texts):
      values — float64; NaN for missing, text and too-large cells; -0.0 -> 0.0
      status — 0 numeric, 1 missing (blank/NA), 2 non-numeric text,
               3 too large (magnitude above MAX_EXACT_UNITS)
      texts  — {(row, col): text} for text and too-large cells, so they never
               fingerprint the same unless their text matches. Too-large
               integers keep their exact digits; too-large floats keep the
               value as parsed.
    Numbers are compared as numbers: "5" and "5.0" encode identically.
    """
    chunk = chunk[day_cols]
    status = np.zeros(chunk.shape, dtype=np.uint8)
    texts = {}
    for j, col in enumerate(day_cols):
        series = chunk[col]
        if pd.api.types.is_integer_dtype(series):
            # Check before converting to float64, which would round these values.
            big = (series.abs() > MAX_EXACT_UNITS).to_numpy()
            for r in np.flatnonzero(big):
                texts[(int(r), j)] = str(int(series.iat[r]))
            status[big, j] = STATUS_TOO_LARGE
        elif not pd.api.types.is_numeric_dtype(series):
            coerced = pd.to_numeric(series, errors="coerce")
            is_text = (series.notna() & coerced.isna()).to_numpy()
            for r in np.flatnonzero(is_text):
                texts[(int(r), j)] = str(series.iat[r])
            status[:, j] = np.where(is_text, STATUS_TEXT, STATUS_NUMERIC)
            chunk[col] = coerced
    values = chunk.to_numpy(dtype="float64")
    big_float = (status == STATUS_NUMERIC) & np.isfinite(values) & (np.abs(values) > MAX_EXACT_UNITS)
    for r, j in np.argwhere(big_float):
        texts[(int(r), int(j))] = repr(float(values[r, j]))
    status[big_float] = STATUS_TOO_LARGE
    values[status == STATUS_TOO_LARGE] = np.nan
    blank = np.isnan(values) & (status == STATUS_NUMERIC)
    status[blank] = STATUS_MISSING
    values[np.isnan(values)] = np.nan      # one canonical NaN bit pattern
    values = values + 0.0                  # -0.0 -> 0.0
    return values, status, texts


def _fingerprint_prefix(overlap_days):
    """Hasher seeded with the encoding version and the ordered day list."""
    prefix = hashlib.blake2b(digest_size=16)
    prefix.update(FINGERPRINT_VERSION)
    prefix.update(len(overlap_days).to_bytes(4, "little"))
    prefix.update("\x1f".join(overlap_days).encode("utf-8"))
    return prefix


def _row_digests(values, status, texts, overlap_idx, prefix):
    """One BLAKE2b digest per row over the overlapping days, in overlap order.

    Each row hashes: little-endian float64 values, one status byte per day,
    then any text cells as (overlap position, byte length, UTF-8 text).
    """
    position = {int(j): k for k, j in enumerate(overlap_idx)}
    row_texts = {}
    for (r, j), text in texts.items():
        if j in position:
            row_texts.setdefault(r, []).append((position[j], text))
    vals = np.ascontiguousarray(values[:, overlap_idx], dtype="<f8")
    stat = np.ascontiguousarray(status[:, overlap_idx])
    digests = []
    for r in range(vals.shape[0]):
        h = prefix.copy()
        h.update(vals[r].tobytes())
        h.update(stat[r].tobytes())
        for k, text in sorted(row_texts.get(r, [])):
            raw = text.encode("utf-8")
            h.update(b"T" + k.to_bytes(4, "little") + len(raw).to_bytes(4, "little") + raw)
        digests.append(h.digest())
    return digests


def fingerprint_sales_file(filename, overlap_days, raw_dir=RAW_DIR, chunk_rows=CHUNK_ROWS):
    """One block-by-block pass over a sales file.

    Returns the ID columns, one fingerprint per row over `overlap_days`
    (in that order), and two kinds of daily totals for every day column:
      day_units       — float sum of finite numeric values as recorded
      day_units_exact — exact sum (Python integers) of valid (present,
                        non-negative, whole-number) values
    `quantities_valid` says whether every value was valid; when it is,
    day_units_exact holds the exact totals and is used for reconciliation.

    Precision and overflow protection: values whose magnitude exceeds
    MAX_EXACT_UNITS (2**53) cannot be held exactly as floating-point numbers,
    so _encode_block marks them "too large" (before any float conversion for
    integer columns). They are counted in `values_above_exact_limit`, excluded
    from totals and treated as invalid (provisional results, no
    recommendation). Block sums use int64 only when they cannot overflow;
    otherwise they are added as unbounded Python integers.
    """
    path = raw_dir / filename
    day_cols = [c for c in read_header(filename, raw_dir) if DAY_COLUMN.match(c)]
    position = {d: j for j, d in enumerate(day_cols)}
    overlap_idx = np.array([position[d] for d in overlap_days], dtype=np.intp)
    ids = pd.read_csv(path, usecols=SALES_ID_COLUMNS, dtype=str,
                      keep_default_na=False, na_values=[""])[SALES_ID_COLUMNS]
    prefix = _fingerprint_prefix(overlap_days)
    digests, day_units = [], np.zeros(len(day_cols))
    day_units_exact = np.zeros(len(day_cols), dtype=object)   # Python ints: cannot overflow
    invalid = too_large = rows_seen = 0

    for chunk in pd.read_csv(path, usecols=day_cols, chunksize=chunk_rows):
        rows_seen += len(chunk)
        if rows_seen > len(ids):
            raise ValueError(f"{filename}: ID columns and day columns were read with different row counts")
        values, status, texts = _encode_block(chunk, day_cols)
        finite = (status == STATUS_NUMERIC) & np.isfinite(values)
        valid = finite & (values >= 0) & (values == np.floor(values))
        too_large += int((status == STATUS_TOO_LARGE).sum())   # invalid, excluded from totals
        day_units += np.where(finite, values, 0.0).sum(axis=0)

        whole = np.where(valid, values, 0.0).astype(np.int64)  # exact: every value <= 2**53
        if whole.size and int(whole.max()) * whole.shape[0] <= INT64_MAX:
            block_sums = whole.sum(axis=0)                      # int64 cannot overflow here
        else:
            block_sums = whole.astype(object).sum(axis=0)       # unbounded Python integers
        day_units_exact += block_sums.astype(object)

        invalid += int((~valid).sum())
        digests += _row_digests(values, status, texts, overlap_idx, prefix)

    if rows_seen != len(ids):
        raise ValueError(f"{filename}: ID columns and day columns were read with different row counts")
    return {
        "file": filename,
        "rows": rows_seen,
        "ids": ids,
        "keys": sales_keys(ids),
        "digests": digests,
        "day_columns": day_cols,
        "day_units": pd.Series(day_units, index=day_cols),
        "day_units_exact": pd.Series(day_units_exact, index=day_cols, dtype=object),
        "invalid_values": invalid,
        "values_above_exact_limit": too_large,
        "quantities_valid": rows_seen > 0 and invalid == 0,
    }


def _collect_rows(filename, keys, overlap_days, raw_dir, chunk_rows):
    """Encoded overlap values for selected product-store keys, read block by block."""
    wanted = set(keys)
    path = raw_dir / filename
    day_cols = [c for c in read_header(filename, raw_dir) if DAY_COLUMN.match(c)]
    position = {d: j for j, d in enumerate(day_cols)}
    overlap_idx = [position[d] for d in overlap_days]
    ids = pd.read_csv(path, usecols=SALES_ID_COLUMNS, dtype=str,
                      keep_default_na=False, na_values=[""])
    row_keys = sales_keys(ids).to_numpy()
    found, start = {}, 0
    for chunk in pd.read_csv(path, usecols=day_cols, chunksize=chunk_rows):
        block_keys = row_keys[start:start + len(chunk)]
        start += len(chunk)
        hits = [r for r, k in enumerate(block_keys) if k in wanted]
        if not hits:
            continue
        values, status, texts = _encode_block(chunk.iloc[hits], day_cols)
        for i, r in enumerate(hits):
            row_texts = {k: texts[(i, j)] for k, j in enumerate(overlap_idx) if (i, j) in texts}
            found[block_keys[r]] = (values[i, overlap_idx], status[i, overlap_idx], row_texts)
    return found


def _cell_text(value, status, text):
    """Readable form of one encoded cell."""
    if status == STATUS_MISSING:
        return "(blank)"
    if status == STATUS_TEXT:
        return repr(text)
    if status == STATUS_TOO_LARGE:
        return f"{text} (too large)"
    return fmt_units(value) if np.isfinite(value) else str(value)


def _locate_differences(base_file, long_file, keys, overlap_days, raw_dir, chunk_rows, dates):
    """For each key: first differing overlap day, both values, number of differing days."""
    a = _collect_rows(base_file, keys, overlap_days, raw_dir, chunk_rows)
    b = _collect_rows(long_file, keys, overlap_days, raw_dir, chunk_rows)
    located = []
    for key in keys:
        va, sa, ta = a[key]
        vb, sb, tb = b[key]
        same = (sa == sb) & ((sa != STATUS_NUMERIC) | (va == vb))
        for k in set(ta) | set(tb):
            if ta.get(k) != tb.get(k):
                same[k] = False
        differing = np.flatnonzero(~same)
        if not len(differing):
            located.append({"key": key, "first_day": "", "date": "", base_file: "", long_file: "",
                            "days_differing": 0})
            continue
        k = int(differing[0])
        day = overlap_days[k]
        located.append({"key": key, "first_day": day, "date": fmt_date(dates.get(day)),
                        base_file: _cell_text(va[k], sa[k], ta.get(k)),
                        long_file: _cell_text(vb[k], sb[k], tb.get(k)),
                        "days_differing": len(differing)})
    return located


def compare_sales_files(calendar=None, raw_dir=RAW_DIR, files=SALES_FILES, chunk_rows=CHUNK_ROWS,
                        expected_extra_days=EXPECTED_EXTRA_DAYS, max_located=MAX_LOCATED):
    """Compare the shorter sales file (`files[0]`) with the longer one (`files[1]`).

    Runs only if Group 2's sales-coverage check has no FAIL for either file;
    otherwise raises ValueError. Returns a small summary dict for the checks.
    """
    if calendar is None:
        calendar = load_calendar()
    base_file, long_file = files
    coverage = check_sales_day_coverage(calendar, raw_dir=raw_dir, files=list(files))
    fails = [r["message"] for r in coverage if r["level"] == FAIL]
    if fails:
        raise ValueError(f"not compared until coverage checks pass: {'; '.join(fails)}")
    dates = day_dates(calendar)

    # Day columns.
    base_days = [c for c in read_header(base_file, raw_dir) if DAY_COLUMN.match(c)]
    long_days = [c for c in read_header(long_file, raw_dir) if DAY_COLUMN.match(c)]
    base_set, long_set = set(base_days), set(long_days)
    overlap = [d for d in base_days if d in long_set]
    extra = [d for d in long_days if d not in base_set]
    next_day = int(base_days[-1][2:]) + 1 if base_days else 1
    consecutive = (extra == long_days[len(base_days):]
                   and [int(d[2:]) for d in extra] == list(range(next_day, next_day + len(extra))))

    # One fingerprint pass per file.
    base = fingerprint_sales_file(base_file, overlap, raw_dir, chunk_rows)
    long = fingerprint_sales_file(long_file, overlap, raw_dir, chunk_rows)

    # Product-store keys.
    base_keys, long_keys = base["keys"], long["keys"]

    def key_problems(keys):
        blank = int(keys.isna().sum())
        dups = keys[keys.notna() & keys.duplicated(keep=False)].unique().tolist()
        return blank, dups

    base_blank, base_dups = key_problems(base_keys)
    long_blank, long_dups = key_problems(long_keys)
    long_key_set, base_key_set = set(long_keys.dropna()), set(base_keys.dropna())
    only_base = [k for k in base_keys.dropna().unique() if k not in long_key_set]
    only_long = [k for k in long_keys.dropna().unique() if k not in base_key_set]
    keys_usable = not (base_blank or long_blank or base_dups or long_dups)
    common = [k for k in base_keys if k in long_key_set] if keys_usable else []

    def suffixes(fp):
        ids, keys = fp["ids"], fp["keys"]
        ok = keys.notna() & ids["id"].notna()
        return sorted({i[len(k) + 1:] for i, k in zip(ids["id"][ok], keys[ok]) if i.startswith(k + "_")})

    # Hierarchy and values for keys present in both files (matched by key).
    hierarchy_diffs, mismatched = [], []
    if keys_usable:
        b_ids = base["ids"].set_index(base_keys)
        l_ids = long["ids"].set_index(long_keys)
        for col in HIERARCHY_COLUMNS:
            b_col = b_ids.loc[common, col].fillna("(blank)")
            l_col = l_ids.loc[common, col].fillna("(blank)")
            for key in b_col.index[b_col.to_numpy() != l_col.to_numpy()]:
                hierarchy_diffs.append((key, col, b_col[key], l_col[key]))
        b_digest = dict(zip(base_keys, base["digests"]))
        l_digest = dict(zip(long_keys, long["digests"]))
        mismatched = [k for k in common if b_digest[k] != l_digest[k]]

    # Independent check: daily totals over the overlapping days. When both files
    # hold only valid whole-number quantities, totals are exact integers and are
    # compared exactly; otherwise recorded float totals are used (provisional).
    exact = base["quantities_valid"] and long["quantities_valid"]
    units = "day_units_exact" if exact else "day_units"
    as_number = int if exact else float
    b_units, l_units = base[units], long[units]
    b_daily, l_daily = b_units[overlap], l_units[overlap]
    day_total_diffs = [(d, as_number(b_daily[d]), as_number(l_daily[d]))
                       for d in overlap if b_daily[d] != l_daily[d]]

    located = (_locate_differences(base_file, long_file, mismatched[:max_located], overlap,
                                   raw_dir, chunk_rows, dates) if mismatched else [])

    return {
        "base_file": base_file,
        "long_file": long_file,
        "expected_extra_days": expected_extra_days,
        "base_days": base_days,
        "long_days": long_days,
        "overlap": overlap,
        "base_only_days": [d for d in base_days if d not in long_set],
        "extra_days": extra,
        "aligned": long_days[:len(base_days)] == base_days,
        "consecutive": consecutive,
        "dates": dates,
        "rows": (base["rows"], long["rows"]),
        "suffixes": (suffixes(base), suffixes(long)),
        "row_order_same": base_keys.tolist() == long_keys.tolist(),
        "blank_keys": (base_blank, long_blank),
        "duplicate_keys": (base_dups, long_dups),
        "only_base": only_base,
        "only_long": only_long,
        "keys_usable": keys_usable,
        "compared_keys": len(common),
        "hierarchy_diffs": hierarchy_diffs,
        "mismatched_keys": mismatched,
        "located": located,
        "day_total_diffs": day_total_diffs,
        "quantities_valid": (base["quantities_valid"], long["quantities_valid"]),
        "values_above_exact_limit": (base["values_above_exact_limit"], long["values_above_exact_limit"]),
        "exact": exact,
        "base_total": as_number(b_units.sum()),
        "long_total": as_number(l_units.sum()),
        "base_overlap_total": as_number(b_daily.sum()),
        "long_overlap_total": as_number(l_daily.sum()),
        "extra_day_units": l_units[extra],
    }


# --- 4.1 Product-store match -----------------------------------------------
def check_product_match(cmp):
    name = "product match"
    b, l = cmp["base_file"], cmp["long_file"]
    out = []
    rows_b, rows_l = cmp["rows"]
    level = PASS if rows_b == rows_l else FAIL
    out.append(result(level, name, f"row counts — {b}: {rows_b:,}; {l}: {rows_l:,}"))

    key_problem = False
    for f, blank, dups in [(b, cmp["blank_keys"][0], cmp["duplicate_keys"][0]),
                           (l, cmp["blank_keys"][1], cmp["duplicate_keys"][1])]:
        if blank:
            key_problem = True
            out.append(result(FAIL, name, f"{f}: {blank:,} rows have a blank item_id or store_id"))
        if dups:
            key_problem = True
            out.append(result(FAIL, name, f"{f}: {len(dups):,} product-store keys appear more than "
                                          f"once, e.g. {preview(dups)}"))
    for missing, present_in, absent_from in [(cmp["only_base"], b, l), (cmp["only_long"], l, b)]:
        if missing:
            key_problem = True
            out.append(result(FAIL, name, f"{len(missing):,} product-store keys are in {present_in} "
                                          f"but not in {absent_from}, e.g. {preview(missing)}"))
    if not key_problem:
        out.append(result(PASS, name, f"both files contain the same {cmp['compared_keys']:,} "
                                      f"product-store keys, each exactly once"))

    if not cmp["keys_usable"]:
        out.append(result(INFO, name, "hierarchy comparison skipped: keys are blank or duplicated"))
    elif cmp["hierarchy_diffs"]:
        examples = [f"{k} {col}: {x} vs {y}" for k, col, x, y in cmp["hierarchy_diffs"]]
        out.append(result(FAIL, name, f"{len(cmp['hierarchy_diffs']):,} hierarchy values differ for "
                                      f"the same key, e.g. {preview(examples)}"))
    else:
        out.append(result(PASS, name, f"for every shared key, {', '.join(HIERARCHY_COLUMNS)} are "
                                      f"identical in both files"))

    sb, sl = cmp["suffixes"]
    out.append(result(INFO, name, f"id suffixes — {b}: {preview(sb) or '(none)'}; "
                                  f"{l}: {preview(sl) or '(none)'}"))
    order = "identical" if cmp["row_order_same"] else "different (rows are matched by key)"
    out.append(result(INFO, name, f"row order of product-store keys: {order}"))
    return out


# --- 4.2 Day-column alignment ----------------------------------------------
def check_day_alignment(cmp):
    name = "day alignment"
    b, l = cmp["base_file"], cmp["long_file"]
    out = []
    missing = cmp["base_only_days"]
    if missing:
        out.append(result(FAIL, name, f"{len(missing):,} {b} day columns are missing from {l}, "
                                      f"e.g. {preview(missing)}"))
    else:
        out.append(result(PASS, name, f"all {len(cmp['base_days']):,} {b} day columns exist in {l}"))
    if cmp["aligned"]:
        out.append(result(PASS, name, f"{l}'s first {len(cmp['base_days']):,} day columns are {b}'s "
                                      f"day columns, in the same order"))
    else:
        out.append(result(FAIL, name, f"{l}'s first {len(cmp['base_days']):,} day columns are not "
                                      f"{b}'s day columns in the same order"))

    extra, expected = cmp["extra_days"], cmp["expected_extra_days"]
    if len(extra) == expected:
        out.append(result(PASS, name, f"{l} has exactly {expected:,} additional day columns"))
    else:
        out.append(result(FAIL, name, f"{l} has {len(extra):,} additional day columns; "
                                      f"expected exactly {expected:,}"))
    if extra:
        if cmp["consecutive"]:
            out.append(result(PASS, name, f"the additional days are consecutive and follow "
                                          f"{cmp['base_days'][-1]}: {extra[0]} to {extra[-1]}"))
        else:
            out.append(result(FAIL, name, f"the additional day columns are not the consecutive days "
                                          f"after {cmp['base_days'][-1]}, e.g. {preview(extra)}"))
        dates = cmp["dates"]
        out.append(result(INFO, name, f"additional days cover {fmt_date(dates.get(extra[0]))} to "
                                      f"{fmt_date(dates.get(extra[-1]))}"))
    return out


# --- 4.3 Identical overlapping values --------------------------------------
def check_overlap_values(cmp):
    name = "overlap values"
    b, l = cmp["base_file"], cmp["long_file"]
    n_days = len(cmp["overlap"])
    out = []
    if not cmp["keys_usable"]:
        out.append(result(FAIL, name, "row comparison skipped: product-store keys are blank or "
                                      "duplicated (see product match)"))
    else:
        mismatched = cmp["mismatched_keys"]
        if mismatched:
            examples = [f"{x['key']} {x['first_day']} ({x[b]} vs {x[l]})" for x in cmp["located"]]
            out.append(result(FAIL, name, f"{len(mismatched):,} of {cmp['compared_keys']:,} shared "
                                          f"product-store keys have different values on overlapping "
                                          f"days, e.g. {preview(examples)}"))
        else:
            out.append(result(PASS, name, f"all {cmp['compared_keys']:,} shared product-store keys have "
                                          f"identical values on all {n_days:,} overlapping days "
                                          f"(BLAKE2b fingerprints)"))
        not_compared = len(cmp["only_base"]) + len(cmp["only_long"])
        if not_compared:
            out.append(result(INFO, name, f"{not_compared:,} product-store keys present in only one "
                                          f"file were not compared (see product match)"))

    diffs = cmp["day_total_diffs"]
    if diffs:
        examples = [f"{d} ({fmt_units(x)} vs {fmt_units(y)})" for d, x, y in diffs]
        out.append(result(FAIL, name, f"{len(diffs):,} of {n_days:,} overlapping days have different "
                                      f"daily totals, e.g. {preview(examples)}"))
    else:
        out.append(result(PASS, name, f"daily totals are identical on all {n_days:,} overlapping days"))
    label = "validated" if all(cmp["quantities_valid"]) else PROVISIONAL
    out.append(result(INFO, name, f"total units on overlapping days ({label}) — "
                                  f"{b}: {fmt_units(cmp['base_overlap_total'])}; "
                                  f"{l}: {fmt_units(cmp['long_overlap_total'])}"))
    return out


# --- 4.4 Is the difference explained by the additional days? ---------------
def check_difference_explained(cmp):
    name = "difference explained"
    b, l = cmp["base_file"], cmp["long_file"]
    label = "validated" if all(cmp["quantities_valid"]) else PROVISIONAL
    exact = cmp["exact"]
    total_diff = cmp["long_total"] - cmp["base_total"]
    overlap_diff = cmp["long_overlap_total"] - cmp["base_overlap_total"]
    extra_units = (int if exact else float)(cmp["extra_day_units"].sum())
    base_only_units = cmp["base_total"] - cmp["base_overlap_total"]
    method = ("exact whole-number arithmetic (both files have valid quantities)" if exact else
              "floating-point arithmetic on recorded values (provisional: invalid quantities present)")
    out = [
        result(INFO, name, f"total difference ({label}): {l} {fmt_units(cmp['long_total'])} − "
                           f"{b} {fmt_units(cmp['base_total'])} = {fmt_units(total_diff)} units"),
        result(INFO, name, f"units on the {len(cmp['extra_days']):,} additional days in {l}: "
                           f"{fmt_units(extra_units)}"),
        result(INFO, name, f"difference on overlapping days: {fmt_units(overlap_diff)} units"),
        result(INFO, name, f"reconciliation method: {method}"),
    ]
    for f, n in zip((b, l), cmp["values_above_exact_limit"]):
        if n:
            out.append(result(INFO, name, f"{f}: {n:,} values exceed {MAX_EXACT_UNITS:,} and cannot be "
                                          f"reconciled exactly; treated as invalid quantities"))
    if exact:
        # Validated unit counts: exact integer comparisons, no tolerance.
        explained = overlap_diff == 0 and base_only_units == 0 and extra_units == total_diff
    else:
        explained = (math.isclose(overlap_diff, 0, abs_tol=1e-6)
                     and math.isclose(base_only_units, 0, abs_tol=1e-6)
                     and math.isclose(extra_units, total_diff, abs_tol=1e-6))
    if explained:
        out.append(result(PASS, name, f"the difference of {fmt_units(total_diff)} units is fully "
                                      f"explained by the {len(cmp['extra_days']):,} additional days "
                                      f"(difference on overlapping days: 0)"))
        if cmp["mismatched_keys"]:
            out.append(result(INFO, name, f"totals balance, but {len(cmp['mismatched_keys']):,} "
                                          f"product-store keys differ on overlapping days "
                                          f"(see overlap values)"))
    else:
        out.append(result(FAIL, name, f"the difference is not fully explained by the additional days: "
                                      f"total difference {fmt_units(total_diff)}, additional-day units "
                                      f"{fmt_units(extra_units)}, overlapping-day difference "
                                      f"{fmt_units(overlap_diff)}"))
    return out


CONSISTENCY_CHECKS = [
    check_product_match,
    check_day_alignment,
    check_overlap_values,
    check_difference_explained,
]


# --- 4.5 Primary source recommendation -------------------------------------
def recommend_primary_source(cmp, results):
    """Recommend the longer file only when every Group 4 check passed (no FAIL)
    AND both files contain only valid sales quantities."""
    name = "primary source"
    fails = [r for r in results if r["level"] == FAIL]
    invalid_files = [f for f, ok in zip((cmp["base_file"], cmp["long_file"]), cmp["quantities_valid"])
                     if not ok]
    if fails or invalid_files:
        reasons = []
        if fails:
            checks = sorted({r["check"] for r in fails})
            reasons.append(f"{len(fails):,} Group 4 FAIL result(s) ({', '.join(checks)})")
        if invalid_files:
            reasons.append(f"invalid sales quantities in {', '.join(invalid_files)}")
        return [result(INFO, name, f"no recommendation until resolved: {'; '.join(reasons)}")]
    dates = cmp["dates"]
    last_day = cmp["long_days"][-1]
    return [result(INFO, name, f"recommendation, for your decision: use {cmp['long_file']} as the single "
                               f"primary sales source — it contains {cmp['base_file']}'s "
                               f"{len(cmp['overlap']):,} days identically plus {len(cmp['extra_days']):,} "
                               f"additional days; sales cover {fmt_date(dates.get(cmp['long_days'][0]))} "
                               f"to {fmt_date(dates.get(last_day))}")]


# --- Small summary tables for interactive use ------------------------------------
def extra_days_table(cmp, calendar):
    """The longer file's additional days, with calendar details and recorded units."""
    cols = [c for c in ["d", "date", "weekday", "event_name_1"] if c in calendar.columns]
    table = calendar.loc[calendar["d"].isin(cmp["extra_days"]), cols].copy()
    table["units"] = table["d"].map(cmp["extra_day_units"]).to_numpy()
    return table


def mismatch_table(cmp):
    """Located differences (up to MAX_LOCATED keys), in the shorter file's row order."""
    columns = ["key", "first_day", "date", cmp["base_file"], cmp["long_file"], "days_differing"]
    return pd.DataFrame(cmp["located"], columns=columns)


def run_consistency_group():
    """Command-line runner: print Group 4 results."""
    print("\nGroup 4 — sales file consistency")
    label = "sales files"
    calendar = load_calendar()
    try:
        cmp = compare_sales_files(calendar)
    except ValueError as exc:
        record(FAIL, label, f"comparison: {exc}")
        return
    group4 = [r for check in CONSISTENCY_CHECKS for r in check(cmp)]
    group4 += recommend_primary_source(cmp, group4)
    for r in group4:
        record(r["level"], label, f"{r['check']}: {r['message']}")


# ---------------------------------------------------------------------------
# Group 5 — sell prices
# sell_prices.csv is read once, with every column as a pandas category: each
# distinct text (store, item, week, price) is stored once and rows hold small
# codes. Validation parses the distinct texts exactly (Decimal), so:
#   - unexpected types (text, blanks, "inf", "1e3", "11101.0") are classified,
#     never silently converted;
#   - prices keep their original precision — nothing is rounded, imputed,
#     corrected or deleted;
#   - "9.5" and "9.50" are the same price value but keep their own text.
# Missing weeks and price-change intervals use the calendar's ordered week
# sequence, never arithmetic on week identifiers.
# Overflow safety: week identifiers outside the 64-bit integer range are a
# FAIL ("out of range"), never converted. Prices are never converted to
# floating-point numbers: screening, ordering, percentiles and ratios all use
# exact Decimal values, so extreme but finite prices cannot overflow,
# underflow or turn into inf/0.
# ---------------------------------------------------------------------------

PRICE_FILE = "sell_prices.csv"
PRICE_COLUMNS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
PRIMARY_SALES_FILE = "sales_train_evaluation.csv"   # confirmed as primary source in Group 4
PRICE_JUMP_UP = Decimal(2)          # screening: new price >= 2 x previous price ...
PRICE_JUMP_DOWN = Decimal("0.5")    # ... or new price <= 0.5 x previous price (INFO only)
MAX_PRICE_DECIMALS = 2              # more decimal places -> INFO, not FAIL
PERCENTILES = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
INT64_MIN = int(np.iinfo(np.int64).min)
WEEK_STATUSES = ["ok", "missing", "non_numeric", "non_finite", "fractional", "out_of_range"]
PRICE_STATUSES = ["ok", "missing", "non_numeric", "non_finite", "zero", "negative"]
STATUS_LABELS = {
    "missing": "missing",
    "non_numeric": "non-numeric",
    "non_finite": "infinite or NaN",
    "fractional": "not whole numbers",
    "out_of_range": "outside the 64-bit integer range",
    "zero": "zero",
    "negative": "negative",
}
# Exact arithmetic for price screening (multiplication/comparison only — never
# division, which could need infinitely many digits) and a wide-exponent context
# for descriptive ratios, so no Decimal operation can overflow.
EXACT_CONTEXT = Context(prec=MAX_PREC, Emax=MAX_EMAX, Emin=MIN_EMIN)
RATIO_CONTEXT = Context(prec=28, Emax=MAX_EMAX, Emin=MIN_EMIN)


def _parse_week_key(text):
    """Classify one week-key text exactly: (status, integer value or None).

    Values outside the int64 range are "out_of_range" (checked before any
    integer conversion, so huge exponents such as "1e999999999" are cheap).
    """
    s = "" if text is None else str(text).strip()
    if not s:
        return "missing", None
    try:
        d = Decimal(s)
    except (ArithmeticError, ValueError):        # includes InvalidOperation
        return "non_numeric", None
    if not d.is_finite():
        return "non_finite", None
    if d.adjusted() >= 19:                       # at least 10**19 > int64 max
        return "out_of_range", None
    if d != d.to_integral_value(context=EXACT_CONTEXT):
        return "fractional", None
    value = int(d)
    if not INT64_MIN <= value <= INT64_MAX:
        return "out_of_range", None
    return "ok", value


def _safe_ratio(numerator, denominator):
    """numerator / denominator as a Decimal (28 significant digits, any exponent).

    Returns Decimal('Infinity') only if even the widest Decimal range is
    exceeded; _ratio_text then reports that instead of a misleading number.
    """
    try:
        return RATIO_CONTEXT.divide(numerator, denominator)
    except ArithmeticError:
        return Decimal("Infinity")


PLAIN_RATIO_EXPONENTS = range(-6, 15)   # 0.000001 <= ratio < 10**15 shown as a plain number


def _ratio_text(ratio):
    """Readable ratio from a Decimal, rounded to 4 significant digits (display only).

    Ordinary ratios are plain numbers ("250", "197.2"); only genuinely extreme
    ratios keep scientific notation ("1e+800"). Calculations never use this text.
    """
    if not ratio.is_finite():
        return "beyond calculable range"
    # Wide-exponent context: normalising must not overflow for extreme ratios.
    rounded = Decimal(format(ratio, ".4g")).normalize(context=RATIO_CONTEXT)
    if rounded.adjusted() in PLAIN_RATIO_EXPONENTS:
        return format(rounded, "f")
    return format(rounded, ".4g")                  # e.g. "1e+800", "1e+15" (no trailing zeros)


def _mantissa(x):
    """Positive Decimal x as (m, e) with x = m * 10**e and 1 <= m < 10 (exact)."""
    e = x.adjusted()
    return x.scaleb(-e, context=EXACT_CONTEXT), e


def _compare_products(a, b, c, d):
    """Sign (-1, 0, 1) of a*b - c*d for positive Decimals, exact and overflow-free.

    Exponents are compared as Python integers; only mantissas in [1, 10) are
    multiplied, so no Decimal result can overflow or underflow.
    """
    (ma, ea), (mb, eb), (mc, ec), (md, ed) = map(_mantissa, (a, b, c, d))
    e1, e2 = ea + eb, ec + ed
    if e1 - e2 >= 2:          # a*b >= 10**e1 > 100 * 10**e2 > c*d
        return 1
    if e2 - e1 >= 2:
        return -1
    low = min(e1, e2)
    p1 = EXACT_CONTEXT.multiply(ma, mb).scaleb(e1 - low, context=EXACT_CONTEXT)
    p2 = EXACT_CONTEXT.multiply(mc, md).scaleb(e2 - low, context=EXACT_CONTEXT)
    return (p1 > p2) - (p1 < p2)


ONE = Decimal(1)


def _screen_jump(old, new):
    """Exact screening: new >= 2 x old, or new <= 0.5 x old (i.e. old >= 2 x new)."""
    return (_compare_products(new, ONE, PRICE_JUMP_UP, old) >= 0
            or _compare_products(old, ONE, PRICE_JUMP_UP, new) >= 0)


def _dense_ratio_ranks(ratios):
    """Rank (numerator, denominator) pairs by exact ratio; equal ratios share a rank."""
    def cmp(i, j):
        (a, b), (c, d) = ratios[i], ratios[j]
        return _compare_products(a, d, c, b)          # a/b vs c/d  <=>  a*d vs c*b
    order = sorted(range(len(ratios)), key=functools.cmp_to_key(cmp))
    ranks = np.empty(len(ratios), dtype=np.int64)
    rank, prev = -1, None
    for i in order:
        if prev is None or cmp(prev, i) != 0:
            rank += 1
        ranks[i], prev = rank, i
    return ranks


def _parse_price(text):
    """Classify one price text exactly: (status, Decimal value or None, decimal places as written)."""
    s = "" if text is None else str(text).strip()
    if not s:
        return "missing", None, 0
    try:
        d = Decimal(s)
    except (ArithmeticError, ValueError):        # includes InvalidOperation
        return "non_numeric", None, 0
    if not d.is_finite():
        return "non_finite", None, 0
    if d == 0:
        return "zero", None, 0
    if d < 0:
        return "negative", None, 0
    return "ok", d, max(0, -d.as_tuple().exponent)


def load_prices(raw_dir=RAW_DIR, filename=PRICE_FILE):
    """Read the price file once, every column as a category of its original texts.

    Only empty fields become missing; texts such as "NA" stay as written.
    Raises ValueError if a required column is absent.
    """
    header = read_header(filename, raw_dir)
    absent = [c for c in PRICE_COLUMNS if c not in header]
    if absent:
        raise ValueError(f"{filename}: required column(s) missing: {', '.join(absent)}")
    # dtype=str first: reading straight into "category" would parse numeric-looking
    # texts (1.00 -> 1.0, 1e-400 -> 0.0, 1e400 -> inf) and lose the original text.
    prices = pd.read_csv(raw_dir / filename, usecols=PRICE_COLUMNS, dtype=str,
                         keep_default_na=False, na_values=[""])
    return prices[PRICE_COLUMNS].astype("category")


def _category_codes(series):
    """Category texts and row codes (-1 = missing) for one categorical column."""
    return [str(c) for c in series.cat.categories], series.cat.codes.to_numpy()


def _text_at(cats, codes, row):
    """Original text of one cell, or '(blank)'."""
    code = codes[row]
    return cats[code] if code >= 0 else "(blank)"


def _lines(mask, limit=3):
    """CSV line numbers (header = line 1) for a boolean row array."""
    return file_lines(pd.Series(mask), limit)


def profile_prices(calendar=None, raw_dir=RAW_DIR, filename=PRICE_FILE, sales_file=PRIMARY_SALES_FILE):
    """Validate-ready profile of the price file (a small dict).

    Runs only if Group 2's week-key checks pass for the calendar and the
    primary sales file has item_id and store_id columns; otherwise raises
    ValueError. Only the sales file's two ID columns are read.
    """
    if calendar is None:
        calendar = load_calendar()
    week_fails = [r["message"] for r in check_week_keys(calendar) if r["level"] == FAIL]
    if week_fails:
        raise ValueError(f"not profiled until calendar week keys pass: {'; '.join(week_fails)}")
    sales_header = read_header(sales_file, raw_dir)
    absent = [c for c in ["item_id", "store_id"] if c not in sales_header]
    if absent:
        raise ValueError(f"{sales_file}: required column(s) missing: {', '.join(absent)}")
    sales_days = [c for c in sales_header if DAY_COLUMN.match(c)]

    prices = load_prices(raw_dir, filename)
    n_rows = len(prices)

    # --- Calendar week order (validated in Group 2) --------------------------
    cal_weeks = pd.to_numeric(calendar["wm_yr_wk"]).astype("int64").to_numpy()
    week_order = list(dict.fromkeys(cal_weeks.tolist()))       # weeks in date order
    week_pos = {w: i for i, w in enumerate(week_order)}
    cal_dates = parsed_dates(calendar).to_numpy()
    week_start = {w: pd.Timestamp(cal_dates[cal_weeks == w].min()) for w in week_order}

    # --- Store and item codes ------------------------------------------------
    store_cats, store_codes = _category_codes(prices["store_id"])
    item_cats, item_codes = _category_codes(prices["item_id"])
    n_items = max(len(item_cats), 1)

    # --- Week keys: parse each distinct text once -----------------------------
    week_cats, week_codes = _category_codes(prices["wm_yr_wk"])
    parsed = [_parse_week_key(c) for c in week_cats]
    norm_ids = {}   # valid weeks by value; invalid texts by their own text
    w_status = np.array([WEEK_STATUSES.index(s) for s, _ in parsed] + [WEEK_STATUSES.index("missing")],
                        dtype=np.int8)
    w_value = np.array([v if v is not None else -1 for _, v in parsed] + [-1], dtype=np.int64)
    w_pos = np.array([week_pos.get(v, -1) if s == "ok" else -1 for s, v in parsed] + [-1], dtype=np.int64)
    w_norm = np.array([norm_ids.setdefault(("v", v) if s == "ok" else ("t", c), len(norm_ids))
                       for (s, v), c in zip(parsed, week_cats)] + [norm_ids.setdefault(("missing",), len(norm_ids))],
                      dtype=np.int64)
    row_w_status, row_week = w_status[week_codes], w_value[week_codes]
    row_pos, row_w_norm = w_pos[week_codes], w_norm[week_codes]

    # --- Prices: parse each distinct text once --------------------------------
    price_cats, price_codes = _category_codes(prices["sell_price"])
    p_parsed = [_parse_price(c) for c in price_cats]
    value_ids, values = {}, []      # equal values ("9.5", "9.50") share one id
    for status, d, _ in p_parsed:
        if status == "ok" and d not in value_ids:
            value_ids[d] = len(values)
            values.append(d)
    vids_by_rank = sorted(range(len(values)), key=lambda i: values[i])   # exact Decimal order
    rank_of = {vid: r for r, vid in enumerate(vids_by_rank)}
    p_status = np.array([PRICE_STATUSES.index(s) for s, _, _ in p_parsed] + [PRICE_STATUSES.index("missing")],
                        dtype=np.int8)
    p_places = np.array([pl for _, _, pl in p_parsed] + [0], dtype=np.int64)
    p_value = np.array([value_ids[d] if s == "ok" else -1 for s, d, _ in p_parsed] + [-1], dtype=np.int64)
    p_rank = np.array([rank_of[value_ids[d]] if s == "ok" else -1 for s, d, _ in p_parsed] + [-1], dtype=np.int64)
    row_p_status = p_status[price_codes]
    row_value, row_rank = p_value[price_codes], p_rank[price_codes]

    # --- 5.1 Keys ---------------------------------------------------------------
    blank_store, blank_item = store_codes < 0, item_codes < 0
    week_problems = {s: row_w_status == WEEK_STATUSES.index(s) for s in WEEK_STATUSES[1:]}
    # Duplicates on (store text, item text, normalised week) as three separate
    # columns, so no combined key can overflow however many distinct texts exist.
    duplicate = pd.DataFrame({"s": store_codes, "i": item_codes, "w": row_w_norm}).duplicated(keep=False).to_numpy()
    week_ok = row_w_status == 0

    # --- 5.2 Price values ------------------------------------------------------
    price_problems = {s: row_p_status == PRICE_STATUSES.index(s) for s in PRICE_STATUSES[1:]}
    price_ok = row_p_status == 0
    many_places = price_ok & (p_places[price_codes] > MAX_PRICE_DECIMALS)

    def examples(mask, cats, codes):
        return [_text_at(cats, codes, r) for r in np.flatnonzero(mask)[:3]]

    # Distribution from exact ranks (no float conversion): each percentile is the
    # observed price at position floor(q * (n - 1)) of the sorted valid prices.
    valid_ranks = row_rank[price_ok]
    if len(valid_ranks):
        cumulative = np.cumsum(np.bincount(valid_ranks, minlength=len(values)))
        positions = [math.floor(q * (len(valid_ranks) - 1)) for q in PERCENTILES]
        pct = [values[vids_by_rank[int(np.searchsorted(cumulative, k, side="right"))]] for k in positions]
        lo = int(np.argmin(np.where(price_ok, row_rank, np.iinfo(np.int64).max)))   # earliest line on ties
        hi = int(np.argmax(np.where(price_ok, row_rank, -1)))
    else:
        pct, lo, hi = None, None, None

    def describe_row(r):
        return {"store_id": _text_at(store_cats, store_codes, r), "item_id": _text_at(item_cats, item_codes, r),
                "wm_yr_wk": _text_at(week_cats, week_codes, r), "sell_price": _text_at(price_cats, price_codes, r),
                "line": int(r) + 2}

    # --- 5.3 Links to calendar and sales ---------------------------------------
    not_in_calendar = week_ok & (row_pos < 0)
    sales_ids = pd.read_csv(raw_dir / sales_file, usecols=["item_id", "store_id"], dtype=str,
                            keep_default_na=False, na_values=[""])
    sales_pairs = list(dict.fromkeys(zip(sales_ids["store_id"], sales_ids["item_id"])))
    sales_pair_set, sales_stores, sales_items = set(sales_pairs), set(sales_ids["store_id"]), set(sales_ids["item_id"])
    named = ~blank_store & ~blank_item
    pair_code = store_codes.astype(np.int64) * n_items + item_codes
    price_pair_codes = np.unique(pair_code[named])
    price_pairs = [(store_cats[c // n_items], item_cats[c % n_items]) for c in price_pair_codes]
    orphans = [(c, p) for c, p in zip(price_pair_codes, price_pairs) if p not in sales_pair_set]
    orphan_codes = [c for c, _ in orphans]
    orphan_rows = named & np.isin(pair_code, orphan_codes)
    price_pair_set = set(price_pairs)
    unpriced_pairs = [p for p in sales_pairs if p not in price_pair_set]
    used_stores = {store_cats[c] for c in np.unique(store_codes[store_codes >= 0])}
    used_items = {item_cats[c] for c in np.unique(item_codes[item_codes >= 0])}

    last_sales_day = sales_days[-1] if sales_days else None
    day_week = dict(zip(calendar["d"], cal_weeks))
    last_week = day_week.get(last_sales_day)
    last_pos = week_pos.get(last_week, -1)
    after_window = week_ok & (row_pos > last_pos) if last_week is not None else np.zeros(n_rows, bool)
    sales_day_set = set(sales_days)
    boundary_days = [d for d, w in zip(calendar["d"], cal_weeks) if w == last_week]
    boundary_with_sales = sum(d in sales_day_set for d in boundary_days)

    # --- 5.4 Price history: fully valid, non-duplicate rows only ---------------
    usable = named & week_ok & (row_pos >= 0) & price_ok & ~duplicate
    idx = np.flatnonzero(usable)
    history = {"rows_used": len(idx), "rows_excluded": n_rows - len(idx)}
    if len(idx):
        pair = pair_code[idx]
        pos, vals, line = row_pos[idx], row_value[idx], idx
        order = np.lexsort((pos, pair))
        pair, pos, vals, line = pair[order], pos[order], vals[order], line[order]
        new_pair = np.r_[True, pair[1:] != pair[:-1]]
        starts = np.flatnonzero(new_pair)
        ends = np.r_[starts[1:], len(pair)] - 1
        priced_weeks = ends - starts + 1
        span = pos[ends] - pos[starts] + 1
        missing_weeks = span - priced_weeks                  # calendar weeks with no price inside the span
        pair_index = np.cumsum(new_pair) - 1
        same = ~new_pair[1:]
        step = pos[1:] - pos[:-1]                            # calendar weeks between observations
        changed = same & (vals[1:] != vals[:-1])
        changes_per_pair = np.bincount(pair_index[1:][changed], minlength=len(starts))

        ch = np.flatnonzero(changed)
        transition = vals[ch].astype(np.int64) * len(values) + vals[ch + 1]
        uniq, inv = np.unique(transition, return_inverse=True)
        flag_u, factor_u, up_u, pair_u = [], [], [], []
        for t in uniq:
            old, new = values[int(t) // len(values)], values[int(t) % len(values)]
            flag_u.append(_screen_jump(old, new))          # exact and overflow-free
            up_u.append(new > old)
            pair_u.append((new, old) if new > old else (old, new))   # factor = larger / smaller
            factor_u.append(_safe_ratio(*pair_u[-1]))      # display only
        # Rank by exact ratio (cross-multiplication); equal ratios share a rank, so
        # ties fall back to file line order.
        factor_rank_u = _dense_ratio_ranks(pair_u)
        flagged = np.array(flag_u, dtype=bool)[inv] if len(uniq) else np.zeros(0, bool)
        factor_rank = factor_rank_u[inv] if len(uniq) else np.zeros(0, np.int64)
        increase = np.array(up_u, dtype=bool)[inv] if len(uniq) else np.zeros(0, bool)
        ch_step = step[ch]

        jump_rows = []
        jumps = np.flatnonzero(flagged)
        ranked = jumps[np.lexsort((line[ch[jumps] + 1], -factor_rank[jumps]))][:TOP_N]
        for j in ranked:
            i = ch[j]
            r_old, r_new = line[i], line[i + 1]
            w_old, w_new = week_order[pos[i]], week_order[pos[i + 1]]
            jump_rows.append({
                "store_id": _text_at(store_cats, store_codes, r_new), "item_id": _text_at(item_cats, item_codes, r_new),
                "from_week": w_old, "from_week_start": fmt_date(week_start[w_old]),
                "to_week": w_new, "to_week_start": fmt_date(week_start[w_new]),
                "weeks_apart": int(ch_step[j]),
                "from_price": _text_at(price_cats, price_codes, r_old), "to_price": _text_at(price_cats, price_codes, r_new),
                "direction": "increase" if increase[j] else "decrease", "factor": _ratio_text(factor_u[inv[j]]),
                "line": int(r_new) + 2,
            })

        history.update({
            "pairs": len(starts),
            "pairs_with_missing_weeks": int((missing_weeks > 0).sum()),
            "missing_weeks_total": int(missing_weeks.sum()),
            "missing_weeks_max": int(missing_weeks.max()),
            "pairs_never_changing": int((changes_per_pair == 0).sum()),
            "changes_consecutive": int((changed & (step == 1)).sum()),
            "changes_after_gap": int((changed & (step > 1)).sum()),
            "gap_weeks_apart": (pd.Series(ch_step[ch_step > 1]).describe()
                                if (ch_step > 1).any() else pd.Series(dtype=float)),
            "jumps": int(flagged.sum()),
            "jumps_consecutive": int((flagged & (ch_step == 1)).sum()),
            "jumps_after_gap": int((flagged & (ch_step > 1)).sum()),
            "top_jumps": pd.DataFrame(jump_rows, columns=[
                "store_id", "item_id", "from_week", "from_week_start", "to_week", "to_week_start",
                "weeks_apart", "from_price", "to_price", "direction", "factor", "line"]),
        })

        # Cross-store: same item AND same calendar week only.
        item, pos2, rank2, line2 = item_codes[idx].astype(np.int64), row_pos[idx], row_rank[idx], idx
        order = np.lexsort((line2, rank2, pos2, item))
        item, pos2, rank2, line2 = item[order], pos2[order], rank2[order], line2[order]
        group = item * len(week_order) + pos2
        g_new = np.r_[True, group[1:] != group[:-1]]
        g_starts = np.flatnonzero(g_new)
        g_ends = np.r_[g_starts[1:], len(group)] - 1
        stores_per = g_ends - g_starts + 1
        # Distinct prices per item-week: 1 at each group start + 1 per change of exact price value.
        new_value = g_new | np.r_[False, rank2[1:] != rank2[:-1]]
        distinct = np.add.reduceat(new_value.astype(np.int64), g_starts)
        multi = stores_per > 1
        cand = np.flatnonzero(multi & (distinct > 1))
        # Exact highest/lowest ratio per distinct (lowest, highest) price pair, ranked in Decimal order.
        lo_vid, hi_vid = row_value[line2[g_starts[cand]]], row_value[line2[g_ends[cand]]]
        pair_u, pair_inv = np.unique(lo_vid * len(values) + hi_vid, return_inverse=True)
        hi_lo = [(values[int(p) % len(values)], values[int(p) // len(values)]) for p in pair_u]
        ratio_u = [_safe_ratio(hi, lo) for hi, lo in hi_lo]          # display only
        ratio_rank_u = _dense_ratio_ranks(hi_lo)                      # exact, equal ratios tie
        ratio_rank = ratio_rank_u[pair_inv] if len(pair_u) else np.zeros(0, np.int64)
        top = np.lexsort((line2[g_starts[cand]], -ratio_rank))[:TOP_N]
        spread_rows = []
        for t in top:
            g = cand[t]
            r_lo, r_hi = line2[g_starts[g]], line2[g_ends[g]]
            w = week_order[pos2[g_starts[g]]]
            spread_rows.append({
                "item_id": _text_at(item_cats, item_codes, r_lo), "wm_yr_wk": w, "week_start": fmt_date(week_start[w]),
                "stores_priced": int(stores_per[g]), "distinct_prices": int(distinct[g]),
                "lowest": _text_at(price_cats, price_codes, r_lo), "lowest_store": _text_at(store_cats, store_codes, r_lo),
                "highest": _text_at(price_cats, price_codes, r_hi), "highest_store": _text_at(store_cats, store_codes, r_hi),
                "highest_to_lowest": _ratio_text(ratio_u[pair_inv[t]]),
            })
        history.update({
            "item_weeks": len(g_starts),
            "item_weeks_multi_store": int(multi.sum()),
            "item_weeks_price_differs": int((multi & (distinct > 1)).sum()),
            "top_spreads": pd.DataFrame(spread_rows, columns=[
                "item_id", "wm_yr_wk", "week_start", "stores_priced", "distinct_prices",
                "lowest", "lowest_store", "highest", "highest_store", "highest_to_lowest"]),
        })

    return {
        "file": filename,
        "sales_file": sales_file,
        "rows": n_rows,
        "n_stores": len(used_stores),
        "n_items": len(used_items),
        "n_weeks": len({int(v) for v in np.unique(row_week[week_ok])}),
        "blank": {"store_id": (int(blank_store.sum()), _lines(blank_store)),
                  "item_id": (int(blank_item.sum()), _lines(blank_item))},
        "week_problems": {s: (int(m.sum()), _lines(m), examples(m, week_cats, week_codes))
                          for s, m in week_problems.items()},
        "duplicates": (int(duplicate.sum()), _lines(duplicate),
                       [describe_row(r) for r in np.flatnonzero(duplicate)[:3]]),
        "price_problems": {s: (int(m.sum()), _lines(m), examples(m, price_cats, price_codes))
                           for s, m in price_problems.items()},
        "valid_prices": int(price_ok.sum()),
        "price_percentiles": pct,
        "lowest": describe_row(lo) if lo is not None else None,
        "highest": describe_row(hi) if hi is not None else None,
        "many_places": (int(many_places.sum()), int(p_places[price_codes][many_places].max()) if many_places.any() else 0,
                        list(dict.fromkeys(examples(many_places, price_cats, price_codes)))),
        "not_in_calendar": (int(not_in_calendar.sum()), _lines(not_in_calendar),
                            sorted({int(w) for w in row_week[not_in_calendar]})[:5]),
        "orphan_pairs": [p for _, p in orphans],
        "orphan_rows": int(orphan_rows.sum()),
        "unknown_stores": sorted(used_stores - sales_stores),
        "unknown_items": sorted(used_items - sales_items),
        "sales_pairs": len(sales_pairs),
        "unpriced_pairs": unpriced_pairs,
        "last_sales_day": last_sales_day,
        "last_sales_week": last_week,
        "boundary_week_days": (boundary_with_sales, len(boundary_days)),
        "rows_after_window": int(after_window.sum()),
        "weeks_after_window": [w for w in week_order[last_pos + 1:]] if last_pos >= 0 else [],
        "week_start": week_start,
        "history": history,
    }


# --- 5.1 Structure and keys ------------------------------------------------
def check_price_keys(prof):
    name = "price keys"
    f = prof["file"]
    out = [result(PASS, name, f"{f}: all required columns present ({', '.join(PRICE_COLUMNS)})")]
    problem = False
    for col, (n, lines) in prof["blank"].items():
        if n:
            problem = True
            out.append(result(FAIL, name, f"{f}: {n:,} blank {col} values (file lines {lines})"))
    for status, (n, lines, ex) in prof["week_problems"].items():
        if n:
            problem = True
            out.append(result(FAIL, name, f"{f}: {n:,} week keys are {STATUS_LABELS[status]}, "
                                          f"e.g. {preview(map(repr, ex))} (file lines {lines})"))
    if not problem:
        out.append(result(PASS, name, f"{f}: no blank store or item codes; every week key is a whole number"))
    n, lines, ex = prof["duplicates"]
    if n:
        shown = [f"{e['store_id']} {e['item_id']} {e['wm_yr_wk']}" for e in ex]
        out.append(result(FAIL, name, f"{f}: {n:,} rows share a (store, item, week) with another row, "
                                      f"e.g. {preview(shown)} (file lines {lines})"))
    else:
        out.append(result(PASS, name, f"{f}: every (store, item, week) appears exactly once"))
    out.append(result(INFO, name, f"{f}: {prof['rows']:,} rows; {prof['n_stores']:,} stores, "
                                  f"{prof['n_items']:,} items, {prof['n_weeks']:,} distinct valid weeks"))
    return out


# --- 5.2 Price values ------------------------------------------------------
def check_price_values(prof):
    name = "price values"
    f = prof["file"]
    out = []
    problem = False
    for status, (n, lines, ex) in prof["price_problems"].items():
        if n:
            problem = True
            out.append(result(FAIL, name, f"{f}: {n:,} prices are {STATUS_LABELS[status]}, "
                                          f"e.g. {preview(map(repr, ex))} (file lines {lines})"))
    if not problem:
        out.append(result(PASS, name, f"{f}: all {prof['rows']:,} prices are present, numeric, finite "
                                      f"and greater than 0"))
    if prof["price_percentiles"] is not None:
        lo, hi = prof["lowest"], prof["highest"]
        p = prof["price_percentiles"]
        out.append(result(INFO, name, f"{f}: lowest price {lo['sell_price']} ({lo['store_id']} {lo['item_id']}, "
                                      f"week {lo['wm_yr_wk']}); highest {hi['sell_price']} ({hi['store_id']} "
                                      f"{hi['item_id']}, week {hi['wm_yr_wk']})"))
        out.append(result(INFO, name, f"{f}: price percentiles (10th / 25th / median / 75th / 90th, "
                                      f"observed prices): {' / '.join(str(x) for x in p[1:6])}"))
    n, most, ex = prof["many_places"]
    if n:
        out.append(result(INFO, name, f"{f}: {n:,} prices have more than {MAX_PRICE_DECIMALS} decimal places "
                                      f"(up to {most}), e.g. {preview(ex)}; kept as written"))
    else:
        out.append(result(INFO, name, f"{f}: no valid price has more than {MAX_PRICE_DECIMALS} decimal places"))
    return out


# --- 5.3 Links to the calendar and the primary sales file ------------------
def check_price_links(prof):
    name = "price links"
    f, s = prof["file"], prof["sales_file"]
    out = []
    n, lines, weeks = prof["not_in_calendar"]
    if n:
        out.append(result(FAIL, name, f"{f}: {n:,} rows have weeks not in the calendar, e.g. "
                                      f"{preview(weeks)} (file lines {lines})"))
    else:
        out.append(result(PASS, name, f"{f}: every valid price week exists in the calendar"))
    orphans = prof["orphan_pairs"]
    if orphans:
        shown = [f"{st} {it}" for st, it in orphans]
        detail = []
        if prof["unknown_stores"]:
            detail.append(f"unknown stores: {preview(prof['unknown_stores'])}")
        if prof["unknown_items"]:
            detail.append(f"unknown items: {preview(prof['unknown_items'])}")
        out.append(result(FAIL, name, f"{f}: {len(orphans):,} product-stores ({prof['orphan_rows']:,} rows) are "
                                      f"not in {s}, e.g. {preview(shown)}"
                                      + (f" ({'; '.join(detail)})" if detail else "")))
    else:
        out.append(result(PASS, name, f"{f}: every priced product-store exists in {s}"))
    unpriced = prof["unpriced_pairs"]
    if unpriced:
        shown = [f"{st} {it}" for st, it in unpriced]
        out.append(result(INFO, name, f"{len(unpriced):,} of {prof['sales_pairs']:,} product-stores in {s} have "
                                      f"no price records, e.g. {preview(shown)} (sales impact: Group 6)"))
    else:
        out.append(result(INFO, name, f"all {prof['sales_pairs']:,} product-stores in {s} have price records"))
    if prof["last_sales_week"] is not None:
        with_sales, days = prof["boundary_week_days"]
        out.append(result(INFO, name, f"week {prof['last_sales_week']} contains the last sales day "
                                      f"({prof['last_sales_day']}); {with_sales} of its {days} calendar days "
                                      f"have sales"))
        after = prof["weeks_after_window"]
        out.append(result(INFO, name, f"{f}: {prof['rows_after_window']:,} price rows are for the "
                                      f"{len(after):,} calendar weeks after week {prof['last_sales_week']}"
                                      + (f" ({after[0]}–{after[-1]})" if after else "")
                                      + ", where there are no observed sales"))
    return out


# --- 5.4 Price history patterns (INFO only) --------------------------------
def check_price_history(prof):
    name = "price history"
    f, h = prof["file"], prof["history"]
    out = [result(INFO, name, f"{f}: {h['rows_used']:,} rows used ({h['rows_excluded']:,} excluded because a "
                              f"key, week or price is invalid or duplicated)")]
    if not h["rows_used"]:
        return out
    out.append(result(INFO, name, f"{f}: {h['pairs']:,} product-stores priced; {h['pairs_with_missing_weeks']:,} "
                                  f"have calendar weeks without a price between their first and last priced week "
                                  f"({h['missing_weeks_total']:,} weeks in total, up to {h['missing_weeks_max']:,} "
                                  f"for one product-store)"))
    out.append(result(INFO, name, f"{f}: price changes — {h['changes_consecutive']:,} between consecutive calendar "
                                  f"weeks, {h['changes_after_gap']:,} across gaps of unpriced weeks; "
                                  f"{h['pairs_never_changing']:,} product-stores never change price"))
    if len(h["gap_weeks_apart"]):
        g = h["gap_weeks_apart"]
        out.append(result(INFO, name, f"{f}: changes across gaps span {g['min']:.0f} to {g['max']:.0f} calendar "
                                      f"weeks (median {g['50%']:.0f})"))
    out.append(result(INFO, name, f"{f}: screening rule — new price ≥ {PRICE_JUMP_UP}× or ≤ "
                                  f"{PRICE_JUMP_DOWN}× the previous observed price: {h['jumps']:,} changes flagged "
                                  f"({h['jumps_consecutive']:,} between consecutive weeks, "
                                  f"{h['jumps_after_gap']:,} across gaps)"))
    out.append(result(INFO, name, f"{f}: same item in the same calendar week — {h['item_weeks_multi_store']:,} of "
                                  f"{h['item_weeks']:,} item-weeks are priced in more than one store; prices differ "
                                  f"between stores in {h['item_weeks_price_differs']:,} of them"))
    return out


PRICE_CHECKS = [check_price_keys, check_price_values, check_price_links, check_price_history]


# --- Small summary tables for interactive use ------------------------------------
def price_percentile_table(prof):
    """Price distribution of valid prices: exact observed values (no rounding)."""
    p = prof["price_percentiles"]
    labels = ["minimum", "10th percentile", "25th percentile", "median", "75th percentile",
              "90th percentile", "maximum"]
    return pd.DataFrame({"price": [] if p is None else [str(x) for x in p]},
                        index=pd.Index([] if p is None else labels, name="statistic"))


def price_jumps_table(prof):
    """Top flagged price changes (largest factor first; ties by file line)."""
    return prof["history"].get("top_jumps", pd.DataFrame())


def price_spread_table(prof):
    """Item-weeks with the largest highest-to-lowest price across stores (same week only)."""
    return prof["history"].get("top_spreads", pd.DataFrame())


def run_price_group():
    """Command-line runner: print Group 5 results."""
    print("\nGroup 5 — sell prices")
    calendar = load_calendar()
    try:
        prof = profile_prices(calendar)
    except ValueError as exc:
        record(FAIL, PRICE_FILE, f"price profile: {exc}")
        return
    for check in PRICE_CHECKS:
        for r in check(prof):
            record(r["level"], PRICE_FILE, f"{r['check']}: {r['message']}")


# ---------------------------------------------------------------------------
# Group 6 — sales–calendar–price join
# Daily sales are never expanded into a long table. Instead:
#   - a price grid (one row per sales product-store, one column per calendar
#     week) holds a price id or -1, built from sell_prices.csv read in chunks;
#     a second price for the same cell is detected while building it;
#   - sales are read in blocks of CHUNK_ROWS rows; each daily record looks up
#     exactly one grid cell (its row, the week of its day), so the join cannot
#     multiply rows.
# Money is exact: every weekly listed price becomes an integer number of
# 10**-scale dollars (scale = most decimal places used, at most 6; cents for
# the real data). Value = units x that integer, summed as Python integers.
# Totals are "estimated product sales value" — never revenue.
# ---------------------------------------------------------------------------

JOIN_PRICE_CHUNK_ROWS = 500_000
MAX_PRICE_SCALE = 6                         # up to 6 decimal places reconcile exactly
# Project-defined screening threshold (not an industry standard): if units without
# a price are at least 1% of all units, coverage is flagged with a WARNING (INFO).
MATERIAL_UNMATCHED_SHARE = Decimal("0.01")
LOW_PRICE_BANDS = [                         # overlapping bands: $0.01 is also under $0.10
    ("exactly $0.01", lambda d: d == Decimal("0.01")),
    ("under $0.10", lambda d: d < Decimal("0.10")),
]
UNMATCHED_REASONS = ["before first priced week", "after last priced week", "internal price gap",
                     "no price history"]
JOIN_SEGMENTS = ["cat_id", "dept_id", "state_id", "store_id"]


def _pct(part, whole):
    """Exact percentage text with 2 decimals (no float conversion)."""
    if not whole:
        return "n/a"
    value = RATIO_CONTEXT.divide(Decimal(part) * 100, Decimal(whole))
    return f"{value.quantize(Decimal('0.01'), context=RATIO_CONTEXT)}%"


def _money(amount, scale):
    """Dollar text from an exact integer number of 10**-scale dollars."""
    value = Decimal(amount).scaleb(-scale, context=EXACT_CONTEXT)
    return f"${value:,.{scale}f}"


def _int_sum(array, axis=None):
    """Exact sums of a non-negative int64/object array as Python ints (no overflow)."""
    if array.dtype != object and array.size:
        biggest = int(array.max())
        cells = array.size if axis is None else array.shape[axis]
        if biggest * cells <= INT64_MAX:
            total = array.sum(axis=axis)
            return int(total) if axis is None else total.astype(object)
    total = array.astype(object).sum(axis=axis)
    return int(total) if axis is None else total


def _product(units, prices):
    """units * prices elementwise, in int64 when it cannot overflow, else Python ints."""
    if units.size and prices.dtype != object:
        if int(units.max()) * int(prices.max()) <= INT64_MAX:
            return units * prices
    return units.astype(object) * prices.astype(object)


def _week_sums(qty, week_starts):
    """Exact per-week sums of daily quantities (columns grouped at `week_starts`).

    Fast int64 path when the largest possible weekly total fits in int64;
    otherwise the same sums in unbounded Python integers.
    """
    if not qty.size:
        return np.zeros((qty.shape[0], len(week_starts)), dtype=np.int64)
    longest_week = int(np.diff(np.r_[week_starts, qty.shape[1]]).max())
    if qty.dtype != object and int(qty.max()) * longest_week <= INT64_MAX:
        return np.add.reduceat(qty, week_starts, axis=1)
    return np.add.reduceat(qty.astype(object), week_starts, axis=1)


def build_price_grid(calendar, sales_ids, raw_dir=RAW_DIR, filename=PRICE_FILE,
                     chunk_rows=JOIN_PRICE_CHUNK_ROWS):
    """Price grid for the join: (sales rows x calendar weeks) of price ids, -1 = no price.

    Reads the price file in chunks of text (values kept exactly as written) and
    parses each distinct week and price text once. Raises ValueError if any
    (store, item, week) has more than one price, because joining it would
    multiply sales rows.
    """
    header = read_header(filename, raw_dir)
    absent = [c for c in PRICE_COLUMNS if c not in header]
    if absent:
        raise ValueError(f"{filename}: required column(s) missing: {', '.join(absent)}")
    cal_weeks = pd.to_numeric(calendar["wm_yr_wk"]).astype("int64").to_numpy()
    week_order = list(dict.fromkeys(cal_weeks.tolist()))
    week_pos = {w: i for i, w in enumerate(week_order)}
    n_weeks = len(week_order)
    row_of = {(s, i): r for r, (s, i) in enumerate(zip(sales_ids["store_id"], sales_ids["item_id"]))}

    grid = np.full(len(sales_ids) * n_weeks, -1, dtype=np.int32)
    week_cache, price_cache, value_ids, values = {}, {}, {}, []
    max_places = [0]   # most decimal places across ALL valid price texts ("1.00" and "1.0000000" both count)
    unusable = dict.fromkeys(["blank store or item", "invalid week", "week not in calendar",
                              "invalid price", "product-store not in sales file"], 0)
    duplicates = rows_read = chunks = 0

    def week_code(text):
        if text not in week_cache:
            status, value = _parse_week_key(text)
            week_cache[text] = (-2 if status != "ok" else week_pos.get(value, -1))
        return week_cache[text]

    def price_code(text):
        if text not in price_cache:
            status, d, places = _parse_price(text)
            if status != "ok":
                price_cache[text] = -1
            else:
                # Equal values share one id, but every distinct text's precision is
                # recorded, so the scale does not depend on which text appears first.
                max_places[0] = max(max_places[0], places)
                if d not in value_ids:
                    value_ids[d] = len(values)
                    values.append(d)
                price_cache[text] = value_ids[d]
        return price_cache[text]

    for chunk in pd.read_csv(raw_dir / filename, usecols=PRICE_COLUMNS, dtype=str, keep_default_na=False,
                             na_values=[""], chunksize=chunk_rows):
        chunks += 1
        rows_read += len(chunk)
        blank = (chunk["store_id"].isna() | chunk["item_id"].isna()).to_numpy()
        pair = pd.Series(list(zip(chunk["store_id"], chunk["item_id"]))).map(row_of)
        row = pair.fillna(-1).astype(np.int64).to_numpy()
        pos = chunk["wm_yr_wk"].map(lambda t: -2 if pd.isna(t) else week_code(t)).astype(np.int64).to_numpy()
        pid = chunk["sell_price"].map(lambda t: -1 if pd.isna(t) else price_code(t)).astype(np.int64).to_numpy()
        unusable["blank store or item"] += int(blank.sum())
        unusable["invalid week"] += int((~blank & (pos == -2)).sum())
        unusable["week not in calendar"] += int((~blank & (pos == -1)).sum())
        unusable["invalid price"] += int((~blank & (pos >= 0) & (pid < 0)).sum())
        unusable["product-store not in sales file"] += int((~blank & (pos >= 0) & (pid >= 0) & (row < 0)).sum())
        ok = ~blank & (pos >= 0) & (pid >= 0) & (row >= 0)
        flat = row[ok] * n_weeks + pos[ok]
        _, counts = np.unique(flat, return_counts=True)
        duplicates += int((counts - 1).sum()) + int((grid[flat] >= 0).sum())
        grid[flat] = pid[ok]

    if duplicates:
        raise ValueError(f"not joined: {duplicates:,} price rows repeat a (store, item, week) that already has "
                         f"a price; joining them would multiply sales rows")
    scale = max_places[0]
    return {
        "grid": grid.reshape(len(sales_ids), n_weeks),
        "week_order": week_order,
        "values": values,
        "scale": scale,
        "exact_value": scale <= MAX_PRICE_SCALE,
        "rows_read": rows_read,
        "chunks": chunks,
        "unusable": unusable,
    }


def join_sales_prices(calendar=None, raw_dir=RAW_DIR, sales_file=PRIMARY_SALES_FILE, price_file=PRICE_FILE,
                      chunk_rows=CHUNK_ROWS, price_chunk_rows=JOIN_PRICE_CHUNK_ROWS):
    """Join every daily sales record to its weekly listed price and measure coverage.

    Gates (raise ValueError): calendar week keys must pass Group 2; the sales
    file must pass Group 2's coverage check; sales product-store keys must be
    unique; no (store, item, week) may have two prices. Raw values are only
    read, never changed. Returns a small summary dict.
    """
    if calendar is None:
        calendar = load_calendar()
    week_fails = [r["message"] for r in check_week_keys(calendar) if r["level"] == FAIL]
    if week_fails:
        raise ValueError(f"not joined until calendar week keys pass: {'; '.join(week_fails)}")
    coverage = check_sales_day_coverage(calendar, raw_dir=raw_dir, files=[sales_file])
    fails = [r["message"] for r in coverage if r["level"] == FAIL]
    if fails:
        raise ValueError(f"not joined until sales-day coverage passes: {'; '.join(fails)}")

    sales_ids = pd.read_csv(raw_dir / sales_file, usecols=SALES_ID_COLUMNS, dtype=str,
                            keep_default_na=False, na_values=[""])[SALES_ID_COLUMNS]
    keys = sales_ids["store_id"] + "\x1f" + sales_ids["item_id"]
    if sales_ids[["store_id", "item_id"]].isna().any().any() or keys.duplicated().any():
        raise ValueError(f"not joined: {sales_file} has blank or duplicated product-store keys")

    prices = build_price_grid(calendar, sales_ids, raw_dir, price_file, price_chunk_rows)
    grid, values, scale = prices["grid"], prices["values"], prices["scale"]
    n_weeks = len(prices["week_order"])

    # Day -> calendar week position and calendar year (from the mapped date).
    day_cols = [c for c in read_header(sales_file, raw_dir) if DAY_COLUMN.match(c)]
    cal_weeks = pd.to_numeric(calendar["wm_yr_wk"]).astype("int64").to_numpy()
    week_pos = {w: i for i, w in enumerate(prices["week_order"])}
    day_week = dict(zip(calendar["d"], cal_weeks))
    day_date = dict(zip(calendar["d"], parsed_dates(calendar)))
    day_pos = np.array([week_pos[day_week[d]] for d in day_cols], dtype=np.int64)
    day_year = np.array([day_date[d].year for d in day_cols], dtype=np.int64)
    week_starts = np.flatnonzero(np.r_[True, day_pos[1:] != day_pos[:-1]])   # days are in calendar order
    window_weeks = day_pos[week_starts]

    # Exact integer prices (10**-scale dollars) and low-price flags, per price id.
    if prices["exact_value"]:
        scaled = [d.scaleb(scale, context=EXACT_CONTEXT) for d in values]
        # Guard: every scaled price must be a whole number (true when no text has more
        # than `scale` decimal places); otherwise value is not calculated.
        if any(s != s.to_integral_value(context=EXACT_CONTEXT) for s in scaled):
            prices["exact_value"] = False
            price_int = np.zeros(len(values), dtype=np.int64)
        else:
            ints = [int(s) for s in scaled]
            price_int = np.array(ints, dtype=np.int64 if max(ints, default=0) <= INT64_MAX else object)
    else:
        price_int = np.zeros(len(values), dtype=np.int64)
    band_flags = [np.array([test(d) for d in values], dtype=bool) for _, test in LOW_PRICE_BANDS]

    # First / last priced week per sales row (positions in calendar order).
    priced = grid >= 0
    has_price = priced.any(axis=1)
    first_pos = np.where(has_price, priced.argmax(axis=1), -1)
    last_pos = np.where(has_price, n_weeks - 1 - priced[:, ::-1].argmax(axis=1), -1)

    n_rows, n_days = len(sales_ids), len(day_cols)
    # Every daily record is counted exactly once: matched or unmatched, and within
    # that as zero-unit, positive-unit or invalid-quantity.
    zero = {"matched": [0, 0, 0], "unmatched": [0, 0, 0]}   # [zero-unit, positive-unit, invalid-quantity]
    units = {"matched": 0, "unmatched": 0}                  # valid quantities only
    invalid_records = too_large_records = 0
    reasons = {r: {"zero": 0, "positive": 0, "invalid": 0, "units": 0} for r in UNMATCHED_REASONS}
    bands = {label: {"records": 0, "positive": 0, "units": 0, "value": 0} for label, _ in LOW_PRICE_BANDS}
    row_units_matched = np.zeros(n_rows, dtype=object)
    row_units_unmatched = np.zeros(n_rows, dtype=object)
    row_units_before = np.zeros(n_rows, dtype=object)
    row_value = np.zeros(n_rows, dtype=object)
    day_units_matched = np.zeros(n_days, dtype=object)
    day_units_unmatched = np.zeros(n_days, dtype=object)
    day_value = np.zeros(n_days, dtype=object)
    weekly_value = weekly_units_matched = 0
    one_cent_weeks, one_cent_zero_weeks = [], 0
    rows_seen = blocks = 0

    for chunk in pd.read_csv(raw_dir / sales_file, usecols=day_cols, chunksize=chunk_rows):
        start, n = rows_seen, len(chunk)
        rows_seen += n
        blocks += 1
        if rows_seen > n_rows:
            raise ValueError("ID columns and day columns were read with different row counts")
        raw, status, _ = _encode_block(chunk, day_cols)
        # Explicit bounds before any integer conversion: a quantity is valid only if it
        # is a finite, non-negative whole number no larger than MAX_EXACT_UNITS (2**53),
        # so it is held exactly as float64 and as int64. Larger magnitudes are flagged
        # by _encode_block as "too large" and counted as invalid — never converted.
        valid = ((status == STATUS_NUMERIC) & np.isfinite(raw) & (raw >= 0)
                 & (raw <= MAX_EXACT_UNITS) & (raw == np.floor(raw)))
        qty = np.where(valid, raw, 0).astype(np.int64)        # safe: every value is in [0, 2**53]
        invalid = ~valid
        invalid_records += int(invalid.sum())
        too_large_records += int((status == STATUS_TOO_LARGE).sum())

        pid = grid[start:start + n][:, day_pos]                # exactly one cell per daily record
        matched = pid >= 0
        positive, is_zero = valid & (qty > 0), valid & (qty == 0)
        for key, mask in (("matched", matched), ("unmatched", ~matched)):
            zero[key][0] += int((is_zero & mask).sum())
            zero[key][1] += int((positive & mask).sum())
            zero[key][2] += int((invalid & mask).sum())
            units[key] += _int_sum(np.where(mask, qty, 0))

        # Mutually exclusive reasons for unmatched records.
        f, l, h = first_pos[start:start + n, None], last_pos[start:start + n, None], has_price[start:start + n, None]
        reason_masks = [~matched & h & (day_pos < f), ~matched & h & (day_pos > l),
                        ~matched & h & (day_pos >= f) & (day_pos <= l), ~matched & ~h]
        for name, mask in zip(UNMATCHED_REASONS, reason_masks):
            reasons[name]["zero"] += int((is_zero & mask).sum())
            reasons[name]["positive"] += int((positive & mask).sum())
            reasons[name]["invalid"] += int((invalid & mask).sum())
            reasons[name]["units"] += _int_sum(np.where(mask, qty, 0))

        # Daily value path: units x exact integer price, matched records only.
        safe_pid = np.where(matched, pid, 0)
        cell_price = np.where(matched, price_int[safe_pid], 0) if len(values) else np.zeros_like(qty)
        cell_value = _product(qty, cell_price)
        row_value[start:start + n] += _int_sum(cell_value, axis=1)
        day_value += _int_sum(cell_value, axis=0)
        row_units_matched[start:start + n] += _int_sum(np.where(matched, qty, 0), axis=1)
        row_units_unmatched[start:start + n] += _int_sum(np.where(~matched, qty, 0), axis=1)
        row_units_before[start:start + n] += _int_sum(np.where(reason_masks[0], qty, 0), axis=1)
        day_units_matched += _int_sum(np.where(matched, qty, 0), axis=0)
        day_units_unmatched += _int_sum(np.where(~matched, qty, 0), axis=0)

        for (label, _), flags in zip(LOW_PRICE_BANDS, band_flags):
            in_band = matched & (flags[safe_pid] if len(values) else False)
            bands[label]["records"] += int(in_band.sum())
            bands[label]["positive"] += int((in_band & positive).sum())
            bands[label]["units"] += _int_sum(np.where(in_band, qty, 0))
            bands[label]["value"] += _int_sum(np.where(in_band, cell_value, 0))

        # Independent weekly path: units summed per product-store-week, then x price.
        week_qty = _week_sums(qty, week_starts)                # exact even if a week exceeds int64
        wpid = grid[start:start + n][:, window_weeks]
        wmatched = wpid >= 0
        wsafe = np.where(wmatched, wpid, 0)
        wprice = np.where(wmatched, price_int[wsafe], 0) if len(values) else np.zeros_like(week_qty)
        weekly_value += _int_sum(_product(week_qty, wprice))
        weekly_units_matched += _int_sum(np.where(wmatched, week_qty, 0))
        if len(values):
            cent_week = wmatched & band_flags[0][wsafe]
            one_cent_zero_weeks += int((cent_week & (week_qty == 0)).sum())
            for r, w in zip(*np.nonzero(cent_week & (week_qty > 0))):
                one_cent_weeks.append((int(week_qty[r, w]), start + int(r), int(window_weeks[w])))

    if rows_seen != n_rows:
        raise ValueError("ID columns and day columns were read with different row counts")

    rows = sales_ids.assign(units_matched=row_units_matched, units_unmatched=row_units_unmatched,
                            units_before_first_price=row_units_before, value=row_value,
                            first_priced_week=pd.array([prices["week_order"][p] if p >= 0 else None
                                                        for p in first_pos], dtype="Int64"))   # whole-number week ids
    days = pd.DataFrame({"d": day_cols, "year": day_year, "units_matched": day_units_matched,
                         "units_unmatched": day_units_unmatched, "value": day_value})
    one_cent_weeks.sort(key=lambda e: (-e[0], e[1], e[2]))
    return {
        "sales_file": sales_file, "price_file": price_file,
        "rows": n_rows, "days": n_days, "records": rows_seen * n_days, "blocks": blocks,
        "price_rows": prices["rows_read"], "price_chunks": prices["chunks"], "unusable_prices": prices["unusable"],
        "weeks_spanned": len(window_weeks),
        "first_week": prices["week_order"][window_weeks[0]] if len(window_weeks) else None,
        "last_week": prices["week_order"][window_weeks[-1]] if len(window_weeks) else None,
        "last_week_days": int(n_days - week_starts[-1]) if len(week_starts) else 0,
        "zero_positive": zero, "units": units, "invalid_records": invalid_records,
        "too_large_records": too_large_records,
        "quantities_valid": invalid_records == 0,
        "reasons": reasons,
        "rows_without_price_history": int((~has_price).sum()),
        "rows_with_positive_before_first": int(sum(u > 0 for u in row_units_before)),
        "bands": bands, "one_cent_weeks": one_cent_weeks[:TOP_N], "one_cent_weeks_with_units": len(one_cent_weeks),
        "one_cent_weeks_zero_units": one_cent_zero_weeks,
        "scale": scale, "exact_value": prices["exact_value"],
        "value_daily": _int_sum(row_value), "value_weekly": weekly_value,
        "value_by_day_total": _int_sum(day_value),
        "weekly_units_matched": weekly_units_matched,
        "row_stats": rows, "day_stats": days, "week_order": prices["week_order"],
    }


# --- 6.1 Sales day -> calendar -> week ---------------------------------------
def check_join_calendar(j):
    name = "join calendar"
    out = [result(PASS, name, f"{j['sales_file']}: all {j['days']:,} sales days map to one calendar date and week")]
    out.append(result(INFO, name, f"sales days span {j['weeks_spanned']:,} calendar weeks ({j['first_week']} to "
                                  f"{j['last_week']}); the last week has {j['last_week_days']} of its days in the "
                                  f"sales window"))
    return out


# --- 6.2 Join integrity --------------------------------------------------------
def check_join_integrity(j):
    name = "join integrity"
    out = []
    expected = j["rows"] * j["days"]
    zp, u = j["zero_positive"], j["units"]
    counted = sum(zp["matched"]) + sum(zp["unmatched"])          # zero + positive + invalid, each counted once
    out.append(result(PASS if j["records"] == expected == counted else FAIL, name,
                      f"{j['records']:,} daily records joined = {j['rows']:,} product-stores × {j['days']:,} days "
                      f"(expected {expected:,}; matched + unmatched = {counted:,}, including "
                      f"{j['invalid_records']:,} invalid-quantity records)"))
    out.append(result(PASS, name, "each daily record looked up exactly one (product-store, week) price cell; "
                                  "no (store, item, week) has more than one price"))
    unmatched_records = sum(zp["unmatched"])
    reason_records = sum(r["zero"] + r["positive"] + r["invalid"] for r in j["reasons"].values())
    reason_units = sum(r["units"] for r in j["reasons"].values())
    ok = reason_records == unmatched_records and reason_units == u["unmatched"]
    out.append(result(PASS if ok else FAIL, name,
                      f"unmatched reasons reconcile: {reason_records:,} records / {fmt_units(reason_units)} units vs "
                      f"{unmatched_records:,} / {fmt_units(u['unmatched'])} unmatched"))
    bad = {k: v for k, v in j["unusable_prices"].items() if v}
    if bad:
        out.append(result(FAIL, name, f"{j['price_file']}: {sum(bad.values()):,} price rows could not be used "
                                      f"({'; '.join(f'{k}: {v:,}' for k, v in bad.items())}); see Group 5"))
    else:
        out.append(result(PASS, name, f"all {j['price_rows']:,} price rows were usable for the join "
                                      f"(read in {j['price_chunks']:,} chunks)"))
    return out


# --- 6.3 Record coverage ---------------------------------------------------------
def check_record_coverage(j):
    name = "record coverage"
    zp, total = j["zero_positive"], j["records"]
    out = []
    for key in ("matched", "unmatched"):
        z, p, bad = zp[key]
        out.append(result(INFO, name, f"{key} records: {z + p + bad:,} ({_pct(z + p + bad, total)}) — zero-unit {z:,} "
                                      f"({_pct(z, total)}), positive-unit {p:,} ({_pct(p, total)}), "
                                      f"invalid-quantity {bad:,}"))
    if j["invalid_records"]:
        out.append(result(INFO, name, f"{j['invalid_records']:,} records have invalid quantities "
                                      f"({j['too_large_records']:,} above {MAX_EXACT_UNITS:,}); they are counted in "
                                      f"coverage but excluded from units and value ({PROVISIONAL})"))
    return out


# --- 6.4 Unit coverage -------------------------------------------------------------
def check_unit_coverage(j):
    name = "unit coverage"
    u = j["units"]
    total = u["matched"] + u["unmatched"]
    label = "validated" if j["quantities_valid"] else PROVISIONAL
    out = [result(INFO, name, f"units ({label}): {fmt_units(total)} — with a price {fmt_units(u['matched'])} "
                              f"({_pct(u['matched'], total)}), without a price {fmt_units(u['unmatched'])} "
                              f"({_pct(u['unmatched'], total)})")]
    num, den = MATERIAL_UNMATCHED_SHARE.as_integer_ratio()      # exact: 1/100
    if total and u["unmatched"] * den >= num * total:
        out.append(result(INFO, name, f"WARNING: units without a price are at least "
                                      f"{MATERIAL_UNMATCHED_SHARE:.0%} of all units; estimated sales value "
                                      f"covers only {_pct(u['matched'], total)} of units sold"))
    return out


# --- 6.5 Unmatched reasons -----------------------------------------------------------
def check_unmatched_reasons(j):
    name = "unmatched reasons"
    out = []
    for reason, r in j["reasons"].items():
        out.append(result(INFO, name, f"{reason}: {r['zero'] + r['positive'] + r['invalid']:,} records "
                                      f"(zero-unit {r['zero']:,}, positive-unit {r['positive']:,}, "
                                      f"invalid-quantity {r['invalid']:,}), {fmt_units(r['units'])} units"))
    out.append(result(INFO, name, f"{j['rows_with_positive_before_first']:,} of {j['rows']:,} product-stores sold "
                                  f"units before their first priced week; {j['rows_without_price_history']:,} have "
                                  f"no price history"))
    return out


# --- 6.6 Low listed prices (INFO only) ------------------------------------------------
def check_low_prices(j):
    name = "low prices"
    out = []
    for label, b in j["bands"].items():
        value = _money(b["value"], j["scale"]) if j["exact_value"] else "not calculated"
        out.append(result(INFO, name, f"listed price {label}: {b['records']:,} records ({b['positive']:,} with units "
                                      f"sold), {fmt_units(b['units'])} units, estimated sales value {value}"))
    out.append(result(INFO, name, "bands overlap: every $0.01 record is also counted under $0.10"))
    out.append(result(INFO, name, f"$0.01 product-store-weeks in the sales window: "
                                  f"{j['one_cent_weeks_with_units']:,} with units sold, "
                                  f"{j['one_cent_weeks_zero_units']:,} with none"))
    return out


# --- 6.7 Estimated sales value and reconciliation ---------------------------------------
def check_sales_value(j):
    name = "sales value"
    if not j["exact_value"]:
        return [result(FAIL, name, f"prices use {j['scale']} decimal places (more than {MAX_PRICE_SCALE}); "
                                   f"estimated sales value is not calculated rather than rounded")]
    out = []
    daily, weekly, by_day = j["value_daily"], j["value_weekly"], j["value_by_day_total"]
    ok = daily == weekly == by_day
    out.append(result(PASS if ok else FAIL, name,
                      f"daily path {_money(daily, j['scale'])} vs product-store-week path {_money(weekly, j['scale'])}"
                      f" vs day totals {_money(by_day, j['scale'])} (exact integer arithmetic, "
                      f"10^-{j['scale']} dollar units)"))
    out.append(result(PASS if j["weekly_units_matched"] == j["units"]["matched"] else FAIL, name,
                      f"matched units: daily {fmt_units(j['units']['matched'])} vs weekly "
                      f"{fmt_units(j['weekly_units_matched'])}"))
    label = "validated" if j["quantities_valid"] else PROVISIONAL
    out.append(result(INFO, name, f"estimated product sales value ({label}; units × weekly listed price — "
                                  f"not revenue): {_money(daily, j['scale'])}, covering "
                                  f"{_pct(j['units']['matched'], j['units']['matched'] + j['units']['unmatched'])} "
                                  f"of units sold"))
    return out


JOIN_CHECKS = [check_join_calendar, check_join_integrity, check_record_coverage, check_unit_coverage,
               check_unmatched_reasons, check_low_prices, check_sales_value]


# --- Small summary tables for interactive use -------------------------------------------------
def join_coverage_table(j):
    """2 x 2 table: matched / unmatched x zero-unit / positive-unit records."""
    zp, total = j["zero_positive"], j["records"]
    rows = []
    for key in ("matched", "unmatched"):
        z, p, bad = zp[key]
        rows.append({"price": "with a price" if key == "matched" else "without a price",
                     "zero-unit records": f"{z:,}", "positive-unit records": f"{p:,}",
                     "invalid-quantity records": f"{bad:,}",
                     "all records": f"{z + p + bad:,}", "share of records": _pct(z + p + bad, total)})
    return pd.DataFrame(rows).set_index("price")


def unmatched_reason_table(j):
    """Unmatched records and units by mutually exclusive reason (rows reconcile to the unmatched totals)."""
    rows = [{"reason": k, "zero-unit records": f"{r['zero']:,}", "positive-unit records": f"{r['positive']:,}",
             "invalid-quantity records": f"{r['invalid']:,}", "units": fmt_units(r["units"])}
            for k, r in j["reasons"].items()]
    return pd.DataFrame(rows).set_index("reason")


def unit_coverage_breakdown(j, by):
    """Units with / without a price and estimated value by a sales segment, or by calendar year ('year')."""
    data = j["day_stats"] if by == "year" else j["row_stats"]
    grouped = data.groupby(by, sort=True)[["units_matched", "units_unmatched", "value"]].sum()
    out = pd.DataFrame(index=grouped.index)
    total = grouped["units_matched"] + grouped["units_unmatched"]
    out["units"] = [fmt_units(x) for x in total]
    out["units without a price"] = [fmt_units(x) for x in grouped["units_unmatched"]]
    out["share without a price"] = [_pct(u, t) for u, t in zip(grouped["units_unmatched"], total)]
    out["estimated sales value"] = [_money(v, j["scale"]) if j["exact_value"] else "not calculated"
                                    for v in grouped["value"]]
    return out


def before_first_price_top(j):
    """Product-stores with the most units sold before their first priced week (ties by file row)."""
    rs = j["row_stats"].reset_index(drop=True)
    rs = rs[rs["units_before_first_price"] > 0]
    order = sorted(rs.index, key=lambda i: (-rs.at[i, "units_before_first_price"], i))[:TOP_N]
    table = rs.loc[order, ["store_id", "item_id", "first_priced_week", "units_before_first_price"]]
    table["units_before_first_price"] = table["units_before_first_price"].map(fmt_units)
    return table.reset_index(drop=True)


def low_price_table(j):
    """Records, units and estimated value per (overlapping) low-price band."""
    rows = [{"listed price band (overlapping)": label, "records": f"{b['records']:,}",
             "records with units sold": f"{b['positive']:,}", "units": fmt_units(b["units"]),
             "estimated sales value": _money(b["value"], j["scale"]) if j["exact_value"] else "not calculated"}
            for label, b in j["bands"].items()]
    return pd.DataFrame(rows).set_index("listed price band (overlapping)")


def one_cent_top_weeks(j):
    """Product-store-weeks with the most units sold at a listed price of exactly $0.01."""
    ids = j["row_stats"]
    rows = [{"store_id": ids.at[r, "store_id"], "item_id": ids.at[r, "item_id"],
             "wm_yr_wk": j["week_order"][w], "units": fmt_units(u)} for u, r, w in j["one_cent_weeks"]]
    return pd.DataFrame(rows, columns=["store_id", "item_id", "wm_yr_wk", "units"])


def value_reconciliation_table(j):
    """The two independent value paths and the matched-unit check."""
    if not j["exact_value"]:
        return pd.DataFrame({"result": ["not calculated (prices too precise for exact arithmetic)"]})
    return pd.DataFrame({"result": [
        _money(j["value_daily"], j["scale"]), _money(j["value_weekly"], j["scale"]),
        _money(j["value_by_day_total"], j["scale"]),
        "yes" if j["value_daily"] == j["value_weekly"] == j["value_by_day_total"] else "NO",
    ]}, index=pd.Index(["daily records (units × price)", "product-store-weeks (weekly units × price)",
                        "sum of daily totals", "all three equal"], name="estimated sales value path"))


def run_join_group():
    """Command-line runner: print Group 6 results."""
    print("\nGroup 6 — sales–calendar–price join")
    label = "join"
    try:
        j = join_sales_prices(load_calendar())
    except ValueError as exc:
        record(FAIL, label, f"join: {exc}")
        return
    for check in JOIN_CHECKS:
        for r in check(j):
            record(r["level"], label, f"{r['check']}: {r['message']}")


def print_summary():
    counts = Counter(level for level, _, _ in results)
    print("\n" + "=" * 60)
    print(f"SUMMARY: {counts[PASS]} passed, {counts[FAIL]} failed, {counts[INFO]} informational")
    failures = [(f, m) for level, f, m in results if level == FAIL]
    for filename, message in failures:
        print(f"  FAIL  {filename}: {message}")
    return len(failures)


def main():
    print("Group 1 — file shapes")
    print(f"Reading from: {RAW_DIR}")
    for filename in EXPECTED_FILES:
        check_shape(filename)
    run_calendar_group()
    run_sales_group(verify_totals="--verify-totals" in sys.argv[1:])
    run_consistency_group()
    run_price_group()
    run_join_group()
    failures = print_summary()
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
