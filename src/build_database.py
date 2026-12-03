"""Build the RetailIQ SQLite database from the validated raw M5 files.

Design (schema in src/db_schema.sql, reporting views in src/db_reporting.sql):
  fact_weekly_product_store  one item in one store in one week with a listed price,
                             inside the sales window (sparse)
  fact_daily_store_dept      one store x department x day inside the sales window (dense)
  summary_weekly_dept_prices         department x store x week with listed prices
  summary_weekly_dept_price_changes  department x store x pair of consecutive complete weeks
                                     (product-stores listed in both weeks only)

Rules this script keeps:
  * The only sales source is sales_train_evaluation.csv. The validation sales file
    is never opened, so sales history cannot be double-counted.
  * Raw files are only read. Nothing is corrected, imputed or rounded: any invalid
    quantity, price, key or hierarchy stops the build with an error.
  * No price is invented. Daily records without a listed price must have zero units
    (else the build stops); they are counted in build_metadata, not stored as facts.
  * Money is exact integer cents. Products and sums use int64 only when they provably
    fit, otherwise unbounded Python integers; anything that cannot be stored in
    SQLite's 64-bit INTEGER stops the build.
  * est_value_cents is ESTIMATED PRODUCT SALES VALUE (units x listed price), not revenue.
    A listed price does not show that an item was stocked or available.
  * Large CSVs are read in chunks; the 59 million daily records are never held in
    memory at once.
  * The database is written to a temporary file next to the output, checked with
    src/check_database.py, and only then renamed over the output. A failed build
    never replaces an existing database.
  * Deterministic: the same inputs give the same table contents, whatever the chunk
    sizes. Only provenance entries in build_metadata (time, versions, Git commit,
    chunk sizes) differ between builds.

Usage (from the project root):
    .venv/bin/python src/build_database.py
    .venv/bin/python src/build_database.py --out data/processed/retailiq.db
"""

import argparse
import hashlib
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import check_database  # noqa: E402
from src import validate_data as vd  # noqa: E402

SCHEMA_PATH = ROOT / "src" / "db_schema.sql"
REPORTING_PATH = ROOT / "src" / "db_reporting.sql"   # reporting views, created in the same build
DEFAULT_OUT = ROOT / "data" / "processed" / "retailiq.db"
CALENDAR_FILE = "calendar.csv"
SALES_FILE = "sales_train_evaluation.csv"     # the single primary sales source (Group 4)
PRICE_FILE = vd.PRICE_FILE
SOURCE_FILES = [CALENDAR_FILE, SALES_FILE, PRICE_FILE]
SCHEMA_VERSION = 2
INT64_MAX = int(vd.INT64_MAX)
CHUNK_ROWS = vd.CHUNK_ROWS                    # sales rows per block (memory only; not results)
PRICE_CHUNK_ROWS = vd.JOIN_PRICE_CHUNK_ROWS   # price rows per chunk (memory only; not results)

assert SALES_FILE == vd.PRIMARY_SALES_FILE, "the build must use the validated primary sales source"

VALUE_DEFINITION = ("est_value_cents = units sold x weekly listed price from sell_prices.csv, in exact "
                    "integer cents. This is ESTIMATED PRODUCT SALES VALUE, NOT revenue: it excludes "
                    "checkout discounts, returns, taxes and other adjustments.")
LISTED_PRICE_NOTE = ("A weekly fact row exists because a price was listed. A listed price does not show "
                     "that the item was stocked or available; zero units means no recorded sales only.")


class BuildError(Exception):
    """The build stopped: inputs failed a rule, or the database failed reconciliation."""


# --- small helpers -------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _int_column(frame, column, filename):
    """A column as Python ints, refusing blanks and non-integers (nothing is converted silently)."""
    series = frame[column]
    if not pd.api.types.is_integer_dtype(series):
        raise BuildError(f"{filename}: column {column} must contain only whole numbers")
    return [int(v) for v in series]


def _text_or_none(value):
    return None if pd.isna(value) else str(value)


def _fits_int64(array):
    """True if every value of a non-negative int64/object array fits SQLite's INTEGER."""
    return not array.size or int(array.max()) <= INT64_MAX


def _git_commit():
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True,
                               text=True, check=True, timeout=10).stdout.strip()
        return commit + (" (uncommitted changes present)" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# --- 1. inputs -------------------------------------------------------------------
def load_calendar(raw_dir):
    """calendar.csv read as Group 2 reads it, gated on every Group 2 calendar check."""
    calendar = pd.read_csv(raw_dir / CALENDAR_FILE)
    required = ["date", "d", "wm_yr_wk", "weekday", "wday", "month", "year",
                *(c for pair in vd.EVENT_PAIRS for c in pair), *vd.SNAP_COLUMNS]
    absent = [c for c in required if c not in calendar.columns]
    if absent:
        raise BuildError(f"{CALENDAR_FILE}: required column(s) missing: {', '.join(absent)}")
    if "date" in calendar.columns:
        calendar["date"] = vd.parsed_dates(calendar)
    fails = []
    for check in vd.CALENDAR_CHECKS:
        if check is vd.check_sales_day_coverage:
            results = check(calendar, raw_dir=raw_dir, files=[SALES_FILE])
        else:
            results = check(calendar)
        fails += [f"{r['check']}: {r['message']}" for r in results if r["level"] == vd.FAIL]
    if fails:
        raise BuildError("calendar checks failed: " + "; ".join(fails))
    return calendar


def load_sales_ids(raw_dir):
    """Sales ID columns as text, with unique product-store keys and a consistent hierarchy."""
    ids = pd.read_csv(raw_dir / SALES_FILE, usecols=vd.SALES_ID_COLUMNS, dtype=str,
                      keep_default_na=False, na_values=[""])[vd.SALES_ID_COLUMNS]
    if ids.empty:
        raise BuildError(f"{SALES_FILE}: no product-store rows")
    blank = ids.isna().any(axis=1)
    if blank.any():
        raise BuildError(f"{SALES_FILE}: {int(blank.sum()):,} rows have a blank ID field "
                         f"(file lines {vd.file_lines(blank)})")
    for cols in (["id"], ["item_id", "store_id"]):
        dupes = ids.duplicated(cols)
        if dupes.any():
            raise BuildError(f"{SALES_FILE}: duplicated {' + '.join(cols)} (file lines {vd.file_lines(dupes)})")
    for child, parent in [("item_id", "dept_id"), ("item_id", "cat_id"), ("dept_id", "cat_id"),
                          ("store_id", "state_id")]:
        split = ids.groupby(child)[parent].nunique()
        if (split > 1).any():
            raise BuildError(f"{SALES_FILE}: {child} maps to more than one {parent}, "
                             f"e.g. {vd.preview(split.index[split > 1])}")
    return ids


def load_prices(calendar, ids, raw_dir, price_chunk_rows):
    """Group 6's price grid, refusing unusable or duplicate rows; prices as exact integer cents."""
    try:
        prices = vd.build_price_grid(calendar, ids, raw_dir, PRICE_FILE, price_chunk_rows)
    except ValueError as exc:                                   # duplicate (store, item, week)
        raise BuildError(f"{PRICE_FILE}: {exc}") from exc
    unusable = {k: v for k, v in prices["unusable"].items() if v}
    if unusable:
        raise BuildError(f"{PRICE_FILE}: unusable price rows (nothing is dropped silently): "
                         + ", ".join(f"{k}: {v:,}" for k, v in unusable.items()))
    cents = []
    for d in prices["values"]:
        c = d.scaleb(2, context=vd.EXACT_CONTEXT)
        if c != c.to_integral_value(context=vd.EXACT_CONTEXT):
            raise BuildError(f"{PRICE_FILE}: price {d} is not a whole number of cents; not rounded")
        if int(c) > INT64_MAX:
            raise BuildError(f"{PRICE_FILE}: price {d} is too large to store as 64-bit integer cents")
        cents.append(int(c))
    prices["cents"] = np.array(cents, dtype=np.int64)
    return prices


# --- 2. build ----------------------------------------------------------------------
def _insert(con, sql, rows):
    try:
        con.executemany(sql, rows)
    except sqlite3.IntegrityError as exc:
        raise BuildError(f"database constraint rejected a row: {exc}") from exc


def _write_dimensions(con, calendar, ids, prices, day_cols, in_window):
    dates = [f"{d:%Y-%m-%d}" for d in calendar["date"]]
    weeks = _int_column(calendar, "wm_yr_wk", CALENDAR_FILE)
    week_rows = {}
    for date, week, inside in zip(dates, weeks, in_window):
        start, end, days, window = week_rows.get(week, (date, date, 0, 0))
        week_rows[week] = (min(start, date), max(end, date), days + 1, window + int(inside))
    _insert(con, "INSERT INTO dim_week VALUES (?,?,?,?,?)", [(w, *v) for w, v in week_rows.items()])

    ints = {c: _int_column(calendar, c, CALENDAR_FILE) for c in ["wday", "month", "year", *vd.SNAP_COLUMNS]}
    date_rows = []
    for i in range(len(calendar)):
        date_rows.append((dates[i], str(calendar["d"].iat[i]), weeks[i], _text_or_none(calendar["weekday"].iat[i]),
                          ints["wday"][i], ints["month"][i], ints["year"][i],
                          *(_text_or_none(calendar[c].iat[i]) for pair in vd.EVENT_PAIRS for c in pair),
                          *(ints[c][i] for c in vd.SNAP_COLUMNS), int(in_window[i])))
    _insert(con, "INSERT INTO dim_date VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", date_rows)

    stores = ids.drop_duplicates("store_id").sort_values("store_id")
    _insert(con, "INSERT INTO dim_store VALUES (?,?)", stores[["store_id", "state_id"]].itertuples(index=False))
    depts = ids.drop_duplicates("dept_id").sort_values("dept_id")
    _insert(con, "INSERT INTO dim_department VALUES (?,?)", depts[["dept_id", "cat_id"]].itertuples(index=False))
    items = ids.drop_duplicates("item_id").sort_values("item_id")
    _insert(con, "INSERT INTO dim_product VALUES (?,?,?)",
            items[["item_id", "dept_id", "cat_id"]].itertuples(index=False))

    # Priced-week bounds inside the sales window (calendar week order = week key order, Group 2).
    window_keys = prices["window_keys"]
    priced = prices["grid"][:, prices["window_pos"]] >= 0
    has = priced.any(axis=1)
    first = np.where(has, priced.argmax(axis=1), -1)
    last = np.where(has, priced.shape[1] - 1 - priced[:, ::-1].argmax(axis=1), -1)
    rows = [(r + 1, item, store, int(window_keys[f]) if f >= 0 else None, int(window_keys[l]) if l >= 0 else None,
             None)                                    # first_sale_date is filled after streaming
            for r, (item, store, f, l) in enumerate(zip(ids["item_id"], ids["store_id"], first, last))]
    _insert(con, "INSERT INTO dim_product_store VALUES (?,?,?,?,?,?)", rows)
    return {"stores": stores["store_id"].tolist(), "depts": depts["dept_id"].tolist()}


def _stream_facts(con, raw_dir, ids, prices, day_cols, week_starts, dims, chunk_rows, pairs):
    """One pass over the sales file: weekly facts inserted per block; daily rollups and both price
    summaries accumulated (exact integers). `pairs` = (earlier, later) window-week indices of
    consecutive complete weeks."""
    grid, cents = prices["grid"], prices["cents"]
    day_pos, window_pos, window_keys = prices["day_pos"], prices["window_pos"], prices["window_keys"]
    n_rows, n_days = len(ids), len(day_cols)
    stores, depts = dims["stores"], dims["depts"]
    store_idx = {s: i for i, s in enumerate(stores)}
    dept_idx = {d: i for i, d in enumerate(depts)}
    group = np.array([store_idx[s] * len(depts) + dept_idx[d] for s, d in zip(ids["store_id"], ids["dept_id"])])
    n_groups = len(stores) * len(depts)
    daily_units = np.zeros((n_groups, n_days), dtype=object)
    daily_value = np.zeros((n_groups, n_days), dtype=object)
    daily_items = np.zeros((n_groups, n_days), dtype=np.int64)
    first_sale = np.full(n_rows, -1, dtype=np.int64)
    n_weeks = len(window_keys)
    jp, jc = pairs
    price_sum = {k: np.zeros((n_groups, n_weeks), dtype=object)
                 for k in ("count", "with_sales", "units", "value", "sum_price")}
    change_sum = {k: np.zeros((n_groups, len(jp)), dtype=object)
                  for k in ("compared", "up", "down", "same", "units_prev", "units_cur", "units_prev_up",
                            "units_cur_up", "units_prev_down", "units_cur_down", "units_prev_same",
                            "units_cur_same", "value_prev", "value_cur", "price_prev", "price_cur")}
    # Unpriced-record reasons use the whole price history, exactly as Group 6 defined them.
    priced_any = grid >= 0
    has_price = priced_any.any(axis=1)
    first_pos = np.where(has_price, priced_any.argmax(axis=1), -1)     # calendar week position
    t = dict.fromkeys(["units", "value_daily_path", "value_weekly_path", "weekly_rows", "records",
                       "priced_records", "unpriced_before_first_priced_week", "unpriced_no_price_history",
                       "unpriced_other", "one_cent_records", "one_cent_units", "one_cent_value_cents",
                       "under_10_cents_records", "under_10_cents_units", "under_10_cents_value_cents"], 0)
    rows_seen = 0

    # The reader is closed even when a block stops the build (no open file handle is left).
    with pd.read_csv(raw_dir / SALES_FILE, usecols=day_cols, chunksize=chunk_rows) as reader:
        for chunk in reader:
            start, n = rows_seen, len(chunk)
            rows_seen += n
            if rows_seen > n_rows:
                raise BuildError("ID columns and day columns were read with different row counts")
            raw, status, _ = vd._encode_block(chunk, day_cols)
            # Same bounds as Group 6: finite, non-negative, whole and <= 2**53 (exact as float64 and int64).
            valid = ((status == vd.STATUS_NUMERIC) & np.isfinite(raw) & (raw >= 0)
                     & (raw <= vd.MAX_EXACT_UNITS) & (raw == np.floor(raw)))
            if not valid.all():
                r, c = np.argwhere(~valid)[0]
                raise BuildError(f"{SALES_FILE}: {int((~valid).sum()):,} daily quantities are missing, non-numeric, "
                                 f"negative, fractional or too large; first at file line {start + r + 2}, "
                                 f"column {day_cols[c]}. Nothing is corrected.")
            qty = raw.astype(np.int64)                         # safe: every value is a whole number in [0, 2**53]

            pid = grid[start:start + n][:, day_pos]
            matched = pid >= 0
            unpriced_sales = ~matched & (qty > 0)
            if unpriced_sales.any():
                r, c = np.argwhere(unpriced_sales)[0]
                raise BuildError(f"{SALES_FILE}: units sold on a day without a listed price "
                                 f"(file line {start + r + 2}, "
                                 f"column {day_cols[c]}); no price is invented, so the build stops")
            before = ~matched & has_price[start:start + n, None] & (day_pos[None, :] < first_pos[start:start + n, None])
            no_history = ~matched & ~has_price[start:start + n, None]
            t["records"] += qty.size
            t["priced_records"] += int(matched.sum())
            t["unpriced_before_first_priced_week"] += int(before.sum())
            t["unpriced_no_price_history"] += int(no_history.sum())
            t["unpriced_other"] += int((~matched & ~before & ~no_history).sum())

            day_cents = (np.where(matched, cents[np.where(matched, pid, 0)], 0) if cents.size
                         else np.zeros_like(qty))
            cell_value = vd._product(qty, day_cents)           # int64 only if it cannot overflow
            t["units"] += vd._int_sum(qty)
            t["value_daily_path"] += vd._int_sum(cell_value)
            for label, band in (("one_cent", matched & (day_cents == 1)),
                                ("under_10_cents", matched & (day_cents < 10))):
                t[f"{label}_records"] += int(band.sum())
                t[f"{label}_units"] += vd._int_sum(np.where(band, qty, 0))
                t[f"{label}_value_cents"] += vd._int_sum(np.where(band, cell_value, 0))

            sold = qty > 0
            any_sold = sold.any(axis=1)
            first_sale[start:start + n] = np.where(any_sold, sold.argmax(axis=1), -1)

            block_group = group[start:start + n]
            for g in np.unique(block_group):
                m = block_group == g
                daily_units[g] += vd._int_sum(qty[m], axis=0)
                daily_value[g] += vd._int_sum(cell_value[m], axis=0)
                daily_items[g] += sold[m].sum(axis=0)

            # Weekly facts: units summed per product-store-week, then x that week's listed price.
            week_qty = vd._week_sums(qty, week_starts)         # exact even if a week exceeds int64
            wpid = grid[start:start + n][:, window_pos]
            r, w = np.nonzero(wpid >= 0)                       # row-major: product-store, then week
            units = week_qty[r, w]
            price = cents[wpid[r, w]]
            value = vd._product(units, price)
            if not (_fits_int64(units) and _fits_int64(value)):
                raise BuildError("monetary overflow: a weekly units x listed price value exceeds the 64-bit "
                                 "INTEGER range; nothing is stored")
            t["value_weekly_path"] += vd._int_sum(value)
            t["weekly_rows"] += len(r)
            _insert(con, "INSERT INTO fact_weekly_product_store VALUES (?,?,?,?,?)",
                    zip((start + r + 1).tolist(), window_keys[w].tolist(), units.tolist(), price.tolist(),
                        value.tolist()))

            # Price summaries, from the same weekly units and listed prices (0 where no price is listed).
            priced = wpid >= 0
            pc = (np.where(priced, cents[np.where(priced, wpid, 0)], 0) if cents.size
                  else np.zeros(wpid.shape, dtype=np.int64))
            wval = vd._product(week_qty, pc)
            both = priced[:, jp] & priced[:, jc]           # same product-store listed in both weeks
            p_prev, p_cur = pc[:, jp], pc[:, jc]
            q_prev, q_cur, v_prev, v_cur = week_qty[:, jp], week_qty[:, jc], wval[:, jp], wval[:, jc]
            classes = {"": both, "_up": both & (p_cur > p_prev), "_down": both & (p_cur < p_prev),
                       "_same": both & (p_cur == p_prev)}
            for g in np.unique(block_group):
                m = block_group == g
                price_sum["count"][g] += priced[m].sum(axis=0)
                price_sum["with_sales"][g] += (priced[m] & (week_qty[m] > 0)).sum(axis=0)
                price_sum["units"][g] += vd._int_sum(week_qty[m], axis=0)
                price_sum["value"][g] += vd._int_sum(wval[m], axis=0)
                price_sum["sum_price"][g] += vd._int_sum(pc[m], axis=0)
                if not len(jp):
                    continue
                change_sum["compared"][g] += both[m].sum(axis=0)
                for label, mask in classes.items():
                    if label:
                        change_sum[label[1:]][g] += mask[m].sum(axis=0)
                    change_sum[f"units_prev{label}"][g] += vd._int_sum(np.where(mask[m], q_prev[m], 0), axis=0)
                    change_sum[f"units_cur{label}"][g] += vd._int_sum(np.where(mask[m], q_cur[m], 0), axis=0)
                change_sum["value_prev"][g] += vd._int_sum(np.where(both[m], v_prev[m], 0), axis=0)
                change_sum["value_cur"][g] += vd._int_sum(np.where(both[m], v_cur[m], 0), axis=0)
                change_sum["price_prev"][g] += vd._int_sum(np.where(both[m], p_prev[m], 0), axis=0)
                change_sum["price_cur"][g] += vd._int_sum(np.where(both[m], p_cur[m], 0), axis=0)

    if rows_seen != n_rows:
        raise BuildError("ID columns and day columns were read with different row counts")
    for name, array in (("daily units", daily_units), ("daily estimated value", daily_value),
                        *((f"price summary {k}", a) for k, a in price_sum.items()),
                        *((f"price-change summary {k}", a) for k, a in change_sum.items())):
        if not _fits_int64(array):
            raise BuildError(f"monetary overflow: a {name} total exceeds the 64-bit INTEGER range")
    return t, daily_units, daily_value, daily_items, first_sale, _summary_rows(dims, window_keys, pairs,
                                                                                price_sum, change_sum)


def _summary_rows(dims, window_keys, pairs, price_sum, change_sum):
    """Summary rows in primary-key order (week, store, department); only non-empty populations."""
    stores, depts = dims["stores"], dims["depts"]
    groups = [(s * len(depts) + d, store, dept) for s, store in enumerate(stores) for d, dept in enumerate(depts)]
    ps = price_sum
    prices = [(int(window_keys[w]), store, dept, *(int(ps[k][g, w]) for k in
                                                   ("count", "with_sales", "units", "value", "sum_price")))
              for w in range(len(window_keys)) for g, store, dept in groups if ps["count"][g, w] > 0]
    cs = change_sum
    order = ("compared", "up", "down", "same", "units_prev", "units_cur", "units_prev_up", "units_cur_up",
             "units_prev_down", "units_cur_down", "units_prev_same", "units_cur_same", "value_prev", "value_cur",
             "price_prev", "price_cur")
    jp, jc = pairs
    changes = [(int(window_keys[jc[k]]), int(window_keys[jp[k]]), store, dept, *(int(cs[c][g, k]) for c in order))
               for k in range(len(jp)) for g, store, dept in groups if cs["compared"][g, k] > 0]
    return {"prices": prices, "changes": changes}


def consecutive_complete_week_pairs(calendar, prices, week_starts, n_days):
    """(earlier, later) window-week indices of consecutive complete weeks.

    Consecutive = adjacent weeks in calendar date order (the order of dim_week by start date),
    never wm_yr_wk arithmetic. Complete = all 7 days inside the sales window.
    """
    dates = pd.Series(list(calendar["date"]))
    weeks = pd.Series(_int_column(calendar, "wm_yr_wk", CALENDAR_FILE))
    first_date = dates.groupby(weeks).min()
    order = [prices["week_order"][i] for i in range(len(prices["week_order"]))]
    starts = [first_date[w] for w in order]
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise BuildError(f"{CALENDAR_FILE}: weeks are not in date order; consecutive weeks cannot be determined")
    days = np.diff(np.r_[week_starts, n_days])
    pos = prices["window_pos"]
    keep = [j for j in range(1, len(pos)) if days[j - 1] == 7 and days[j] == 7 and pos[j] == pos[j - 1] + 1]
    return np.array([j - 1 for j in keep], dtype=np.int64), np.array(keep, dtype=np.int64)


def _write_daily(con, dates, dims, daily_units, daily_value, daily_items):
    stores, depts = dims["stores"], dims["depts"]
    rows = ((dates[day], store, dept, int(daily_units[s * len(depts) + d, day]),
             int(daily_value[s * len(depts) + d, day]), int(daily_items[s * len(depts) + d, day]))
            for day in range(len(dates)) for s, store in enumerate(stores) for d, dept in enumerate(depts))
    _insert(con, "INSERT INTO fact_daily_store_dept VALUES (?,?,?,?,?,?)", rows)


def _metadata(fingerprints, prices, totals, n_daily, summaries, chunk_rows, price_chunk_rows, started):
    t = totals
    entries = [
        ("schema_version", SCHEMA_VERSION, "PRAGMA user_version of src/db_schema.sql"),
        ("value_definition", VALUE_DEFINITION, "meaning of est_value_cents"),
        ("listed_price_note", LISTED_PRICE_NOTE, "what a weekly fact row does and does not show"),
        ("sales_source_file", SALES_FILE, "the only sales file read; the validation sales file is never loaded"),
        *((f"sha256:{name}", h, f"SHA-256 of data/raw/{name} at build time") for name, h in fingerprints.items()),
        ("stream_units", t["units"], "units sold, summed while reading daily records"),
        ("stream_value_cents_daily_path", t["value_daily_path"], "sum of daily units x listed price, cents"),
        ("stream_value_cents_weekly_path", t["value_weekly_path"], "sum of weekly units x listed price, cents"),
        ("daily_records_read", t["records"], "product-store x day records read"),
        ("daily_records_priced", t["priced_records"], "daily records whose week has a listed price"),
        ("unpriced_before_first_priced_week", t["unpriced_before_first_priced_week"],
         "zero-unit daily records before the product-store's first priced week; not stored as facts"),
        ("unpriced_no_price_history", t["unpriced_no_price_history"],
         "zero-unit daily records of product-stores with no row in sell_prices.csv; not stored as facts"),
        ("unpriced_other", t["unpriced_other"],
         "zero-unit daily records after the last priced week or in a price gap; not stored as facts"),
        ("one_cent_records", t["one_cent_records"], "daily records listed at exactly $0.01"),
        ("one_cent_units", t["one_cent_units"], "units sold at a listed price of exactly $0.01"),
        ("one_cent_value_cents", t["one_cent_value_cents"], "estimated value at exactly $0.01, cents"),
        ("under_10_cents_records", t["under_10_cents_records"], "daily records listed under $0.10 (includes $0.01)"),
        ("under_10_cents_units", t["under_10_cents_units"], "units sold at a listed price under $0.10"),
        ("under_10_cents_value_cents", t["under_10_cents_value_cents"], "estimated value under $0.10, cents"),
        ("price_rows_read", prices["rows_read"], f"rows read from {PRICE_FILE}"),
        ("price_rows_stored", t["weekly_rows"], "price rows in weeks with sales-window days = weekly fact rows"),
        ("price_rows_outside_sales_window", prices["outside_window"],
         "price rows in weeks with no sales-window day; excluded from facts"),
        ("daily_fact_rows", n_daily, "stores x departments x sales-window days"),
        ("summary_weekly_dept_prices_rows", len(summaries["prices"]),
         "department x store x week rows with at least one listed price"),
        ("summary_weekly_dept_price_changes_rows", len(summaries["changes"]),
         "department x store x consecutive complete week pairs with at least one product-store compared"),
        ("price_change_pairs_compared", sum(r[4] for r in summaries["changes"]),
         "product-store week pairs compared (listed in both consecutive complete weeks)"),
        ("build_started_utc", started, "provenance"),
        ("git_commit", _git_commit(), "provenance: code version used for the build"),
        ("python_version", platform.python_version(), "provenance"),
        ("pandas_version", pd.__version__, "provenance"),
        ("numpy_version", np.__version__, "provenance"),
        ("sqlite_version", sqlite3.sqlite_version, "provenance"),
        ("chunk_rows", chunk_rows, "provenance: sales rows per block (does not affect results)"),
        ("price_chunk_rows", price_chunk_rows, "provenance: price rows per chunk (does not affect results)"),
    ]
    return [(k, str(v), d) for k, v, d in entries]


def build_database(raw_dir=vd.RAW_DIR, out_path=DEFAULT_OUT, expected=None, chunk_rows=CHUNK_ROWS,
                   price_chunk_rows=PRICE_CHUNK_ROWS, schema_path=SCHEMA_PATH, reporting_path=None):
    """Build, check and publish the database. Returns the check results.

    `expected` holds control totals the database must reproduce (check_database.VALIDATED_CONTROLS
    for the real M5 files). Raises BuildError and leaves `out_path` untouched on any failure.
    """
    raw_dir, out_path = Path(raw_dir), Path(out_path)
    if expected is None:
        raise BuildError("expected control totals are required; the database is never published unchecked")
    incomplete = check_database.missing_controls(expected)
    if incomplete:
        raise BuildError("incomplete control totals (every control is required): " + ", ".join(incomplete))
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    missing = [f for f in SOURCE_FILES if not (raw_dir / f).is_file()]
    if missing:
        raise BuildError(f"missing source file(s) in {raw_dir}: {', '.join(missing)}")
    fingerprints = {f: sha256(raw_dir / f) for f in SOURCE_FILES}

    calendar = load_calendar(raw_dir)
    ids = load_sales_ids(raw_dir)
    prices = load_prices(calendar, ids, raw_dir, price_chunk_rows)

    # Day -> calendar week position; sales-window weeks and their first day.
    day_cols = [c for c in vd.read_header(SALES_FILE, raw_dir) if vd.DAY_COLUMN.match(c)]
    week_pos = {w: i for i, w in enumerate(prices["week_order"])}
    day_week = dict(zip(calendar["d"], _int_column(calendar, "wm_yr_wk", CALENDAR_FILE)))
    prices["day_pos"] = np.array([week_pos[day_week[d]] for d in day_cols], dtype=np.int64)
    week_starts = np.flatnonzero(np.r_[True, prices["day_pos"][1:] != prices["day_pos"][:-1]])
    prices["window_pos"] = prices["day_pos"][week_starts]
    prices["window_keys"] = np.array(prices["week_order"], dtype=np.int64)[prices["window_pos"]]
    outside = np.ones(len(prices["week_order"]), dtype=bool)
    outside[prices["window_pos"]] = False
    prices["outside_window"] = int((prices["grid"][:, outside] >= 0).sum())
    in_window = calendar["d"].isin(list(day_cols)).to_numpy()
    window_dates = [f"{d:%Y-%m-%d}" for d in calendar["date"][in_window]]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".retailiq-build-", suffix=".tmp.db", dir=out_path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    published = False
    try:
        con = sqlite3.connect(tmp, isolation_level=None)
        try:
            con.executescript(schema_path.read_text(encoding="utf-8"))   # also sets foreign_keys = ON
            if con.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
                raise BuildError("foreign key enforcement could not be enabled")
            con.execute("PRAGMA journal_mode = MEMORY")   # temporary file: discarded on any failure
            con.execute("PRAGMA synchronous = OFF")
            con.execute("BEGIN")
            dims = _write_dimensions(con, calendar, ids, prices, day_cols, in_window)
            pairs = consecutive_complete_week_pairs(calendar, prices, week_starts, len(day_cols))
            totals, d_units, d_value, d_items, first_sale, summaries = _stream_facts(
                con, raw_dir, ids, prices, day_cols, week_starts, dims, chunk_rows, pairs)
            _insert(con, "UPDATE dim_product_store SET first_sale_date = ? WHERE product_store_id = ?",
                    [(window_dates[f], r + 1) for r, f in enumerate(first_sale.tolist()) if f >= 0])
            _write_daily(con, window_dates, dims, d_units, d_value, d_items)
            _insert(con, "INSERT INTO summary_weekly_dept_prices VALUES (?,?,?,?,?,?,?,?)", summaries["prices"])
            _insert(con, f"INSERT INTO summary_weekly_dept_price_changes VALUES ({','.join('?' * 20)})",
                    summaries["changes"])
            n_daily = len(window_dates) * len(dims["stores"]) * len(dims["depts"])
            _insert(con, "INSERT INTO build_metadata VALUES (?,?,?)",
                    _metadata(fingerprints, prices, totals, n_daily, summaries, chunk_rows, price_chunk_rows,
                              started))
            con.execute("COMMIT")
            # Reporting views are part of the published database, so they exist before the checks run.
            try:
                con.executescript(Path(reporting_path or REPORTING_PATH).read_text(encoding="utf-8"))
                # SQLite accepts a view with an unknown column at CREATE VIEW; compiling each one catches it.
                for (view,) in con.execute("SELECT name FROM sqlite_schema WHERE type = 'view'").fetchall():
                    con.execute(f'SELECT * FROM "{view}" LIMIT 0').fetchall()
            except sqlite3.Error as exc:
                raise BuildError(f"reporting views could not be created: {exc}") from exc
        finally:
            con.close()

        results = check_database.run_checks(tmp, expected)
        fails = [r for r in results if r["level"] == vd.FAIL]
        if fails:
            raise BuildError(f"{len(fails)} reconciliation check(s) failed; database not published: "
                             + "; ".join(f"{r['check']}: {r['message']}" for r in fails))
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, out_path)                          # atomic on the same file system
        published = True
        return results
    finally:
        if not published:
            for leftover in (tmp, Path(f"{tmp}-journal"), Path(f"{tmp}-wal"), Path(f"{tmp}-shm")):
                leftover.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Build data/processed/retailiq.db from data/raw.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output database path")
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS, help="sales rows per block")
    parser.add_argument("--price-chunk-rows", type=int, default=PRICE_CHUNK_ROWS, help="price rows per chunk")
    args = parser.parse_args()
    t0 = time.perf_counter()
    try:
        results = build_database(vd.RAW_DIR, args.out, check_database.VALIDATED_CONTROLS,
                                 args.chunk_rows, args.price_chunk_rows)
    except BuildError as exc:
        print(f"BUILD FAILED — no database was published.\n{exc}", file=sys.stderr)
        return 1
    check_database.print_results(results)
    print(f"\nPublished {args.out} in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
