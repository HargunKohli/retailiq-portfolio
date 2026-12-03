"""Reconciliation and integrity checks for the RetailIQ SQLite database.

Every check returns PASS / INFO / FAIL results (the format of src/validate_data.py).
The database is opened READ-ONLY. src/build_database.py runs these checks on its
temporary file and publishes the database only if none FAIL.

Three kinds of check:
  * integrity     SQLite integrity, foreign keys, schema version, STRICT tables, no
                  duplicate fact rows, both fact grains as documented
  * internal      weekly and daily facts agree with each other and with the totals
                  measured while the raw files were streamed (build_metadata)
  * controls      the database reproduces fixed expected totals: VALIDATED_CONTROLS
                  (measured on the official raw files) for the real M5 files, or a test's own

All amounts are compared as exact integers (units, cents). SQLite's SUM raises an
error on integer overflow instead of wrapping, and that error is reported as FAIL.

Usage (from the project root):
    .venv/bin/python src/check_database.py
    .venv/bin/python src/check_database.py --db data/processed/retailiq.db
"""

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import validate_data as vd  # noqa: E402

PASS, INFO, FAIL = vd.PASS, vd.INFO, vd.FAIL
DEFAULT_DB = ROOT / "data" / "processed" / "retailiq.db"
SCHEMA_VERSION = 2
TABLES = ["dim_week", "dim_date", "dim_store", "dim_department", "dim_product", "dim_product_store",
          "fact_weekly_product_store", "fact_daily_store_dept", "summary_weekly_dept_prices",
          "summary_weekly_dept_price_changes", "build_metadata"]
# Names that would wrongly suggest actual revenue or confirmed stock/availability.
FORBIDDEN_NAME_PARTS = ["revenue", "inventory", "stock", "availab", "in_stock"]
SEGMENTS = ["category", "department", "state", "store"]

# Control totals measured on the official raw files by src/validate_data.py (Group 6).
# Pairs are (units, estimated value in cents).
VALIDATED_CONTROLS = {
    "sha256": {
        "calendar.csv": "d12b5914ef03e66649adf5dd9e996e6602251c22b7a6af8f1f7e3aa12f8860f5",
        "sales_train_evaluation.csv": "4b4a47c44c38380d2a9168216fea8c9ff2f31b1ddb772f8a0995952a038b8aa0",
        "sell_prices.csv": "9da3ad1f8b8ccacdbdc70612191dd375ec24a4ac6625c24b75b3bc60b0bed2ef",
    },
    "counts": {
        "product_stores": 30_490, "items": 3_049, "stores": 10, "states": 3, "departments": 7,
        "categories": 3, "calendar_days": 1_969, "sales_window_days": 1_941,
    },
    "sales_window": ("2011-01-29", "2016-05-22"),
    "units": 66_927_173,
    "value_cents": 19_157_754_604,
    "by_category": {
        "FOODS": (45_922_427, 11_114_002_526),
        "HOBBIES": (6_240_656, 2_332_164_431),
        "HOUSEHOLD": (14_764_090, 5_711_587_647),
    },
    "by_department": {
        "FOODS_1": (5_190_400, 1_320_179_607),
        "FOODS_2": (7_795_025, 2_559_236_562),
        "FOODS_3": (32_937_002, 7_234_586_357),
        "HOBBIES_1": (5_699_014, 2_212_024_460),
        "HOBBIES_2": (541_642, 120_139_971),
        "HOUSEHOLD_1": (11_722_853, 4_213_277_857),
        "HOUSEHOLD_2": (3_041_237, 1_498_309_790),
    },
    "by_state": {
        "CA": (29_196_717, 8_596_735_903),
        "TX": (19_228_405, 5_512_064_203),
        "WI": (18_502_051, 5_048_954_498),
    },
    "by_store": {
        "CA_1": (7_832_248, 2_295_428_377),
        "CA_2": (5_818_395, 1_784_820_940),
        "CA_3": (11_363_540, 3_269_913_767),
        "CA_4": (4_182_534, 1_246_572_819),
        "TX_1": (5_692_823, 1_603_734_114),
        "TX_2": (7_329_642, 2_089_300_219),
        "TX_3": (6_205_940, 1_819_029_870),
        "WI_1": (5_261_506, 1_510_743_380),
        "WI_2": (6_697_988, 1_813_198_502),
        "WI_3": (6_542_557, 1_725_012_616),
    },
    "by_year": {    # calendar year of each day; 2011 and 2016 are partial years
        "2011": (8_856_585, 2_389_133_608),
        "2012": (12_061_837, 3_264_920_084),
        "2013": (13_135_753, 3_592_337_331),
        "2014": (13_089_776, 3_786_191_319),
        "2015": (13_800_811, 4_241_645_661),
        "2016": (5_982_411, 1_883_526_601),
    },
    "low_prices": {    # (daily records, units, estimated value in cents); bands overlap
        "one_cent": (84, 19, 19),
        "under_10_cents": (1_617, 14_770, 91_476),
    },
    "metadata": {
        "daily_records_read": 59_181_090,
        "daily_records_priced": 46_881_677,
        "unpriced_before_first_priced_week": 12_299_413,
        "unpriced_no_price_history": 0,
        "unpriced_other": 0,
        "price_rows_read": 6_841_121,
        "price_rows_outside_sales_window": 121_960,
    },
}


def missing_controls(expected):
    """Control names absent from `expected`, compared with the structure of VALIDATED_CONTROLS.

    A build must supply every control: the checks skip any control that is absent, so a
    partial set would let a database be published without that reconciliation.
    """
    missing = [k for k in VALIDATED_CONTROLS if k not in expected]
    for section in ("sha256", "counts", "low_prices", "metadata"):
        if section in expected:
            missing += [f"{section}.{k}" for k in VALIDATED_CONTROLS[section] if k not in expected[section]]
    missing += [k for k in VALIDATED_CONTROLS if k.startswith("by_") and k in expected and not expected[k]]
    return missing


def _r(level, check, message):
    return vd.result(level, check, message)


def _scalar(con, sql, *args):
    return con.execute(sql, args).fetchone()[0]


def _equal(check, label, actual, expected):
    if actual == expected:
        return _r(PASS, check, f"{label}: {_fmt(actual)}")
    return _r(FAIL, check, f"{label}: database {_fmt(actual)} but expected {_fmt(expected)}")


def _fmt(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, tuple):
        return "(" + ", ".join(_fmt(v) for v in value) + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_fmt(v)}" for k, v in sorted(value.items())) + "}"
    return str(value)


def _metadata(con):
    return {k: v for k, v in con.execute("SELECT key, value FROM build_metadata")}


def _meta_int(meta, key):
    if key not in meta:
        raise KeyError(f"build_metadata has no '{key}'")
    return int(meta[key])


# --- integrity --------------------------------------------------------------------
def check_integrity(con, meta, expected):
    name = "integrity"
    out = []
    ic = [row[0] for row in con.execute("PRAGMA integrity_check")]
    out.append(_r(PASS, name, "PRAGMA integrity_check = ok") if ic == ["ok"]
               else _r(FAIL, name, f"PRAGMA integrity_check: {vd.preview(ic)}"))
    fk = con.execute("PRAGMA foreign_key_check").fetchall()
    out.append(_r(PASS, name, "PRAGMA foreign_key_check: no violations") if not fk
               else _r(FAIL, name, f"PRAGMA foreign_key_check: {len(fk):,} violations, e.g. {vd.preview(fk)}"))
    return out


def check_schema(con, meta, expected):
    name = "schema"
    out = [_equal(name, "schema version (PRAGMA user_version)", _scalar(con, "PRAGMA user_version"), SCHEMA_VERSION)]
    found = {row[0]: row[1] for row in con.execute(
        "SELECT name, strict FROM pragma_table_list WHERE schema = 'main' AND type = 'table' "
        "AND name NOT LIKE 'sqlite_%'")}
    out.append(_equal(name, "tables", sorted(found), sorted(TABLES)))
    not_strict = sorted(t for t, strict in found.items() if not strict)
    out.append(_r(PASS, name, "every table is STRICT") if not not_strict
               else _r(FAIL, name, f"tables not STRICT: {', '.join(not_strict)}"))
    names = list(found) + [f"{t}.{c[1]}" for t in found for c in con.execute(f"PRAGMA table_info({t})")]
    names += [row[0] for row in con.execute("SELECT name FROM sqlite_schema WHERE type IN ('view', 'index')")]
    views = [row[0] for row in con.execute("SELECT name FROM sqlite_schema WHERE type = 'view'")]
    names += [f"{v}.{c[1]}" for v in views for c in con.execute(f"PRAGMA table_info({v})")]   # view columns
    bad = [n for n in names if any(p in n.lower() for p in FORBIDDEN_NAME_PARTS)]
    out.append(_r(PASS, name, "no table, column, view or index name suggests revenue or stock/availability")
               if not bad else _r(FAIL, name, f"misleading names: {', '.join(bad)}"))
    return out


def check_metadata(con, meta, expected):
    name = "build metadata"
    out = [_equal(name, "sales source file", meta.get("sales_source_file"), "sales_train_evaluation.csv")]
    definition = meta.get("value_definition", "")
    out.append(_r(PASS, name, "value is defined as estimated product sales value, not revenue")
               if "ESTIMATED PRODUCT SALES VALUE" in definition and "NOT revenue" in definition
               else _r(FAIL, name, "value_definition must say estimated product sales value, NOT revenue"))
    note = meta.get("listed_price_note", "")
    out.append(_r(PASS, name, "listed-price note says a price does not show stock or availability")
               if "does not show" in note else _r(FAIL, name, "listed_price_note is missing or incomplete"))
    for file, digest in expected.get("sha256", {}).items():
        out.append(_equal(name, f"SHA-256 of {file}", meta.get(f"sha256:{file}"), digest))
    for key, value in expected.get("metadata", {}).items():
        out.append(_equal(name, key, _meta_int(meta, key), value))
    read, stored, outside = (_meta_int(meta, k) for k in
                             ("price_rows_read", "price_rows_stored", "price_rows_outside_sales_window"))
    out.append(_equal(name, "price rows read = stored + outside the sales window", read, stored + outside))
    records = _meta_int(meta, "daily_records_read")
    accounted = sum(_meta_int(meta, k) for k in ("daily_records_priced", "unpriced_before_first_priced_week",
                                                 "unpriced_no_price_history", "unpriced_other"))
    out.append(_equal(name, "daily records read = priced + each unpriced reason", records, accounted))
    return out


def check_dimensions(con, meta, expected):
    name = "dimensions"
    counts = {
        "product_stores": _scalar(con, "SELECT COUNT(*) FROM dim_product_store"),
        "items": _scalar(con, "SELECT COUNT(*) FROM dim_product"),
        "stores": _scalar(con, "SELECT COUNT(*) FROM dim_store"),
        "states": _scalar(con, "SELECT COUNT(DISTINCT state_id) FROM dim_store"),
        "departments": _scalar(con, "SELECT COUNT(*) FROM dim_department"),
        "categories": _scalar(con, "SELECT COUNT(DISTINCT cat_id) FROM dim_department"),
        "calendar_days": _scalar(con, "SELECT COUNT(*) FROM dim_date"),
        "sales_window_days": _scalar(con, "SELECT COUNT(*) FROM dim_date WHERE in_sales_window = 1"),
    }
    out = []
    for key, value in counts.items():
        if key in expected.get("counts", {}):
            out.append(_equal(name, key, value, expected["counts"][key]))
        else:
            out.append(_r(INFO, name, f"{key}: {value:,}"))
    out.append(_equal(name, "product-stores = items x stores (every item in every store)",
                      counts["product_stores"], counts["items"] * counts["stores"]))
    window = con.execute("SELECT MIN(date), MAX(date), COUNT(*), "
                         "julianday(MAX(date)) - julianday(MIN(date)) + 1 FROM dim_date "
                         "WHERE in_sales_window = 1").fetchone()
    out.append(_equal(name, "sales-window days are consecutive", int(window[3]), window[2]))
    if "sales_window" in expected:
        out.append(_equal(name, "sales window", (window[0], window[1]), tuple(expected["sales_window"])))
    before_window = _scalar(con, "SELECT COUNT(*) FROM dim_date WHERE in_sales_window = 0 AND date < ?", window[0])
    out.append(_equal(name, "calendar days before the sales window (all outside days come after it)",
                      before_window, 0))
    mismatched = _scalar(con, """
        SELECT COUNT(*) FROM dim_week w JOIN (
            SELECT wm_yr_wk, COUNT(*) AS days, SUM(in_sales_window) AS window_days,
                   MIN(date) AS first_date, MAX(date) AS last_date
            FROM dim_date GROUP BY wm_yr_wk) d USING (wm_yr_wk)
        WHERE w.days_in_calendar != d.days OR w.days_in_sales_window != d.window_days
           OR w.week_start_date != d.first_date OR w.week_end_date != d.last_date""")
    out.append(_equal(name, "weeks whose day counts or dates disagree with dim_date", mismatched, 0))
    unused = _scalar(con, "SELECT COUNT(*) FROM dim_week WHERE wm_yr_wk NOT IN (SELECT wm_yr_wk FROM dim_date)")
    out.append(_equal(name, "weeks without calendar days", unused, 0))
    partial = con.execute("SELECT wm_yr_wk, days_in_sales_window FROM dim_week "
                          "WHERE days_in_sales_window BETWEEN 1 AND 6 ORDER BY wm_yr_wk").fetchall()
    out.append(_r(INFO, name, "partial weeks in the sales window (week: days): "
                              + (", ".join(f"{w}: {d}" for w, d in partial) or "none")))
    return out


def check_fact_keys(con, meta, expected):
    name = "fact keys"
    out = []
    for table, key in (("fact_weekly_product_store", "product_store_id, wm_yr_wk"),
                       ("fact_daily_store_dept", "date, store_id, dept_id")):
        dupes = _scalar(con, f"SELECT COUNT(*) FROM (SELECT 1 FROM {table} GROUP BY {key} HAVING COUNT(*) > 1)")
        out.append(_equal(name, f"{table}: duplicate ({key}) keys", dupes, 0))
    return out


def check_weekly_grain(con, meta, expected):
    name = "weekly grain"
    rows = _scalar(con, "SELECT COUNT(*) FROM fact_weekly_product_store")
    out = [_equal(name, "weekly rows = price rows in sales-window weeks", rows, _meta_int(meta, "price_rows_stored"))]
    outside = _scalar(con, """SELECT COUNT(*) FROM fact_weekly_product_store f JOIN dim_week w USING (wm_yr_wk)
                              WHERE w.days_in_sales_window = 0""")
    out.append(_equal(name, "weekly rows in weeks with no sales-window day", outside, 0))
    bounds = _scalar(con, """
        SELECT COUNT(*) FROM dim_product_store ps LEFT JOIN (
            SELECT product_store_id, MIN(wm_yr_wk) AS first_week, MAX(wm_yr_wk) AS last_week
            FROM fact_weekly_product_store GROUP BY product_store_id) f USING (product_store_id)
        WHERE ps.first_priced_week IS NOT f.first_week OR ps.last_priced_week IS NOT f.last_week""")
    out.append(_equal(name, "product-stores whose first/last priced week disagrees with weekly rows", bounds, 0))
    sale_flag = _scalar(con, """
        SELECT COUNT(*) FROM dim_product_store ps LEFT JOIN (
            SELECT product_store_id, SUM(units) AS units FROM fact_weekly_product_store
            GROUP BY product_store_id) f USING (product_store_id)
        WHERE (ps.first_sale_date IS NULL) != (COALESCE(f.units, 0) = 0)""")
    out.append(_equal(name, "product-stores whose first sale date disagrees with their units", sale_flag, 0))
    early = _scalar(con, """
        SELECT COUNT(*) FROM fact_weekly_product_store f
        JOIN dim_product_store ps USING (product_store_id) JOIN dim_date d ON d.date = ps.first_sale_date
        WHERE (f.wm_yr_wk < d.wm_yr_wk AND f.units > 0) OR (f.wm_yr_wk = d.wm_yr_wk AND f.units = 0)""")
    out.append(_equal(name, "weekly rows inconsistent with the first sale date", early, 0))
    zero = _scalar(con, "SELECT COUNT(*) FROM fact_weekly_product_store WHERE units = 0")
    out.append(_r(INFO, name, f"{rows:,} product-store-weeks with a listed price; {zero:,} of them recorded zero "
                              f"units (a listed price does not show the item was stocked or available)"))
    return out


def check_daily_grain(con, meta, expected):
    name = "daily grain"
    rows = _scalar(con, "SELECT COUNT(*) FROM fact_daily_store_dept")
    dense = _scalar(con, """SELECT (SELECT COUNT(*) FROM dim_store) * (SELECT COUNT(*) FROM dim_department)
                                 * (SELECT COUNT(*) FROM dim_date WHERE in_sales_window = 1)""")
    out = [_equal(name, "daily rows = stores x departments x sales-window days", rows, dense),
           _equal(name, "daily rows recorded in build metadata", rows, _meta_int(meta, "daily_fact_rows"))]
    outside = _scalar(con, """SELECT COUNT(*) FROM fact_daily_store_dept f JOIN dim_date d USING (date)
                              WHERE d.in_sales_window = 0""")
    out.append(_equal(name, "daily rows outside the sales window", outside, 0))
    items = _scalar(con, """
        SELECT COUNT(*) FROM fact_daily_store_dept f JOIN (
            SELECT ps.store_id, p.dept_id, COUNT(*) AS n FROM dim_product_store ps
            JOIN dim_product p USING (item_id) GROUP BY ps.store_id, p.dept_id) c
          ON c.store_id = f.store_id AND c.dept_id = f.dept_id
        WHERE f.items_with_sales > c.n""")
    out.append(_equal(name, "daily rows with more selling items than the store-department has", items, 0))
    return out


# --- internal reconciliation -----------------------------------------------------------
def _segment_totals(con):
    """{segment: {key: (units, cents)}} for both fact tables, from one pass over each."""
    dims = {row[0]: row[1:] for row in con.execute(
        "SELECT d.dept_id, d.cat_id FROM dim_department d")}
    states = {s: st for s, st in con.execute("SELECT store_id, state_id FROM dim_store")}
    weekly = con.execute("""
        SELECT p.dept_id, ps.store_id, SUM(f.units), SUM(f.est_value_cents)
        FROM fact_weekly_product_store f JOIN dim_product_store ps USING (product_store_id)
        JOIN dim_product p USING (item_id) GROUP BY p.dept_id, ps.store_id""").fetchall()
    daily = con.execute("""SELECT dept_id, store_id, SUM(units), SUM(est_value_cents)
                           FROM fact_daily_store_dept GROUP BY dept_id, store_id""").fetchall()
    result = {}
    for table, rows in (("weekly", weekly), ("daily", daily)):
        seg = {s: {} for s in SEGMENTS}
        for dept, store, units, cents in rows:
            for s, key in (("category", dims[dept][0]), ("department", dept), ("state", states[store]),
                           ("store", store)):
                u, v = seg[s].get(key, (0, 0))
                seg[s][key] = (u + units, v + cents)
        result[table] = seg
    return result


def check_totals(con, meta, expected):
    name = "totals"
    w_units, w_value = con.execute("SELECT COALESCE(SUM(units), 0), COALESCE(SUM(est_value_cents), 0) "
                                   "FROM fact_weekly_product_store").fetchone()
    d_units, d_value = con.execute("SELECT COALESCE(SUM(units), 0), COALESCE(SUM(est_value_cents), 0) "
                                   "FROM fact_daily_store_dept").fetchone()
    out = [_equal(name, "units: weekly table = daily table", w_units, d_units),
           _equal(name, "estimated value (cents): weekly table = daily table", w_value, d_value),
           _equal(name, "units: database = streamed from raw records", w_units, _meta_int(meta, "stream_units")),
           _equal(name, "estimated value (cents): weekly table = streamed weekly path", w_value,
                  _meta_int(meta, "stream_value_cents_weekly_path")),
           _equal(name, "estimated value (cents): daily table = streamed daily path", d_value,
                  _meta_int(meta, "stream_value_cents_daily_path"))]
    if "units" in expected:
        out.append(_equal(name, "units sold vs control", w_units, expected["units"]))
    if "value_cents" in expected:
        out.append(_equal(name, "estimated product sales value (cents) vs control", w_value, expected["value_cents"]))
    return out


def check_segments(con, meta, expected):
    name = "segments"
    totals = _segment_totals(con)
    out = []
    for s in SEGMENTS:
        out.append(_equal(name, f"by {s}: weekly table = daily table", totals["weekly"][s], totals["daily"][s]))
        if f"by_{s}" in expected:
            want = {k: tuple(v) for k, v in expected[f"by_{s}"].items()}
            out.append(_equal(name, f"by {s} (units, cents) vs control", totals["weekly"][s], want))
    return out


def check_years(con, meta, expected):
    name = "calendar years"
    years = {str(y): (u, v) for y, u, v in con.execute("""
        SELECT d.year, SUM(f.units), SUM(f.est_value_cents) FROM fact_daily_store_dept f
        JOIN dim_date d USING (date) GROUP BY d.year ORDER BY d.year""")}
    out = [_r(INFO, name, "years come from each day's date in the daily table (weekly rows can span two years)")]
    if "by_year" in expected:
        want = {k: tuple(v) for k, v in expected["by_year"].items()}
        out.append(_equal(name, "by calendar year (units, cents) vs control", years, want))
    else:
        out.append(_r(INFO, name, f"by calendar year (units, cents): {_fmt(years)}"))
    return out


def check_low_prices(con, meta, expected):
    name = "low listed prices"
    out = []
    for label, sql_filter in (("one_cent", "listed_price_cents = 1"), ("under_10_cents", "listed_price_cents < 10")):
        units, cents = con.execute(f"SELECT COALESCE(SUM(units), 0), COALESCE(SUM(est_value_cents), 0) "
                                   f"FROM fact_weekly_product_store WHERE {sql_filter}").fetchone()
        streamed = (_meta_int(meta, f"{label}_units"), _meta_int(meta, f"{label}_value_cents"))
        out.append(_equal(name, f"{label} (units, cents): weekly table = streamed daily records", (units, cents),
                          streamed))
        if label in expected.get("low_prices", {}):
            records, want_units, want_cents = expected["low_prices"][label]
            out.append(_equal(name, f"{label} (daily records, units, cents) vs control",
                              (_meta_int(meta, f"{label}_records"), units, cents), (records, want_units, want_cents)))
    return out


# Independent SQL derivations of the two price summaries (the build computes them in Python).
_SUMMARY_PRICES_SQL = """
    SELECT f.wm_yr_wk, ps.store_id, p.dept_id, COUNT(*), SUM(f.units > 0), SUM(f.units), SUM(f.est_value_cents),
           SUM(f.listed_price_cents)
    FROM fact_weekly_product_store f
    JOIN dim_product_store ps ON ps.product_store_id = f.product_store_id
    JOIN dim_product p ON p.item_id = ps.item_id
    GROUP BY f.wm_yr_wk, ps.store_id, p.dept_id"""

_SUMMARY_CHANGES_SQL = """
    WITH wk AS (
        SELECT wm_yr_wk, days_in_sales_window AS days, ROW_NUMBER() OVER (ORDER BY week_start_date) AS seq
        FROM dim_week),
    lagged AS (
        SELECT f.product_store_id, f.wm_yr_wk, wk.seq, wk.days, f.units, f.listed_price_cents AS price,
               f.est_value_cents AS value,
               LAG(f.wm_yr_wk) OVER w AS prev_wk, LAG(wk.seq) OVER w AS prev_seq, LAG(wk.days) OVER w AS prev_days,
               LAG(f.units) OVER w AS prev_units, LAG(f.listed_price_cents) OVER w AS prev_price,
               LAG(f.est_value_cents) OVER w AS prev_value
        FROM fact_weekly_product_store f JOIN wk ON wk.wm_yr_wk = f.wm_yr_wk
        WINDOW w AS (PARTITION BY f.product_store_id ORDER BY wk.seq)),
    c AS (
        SELECT l.*, ps.store_id, p.dept_id,
               CASE WHEN l.price > l.prev_price THEN 1 WHEN l.price < l.prev_price THEN -1 ELSE 0 END AS mv
        FROM lagged l
        JOIN dim_product_store ps ON ps.product_store_id = l.product_store_id
        JOIN dim_product p ON p.item_id = ps.item_id
        WHERE l.prev_seq = l.seq - 1 AND l.days = 7 AND l.prev_days = 7)
    SELECT wm_yr_wk, prev_wk, store_id, dept_id, COUNT(*), SUM(mv = 1), SUM(mv = -1), SUM(mv = 0),
           SUM(prev_units), SUM(units),
           SUM(CASE WHEN mv = 1 THEN prev_units ELSE 0 END), SUM(CASE WHEN mv = 1 THEN units ELSE 0 END),
           SUM(CASE WHEN mv = -1 THEN prev_units ELSE 0 END), SUM(CASE WHEN mv = -1 THEN units ELSE 0 END),
           SUM(CASE WHEN mv = 0 THEN prev_units ELSE 0 END), SUM(CASE WHEN mv = 0 THEN units ELSE 0 END),
           SUM(prev_value), SUM(value), SUM(prev_price), SUM(price)
    FROM c GROUP BY wm_yr_wk, prev_wk, store_id, dept_id"""


def _except_counts(con, reference_sql, table):
    """(rows only in the reference derivation, rows only in the table)."""
    return con.execute(f"""
        WITH ref AS ({reference_sql})
        SELECT (SELECT COUNT(*) FROM (SELECT * FROM ref EXCEPT SELECT * FROM {table})),
               (SELECT COUNT(*) FROM (SELECT * FROM {table} EXCEPT SELECT * FROM ref))""").fetchone()


def check_summaries(con, meta, expected):
    name = "price summaries"
    out = []
    for table, key in (("summary_weekly_dept_prices", "summary_weekly_dept_prices_rows"),
                       ("summary_weekly_dept_price_changes", "summary_weekly_dept_price_changes_rows")):
        out.append(_equal(name, f"{table}: rows = build metadata", _scalar(con, f"SELECT COUNT(*) FROM {table}"),
                          _meta_int(meta, key)))
    out.append(_equal(name, "summary_weekly_dept_prices = SQL re-derivation from weekly facts "
                            "(rows missing, rows extra)", _except_counts(con, _SUMMARY_PRICES_SQL,
                                                                         "summary_weekly_dept_prices"), (0, 0)))
    out.append(_equal(name, "summary_weekly_dept_prices totals (rows, units, cents) = weekly facts",
                      con.execute("SELECT SUM(priced_product_store_weeks), SUM(units), SUM(est_value_cents) "
                                  "FROM summary_weekly_dept_prices").fetchone(),
                      con.execute("SELECT COUNT(*), SUM(units), SUM(est_value_cents) "
                                  "FROM fact_weekly_product_store").fetchone()))
    out.append(_equal(name, "summary_weekly_dept_price_changes = SQL re-derivation with consecutive weeks in "
                            "dim_week date order (rows missing, rows extra)",
                      _except_counts(con, _SUMMARY_CHANGES_SQL, "summary_weekly_dept_price_changes"), (0, 0)))
    bad_pairs = _scalar(con, """
        WITH wk AS (SELECT wm_yr_wk, days_in_sales_window AS days,
                           LAG(wm_yr_wk) OVER (ORDER BY week_start_date) AS prev_wk,
                           LAG(days_in_sales_window) OVER (ORDER BY week_start_date) AS prev_days FROM dim_week)
        SELECT COUNT(*) FROM summary_weekly_dept_price_changes s LEFT JOIN wk ON wk.wm_yr_wk = s.wm_yr_wk
        WHERE wk.prev_wk IS NOT s.prev_wm_yr_wk OR wk.days IS NOT 7 OR wk.prev_days IS NOT 7""")
    out.append(_equal(name, "price-change rows whose weeks are not consecutive complete weeks", bad_pairs, 0))
    compared, up, down, same = con.execute(
        "SELECT COALESCE(SUM(product_stores_compared), 0), COALESCE(SUM(price_up_count), 0), "
        "COALESCE(SUM(price_down_count), 0), COALESCE(SUM(price_unchanged_count), 0) "
        "FROM summary_weekly_dept_price_changes").fetchone()
    out.append(_equal(name, "product-store week pairs compared = build metadata", compared,
                      _meta_int(meta, "price_change_pairs_compared")))
    out.append(_r(INFO, name, f"{compared:,} product-store week pairs compared: {up:,} price up, {down:,} down, "
                              f"{same:,} unchanged (descriptive; not evidence that price changes caused unit changes)"))
    return out


CHECKS = [check_integrity, check_schema, check_metadata, check_dimensions, check_fact_keys, check_weekly_grain,
          check_daily_grain, check_totals, check_segments, check_years, check_low_prices, check_summaries]


def run_checks(db_path, expected=None):
    """Run every check on a database file opened read-only. `expected` = control totals (or None)."""
    expected = expected or {}
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        try:
            meta = _metadata(con)
        except sqlite3.Error as exc:
            return [_r(FAIL, "build metadata", f"cannot read build_metadata: {exc}")]
        out = []
        for check in CHECKS:
            try:
                out += check(con, meta, expected)
            except (sqlite3.Error, KeyError, ValueError, TypeError) as exc:   # e.g. SUM integer overflow
                out.append(_r(FAIL, check.__name__.removeprefix("check_"), f"check could not run: {exc}"))
        return out
    finally:
        con.close()


def print_results(results):
    for r in results:
        print(f"  {r['level']:<4}  {r['check']:<18} {r['message']}")
    counts = {lvl: sum(r["level"] == lvl for r in results) for lvl in (PASS, INFO, FAIL)}
    print(f"\n{counts[PASS]} passed, {counts[FAIL]} failed, {counts[INFO]} informational")


def main():
    parser = argparse.ArgumentParser(description="Check the RetailIQ database against its control totals.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="database file to check")
    args = parser.parse_args()
    if not args.db.is_file():
        print(f"No database at {args.db}", file=sys.stderr)
        return 1
    results = run_checks(args.db, VALIDATED_CONTROLS)
    print_results(results)
    return 1 if any(r["level"] == FAIL for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
