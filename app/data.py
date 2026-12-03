"""Read-only data layer for the RetailIQ Streamlit app.

Every query runs against the existing reporting views in data/processed/retailiq.db,
opened read-only (SQLite URI mode=ro plus PRAGMA query_only). Nothing here creates,
changes or deletes anything in the database.

Money is summed in integer cents in SQL and converted to dollars once, so totals stay exact.
"Estimated sales value" = units x weekly listed price. It is an estimate, NOT revenue.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "retailiq.db"
YEARS = (2011, 2012, 2013, 2014, 2015, 2016)
STATES = ("All", "CA", "TX", "WI")

# Optional state filter shared by the queries below (:state is 'All' or a state id).
STATE_FILTER = "(:state = 'All' OR state_id = :state)"


def connect(db_path=DB_PATH):
    """Open the database read-only. Writes raise sqlite3.OperationalError."""
    con = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    return con


def _query(sql, params=None, db_path=DB_PATH):
    with closing(connect(db_path)) as con:
        return pd.read_sql_query(sql, con, params=params or {})


def _check(year=None, state=None):
    if year is not None and year not in YEARS:
        raise ValueError(f"year must be one of {YEARS}, got {year!r}")
    if state is not None and state not in STATES:
        raise ValueError(f"state must be one of {STATES}, got {state!r}")


def year_coverage(db_path=DB_PATH):
    """Calendar-year coverage: days observed, days in year, complete flag (2011 and 2016 are partial)."""
    df = _query(
        "SELECT calendar_year, days_observed, days_in_year, is_complete_year "
        "FROM v_calendar_year_coverage WHERE days_observed > 0 ORDER BY calendar_year",
        db_path=db_path,
    )
    df["is_complete_year"] = df["is_complete_year"].astype(bool)
    return df


def _year_totals(state, db_path):
    """Units, value (cents) and days observed per calendar year for one state or all states."""
    return _query(
        f"SELECT calendar_year, SUM(units_sold) AS units, "
        f"SUM(est_sales_value_cents) AS value_cents, COUNT(DISTINCT sales_date) AS days "
        f"FROM v_daily_sales WHERE {STATE_FILTER} GROUP BY calendar_year",
        {"state": state},
        db_path,
    ).set_index("calendar_year")


def kpis(year, state="All", db_path=DB_PATH):
    """The four KPI values for a reporting year and state, with coverage and growth context.

    Growth vs the prior year is returned only when BOTH years are complete calendar years
    (2013-2015); otherwise it is None, so partial years are never compared with full ones.
    """
    _check(year, state)
    totals = _year_totals(state, db_path)
    cov = year_coverage(db_path).set_index("calendar_year")
    row = totals.loc[year]
    units, cents, days = int(row["units"]), int(row["value_cents"]), int(row["days"])
    complete = bool(cov.loc[year, "is_complete_year"])
    prior_complete = (year - 1) in cov.index and bool(cov.loc[year - 1, "is_complete_year"])
    yoy_value = yoy_units = None
    if complete and prior_complete:
        prior = totals.loc[year - 1]
        yoy_value = cents / int(prior["value_cents"]) - 1
        yoy_units = units / int(prior["units"]) - 1
    return {
        "year": year,
        "state": state,
        "est_sales_value": cents / 100,
        "est_sales_value_cents": cents,
        "units_sold": units,
        "avg_daily_units": units / days,
        "est_value_per_unit": cents / 100 / units if units else None,
        "days_observed": days,
        "days_in_year": int(cov.loc[year, "days_in_year"]),
        "is_complete_year": complete,
        "yoy_est_sales_value_pct": yoy_value,
        "yoy_units_pct": yoy_units,
    }


def weekly_trend(state="All", db_path=DB_PATH):
    """Weekly estimated sales value and units for complete weeks only (the final 2-day week is excluded).

    One row per Walmart week, ordered by week start date (277 rows), ready for a Plotly line chart.
    """
    _check(state=state)
    df = _query(
        f"SELECT w.week_start_date, w.walmart_week, "
        f"SUM(s.units_sold) AS units_sold, SUM(s.est_sales_value_cents) AS est_sales_value_cents "
        f"FROM v_daily_sales s JOIN v_weekly_totals w ON w.walmart_week = s.walmart_week "
        f"WHERE w.is_complete_week = 1 AND {STATE_FILTER.replace('state_id', 's.state_id')} "
        f"GROUP BY w.walmart_week ORDER BY w.week_start_date",
        {"state": state},
        db_path,
    )
    df["week_start_date"] = pd.to_datetime(df["week_start_date"])
    df["est_sales_value"] = df["est_sales_value_cents"] / 100
    return df


def category_contribution(year, state="All", db_path=DB_PATH):
    """Estimated sales value and units by category for a year and state, with each category's share (%)."""
    _check(year, state)
    df = _query(
        f"SELECT category_id, SUM(units_sold) AS units_sold, "
        f"SUM(est_sales_value_cents) AS est_sales_value_cents "
        f"FROM v_daily_sales WHERE calendar_year = :year AND {STATE_FILTER} "
        f"GROUP BY category_id ORDER BY est_sales_value_cents DESC",
        {"year": year, "state": state},
        db_path,
    )
    df["est_sales_value"] = df["est_sales_value_cents"] / 100
    df["share_pct"] = df["est_sales_value_cents"] / df["est_sales_value_cents"].sum() * 100
    return df


def store_performance(year, state="All", db_path=DB_PATH):
    """Stores ranked by estimated sales value (highest first) for a year and state."""
    _check(year, state)
    df = _query(
        f"SELECT store_id, state_id, SUM(units_sold) AS units_sold, "
        f"SUM(est_sales_value_cents) AS est_sales_value_cents "
        f"FROM v_daily_sales WHERE calendar_year = :year AND {STATE_FILTER} "
        f"GROUP BY store_id, state_id ORDER BY est_sales_value_cents DESC, store_id",
        {"year": year, "state": state},
        db_path,
    )
    df["est_sales_value"] = df["est_sales_value_cents"] / 100
    df.insert(0, "rank", range(1, len(df) + 1))
    return df
