-- =============================================================================
-- RetailIQ reporting views (schema version 2)
-- =============================================================================
-- Read-only views over the tables in src/db_schema.sql. They add business-friendly
-- names and the project's KPI definitions (see README.md); they store no data.
--
-- Rules every view keeps
--   * est_sales_value_* = ESTIMATED PRODUCT SALES VALUE = units x weekly listed price.
--     It is an estimate, NOT revenue (no discounts, returns or taxes).
--   * Money is summed in integer cents; *_usd columns divide by 100 only for display.
--   * Zero units means no recorded sales. It does not show that an item was out of stock.
--   * Calendar years, months, weekdays, events and SNAP days come from daily rows and
--     their own dates. Item-level views are weekly and have no calendar-year column,
--     because a Walmart week can span two calendar years.
--   * Every join is on a dimension's primary key (or a one-row-per-key derived table),
--     so no view multiplies fact rows.
--   * Ratios are computed once from integer sums (never AVG over REAL values), so results
--     are deterministic.
--   * Comparisons (events, SNAP days, price moves) are descriptive, not causal.
-- =============================================================================


-- Calendar-year coverage, one row per calendar year in dim_date.
-- days_observed = days inside the sales window; a year is complete only if every day was observed.
CREATE VIEW v_calendar_year_coverage AS
SELECT year AS calendar_year,
       SUM(in_sales_window) AS days_observed,
       CAST(julianday((year + 1) || '-01-01') - julianday(year || '-01-01') AS INTEGER) AS days_in_year,
       (SUM(in_sales_window)
        = CAST(julianday((year + 1) || '-01-01') - julianday(year || '-01-01') AS INTEGER)) AS is_complete_year
FROM dim_date
GROUP BY year;


-- Grain: one store x one department x one calendar day (dense; same rows as fact_daily_store_dept).
CREATE VIEW v_daily_sales AS
SELECT f.date                    AS sales_date,
       d.year                    AS calendar_year,
       d.month                   AS calendar_month,
       d.weekday                 AS weekday,
       d.wday                    AS weekday_number,          -- 1 = Saturday (calendar.csv)
       d.wm_yr_wk                AS walmart_week,
       s.state_id                AS state_id,
       f.store_id                AS store_id,
       dd.cat_id                 AS category_id,
       f.dept_id                 AS department_id,
       f.units                   AS units_sold,
       f.est_value_cents         AS est_sales_value_cents,
       f.est_value_cents / 100.0 AS est_sales_value_usd,
       f.items_with_sales        AS items_with_sales,          -- items selling, not items stocked
       d.event_name_1, d.event_type_1, d.event_name_2, d.event_type_2,
       (d.event_name_1 IS NOT NULL) + (d.event_name_2 IS NOT NULL) AS event_count,
       CASE WHEN d.event_name_2 IS NOT NULL THEN 'Multiple events'
            WHEN d.event_name_1 IS NOT NULL THEN d.event_type_1
            ELSE 'No event' END  AS day_type,                  -- one label per day: no double counting
       CASE s.state_id WHEN 'CA' THEN d.snap_ca WHEN 'TX' THEN d.snap_tx
                       WHEN 'WI' THEN d.snap_wi END AS is_snap_day,   -- the store's own state flag
       y.is_complete_year        AS is_complete_calendar_year
FROM fact_daily_store_dept f
JOIN dim_date d                 ON d.date = f.date
JOIN dim_store s                ON s.store_id = f.store_id
JOIN dim_department dd          ON dd.dept_id = f.dept_id
JOIN v_calendar_year_coverage y ON y.calendar_year = d.year;


-- Grain: one store x one calendar day. Use this for per-store-day averages
-- (AVG(units_sold) here = units per store-day; averaging v_daily_sales rows would give a
-- per-department figure instead). The non-summed columns depend only on (date, store),
-- so they are identical across the grouped department rows.
CREATE VIEW v_daily_store_totals AS
SELECT sales_date, calendar_year, calendar_month, weekday, weekday_number, walmart_week,
       state_id, store_id, event_name_1, event_type_1, event_name_2, event_type_2,
       event_count, day_type, is_snap_day, is_complete_calendar_year,
       SUM(units_sold)            AS units_sold,
       SUM(est_sales_value_cents) AS est_sales_value_cents,
       SUM(est_sales_value_cents) / 100.0 AS est_sales_value_usd
FROM v_daily_sales
GROUP BY sales_date, store_id;


-- Grain: one product-store x one Walmart week with a listed price (same rows as
-- fact_weekly_product_store). No calendar-year or day column by design.
CREATE VIEW v_weekly_product_sales AS
SELECT f.wm_yr_wk                     AS walmart_week,
       w.week_start_date, w.week_end_date,
       w.days_in_sales_window,
       (w.days_in_sales_window = 7)   AS is_complete_week,
       ps.item_id                     AS item_id,
       p.dept_id                      AS department_id,
       p.cat_id                       AS category_id,
       ps.store_id                    AS store_id,
       s.state_id                     AS state_id,
       f.units                        AS units_sold,
       f.listed_price_cents           AS listed_price_cents,
       f.listed_price_cents / 100.0   AS listed_price_usd,
       f.est_value_cents              AS est_sales_value_cents,
       f.est_value_cents / 100.0      AS est_sales_value_usd,
       (f.units > 0)                  AS had_recorded_sales      -- 0 = no recorded sales, not "out of stock"
FROM fact_weekly_product_store f
JOIN dim_week w           ON w.wm_yr_wk = f.wm_yr_wk
JOIN dim_product_store ps ON ps.product_store_id = f.product_store_id
JOIN dim_product p        ON p.item_id = ps.item_id
JOIN dim_store s          ON s.store_id = ps.store_id;


-- Grain: one Walmart week with sales-window days, totals from the daily facts
-- (exact, and identical to the weekly facts week by week).
CREATE VIEW v_weekly_totals AS
SELECT d.wm_yr_wk AS walmart_week,
       w.week_start_date, w.week_end_date, w.days_in_sales_window,
       (w.days_in_sales_window = 7) AS is_complete_week,
       SUM(f.units)                 AS units_sold,
       SUM(f.est_value_cents)       AS est_sales_value_cents,
       SUM(f.est_value_cents) / 100.0 AS est_sales_value_usd
FROM fact_daily_store_dept f
JOIN dim_date d ON d.date = f.date
JOIN dim_week w ON w.wm_yr_wk = d.wm_yr_wk
GROUP BY d.wm_yr_wk;


-- Grain: one calendar year, from daily facts and real dates. 2011 and 2016 are partial.
CREATE VIEW v_calendar_year_totals AS
SELECT y.calendar_year, y.days_observed, y.days_in_year, y.is_complete_year,
       SUM(f.units)                   AS units_sold,
       SUM(f.est_value_cents)         AS est_sales_value_cents,
       SUM(f.est_value_cents) / 100.0 AS est_sales_value_usd,
       1.0 * SUM(f.units) / y.days_observed AS avg_daily_units
FROM fact_daily_store_dept f
JOIN dim_date d                 ON d.date = f.date
JOIN v_calendar_year_coverage y ON y.calendar_year = d.year
GROUP BY y.calendar_year;


-- Grain: one department x one store x one Walmart week with at least one listed price.
-- Reads summary_weekly_dept_prices (exact integer sums generated by the build).
-- Simple average listed price: every priced product-store-week counts once (zero-unit weeks
-- included). Units-weighted average listed price: estimated value / units; NULL if no units.
CREATE VIEW v_weekly_dept_prices AS
SELECT sp.wm_yr_wk AS walmart_week, w.week_start_date, w.days_in_sales_window,
       (w.days_in_sales_window = 7) AS is_complete_week,
       s.state_id, sp.store_id, dd.cat_id AS category_id, sp.dept_id AS department_id,
       sp.priced_product_store_weeks,                                  -- listed prices, not stock
       sp.product_stores_with_sales,
       sp.units                  AS units_sold,
       sp.est_value_cents        AS est_sales_value_cents,
       sp.sum_listed_price_cents AS sum_listed_price_cents,
       1.0 * sp.sum_listed_price_cents / sp.priced_product_store_weeks AS simple_avg_listed_price_cents,
       1.0 * sp.est_value_cents / NULLIF(sp.units, 0)                  AS units_weighted_avg_listed_price_cents
FROM summary_weekly_dept_prices sp
JOIN dim_week w        ON w.wm_yr_wk = sp.wm_yr_wk
JOIN dim_store s       ON s.store_id = sp.store_id
JOIN dim_department dd ON dd.dept_id = sp.dept_id;


-- Grain: one department x one store x one pair of consecutive complete Walmart weeks
-- (walmart_week and the week just before it in dim_week date order; both 7 sales days).
-- Reads summary_weekly_dept_price_changes. Only product-stores with a listed price in BOTH
-- weeks are compared; listings that start, stop or pause between the two weeks are not
-- counted. Each compared product-store is classed by its own listed-price move (up / down /
-- unchanged); units are summed per class.
-- Descriptive only: unit changes also reflect seasonality, events and other factors.
CREATE VIEW v_weekly_dept_price_changes AS
SELECT pc.wm_yr_wk AS walmart_week, pc.prev_wm_yr_wk AS previous_walmart_week,
       s.state_id, pc.store_id, dd.cat_id AS category_id, pc.dept_id AS department_id,
       pc.product_stores_compared, pc.price_up_count, pc.price_down_count, pc.price_unchanged_count,
       pc.units_prev AS units_previous_week,
       pc.units_cur  AS units_this_week,
       pc.units_cur - pc.units_prev AS unit_change,
       1.0 * (pc.units_cur - pc.units_prev) / NULLIF(pc.units_prev, 0) AS unit_change_ratio,
       pc.units_prev_price_up        AS units_previous_week_price_up,
       pc.units_cur_price_up         AS units_this_week_price_up,
       pc.units_prev_price_down      AS units_previous_week_price_down,
       pc.units_cur_price_down       AS units_this_week_price_down,
       pc.units_prev_price_unchanged AS units_previous_week_price_unchanged,
       pc.units_cur_price_unchanged  AS units_this_week_price_unchanged,
       pc.est_value_cents_prev       AS est_sales_value_cents_previous_week,
       pc.est_value_cents_cur        AS est_sales_value_cents_this_week,
       1.0 * pc.sum_listed_price_cents_prev / pc.product_stores_compared AS simple_avg_listed_price_cents_previous_week,
       1.0 * pc.sum_listed_price_cents_cur / pc.product_stores_compared  AS simple_avg_listed_price_cents_this_week,
       1.0 * pc.est_value_cents_prev / NULLIF(pc.units_prev, 0) AS units_weighted_avg_listed_price_cents_previous_week,
       1.0 * pc.est_value_cents_cur / NULLIF(pc.units_cur, 0)   AS units_weighted_avg_listed_price_cents_this_week
FROM summary_weekly_dept_price_changes pc
JOIN dim_store s       ON s.store_id = pc.store_id
JOIN dim_department dd ON dd.dept_id = pc.dept_id;


-- One row per KPI: definitions for the dashboard and the AI copilot.
CREATE VIEW v_kpi_glossary (kpi, definition, source_view, caveat) AS
VALUES
  ('Units sold', 'SUM(units_sold)', 'any fact view', 'Recorded sales only.'),
  ('Estimated product sales value',
   'SUM(est_sales_value_cents) / 100: units x weekly listed price', 'any fact view',
   'An estimate, NOT revenue: excludes checkout discounts, returns, taxes and other adjustments.'),
  ('Simple average listed price',
   'SUM(listed_price_cents) / COUNT(priced product-store-weeks) / 100',
   'v_weekly_dept_prices, v_weekly_dept_price_changes',
   'Each priced week counts once, including weeks with zero units. A shelf-list price, not a paid price.'),
  ('Units-weighted average listed price', 'SUM(est_sales_value_cents) / SUM(units_sold) / 100',
   'v_weekly_dept_prices, v_weekly_dept_price_changes',
   'Listed price per unit sold; NULL when no units. Changes with product mix even if no price changes.'),
  ('Average daily units', 'SUM(units_sold) / number of distinct days',
   'v_calendar_year_totals, v_daily_store_totals',
   'Divide by days, not by rows: v_daily_sales has one row per store x department x day.'),
  ('Average units per store-day', 'AVG(units_sold) over v_daily_store_totals rows', 'v_daily_store_totals',
   'One row per store x day, so AVG is per store-day.'),
  ('Calendar-year totals', 'v_calendar_year_totals', 'v_calendar_year_totals',
   'From daily rows and real dates. 2011 and 2016 are partial (is_complete_year = 0); compare equal date spans.'),
  ('Weekly totals', 'v_weekly_totals', 'v_weekly_totals',
   'Exclude or flag is_complete_week = 0 (partial week) in trends and growth.'),
  ('Item-level calendar periods', 'not available', 'v_weekly_product_sales',
   'Items are weekly only. Do not assign weeks to calendar years or months; daily item questions are unsupported.'),
  ('Event days', 'day_type: one event type, Multiple events, or No event', 'v_daily_sales, v_daily_store_totals',
   'One label per day, so days are not double counted. Descriptive, not causal.'),
  ('SNAP day', 'is_snap_day: the snap flag of the store''s own state', 'v_daily_sales, v_daily_store_totals',
   'Descriptive comparison only.'),
  ('Price move', 'listed price this week vs the previous consecutive complete week',
   'v_weekly_dept_price_changes',
   'Only product-stores listed in both weeks. Unit changes also reflect seasonality and events; not causal.'),
  ('Zero units', 'units_sold = 0 or had_recorded_sales = 0', 'any fact view',
   'No recorded sales. It does not show that an item was out of stock or unavailable.'),
  ('Priced product-store-weeks', 'COUNT of weekly rows', 'v_weekly_dept_prices',
   'Counts listed prices. Not a measure of items stocked or available.');
