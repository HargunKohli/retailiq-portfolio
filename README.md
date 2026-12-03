# RetailIQ · Retail Decision Support with Validated KPIs and a Constrained AI Copilot

**RetailIQ helps retail leaders answer three questions: *How are we performing? What is driving it?
Where should we look next?*** Built with **Python and SQL**, it turns five years of Walmart sales
history (the M5 dataset, 59 million daily item-store records) into a SQL dimensional model, business
reporting views, SQL-defined KPIs reconciled to the cent, a one-page executive dashboard and an AI
copilot that can answer **only through approved, read-only SQL**, so every number comes from the
database, never from the language model.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQL](https://img.shields.io/badge/SQL-schema%20%C2%B7%20views%20%C2%B7%20window%20functions%20%C2%B7%20reconciliation-4479A1)
![SQLite](https://img.shields.io/badge/SQLite-dimensional%20model-003B57?logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.1-3F4F75?logo=plotly&logoColor=white)

![RetailIQ executive overview](docs/screenshots/dashboard-overview.png)

## At a glance

- **Decision support, not just charts.** Four executive KPIs with explicit rules: growth is shown only
  when both years are complete, and partial years are labelled instead of silently compared.
- **A data model built for trust.** The official files are validated, streamed into a dimensional
  model defined in SQL (SQLite) with exact integer-cent money, exposed through business reporting
  views, and reconciled to the cent with SQL checks before the dashboard can use them.
- **Insight, not only reporting.** The analysis separates volume growth from value-per-unit growth,
  category mix from within-category change, and store-level divergence from state averages.
- **AI with guardrails.** A language model only chooses which of 8 approved analyses to run; Python
  validates it, SQLite computes it and the answer shows its SQL.

**Scale:** 59,181,090 daily item-store records · 3,049 products · 10 stores in California, Texas and
Wisconsin · 29 Jan 2011 – 22 May 2016 · **66,927,173 units** · **$191,577,546.04 estimated sales value**.

> **Estimated product sales value is not revenue.** It is units sold × the item's weekly listed shelf
> price, without checkout discounts, returns or taxes. **2011 and 2016 are partial calendar years**
> (337 of 365 and 143 of 366 days); they are labelled and never used for growth comparisons.

## Dashboard

One Streamlit page: every figure is a read-only SQL query on the validated database, rendered with Plotly.

- **KPI cards** for the selected year and state, with growth badges only for comparable years ·
  [layout](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/streamlit_app.py#L92-L119) · [KPI SQL and growth rule](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L66-L97)
- **Weekly trend** with the selected year highlighted ·
  [chart](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/charts.py#L51-L71) · [SQL](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L100-L117)
- **Category contribution** (FOODS, HOUSEHOLD, HOBBIES) ·
  [chart](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/charts.py#L74-L88) · [SQL](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L120-L133)
- **Store ranking** coloured by state ·
  [chart](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/charts.py#L91-L110) · [SQL](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L136-L149)
- **Filters and partial-year handling:** reporting year 2011–2016 and state (all, CA, TX, WI) update every KPI
  and chart; partial years are flagged · [filters](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/streamlit_app.py#L58-L70) ·
  [partial-year note](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/streamlit_app.py#L73-L81) · [coverage view](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_reporting.sql#L25-L32)
- **Runs without an API key;** the key only enables typed natural-language questions.

![Weekly trend, category contribution and store ranking](docs/screenshots/dashboard-charts.png)

![2016 partial-year handling](docs/screenshots/partial-year.png)

## The AI copilot: constrained by design

The copilot is **LLM routing over approved SQL templates**, not free-form text-to-SQL.

1. **Route.** A low-cost Claude Haiku model reads a typed question and returns, through a strict
   JSON schema, one of 8 approved intents plus an optional year and state. It never sees or
   writes SQL.
2. **Validate.** Python checks the intent and parameters (years 2011–2016, states, and rules such
   as "growth needs two complete years"). Anything else is rejected with the list of supported
   questions.
3. **Query.** The intent's fixed, parameter-bound `SELECT` runs on a read-only SQLite connection.
4. **Format.** Python formats every figure; the answer shows the reporting period, metric
   definition, SQL and result rows.
5. **Explain.** The model may add 2–3 sentences, which are shown only if every number in them
   appears in the query results and they never call the value "revenue". Otherwise the app shows
   the key facts instead.

Supported questions: totals for a year · year-over-year growth · store ranking · category share ·
state comparison · department ranking · best and worst week · best year.

Code: [intent catalogue and approved SQL](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/copilot.py#L65-L135) ·
[parameter validation](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/copilot.py#L177-L190) · [answer panel](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/streamlit_app.py#L142-L188)

![Copilot answer with SQL and result table](docs/screenshots/copilot-answer.png)

**Status:** natural-language routing is implemented and covered by automated tests with a
**mocked** model, but it **has not yet been validated against a live Claude model**. The 8
one-click questions and the deterministic summaries work without any API key.

## Business decision insights

Descriptive findings from the validated database (complete calendar years for every comparison). They
show *what* happened and which questions management should ask; they do not establish *why*.

**1. Value grew twice as fast as volume (2012–2015).** Estimated sales value rose **+29.9%** while units
rose **+14.4%**, because value per unit rose **+13.5%** ($2.71 → $3.07). The two effects were almost
equal in size (1.144 × 1.135 = 1.299). In 2014 units *fell* 0.4% while value grew 5.4%.
*Implication:* units alone understate performance; value per unit belongs next to volume in reviews.

**2. Most of the per-unit increase happened within categories, not from category mix.** Of the $0.37
rise in value per unit, **$0.10 (26%)** came from the unit mix shifting from FOODS toward HOUSEHOLD and
HOBBIES, which have higher value per unit, and **$0.27 (74%)** from changes within each category.
The within-category part combines item mix inside a category and listed-price changes; this data
cannot separate the two, and neither part is a causal effect.
*Implication:* understanding growth requires item-level analysis within categories, not only a
category view.

<details>
<summary>Shift-share method</summary>

Value per unit is a units-weighted average across categories: **V = Σ w<sub>c</sub> · v<sub>c</sub>**,
where w<sub>c</sub> is category c's share of units and v<sub>c</sub> its estimated sales value per unit.
The 2012→2015 change splits exactly into:

- **Category mix** = Σ (w<sub>c,2015</sub> − w<sub>c,2012</sub>) · v<sub>c,2012</sub> = **$0.0954**
- **Within-category** = Σ w<sub>c,2015</sub> · (v<sub>c,2015</sub> − v<sub>c,2012</sub>) = **$0.2712**
- **Total** = V<sub>2015</sub> − V<sub>2012</sub> = $3.0735 − $2.7068 = **$0.3667**; the components
  reconcile with zero residual.

Category values: FOODS units share 71.8% → 65.3%, value per unit $2.29 → $2.60; HOUSEHOLD 20.2% →
24.6%, $3.83 → $3.86; HOBBIES 8.0% → 10.1%, $3.61 → $4.24.
</details>

**3. Store performance diverged, even within one state.** From 2012 to 2015, estimated sales value grew
**+87.9%** at WI_1 and **+62.7%** at WI_2, but fell **−9.1%** at WI_3, the only store to decline. In 2015
the largest store, CA_3, produced 16.6% of all estimated sales value and 2.54× the smallest, CA_4.
*Implication:* state averages hide store-level differences; store reviews should start from the
store, not the state.

**4. Weekends carry markedly higher demand.** Across the full period, units per store-day were **31.1%
higher** on Saturdays and Sundays than on weekdays (Saturday highest at 4,171, Wednesday lowest at
3,013).
*Implication:* a question for staffing and replenishment planning.

**Supporting observations (descriptive only):**
- **SNAP days:** units per store-day were 12.7% higher on each store's own-state SNAP benefit days.
  SNAP days fall on fixed days of the month, so calendar timing and other factors are mixed in; this
  is not a measured effect of SNAP.
- **Price changes:** 98.8% of 6,658,181 week-to-week listed-price comparisons (same item, same store)
  were unchanged (44,647 increases, 33,255 decreases). With so few changes, any price-volume
  conclusion needs care.

Insights 1–3 can be explored in the dashboard and copilot; 4 and the supporting observations come
from the included reporting views (`v_daily_sales`, `v_weekly_dept_price_changes`).

## KPI definitions

| KPI | Formula | Reporting grain | Partial years | Comparison rule |
|---|---|---|---|---|
| Estimated product sales value | Σ units × weekly listed price, in integer cents | Calendar year × all states or one state | Shown, labelled with days observed | Year-over-year only when both years are complete (2013–2015) |
| Units sold | Σ daily units | Calendar year × state | Shown, labelled | Same rule as above |
| Average daily units | Units ÷ days observed | Calendar year × state | Divides by observed days (337 in 2011, 143 in 2016), so levels stay comparable | Shown as a level |
| Estimated sales value per unit | Estimated sales value ÷ units | Calendar year × state | A ratio, unaffected by coverage length | Shown as a level; reflects listed prices and product mix |

The weekly trend uses complete 7-day weeks only (277 weeks); the final 2-day week is excluded.

## Architecture

![RetailIQ architecture](docs/architecture.svg)

## Technical deep dive

### SQL and data modeling

The SQL lives in two standalone files, [`src/db_schema.sql`](src/db_schema.sql) (257 lines) and
[`src/db_reporting.sql`](src/db_reporting.sql) (222 lines), plus SQL embedded in the Python
reconciliation checks and app.

| SQL skill | What it shows | Code |
|---|---|---|
| **Schema design** | Dimensional model with two fact grains: a sparse weekly item-store fact (6,719,161 rows) for price and product analysis and a dense daily store × department fact (135,870 rows) for executive reporting. `STRICT` types, composite primary and foreign keys, `CHECK` business rules (e.g. store IDs must match their state), value = units × price enforced with an integer-overflow guard, and `WITHOUT ROWID` clustering | [Dimensions](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_schema.sql#L42-L108) · [fact tables](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_schema.sql#L137-L171) · [value constraint](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_schema.sql#L143-L150) |
| **Business reporting views** | 9 views that join facts to dimensions and expose business-friendly names: calendar-year coverage computed with date arithmetic, units-weighted average prices with `NULLIF` guards, a like-for-like week-over-week price-change view and a KPI glossary | [Daily sales](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_reporting.sql#L36-L63) · [year coverage](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_reporting.sql#L25-L32) · [weighted prices](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_reporting.sql#L138-L152) · [price changes](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_reporting.sql#L162-L184) · [KPI glossary](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_reporting.sql#L188-L222) |
| **Window functions and set-based reconciliation** | An independent SQL re-derivation of a summary the build computes in Python: CTEs, `ROW_NUMBER()` and `LAG()` over a named `WINDOW` partitioned by item-store, and conditional aggregation with `SUM(CASE …)`. The result is compared with the stored table using `EXCEPT` in both directions, and both must return zero rows. `GROUP BY … HAVING` catches duplicate grains | [Window-function query](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/check_database.py#L420-L445) · [`EXCEPT` comparison](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/check_database.py#L448-L453) · [duplicate grains](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/check_database.py#L270) |
| **KPI calculations** | Yearly totals with `COUNT(DISTINCT sales_date)` for observed days (the partial-year rule); one reusable optional filter, `(:state = 'All' OR state_id = :state)`; a weekly trend joined to complete weeks only; every sum in integer cents | [State filter](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L21-L22) · [year totals](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L55-L63) · [weekly trend](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L100-L117) |
| **Approved analysis queries** | The 8 parameter-bound `SELECT` templates behind the copilot: rankings with shares, year-over-year comparisons, a best-week query restricted to complete weeks, and yearly totals joined to coverage | [Query templates](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/copilot.py#L65-L135) |

### Python engineering and safeguards

| Capability | What it shows | Code |
|---|---|---|
| **Exact financial calculations** | Prices parsed as decimals into integer cents; sums switch to unbounded integers whenever 64-bit arithmetic could overflow | [Price parsing](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/validate_data.py#L1857-L1862) · [exact sums](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/validate_data.py#L2402-L2419) |
| **Streaming ETL** | One chunked pass over 59,181,090 daily records without loading them at once; value is accumulated on independent daily and weekly paths that must agree to the cent | [Streaming pass](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/build_database.py#L236-L380) · [two value paths](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/build_database.py#L437-L438) |
| **Optimization** | The executive fact is pre-aggregated (135,870 rows, 436× fewer than the raw records); the weekly fact is a clustered `WITHOUT ROWID` table; every dashboard query took under 0.1 s on a development laptop, before caching | [Clustered table](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_schema.sql#L151) · [daily fact](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/db_schema.sql#L153-L171) |
| **Reconciliation and publish gate** | 73 checks against control totals measured on the raw files (by category, department, state, store and year, plus SHA-256 of the inputs); the database is built in a temporary file and atomically published only if every check passes | [Controls](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/check_database.py#L46-L111) · [segment checks](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/check_database.py#L369-L378) · [publish gate](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/build_database.py#L514-L562) |
| **Source-of-truth validation** | The two overlapping Kaggle sales files are compared row by row through fingerprints before one is chosen, so sales are never double-counted | [Fingerprints](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/validate_data.py#L1233) · [overlap check](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/src/validate_data.py#L1560) |
| **Growth rule and read-only access** | Growth is returned only when both years are complete; the app opens the database read-only (`mode=ro`, `query_only`, bound parameters) | [Growth rule](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L66-L83) · [read-only connection](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/data.py#L25-L29) |
| **AI safeguards** | A JSON schema limits the model to 8 intents; Python validates every parameter; explanations containing a number not in the results are discarded | [Schema](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/copilot.py#L299-L308) · [validation](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/copilot.py#L177-L190) · [grounding check](https://github.com/HargunKohli/retailiq-portfolio/blob/2d6067187833058748fc13a94070423743ea822d/app/copilot.py#L347-L355) |

**Reproducibility:** rebuilding from a fresh clone, a clean environment and the official Kaggle files
took 59 s (about 0.5 GB of memory) and reproduced all 20 tables and views of the reference database
exactly. The development repository (private) also runs 141 automated tests that reconcile every
KPI, chart and copilot answer against the database.

## Run it locally

RetailIQ is not publicly hosted. This repository contains the application code and the
screenshots above, not a live dashboard; to use the app, run it on your own computer with the
steps below.

**Requirements:** Python 3.13, about 1 GB of free disk space and a Kaggle account. On a recent
laptop the database build takes about a minute and about 0.5 GB of memory; the optional full
validation report takes under a minute and about 2.5 GB.

### 1. Clone and install

```bash
git clone https://github.com/HargunKohli/retailiq-portfolio.git
cd retailiq-portfolio
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

### 2. Get the Walmart M5 data (not included)

1. Sign in to Kaggle and open the
   [M5 Forecasting – Accuracy data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
2. Accept the competition rules, then download the data (`m5-forecasting-accuracy.zip`).
3. Unzip it into `data/raw/`:

```bash
unzip m5-forecasting-accuracy.zip -d data/raw
```

The build needs `calendar.csv`, `sales_train_evaluation.csv` and `sell_prices.csv`, and checks
their SHA-256 fingerprints against the official files.

### 3. Build the database

```bash
.venv/bin/python src/build_database.py
```

This writes `data/processed/retailiq.db` (about 150 MB) and ends with
`73 passed, 0 failed`. Optionally, run the full raw-data validation report first with
`.venv/bin/python src/validate_data.py`.

### 4. Start the app

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

Streamlit then serves the dashboard at `http://localhost:8501`. This address works only on your
own computer while the command above is running; it is not a public link. The dashboard and the
8 one-click copilot questions work without any API key.

### 5. Optional: enable typed AI questions

```bash
cp .env.example .env
```

Add your Anthropic API key to `.env` (`ANTHROPIC_API_KEY=...`) and restart the app. The model
defaults to `claude-haiku-5-5` and can be changed with `RETAILIQ_LLM_MODEL`. `.env` is ignored by
Git; never commit it. Using the API is billed by Anthropic.

## Project structure

```text
app/
  streamlit_app.py   one-page dashboard and copilot
  data.py            read-only data layer (KPIs, weekly trend, categories, stores, coverage)
  charts.py          Plotly figures and number formatting
  copilot.py         intent catalogue, validation, approved SQL, routing and grounded explanations
src/
  validate_data.py   raw-file validation
  build_database.py  streaming SQLite build
  check_database.py  73 integrity and reconciliation checks
  db_schema.sql      SQL schema: dimensional tables, keys and CHECK constraints
  db_reporting.sql   SQL business reporting views and KPI glossary
data/raw/            Walmart M5 CSVs (you download them; never committed)
data/processed/      retailiq.db (built locally; never committed)
docs/                architecture diagram and screenshots
```

## Limitations

- **Estimate, not revenue:** listed prices × units; no discounts, returns or taxes.
- **Descriptive, not causal:** comparisons show what happened, not why.
- **Partial periods:** calendar 2011 and 2016 and the final 2-day week are incomplete and handled
  separately.
- **Scope:** 10 stores in three US states, 2011–2016 historical data; no forecasting.
- **AI copilot:** answers only its 8 question types; live-model routing accuracy has not yet been
  measured.

## Data attribution and usage

This project uses the **Walmart M5 Forecasting – Accuracy** dataset from the
[Kaggle M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy), organised by
the University of Nicosia (MOFC) with data provided by Walmart. The data is subject to Kaggle's
competition rules, which are separate from this repository. **No raw data, derived database or
data export is included or redistributed here**; each user must obtain the files from Kaggle and
accept its terms.

This repository is published for portfolio purposes. No open-source license is granted.

## Built with

Python · SQL · SQLite · Pandas · NumPy · Streamlit · Plotly · Anthropic API (optional, for the AI copilot).

Developed with the help of AI-assisted coding tools, with project direction, requirements,
review and verification by the author. All figures shown were produced by the code and checked
against the database.
