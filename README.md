# RetailIQ · Retail Sales Intelligence with a Constrained AI Copilot

**An executive analytics app built on five years of Walmart sales history (the M5 competition dataset).**
It turns 59 million daily item-store records into a validated SQLite reporting layer, a one-page
Streamlit dashboard and an AI copilot that answers business questions **only through approved,
read-only SQL**, so every number comes from the database, never from the language model.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-reporting%20layer-003B57?logo=sqlite&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.1-3F4F75?logo=plotly&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-Haiku%20(optional)-D97757)

![RetailIQ executive overview](docs/screenshots/dashboard-overview.png)

---

## Why RetailIQ

Retail leaders need answers they can trust: *How did we do this year? Which categories and stores
drive results? Did we grow?* Raw transaction-level data is too large to answer that directly, and
generic "chat with your data" tools can invent numbers or compare incomparable periods.

RetailIQ addresses both problems:

- **One trustworthy reporting layer.** The official Walmart M5 files are validated, streamed into
  SQLite with exact integer-cent arithmetic and checked against control totals before use.
- **A focused executive view.** Four KPIs, three charts and two filters answer the core
  performance questions, with partial years clearly flagged instead of silently compared.
- **AI that stays honest.** The copilot maps a question to one of eight approved analyses; Python
  validates it, SQLite computes it, Python formats it, and any AI explanation must use only the
  returned figures.

## Features

| | |
|---|---|
| **Executive dashboard** | Estimated product sales value, units sold, average daily units, value per unit · year-over-year growth only when both years are complete |
| **Weekly trend** | 277 complete weeks (Jan 2011 – May 2016) with the selected year highlighted; the final 2-day week is excluded |
| **Category contribution** | FOODS, HOUSEHOLD and HOBBIES share of estimated sales value |
| **Store performance** | 10 stores ranked and coloured by state (California, Texas, Wisconsin) |
| **Filters** | Reporting year 2011–2016 and state (all, CA, TX, WI) update every KPI and chart |
| **AI business copilot** | 8 supported question types · shows reporting period, metric definition, SQL and result table · rejects unsupported questions |
| **Works without an API key** | The dashboard and all 8 copilot questions run offline; the key only enables typed natural-language questions |

![Weekly trend, category contribution and store ranking](docs/screenshots/dashboard-charts.png)

## Key results (from the validated database)

| Measure | Value |
|---|---|
| Daily item-store records validated | **59,181,090** (30,490 item-store series × 1,941 days) |
| Coverage | 29 Jan 2011 – 22 May 2016 · 3,049 products · 10 stores · 3 states · 7 departments · 3 categories |
| Units sold | **66,927,173** |
| Estimated product sales value | **$191,577,546.04** |
| 2015 (latest complete year) | $42,416,456.61 · 13,800,811 units · 37,810 units per day · $3.07 per unit |
| 2015 vs 2014 | estimated sales value **+12.0%**, units **+5.4%** |
| 2014 vs 2013 | estimated sales value **+5.4%** while units **−0.4%**, which is why value and volume are reported separately |
| 2015 category mix | FOODS 55.2% · HOUSEHOLD 30.9% · HOBBIES 13.9% |
| 2015 store range | CA_3 highest at $7,054,105.72 · CA_4 lowest at $2,782,280.73 |

> **Estimated product sales value is not revenue.** It is units sold × the item's weekly listed
> shelf price. It excludes checkout discounts, returns, taxes and other adjustments.
>
> **2011 and 2016 are partial calendar years** (337 of 365 and 143 of 366 days). The app labels
> them, never computes growth from them and reports average daily units per *observed* day.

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

![Copilot answer with SQL and result table](docs/screenshots/copilot-answer.png)

**Status:** natural-language routing is implemented and covered by automated tests with a
**mocked** model, but it **has not yet been validated against a live Claude model**. The 8
one-click questions and the deterministic summaries work without any API key.

## Architecture

![RetailIQ architecture](docs/architecture.svg)

## Data engineering and SQL methodology

- **Validation before use** (`src/validate_data.py`): file shapes, calendar continuity, product
  hierarchy, non-negative whole-number units, price keys and links, sales-calendar-price join
  coverage, and the control totals the database must reproduce.
- **Streaming build** (`src/build_database.py`): reads the 59 million daily records in chunks,
  uses only the primary sales file (`sales_train_evaluation.csv`) to avoid double counting,
  stores money as **exact integer cents** and never imputes a price. Days with no listed price
  must have zero units or the build stops.
- **Checks before publishing** (`src/check_database.py`): 73 checks (SQLite integrity, foreign
  keys, duplicate grains, agreement between daily and weekly facts, and control totals by
  category, department, state and store). The database is written to a temporary file and only
  replaces the output if every check passes.
- **Reporting layer** (`src/db_schema.sql`, `src/db_reporting.sql`): 11 STRICT tables (two fact
  grains, dimensions, price summaries, build metadata) and 9 business-friendly views used by the
  app.
- **Read-only app access** (`app/data.py`): SQLite `mode=ro` plus `PRAGMA query_only`, bound
  parameters, sums in integer cents, results cached by Streamlit.

The development repository (private) also contains 141 automated tests that reconcile every KPI,
chart and copilot answer against the database, plus the validation notebooks and design notes.

## Run it locally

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

Open <http://localhost:8501>. The dashboard and the 8 one-click copilot questions work without
any API key.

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
  db_schema.sql      tables
  db_reporting.sql   reporting views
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

Python · Pandas · NumPy · SQLite · Streamlit · Plotly · Anthropic Claude API (optional).

Developed with AI-assisted coding tools (Claude Code), with project direction, requirements,
review and verification by the author. All figures shown were produced by the code and checked
against the database.
