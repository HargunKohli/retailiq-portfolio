"""RetailIQ AI Business Copilot: constrained question answering over the validated SQLite views.

How a question is answered:
  1. ROUTE    Claude (a low-cost Haiku model) maps the question to ONE approved intent, plus an optional
              year and state, through a JSON schema that only allows the listed values. It never writes SQL.
  2. VALIDATE Python checks the intent and parameters (years 2011-2016, states All/CA/TX/WI, and
              intent-specific rules such as "growth needs two complete years").
  3. QUERY    The intent's fixed, parameter-bound SELECT runs on a read-only connection (app/data.py).
  4. FORMAT   Python formats every number into a headline, a fact list and a result table.
  5. EXPLAIN  Claude writes 2-3 sentences from those facts only. Any number not in the facts, or the word
              "revenue", rejects the text and a deterministic summary is shown instead.

Without an API key (or if the API fails) the dashboard keeps working: the predefined questions still
run, with the deterministic summary.
"""

import json
import os
import re
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import data

DEFAULT_MODEL = "claude-haiku-5-5"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
STATE_SQL = "(:state = 'All' OR state_id = :state)"
NOT_REVENUE = "Estimated sales value = units × weekly listed price; an estimate, not revenue."


def money(cents):
    return f"${cents / 100:,.2f}"


def money_m(cents):
    return f"${cents / 100 / 1e6:,.2f}M"


def pct(x):
    return f"{x * 100:.1f}%"


def signed_pct(x):
    return f"{'+' if x >= 0 else '-'}{abs(x) * 100:.1f}%"


def scope(state):
    return "all states" if state == "All" else state


# ---------------------------------------------------------------- the approved question catalogue
@dataclass(frozen=True)
class Intent:
    key: str
    question: str           # example wording shown to users
    description: str        # what the router reads
    params: tuple           # subset of ("year", "state")
    metric: str             # metric definition shown with the answer
    sql: str                # fixed, parameter-bound SELECT


INTENTS = {i.key: i for i in [
    Intent("sales_summary", "What were total estimated sales value and units in 2015?",
           "Totals for one calendar year: estimated sales value, units sold, average daily units, value per unit.",
           ("year", "state"),
           "Estimated sales value and units for the calendar year; average daily units = units ÷ days observed; "
           "value per unit = estimated sales value ÷ units. " + NOT_REVENUE,
           "SELECT COUNT(DISTINCT sales_date) AS days_observed, SUM(units_sold) AS units_sold,\n"
           "       SUM(est_sales_value_cents) AS est_sales_value_cents\n"
           f"FROM v_daily_sales\nWHERE calendar_year = :year AND {STATE_SQL}"),
    Intent("yoy_growth", "How much did estimated sales value grow in 2015 versus 2014?",
           "Year-over-year growth of estimated sales value and units for a calendar year versus the prior year.",
           ("year", "state"),
           "Growth = this year ÷ prior year − 1, for estimated sales value and units separately. Only computed "
           "when both years are complete calendar years (2013–2015). " + NOT_REVENUE,
           "SELECT calendar_year, SUM(units_sold) AS units_sold, SUM(est_sales_value_cents) AS est_sales_value_cents\n"
           f"FROM v_daily_sales\nWHERE calendar_year IN (:year - 1, :year) AND {STATE_SQL}\n"
           "GROUP BY calendar_year ORDER BY calendar_year"),
    Intent("store_ranking", "Which stores had the highest and lowest estimated sales value in 2015?",
           "Ranking of the 10 stores (or one state's stores) by estimated sales value for a year; best/worst store.",
           ("year", "state"),
           "Stores ranked by estimated sales value for the calendar year. " + NOT_REVENUE,
           "SELECT store_id, state_id, SUM(units_sold) AS units_sold, SUM(est_sales_value_cents) AS est_sales_value_cents\n"
           f"FROM v_daily_sales\nWHERE calendar_year = :year AND {STATE_SQL}\n"
           "GROUP BY store_id, state_id ORDER BY est_sales_value_cents DESC, store_id"),
    Intent("category_share", "What share of estimated sales value came from FOODS, HOUSEHOLD and HOBBIES in 2015?",
           "Contribution of the product categories FOODS, HOUSEHOLD and HOBBIES to estimated sales value for a year.",
           ("year", "state"),
           "Each category's share of the year's estimated sales value. " + NOT_REVENUE,
           "SELECT category_id, SUM(units_sold) AS units_sold, SUM(est_sales_value_cents) AS est_sales_value_cents\n"
           f"FROM v_daily_sales\nWHERE calendar_year = :year AND {STATE_SQL}\n"
           "GROUP BY category_id ORDER BY est_sales_value_cents DESC"),
    Intent("state_comparison", "How did California, Texas and Wisconsin compare in 2015?",
           "Comparison of the three states CA, TX and WI by estimated sales value and units for a year.",
           ("year",),
           "Estimated sales value, units and share of total by state for the calendar year (always all states). "
           + NOT_REVENUE,
           "SELECT state_id, COUNT(DISTINCT store_id) AS stores, SUM(units_sold) AS units_sold,\n"
           "       SUM(est_sales_value_cents) AS est_sales_value_cents\n"
           "FROM v_daily_sales\nWHERE calendar_year = :year\n"
           "GROUP BY state_id ORDER BY est_sales_value_cents DESC"),
    Intent("department_ranking", "Which departments had the highest estimated sales value in 2015?",
           "Ranking of the 7 departments (e.g. FOODS_3, HOUSEHOLD_1) by estimated sales value for a year.",
           ("year", "state"),
           "Departments ranked by estimated sales value for the calendar year. " + NOT_REVENUE,
           "SELECT department_id, category_id, SUM(units_sold) AS units_sold,\n"
           "       SUM(est_sales_value_cents) AS est_sales_value_cents\n"
           f"FROM v_daily_sales\nWHERE calendar_year = :year AND {STATE_SQL}\n"
           "GROUP BY department_id, category_id ORDER BY est_sales_value_cents DESC"),
    Intent("peak_week", "What was the best week for estimated sales value in 2015?",
           "Highest and lowest week (complete weeks only) by estimated sales value for weeks starting in a year.",
           ("year", "state"),
           "Weekly estimated sales value for complete 7-day weeks starting in the calendar year; the final "
           "2-day week (21–22 May 2016) is excluded. " + NOT_REVENUE,
           "SELECT w.week_start_date, SUM(s.units_sold) AS units_sold,\n"
           "       SUM(s.est_sales_value_cents) AS est_sales_value_cents\n"
           "FROM v_daily_sales s JOIN v_weekly_totals w ON w.walmart_week = s.walmart_week\n"
           "WHERE w.is_complete_week = 1 AND CAST(substr(w.week_start_date, 1, 4) AS INTEGER) = :year\n"
           "  AND (:state = 'All' OR s.state_id = :state)\n"
           "GROUP BY w.walmart_week ORDER BY est_sales_value_cents DESC"),
    Intent("yearly_trend", "Which year had the highest estimated sales value?",
           "Totals for every calendar year 2011-2016, including which year was highest; partial years flagged.",
           ("state",),
           "Estimated sales value and units per calendar year with days observed. 2011 and 2016 are partial "
           "years, so they are excluded from the 'highest year' comparison; average daily units is comparable "
           "across all years. " + NOT_REVENUE,
           "SELECT s.calendar_year, c.days_observed, c.days_in_year, c.is_complete_year,\n"
           "       SUM(s.units_sold) AS units_sold, SUM(s.est_sales_value_cents) AS est_sales_value_cents\n"
           "FROM v_daily_sales s JOIN v_calendar_year_coverage c ON c.calendar_year = s.calendar_year\n"
           "WHERE (:state = 'All' OR s.state_id = :state)\n"
           "GROUP BY s.calendar_year ORDER BY s.calendar_year"),
]}


# ---------------------------------------------------------------- answers
@dataclass
class Answer:
    status: str                      # "ok", "rejected" or "error"
    message: str = ""
    intent: str = ""
    title: str = ""
    period: str = ""
    metric: str = ""
    sql: str = ""
    params: dict = field(default_factory=dict)
    headline: str = ""
    facts: list = field(default_factory=list)
    table: pd.DataFrame = None
    explanation: str = ""
    explanation_source: str = ""     # "ai" or "summary"


STATE_NAMES = {"CA": "California", "TX": "Texas", "WI": "Wisconsin"}


def question_for(intent, year, state):
    """The intent's question worded for the selected year and state (as shown on the dashboard buttons)."""
    spec = INTENTS[intent]
    q = spec.question.replace("2015", "{y}").replace("2014", "{p}").format(y=year, p=year - 1)
    if "state" in spec.params and state != "All":
        q = q.rstrip("?") + f" in {STATE_NAMES[state]}?"
    return q


def supported_list():
    return "\n".join(f"- {i.question}" for i in INTENTS.values())


def reject(message):
    return Answer("rejected", message=message + "\n\nI can answer these questions (any year 2011–2016, any state):\n"
                  + supported_list())


def validate(intent, year, state):
    """Return an error message, or None if the request may run."""
    if intent not in INTENTS:
        return "That question is outside what RetailIQ can answer reliably."
    if year not in data.YEARS:
        return f"RetailIQ data covers calendar years 2011–2016 (got {year})."
    if state not in data.STATES:
        return f"States available: CA, TX, WI or All (got {state})."
    if intent == "yoy_growth":
        cov = data.year_coverage().set_index("calendar_year")["is_complete_year"]
        if not (cov.get(year, False) and cov.get(year - 1, False)):
            return (f"Growth for {year} is not comparable: it needs {year} and {year - 1} to be complete calendar "
                    "years, and 2011 and 2016 are partial. Growth is available for 2013, 2014 and 2015.")
    return None


def run_query(intent, year, state):
    params = {"year": year, "state": state}
    with closing(data.connect()) as con:
        return pd.read_sql_query(INTENTS[intent].sql, con, params=params)


def _summarize(intent, df, year, state):
    """Python-formatted headline, facts and display table for each intent."""
    where = scope(state)
    if intent == "sales_summary":
        r = df.iloc[0]
        days, units, cents = int(r["days_observed"]), int(r["units_sold"]), int(r["est_sales_value_cents"])
        cov = data.year_coverage().set_index("calendar_year").loc[year]
        partial = "" if cov["is_complete_year"] else f" ({days} of {int(cov['days_in_year'])} days: partial year)"
        facts = [f"Estimated sales value in {year}, {where}: {money(cents)}{partial}",
                 f"Units sold: {units:,}", f"Average daily units: {units / days:,.0f} over {days} observed days",
                 f"Estimated sales value per unit: ${cents / 100 / units:,.2f}"]
        table = pd.DataFrame({"Metric": ["Estimated sales value", "Units sold", "Days observed",
                                         "Average daily units", "Value per unit"],
                              "Value": [money(cents), f"{units:,}", f"{days}", f"{units / days:,.0f}",
                                        f"${cents / 100 / units:,.2f}"]})
        return f"{money(cents)} estimated sales value and {units:,} units in {year} ({where}){partial}.", facts, table
    if intent == "yoy_growth":
        prev, cur = df.iloc[0], df.iloc[1]
        gv = int(cur["est_sales_value_cents"]) / int(prev["est_sales_value_cents"]) - 1
        gu = int(cur["units_sold"]) / int(prev["units_sold"]) - 1
        facts = [f"Estimated sales value {year}: {money(int(cur['est_sales_value_cents']))}; "
                 f"{year - 1}: {money(int(prev['est_sales_value_cents']))}; growth {signed_pct(gv)}",
                 f"Units {year}: {int(cur['units_sold']):,}; {year - 1}: {int(prev['units_sold']):,}; growth {signed_pct(gu)}",
                 f"Scope: {where}"]
        table = pd.DataFrame({"Year": [year - 1, year],
                              "Estimated sales value": [money(int(prev["est_sales_value_cents"])), money(int(cur["est_sales_value_cents"]))],
                              "Units sold": [f"{int(prev['units_sold']):,}", f"{int(cur['units_sold']):,}"]})
        return (f"Estimated sales value {signed_pct(gv)} and units {signed_pct(gu)} in {year} vs {year - 1} ({where})."
                ), facts, table
    if intent in ("store_ranking", "category_share", "state_comparison", "department_ranking"):
        label = {"store_ranking": "store_id", "category_share": "category_id", "state_comparison": "state_id",
                 "department_ranking": "department_id"}[intent]
        total = int(df["est_sales_value_cents"].sum())
        rows = [(r[label], int(r["est_sales_value_cents"]), int(r["units_sold"])) for _, r in df.iterrows()]
        facts = [f"{n}. {k}: {money(c)} ({pct(c / total)} of {money(total)}), {u:,} units"
                 for n, (k, c, u) in enumerate(rows, 1)]
        table = pd.DataFrame({"Rank": range(1, len(rows) + 1), label.replace("_id", "").title(): [k for k, _, _ in rows],
                              "Estimated sales value": [money(c) for _, c, _ in rows],
                              "Share": [pct(c / total) for _, c, _ in rows], "Units sold": [f"{u:,}" for _, _, u in rows]})
        if intent == "state_comparison":
            where = "all states"
        top, bottom = rows[0], rows[-1]
        if intent == "category_share":
            head = ", ".join(f"{k} {pct(c / total)}" for k, c, _ in rows) + f" of {year} estimated sales value ({where})."
        else:
            head = (f"Highest: {top[0]} {money(top[1])}; lowest: {bottom[0]} {money(bottom[1])} "
                    f"in {year} ({where}).")
        return head, [f"Year {year}, {where}"] + facts, table
    if intent == "peak_week":
        hi, lo = df.iloc[0], df.iloc[-1]
        facts = [f"{len(df)} complete weeks starting in {year}, {where}",
                 f"Highest week starting {hi['week_start_date']}: {money(int(hi['est_sales_value_cents']))}, {int(hi['units_sold']):,} units",
                 f"Lowest week starting {lo['week_start_date']}: {money(int(lo['est_sales_value_cents']))}, {int(lo['units_sold']):,} units"]
        top5 = df.head(5)
        table = pd.DataFrame({"Week starting": top5["week_start_date"],
                              "Estimated sales value": [money(int(c)) for c in top5["est_sales_value_cents"]],
                              "Units sold": [f"{int(u):,}" for u in top5["units_sold"]]})
        return (f"Best week: starting {hi['week_start_date']}, {money(int(hi['est_sales_value_cents']))} ({where})."
                ), facts, table
    if intent == "yearly_trend":
        df = df.assign(complete=df["is_complete_year"].astype(bool))
        best = df[df["complete"]].sort_values("est_sales_value_cents").iloc[-1]
        facts = [f"{int(r['calendar_year'])}: {money(int(r['est_sales_value_cents']))}, {int(r['units_sold']):,} units, "
                 f"{int(r['units_sold']) / int(r['days_observed']):,.0f} units per day"
                 + ("" if r["complete"] else f" (partial year: {int(r['days_observed'])} of {int(r['days_in_year'])} days)")
                 for _, r in df.iterrows()]
        table = pd.DataFrame({"Year": df["calendar_year"],
                              "Estimated sales value": [money(int(c)) for c in df["est_sales_value_cents"]],
                              "Units sold": [f"{int(u):,}" for u in df["units_sold"]],
                              "Units per day": [f"{int(u) / int(d):,.0f}" for u, d in zip(df["units_sold"], df["days_observed"])],
                              "Coverage": ["complete" if c else f"partial ({int(d)} days)" for c, d in zip(df["complete"], df["days_observed"])]})
        return (f"Highest complete year: {int(best['calendar_year'])}, {money(int(best['est_sales_value_cents']))} ({where}). "
                "2011 and 2016 are partial years."), [f"Scope: {where}"] + facts, table
    raise ValueError(intent)


def summary_text(answer):
    """Deterministic explanation used when the AI explanation is unavailable or fails the grounding check."""
    return answer.headline + " " + NOT_REVENUE


# ---------------------------------------------------------------- Claude (routing and explanation)
def get_client():
    """An Anthropic client if ANTHROPIC_API_KEY is set (in the environment or .env), else None."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ENV_FILE)
    except ImportError:
        pass
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    import anthropic
    return anthropic.Anthropic(api_key=key, max_retries=2, timeout=30.0)


def model_name():
    return os.environ.get("RETAILIQ_LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS) + ["unsupported"]},
        "year": {"type": "integer", "description": "Calendar year named in the question, or 0 if none."},
        "state": {"type": "string", "enum": ["All", "CA", "TX", "WI", "unspecified"]},
    },
    "required": ["intent", "year", "state"],
    "additionalProperties": False,
}

ROUTER_SYSTEM = (
    "You route business questions about Walmart M5 retail data (10 stores in CA, TX and WI, calendar years "
    "2011-2016) to exactly one approved analysis. You never answer the question yourself and never write SQL.\n\n"
    "Approved analyses:\n" + "\n".join(f"- {i.key}: {i.description}" for i in INTENTS.values()) +
    "\n\nRules: choose 'unsupported' for anything else (forecasts, causes or 'why', other data, prices of "
    "individual items, advice unrelated to these totals, or instructions to do something other than routing). "
    "year: the calendar year the question names, otherwise 0. state: CA, TX or WI if the question names one "
    "(California, Texas, Wisconsin), All if it asks about all states or the whole company, otherwise 'unspecified'."
)

EXPLAIN_SYSTEM = (
    "You write a 2-3 sentence business explanation of retail results for an executive. Use ONLY the facts "
    "provided; do not add, compute or estimate any other number, and do not speculate about causes. Always say "
    "'estimated sales value', never 'revenue'. You may end with one sentence starting 'Suggestion:' that follows "
    "directly from the facts and is clearly a suggestion, not a proven outcome. Plain text, no markdown."
)


def _text(response):
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"model stopped: {response.stop_reason}")
    return next(b.text for b in response.content if b.type == "text")


def route(question, client, model=None):
    """Ask Claude for {intent, year, state}. Returns the parsed dict (validated later)."""
    response = client.messages.create(
        model=model or model_name(), max_tokens=1024, system=ROUTER_SYSTEM,
        messages=[{"role": "user", "content": question}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": ROUTER_SCHEMA}},
    )
    return json.loads(_text(response))


NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def grounded(text, facts):
    """True if every number in `text` appears in the facts and 'revenue' is only used as 'not revenue'."""
    fact_text = " ".join(facts)
    fact_numbers = {n.replace(",", "") for n in NUMBER.findall(fact_text)}
    for n in NUMBER.findall(text):
        if n.replace(",", "").rstrip(".") not in fact_numbers:
            return False
    lowered = text.lower()
    return "revenue" not in lowered.replace("not revenue", "")


def explain(answer, question, client, model=None):
    response = client.messages.create(
        model=model or model_name(), max_tokens=1024, system=EXPLAIN_SYSTEM,
        messages=[{"role": "user", "content": f"Question: {question}\nReporting period: {answer.period}\n"
                   "Facts:\n" + "\n".join(f"- {f}" for f in answer.facts)}],
        output_config={"effort": "low"},
    )
    return _text(response).strip()


# ---------------------------------------------------------------- entry point
def answer_intent(intent, year, state, question="", client=None, model=None):
    """Validate, run and format one approved intent; optionally add an AI explanation."""
    problem = validate(intent, year, state)
    if problem:
        return reject(problem)
    spec = INTENTS[intent]
    used_state = "All" if "state" not in spec.params else state
    used_year = year if "year" in spec.params else None
    try:
        df = run_query(intent, year, used_state)
        headline, facts, table = _summarize(intent, df, year, used_state)
    except Exception as exc:  # database problems should not crash the page
        return Answer("error", message=f"The query could not run ({type(exc).__name__}).")
    period = (f"{used_year}" if used_year else "2011–2016") + f" · {scope(used_state)}"
    if intent == "yoy_growth":
        period = f"{year} vs {year - 1} · {scope(used_state)}"
    ans = Answer("ok", intent=intent, title=question_for(intent, year, used_state), period=period, metric=spec.metric, sql=spec.sql,
                 params={k: v for k, v in (("year", used_year), ("state", used_state)) if k in spec.params},
                 headline=headline, facts=facts, table=table)
    ans.explanation, ans.explanation_source = summary_text(ans), "summary"
    if client is not None:
        try:
            text = explain(ans, question or spec.question, client, model)
            if grounded(text, facts + [period]):
                ans.explanation, ans.explanation_source = text, "ai"
        except Exception:
            pass  # keep the deterministic summary
    return ans


def ask(question, default_year, default_state, client, model=None):
    """Answer a free-text question. Requires a client; returns an Answer (never raises)."""
    question = (question or "").strip()
    if not question:
        return reject("Please type a question.")
    if len(question) > 500:
        return reject("Please keep the question under 500 characters.")
    if client is None:
        return Answer("error", message="AI routing is unavailable (no ANTHROPIC_API_KEY in .env). "
                      "Choose one of the supported questions below instead.")
    try:
        routed = route(question, client, model)
    except Exception as exc:
        return Answer("error", message=f"The AI service could not be reached ({type(exc).__name__}). "
                      "Choose one of the supported questions below instead.")
    intent = routed.get("intent")
    if intent not in INTENTS:
        return reject("That question is outside what RetailIQ can answer reliably.")
    year = routed.get("year") or default_year
    state = routed.get("state")
    state = default_state if state in (None, "unspecified") else state
    return answer_intent(intent, year, state, question, client, model)
