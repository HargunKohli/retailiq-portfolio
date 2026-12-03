"""RetailIQ — Executive Overview (one-page Streamlit app).

Run from the project root:
    .venv/bin/streamlit run app/streamlit_app.py

All figures come from app/data.py (read-only queries on the validated SQLite reporting views).
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import charts  # noqa: E402
import copilot  # noqa: E402
import data  # noqa: E402

st.set_page_config(page_title="RetailIQ · Executive Overview", page_icon="📊", layout="wide")

NOT_REVENUE = ("Estimated sales value = units sold × weekly listed shelf price. It is an estimate, "
               "**not revenue**: it excludes checkout discounts, returns, taxes and other adjustments.")


# ---------------------------------------------------------------- cached data access (DB is static)
@st.cache_data(show_spinner=False)
def load_coverage():
    return data.year_coverage()


@st.cache_data(show_spinner=False)
def load_kpis(year, state):
    return data.kpis(year, state)


@st.cache_data(show_spinner=False)
def load_weekly(state):
    return data.weekly_trend(state)


@st.cache_data(show_spinner=False)
def load_categories(year, state):
    return data.category_contribution(year, state)


@st.cache_data(show_spinner=False)
def load_stores(year, state):
    return data.store_performance(year, state)


# ---------------------------------------------------------------- page sections
def header():
    st.title("RetailIQ · Executive Overview")
    st.caption("Walmart M5 sales history · 10 stores in California, Texas and Wisconsin · "
               "29 Jan 2011 – 22 May 2016 · 66,927,173 units · $191,577,546.04 estimated sales value")


def filters(coverage):
    complete = dict(zip(coverage["calendar_year"], coverage["is_complete_year"]))
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    with left:
        year = st.segmented_control(
            "Reporting year", list(data.YEARS), default=2015, required=True, key="year", wrap=True,
            format_func=lambda y: f"{y}" if complete[y] else f"{y}*",
            help="* Partial calendar year (2011 starts 29 Jan; 2016 ends 22 May).")
    with right:
        state = st.segmented_control(
            "State", list(data.STATES), default="All", required=True, key="state", wrap=True,
            format_func=lambda s: "All states" if s == "All" else s)
    return year, state


def coverage_note(k):
    period = "all states" if k["state"] == "All" else k["state"]
    if k["is_complete_year"]:
        st.caption(f"**{k['year']}** · {period} · complete calendar year "
                   f"({k['days_observed']} of {k['days_in_year']} days).")
    else:
        st.warning(f"**{k['year']} is a partial year:** {k['days_observed']} of {k['days_in_year']} days "
                   f"observed. Totals are not comparable with complete years, so no growth figures are shown. "
                   f"Average daily units uses observed days only.", icon="⚠️")


def card(label, value, delta, detail, help_text=None):
    """One KPI card: full label (wraps on narrow screens), value, optional growth, detail line."""
    with st.container(border=True, height="stretch"):
        st.markdown(f"**{label}**", help=help_text)
        st.metric(label, value, delta, label_visibility="collapsed")
        st.caption(detail)


def kpi_cards(k):
    prev = k["year"] - 1
    if k["yoy_est_sales_value_pct"] is None:
        note = ("No growth figure: " + ("partial year." if not k["is_complete_year"]
                                         else f"{prev} is a partial year."))
        d_value = d_units = None
    else:
        note = None
        d_value = f"{charts.pct_change(k['yoy_est_sales_value_pct'])} vs {prev}"
        d_units = f"{charts.pct_change(k['yoy_units_pct'])} vs {prev}"
    cols = st.columns(4)
    with cols[0]:
        card("Estimated Product Sales Value", charts.usd_short(k["est_sales_value"]), d_value,
             f"{charts.usd_exact(k['est_sales_value'])} · not revenue",
             "Units × weekly listed price. An estimate, not revenue.")
    with cols[1]:
        card("Units Sold", charts.count_short(k["units_sold"]), d_units, f"{k['units_sold']:,} units")
    with cols[2]:
        card("Average Daily Units", f"{k['avg_daily_units']:,.0f}", None,
             f"per observed day · {k['days_observed']} days",
             "Units sold ÷ days observed in the selected year (all selected stores together).")
    with cols[3]:
        card("Estimated Sales Value per Unit", f"${k['est_value_per_unit']:,.2f}", None,
             "avg listed price per unit sold",
             "Estimated sales value ÷ units: the units-weighted average listed price. "
             "It changes with product mix.")
    if note:
        st.caption(note)


def charts_section(year, state):
    weekly = load_weekly(state)
    st.plotly_chart(charts.weekly_trend_figure(weekly, year), width="stretch")
    scope = "all states" if state == "All" else state
    st.caption(f"{len(weekly)} complete weeks, {scope}. Highlighted: weeks starting in {year}. "
               "The final partial week (21–22 May 2016, 2 days) is excluded.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.category_figure(load_categories(year, state)), width="stretch")
        st.caption(f"Share of {year} estimated sales value, {scope}.")
    with right:
        st.plotly_chart(charts.store_figure(load_stores(year, state)), width="stretch")
        st.caption(f"Stores ranked by {year} estimated sales value, {scope}.")


@st.cache_resource(show_spinner=False)
def llm_client():
    return copilot.get_client()


def show_answer(ans):
    if ans.status == "rejected":
        st.info(ans.message)
        return
    if ans.status == "error":
        st.warning(ans.message)
        return
    st.markdown(f"**{ans.headline}**")
    if ans.explanation_source == "ai":
        st.write(ans.explanation)
        source = "AI explanation from the query results only"
    else:  # no AI explanation: show the key facts instead of repeating the headline
        st.markdown("\n".join(f"- {f}" for f in ans.facts[:6]))
        source = "Key facts from the query results (estimated sales value is an estimate, not revenue)"
    st.caption(f"{source} · Reporting period: {ans.period}")
    with st.expander("How this was answered: metric, SQL and result"):
        st.markdown(f"**Question type:** {ans.title}  \n**Reporting period:** {ans.period}  \n"
                    f"**Metric:** {ans.metric}")
        st.code(ans.sql, language="sql")
        st.caption("Parameters: " + ", ".join(f"{k} = {v}" for k, v in ans.params.items()) +
                   " · read-only query on the validated SQLite views")
        st.dataframe(ans.table, hide_index=True, width="stretch")


def copilot_section(year, state):
    st.divider()
    st.subheader("Ask RetailIQ")
    client = llm_client()
    st.caption("A constrained AI copilot: it answers only the supported questions below, using approved "
               "read-only SQL. Numbers are computed by the database, not by the AI. If a question does not "
               f"name a year or state, the dashboard selection is used ({year}, {'all states' if state == 'All' else state})."
               + ("" if client else " AI routing is off (no API key), so choose a supported question."))
    with st.form("copilot_form", clear_on_submit=False, border=False):
        question = st.text_input("Your question", placeholder="e.g. Which stores led in Texas in 2014?",
                                 disabled=client is None, key="copilot_question")
        asked = st.form_submit_button("Ask", disabled=client is None)
    if asked:
        with st.spinner("Answering…"):
            st.session_state["copilot_answer"] = copilot.ask(question, year, state, client)
    with st.expander("Supported questions (click to run with the current filters)"):
        for key in copilot.INTENTS:
            label = copilot.question_for(key, year, state)
            if st.button(label, key=f"q_{key}"):
                with st.spinner("Answering…"):
                    st.session_state["copilot_answer"] = copilot.answer_intent(key, year, state, label, client)
    if "copilot_answer" in st.session_state:
        show_answer(st.session_state["copilot_answer"])


def footer():
    st.divider()
    st.caption(NOT_REVENUE + " Comparisons are descriptive, not causal. "
               "Source: Walmart M5 Forecasting competition data (Kaggle), validated and reconciled in SQLite.")


# ---------------------------------------------------------------- main
def main():
    header()
    if not data.DB_PATH.exists():
        st.error(f"Database not found at `{data.DB_PATH}`. Build it first with the project's data "
                 "pipeline (see the README); the dashboard only reads it.")
        st.stop()
    try:
        coverage = load_coverage()
        year, state = filters(coverage)
        k = load_kpis(year, state)
        coverage_note(k)
        kpi_cards(k)
        st.space("small")
        charts_section(year, state)
        copilot_section(year, state)
        footer()
    except Exception as exc:  # show a clear message instead of a stack trace
        st.error(f"The dashboard could not load its data ({type(exc).__name__}: {exc}).")
        st.stop()


main()
