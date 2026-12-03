"""Plotly figures and number formatting for the RetailIQ dashboard.

Pure functions: DataFrames from app/data.py in, Plotly figures or strings out (no database access,
no Streamlit), so they can be tested directly.
"""

import plotly.graph_objects as go

# Colour-blind-safe category colours and neutral state colours (one palette across the app).
CATEGORY_COLORS = {"FOODS": "#0072B2", "HOUSEHOLD": "#E69F00", "HOBBIES": "#009E73"}
STATE_COLORS = {"CA": "#7C6FD8", "TX": "#2BB3A3", "WI": "#D98BB4"}   # mid-tones: readable in light and dark themes
ACCENT = "#F59E0B"      # selected reporting year
BASE_LINE = "#94A3B8"   # all other weeks
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13)


# ---------------------------------------------------------------- number formatting
def usd_short(x):
    """$42.4M, $988.7K, $3.07."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.1f}K"
    return f"${x:,.2f}"


def usd_exact(x):
    return f"${x:,.2f}"


def count_short(x):
    """13.8M, 37,810."""
    return f"{x / 1e6:,.1f}M" if abs(x) >= 1e6 else f"{x:,.0f}"


def pct_change(p):
    """'+12.0%' / '-0.4%' (rounded half away from zero like the KPI controls)."""
    return f"{'+' if p >= 0 else '-'}{abs(p) * 100:.1f}%"


def _layout(fig, title, height):
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16)),
        height=height, font=FONT, margin=dict(l=8, r=16, t=56, b=8),
        hoverlabel=dict(font=FONT), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------- charts
def weekly_trend_figure(weekly, year):
    """Line of weekly estimated sales value; weeks starting in `year` overlaid in the accent colour.

    The grey line covers every complete week, so it never jumps across the highlighted year.
    """
    hover = ("Week starting %{x|%d %b %Y}<br>Estimated sales value: %{y:$,.0f}"
             "<br>Units sold: %{customdata:,}<extra></extra>")
    sel = weekly[weekly["week_start_date"].dt.year == year]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=weekly["week_start_date"], y=weekly["est_sales_value"], customdata=weekly["units_sold"],
        mode="lines", name="All weeks", line=dict(color=BASE_LINE, width=1.5), hovertemplate=hover))
    fig.add_trace(go.Scatter(
        x=sel["week_start_date"], y=sel["est_sales_value"], customdata=sel["units_sold"],
        mode="lines", name=f"Weeks starting in {year}", line=dict(color=ACCENT, width=2.5),
        hovertemplate=hover))
    fig.update_yaxes(title="Estimated sales value per week", tickprefix="$", tickformat="~s",
                     rangemode="tozero", gridcolor="rgba(148,163,184,0.25)")
    fig.update_xaxes(title=None, showgrid=False)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    return _layout(fig, "Weekly estimated sales value", 380)


def category_figure(categories):
    """Horizontal bars: estimated sales value by category with its share of the selected total."""
    df = categories.sort_values("est_sales_value")
    labels = [f"{usd_short(v)} · {s:.1f}%" for v, s in zip(df["est_sales_value"], df["share_pct"])]
    fig = go.Figure(go.Bar(
        x=df["est_sales_value"], y=df["category_id"], orientation="h",
        marker_color=[CATEGORY_COLORS[c] for c in df["category_id"]],
        text=labels, textposition="auto", cliponaxis=False,
        customdata=df[["share_pct", "units_sold"]],
        hovertemplate=("%{y}<br>Estimated sales value: %{x:$,.2f}<br>Share: %{customdata[0]:.1f}%"
                       "<br>Units sold: %{customdata[1]:,}<extra></extra>")))
    fig.update_xaxes(title="Estimated sales value", tickprefix="$", tickformat="~s",
                     gridcolor="rgba(148,163,184,0.25)")
    fig.update_yaxes(title=None)
    return _layout(fig, "Category contribution", 330)


def store_figure(stores):
    """Horizontal bars ranked by estimated sales value (highest at the top), coloured by state."""
    df = stores.sort_values("est_sales_value")
    fig = go.Figure()
    for state, color in STATE_COLORS.items():
        part = df[df["state_id"] == state]
        if part.empty:
            continue
        fig.add_trace(go.Bar(
            x=part["est_sales_value"], y=part["store_id"], orientation="h", name=state,
            marker_color=color, text=[usd_short(v) for v in part["est_sales_value"]],
            textposition="auto", cliponaxis=False, customdata=part[["rank", "units_sold"]],
            hovertemplate=("%{y} (" + state + ") · rank %{customdata[0]}<br>"
                           "Estimated sales value: %{x:$,.2f}<br>Units sold: %{customdata[1]:,}<extra></extra>")))
    fig.update_yaxes(categoryorder="array", categoryarray=list(df["store_id"]), title=None)
    fig.update_xaxes(title="Estimated sales value", tickprefix="$", tickformat="~s",
                     gridcolor="rgba(148,163,184,0.25)")
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", yanchor="bottom", y=1.0,
                                                     xanchor="right", x=1, title=None))
    return _layout(fig, "Store performance", 330)
