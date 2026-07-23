"""
Shared visual theme for the dashboard: a validated categorical palette,
sequential ramp, status colors, and a Plotly template so every chart in
app.py reads as one consistent system rather than ad-hoc colors per chart.

Palette values come from the project's dataviz color system (fixed hue
order, colorblind-validated) — see the "Reference palette" for the source
of truth. Do not reorder CATEGORICAL; the order itself is the CVD-safety
mechanism for adjacent series.
"""

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Fixed-order categorical palette (never cycle / reorder)
CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]

# Single-hue sequential ramp (blue), light -> dark, for magnitude encodings
SEQUENTIAL_BLUE = [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b",
]

# Fixed status roles — never reused as a categorical series color
STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"

FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def build_template() -> go.layout.Template:
    template = go.layout.Template()
    template.layout = go.Layout(
        colorway=CATEGORICAL,
        font=dict(family=FONT_FAMILY, color=INK_SECONDARY, size=13),
        title=dict(font=dict(color=INK_PRIMARY, size=16), x=0.01, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            font=dict(color=INK_SECONDARY, size=12),
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom", y=1.0, xanchor="left", x=0,
        ),
        margin=dict(l=10, r=10, t=62, b=10),
        xaxis=dict(
            gridcolor=GRIDLINE, zerolinecolor=BASELINE, linecolor=BASELINE,
            tickfont=dict(color=INK_MUTED, size=11), title=dict(font=dict(color=INK_SECONDARY)),
        ),
        yaxis=dict(
            gridcolor=GRIDLINE, zerolinecolor=BASELINE, linecolor=BASELINE,
            tickfont=dict(color=INK_MUTED, size=11), title=dict(font=dict(color=INK_SECONDARY)),
        ),
        hoverlabel=dict(
            bgcolor=SURFACE, bordercolor=BASELINE,
            font=dict(family=FONT_FAMILY, color=INK_PRIMARY, size=12),
        ),
        hovermode="x unified",
    )
    return template


def register_template():
    pio.templates["zomato_analytics"] = build_template()
    pio.templates.default = "zomato_analytics"


CARD_CSS = f"""
<style>
.kpi-card {{
    background: {SURFACE};
    border: 1px solid rgba(11,11,11,0.10);
    border-radius: 10px;
    padding: 14px 16px;
    height: 100%;
}}
.kpi-label {{
    color: {INK_MUTED};
    font-size: 12.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 4px;
}}
.kpi-value {{
    color: {INK_PRIMARY};
    font-size: 26px;
    font-weight: 700;
    line-height: 1.15;
}}
.kpi-delta-good {{ color: {STATUS['good']}; font-size: 13px; font-weight: 600; }}
.kpi-delta-bad {{ color: {STATUS['critical']}; font-size: 13px; font-weight: 600; }}
.kpi-sub {{ color: {INK_SECONDARY}; font-size: 12.5px; margin-top: 2px; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid rgba(11,11,11,0.08); }}
</style>
"""


def kpi_card(label: str, value: str, sub: str = "", delta: str = None, delta_good: bool = True) -> str:
    delta_html = ""
    if delta:
        cls = "kpi-delta-good" if delta_good else "kpi-delta-bad"
        arrow = "▲" if delta_good else "▼"
        delta_html = f'<div class="{cls}">{arrow} {delta}</div>'
    # Kept as a single line deliberately: st.markdown runs this through a
    # CommonMark parser first, and a blank line followed by whitespace-indented
    # HTML (e.g. when delta_html is "") gets misread as an indented code block.
    return (
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{delta_html}'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


def inject_base_css():
    st.markdown(CARD_CSS, unsafe_allow_html=True)
