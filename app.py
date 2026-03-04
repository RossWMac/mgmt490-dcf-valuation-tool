"""
app.py
------
Streamlit-based DCF Valuation Tool.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

from data_fetcher import get_financial_data
from dcf_engine import run_dcf, compute_wacc
from sensitivity import build_sensitivity_table, plot_sensitivity_heatmap


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="DCF Valuation Tool",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  /* Global */
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Sidebar */
  [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
      border-right: 1px solid #30363d;
  }
  [data-testid="stSidebar"] * { color: #e6edf3 !important; }

  /* Main background */
  .stApp { background-color: #0d1117; color: #e6edf3; }

  /* Metric cards */
  .metric-card {
      background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
      border: 1px solid #30363d;
      border-radius: 12px;
      padding: 20px 24px;
      text-align: center;
      transition: transform 0.2s ease, box-shadow 0.2s ease;
  }
  .metric-card:hover {
      transform: translateY(-2px);
      box-shadow: 0 8px 24px rgba(0,0,0,0.4);
  }
  .metric-label {
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #8b949e;
      margin-bottom: 6px;
  }
  .metric-value {
      font-size: 28px;
      font-weight: 700;
      color: #e6edf3;
      line-height: 1.1;
  }
  .metric-sub {
      font-size: 13px;
      margin-top: 4px;
  }

  /* Section headers */
  .section-header {
      font-size: 18px;
      font-weight: 600;
      color: #58a6ff;
      border-bottom: 1px solid #21262d;
      padding-bottom: 8px;
      margin-bottom: 16px;
      letter-spacing: 0.02em;
  }

  /* Company header */
  .company-header {
      background: linear-gradient(135deg, #161b22, #1c2128);
      border: 1px solid #30363d;
      border-radius: 16px;
      padding: 24px 32px;
      margin-bottom: 24px;
  }
  .company-name { font-size: 28px; font-weight: 700; color: #e6edf3; }
  .company-sub  { font-size: 14px; color: #8b949e; margin-top: 4px; }

  /* Badges */
  .badge {
      display: inline-block;
      background: #21262d;
      border: 1px solid #30363d;
      border-radius: 20px;
      padding: 2px 12px;
      font-size: 12px;
      color: #8b949e;
      margin-right: 6px;
  }

  /* Upside indicator */
  .upside-positive { color: #3fb950; font-weight: 700; }
  .upside-negative { color: #f85149; font-weight: 700; }

  /* Data table */
  .financials-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
  }
  .financials-table th {
      background: #21262d;
      color: #8b949e;
      padding: 10px 16px;
      text-align: left;
      font-weight: 500;
      text-transform: uppercase;
      font-size: 11px;
      letter-spacing: 0.06em;
  }
  .financials-table td {
      padding: 10px 16px;
      border-bottom: 1px solid #21262d;
      color: #e6edf3;
  }
  .financials-table tr:hover td { background: #1c2128; }

  /* Plotly chart container */
  .stPlotlyChart { border-radius: 12px; overflow: hidden; }

  /* Streamlit default overrides */
  div[data-testid="stMarkdownContainer"] p { color: #e6edf3; }
  .stSlider > label { color: #c9d1d9 !important; }
  .stSelectbox > label { color: #c9d1d9 !important; }
  .stTextInput > label { color: #c9d1d9 !important; }
  div[data-baseweb="input"] { background: #21262d !important; border-color: #30363d !important; }
  div[data-baseweb="input"] input { color: #e6edf3 !important; }
  .stButton > button {
      background: linear-gradient(135deg, #238636, #2ea043);
      color: white;
      border: none;
      border-radius: 8px;
      font-weight: 600;
      padding: 10px 24px;
      width: 100%;
      transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.88; }
  div[data-testid="stExpander"] { background: #161b22; border: 1px solid #30363d; border-radius: 10px; }
  .streamlit-expanderHeader { color: #58a6ff !important; font-weight: 600; }
</style>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def fmt_millions(val: float, currency: str = "USD") -> str:
    """Format a dollar value in millions or billions."""
    symbol = "$" if currency == "USD" else currency + " "
    if val is None:
        return "N/A"
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1e12:
        return f"{sign}{symbol}{abs_val/1e12:.2f}T"
    if abs_val >= 1e9:
        return f"{sign}{symbol}{abs_val/1e9:.2f}B"
    if abs_val >= 1e6:
        return f"{sign}{symbol}{abs_val/1e6:.2f}M"
    return f"{sign}{symbol}{abs_val:,.0f}"


def upside_html(pct: float) -> str:
    if pct is None:
        return "<span>N/A</span>"
    css = "upside-positive" if pct >= 0 else "upside-negative"
    arrow = "▲" if pct >= 0 else "▼"
    return f'<span class="{css}">{arrow} {abs(pct):.1f}%</span>'


# ═══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════════════════════════
if "fin_data" not in st.session_state:
    st.session_state.fin_data = None
if "auto_wacc" not in st.session_state:
    st.session_state.auto_wacc = 0.09


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📈 DCF Valuation Tool")
    st.markdown("---")

    # ── Ticker Input ──────────────────────────────────────────────────────────
    st.markdown("### 🔍 Stock Lookup")
    ticker_input = st.text_input(
        "Enter Ticker Symbol",
        value="AAPL",
        placeholder="e.g. AAPL, MSFT, JNJ",
        help="Enter any valid US stock ticker symbol",
    ).strip().upper()

    fetch_btn = st.button("📥  Fetch Financial Data", key="fetch")

    if fetch_btn and ticker_input:
        with st.spinner(f"Fetching data for {ticker_input}…"):
            try:
                data = get_financial_data(ticker_input)
                st.session_state.fin_data = data
                # Auto-compute WACC from fetched data
                auto = compute_wacc(
                    beta=data["beta"],
                    tax_rate=data["tax_rate"],
                    total_debt=data["total_debt"],
                    market_cap=data["market_cap"],
                )
                st.session_state.auto_wacc = round(auto, 4)
                st.success(f"✅ Loaded {data['company_name']}")
            except Exception as e:
                st.error(f"❌ Error fetching data: {e}")

    st.markdown("---")

    # ── Assumptions (only shown after data loaded) ─────────────────────────
    if st.session_state.fin_data:
        fin = st.session_state.fin_data
        st.markdown("### ⚙️ Model Assumptions")

        wacc = st.slider(
            "WACC (%)",
            min_value=4.0, max_value=25.0,
            value=round(st.session_state.auto_wacc * 100, 1),
            step=0.1,
            format="%.1f%%",
            help="Weighted Average Cost of Capital",
        ) / 100

        growth_rate = st.slider(
            "Near-Term FCF Growth (%)",
            min_value=-10.0, max_value=50.0,
            value=round(max(min(fin.get("revenue_growth_3y", 0.05) * 100, 50.0), -10.0), 1),
            step=0.5,
            format="%.1f%%",
            help="Annual FCF growth rate over the projection horizon",
        ) / 100

        years = st.selectbox(
            "Projection Horizon",
            options=[5, 10],
            index=0,
            help="Number of years to project Free Cash Flows",
        )

        st.markdown("**Terminal Value Method**")
        tv_method = st.radio(
            "Terminal Value Method",
            options=["Gordon Growth Model", "EV/EBITDA Exit Multiple"],
            index=0,
            label_visibility="collapsed",
        )
        terminal_method = "gordon" if tv_method == "Gordon Growth Model" else "multiple"

        if terminal_method == "gordon":
            terminal_growth = st.slider(
                "Terminal Growth Rate (%)",
                min_value=0.5, max_value=5.0,
                value=2.5, step=0.1,
                format="%.1f%%",
                help="Long-run perpetuity growth rate (must be < WACC)",
            ) / 100
            exit_multiple = 12.0
        else:
            exit_multiple = st.slider(
                "EV/EBITDA Exit Multiple",
                min_value=3.0, max_value=30.0,
                value=12.0, step=0.5,
                format="%.1fx",
                help="Terminal year EV/EBITDA multiple",
            )
            terminal_growth = 0.025

        margin_of_safety = st.slider(
            "Margin of Safety (%)",
            min_value=0, max_value=50,
            value=20, step=5,
            format="%d%%",
            help="Discount applied to intrinsic value for safety buffer",
        ) / 100

        st.markdown("---")
        st.markdown("### 📊 Sensitivity Grid")
        sens_wacc_steps = st.slider("WACC rows", 5, 9, 7, step=2)
        sens_tv_steps   = st.slider("Terminal cols", 5, 9, 7, step=2)

    else:
        st.info("Enter a ticker and click **Fetch** to begin.")
        # defaults so the page doesn't crash before fetch
        wacc = 0.09
        growth_rate = 0.05
        years = 5
        terminal_method = "gordon"
        terminal_growth = 0.025
        exit_multiple = 12.0
        margin_of_safety = 0.20
        sens_wacc_steps = 7
        sens_tv_steps = 7


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN PANEL
# ═══════════════════════════════════════════════════════════════════════════════
if not st.session_state.fin_data:
    # ── Landing / Welcome ──────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 80px 0 40px 0;">
        <div style="font-size:64px;">📈</div>
        <h1 style="font-size:36px; font-weight:700; color:#e6edf3; margin-bottom:8px;">
            DCF Corporate Valuation Tool
        </h1>
        <p style="font-size:18px; color:#8b949e; max-width:520px; margin:0 auto 24px auto;">
            Enter any stock ticker in the sidebar to instantly retrieve live
            financial data, run a DCF model, and explore a sensitivity analysis.
        </p>
        <div style="display:flex; justify-content:center; gap:16px; flex-wrap:wrap; margin-top:32px;">
    """, unsafe_allow_html=True)

    # Feature cards
    features = [
        ("🌐", "Live Data", "Pulls revenue, FCF, EBITDA, debt, and more via Yahoo Finance"),
        ("⚙️", "Adjustable Inputs", "Tune WACC, growth rate, terminal method, and MoS in real-time"),
        ("🎯", "DCF Engine", "Full WACC-based DCF with Gordon Growth or Exit Multiple TV"),
        ("🔥", "Sensitivity Grid", "2-D heatmap showing intrinsic value across assumption ranges"),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, features):
        col.markdown(f"""
        <div class="metric-card" style="text-align:left;">
            <div style="font-size:28px; margin-bottom:8px;">{icon}</div>
            <div style="font-size:15px; font-weight:600; color:#58a6ff; margin-bottom:6px;">{title}</div>
            <div style="font-size:13px; color:#8b949e;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div></div>", unsafe_allow_html=True)
    st.stop()

# ── Data is loaded ────────────────────────────────────────────────────────────
fin = st.session_state.fin_data

# Run DCF
dcf = run_dcf(
    fin,
    wacc=wacc,
    growth_rate=growth_rate,
    terminal_method=terminal_method,
    terminal_growth=terminal_growth,
    exit_multiple=exit_multiple,
    years=years,
    margin_of_safety=margin_of_safety,
)


# ── Company Header ────────────────────────────────────────────────────────────
price_color = "#3fb950" if fin["current_price"] <= dcf["intrinsic_value_per_share"] else "#f85149"
st.markdown(f"""
<div class="company-header">
    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px;">
        <div>
            <div class="company-name">{fin['company_name']}</div>
            <div class="company-sub">
                <span class="badge">{fin['ticker']}</span>
                <span class="badge">{fin['sector']}</span>
                <span class="badge">{fin['industry']}</span>
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:13px; color:#8b949e;">Current Market Price</div>
            <div style="font-size:36px; font-weight:700; color:{price_color};">
                ${fin['current_price']:,.2f}
            </div>
            <div style="font-size:13px; color:#8b949e;">{fin['currency']}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Key Financials ────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Key Financials (TTM)</div>', unsafe_allow_html=True)

fin_rows = [
    ("Revenue",             fin["revenue"],             "Total trailing-twelve-month revenue"),
    ("EBITDA",              fin["ebitda"],               "Earnings before interest, taxes, depreciation & amortization"),
    ("Free Cash Flow",      fin["free_cash_flow"],       "Operating cash flow minus capital expenditures"),
    ("Operating Cash Flow", fin["operating_cash_flow"],  "Cash generated from core operations"),
    ("CapEx",              -fin["capex"],                "Capital expenditures (negative = cash out)"),
    ("Total Debt",          fin["total_debt"],           "Total short + long-term debt"),
    ("Cash & Equivalents",  fin["cash_and_equivalents"], "Cash and liquid assets on balance sheet"),
    ("Net Debt",            fin["net_debt"],             "Total Debt minus Cash"),
]

fin_table_rows = ""
for label, val, tooltip in fin_rows:
    color = "#3fb950" if val >= 0 else "#f85149"
    fin_table_rows += f"""
    <tr>
        <td title="{tooltip}">{label}</td>
        <td style="color:{color}; text-align:right; font-family:monospace;">
            {fmt_millions(val, fin['currency'])}
        </td>
    </tr>"""

col_fin1, col_fin2 = st.columns([1, 1])
with col_fin1:
    st.markdown(f"""
    <table class="financials-table">
        <thead><tr><th>Metric</th><th style="text-align:right;">Value</th></tr></thead>
        <tbody>{fin_table_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

with col_fin2:
    # Beta / growth info card
    growth_hist = fin.get("revenue_growth_3y", 0) or 0
    fcf_margin  = fin.get("fcf_margin") or 0
    risk_data = [
        ("Beta",                 f"{fin['beta']:.2f}",      "Systematic risk vs. market"),
        ("Market Cap",           fmt_millions(fin["market_cap"], fin["currency"]), ""),
        ("Shares Outstanding",   f"{fin['shares_outstanding']/1e6:,.1f}M",  ""),
        ("3Y Revenue CAGR",      f"{growth_hist:.1%}",      "Compound annual revenue growth (historical)"),
        ("FCF Margin",           f"{fcf_margin:.1%}" if fcf_margin else "N/A", "FCF / Revenue"),
        ("Tax Rate (assumed)",   f"{fin['tax_rate']:.0%}",  "Effective corporate tax rate"),
        ("Auto WACC",            f"{st.session_state.auto_wacc:.2%}", "CAPM-derived WACC before your adjustment"),
    ]
    risk_rows = ""
    for label, val, tip in risk_data:
        risk_rows += f'<tr><td title="{tip}">{label}</td><td style="text-align:right; font-family:monospace;">{val}</td></tr>'

    st.markdown(f"""
    <table class="financials-table">
        <thead><tr><th>Metric</th><th style="text-align:right;">Value</th></tr></thead>
        <tbody>{risk_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)


# ── Valuation Results ─────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">💰 DCF Valuation Results</div>', unsafe_allow_html=True)

upside = dcf.get("upside_pct")
upside_str = upside_html(upside)

c1, c2, c3, c4, c5 = st.columns(5)
valuation_cards = [
    (c1, "Enterprise Value",     fmt_millions(dcf["enterprise_value"], fin["currency"]),
     f'PV FCFs: {fmt_millions(dcf["sum_pv_fcfs"], fin["currency"])}', "#58a6ff"),
    (c2, "Net Debt",             fmt_millions(dcf["net_debt"], fin["currency"]),
     "Debt − Cash",              "#8b949e"),
    (c3, "Equity Value",         fmt_millions(dcf["equity_value"], fin["currency"]),
     "EV − Net Debt",            "#e6edf3"),
    (c4, "Intrinsic Value / Sh", f"${dcf['intrinsic_value_per_share']:,.2f}",
     upside_str,                  "#3fb950" if (upside or 0) >= 0 else "#f85149"),
    (c5, "MoS Price",            f"${dcf['margin_of_safety_price']:,.2f}",
     f"At {margin_of_safety:.0%} margin of safety", "#f0883e"),
]

for col, label, value, sub, color in valuation_cards:
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color};">{value}</div>
        <div class="metric-sub" style="color:#8b949e;">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

# Terminal value breakdown
tv_pct = dcf.get("tv_pct_of_ev", 0)
st.markdown(f"""
<div style="background:#161b22; border:1px solid #30363d; border-radius:10px;
            padding:12px 20px; margin-top:16px; font-size:13px; color:#8b949e;">
    <b style="color:#e6edf3;">Model Settings Used:</b>&nbsp;
    WACC = <b style="color:#58a6ff;">{wacc:.2%}</b> &nbsp;|&nbsp;
    Near-term FCF Growth = <b style="color:#58a6ff;">{growth_rate:.1%}</b> &nbsp;|&nbsp;
    Horizon = <b style="color:#58a6ff;">{years} years</b> &nbsp;|&nbsp;
    Terminal Method = <b style="color:#58a6ff;">{tv_method}</b> &nbsp;|&nbsp;
    {"TGR = <b style='color:#58a6ff;'>" + f"{terminal_growth:.1%}" + "</b>" if terminal_method == "gordon"
     else "Exit Multiple = <b style='color:#58a6ff;'>" + f"{exit_multiple:.1f}x" + "</b>"} &nbsp;|&nbsp;
    Terminal Value = <b style="color:#f0883e;">{tv_pct:.1f}% of EV</b>
</div>
""", unsafe_allow_html=True)


# ── FCF Projection Chart ──────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">📊 Free Cash Flow Projections</div>', unsafe_allow_html=True)

proj_df = pd.DataFrame({
    "Year": [f"Year {y}" for y in dcf["years"]],
    "Projected FCF": dcf["projected_fcfs"],
    "PV of FCF":     dcf["pv_fcfs"],
})

fig_bar = go.Figure()
fig_bar.add_trace(go.Bar(
    name="Projected FCF",
    x=proj_df["Year"],
    y=proj_df["Projected FCF"],
    marker_color="#58a6ff",
    marker_line_color="#1f6feb",
    marker_line_width=1,
    opacity=0.85,
    text=[fmt_millions(v, fin["currency"]) for v in proj_df["Projected FCF"]],
    textposition="outside",
))
fig_bar.add_trace(go.Bar(
    name="PV of FCF",
    x=proj_df["Year"],
    y=proj_df["PV of FCF"],
    marker_color="#3fb950",
    marker_line_color="#238636",
    marker_line_width=1,
    opacity=0.85,
    text=[fmt_millions(v, fin["currency"]) for v in proj_df["PV of FCF"]],
    textposition="outside",
))
# Add base FCF line
fig_bar.add_hline(
    y=fin["free_cash_flow"],
    line_dash="dot",
    line_color="#f0883e",
    annotation_text=f"Base FCF: {fmt_millions(fin['free_cash_flow'], fin['currency'])}",
    annotation_position="top right",
    annotation_font_color="#f0883e",
)
fig_bar.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0d1117",
    plot_bgcolor="#0d1117",
    barmode="group",
    title=f"{fin['ticker']} — {years}-Year FCF Projection & Present Value",
    xaxis_title="",
    yaxis_title=f"Free Cash Flow ({fin['currency']})",
    legend=dict(
        orientation="h", y=1.02, x=0,
        bgcolor="rgba(0,0,0,0)", font_color="#e6edf3",
    ),
    font=dict(color="#e6edf3", family="Inter"),
    height=400,
    margin=dict(t=60, b=40, l=60, r=20),
)
st.plotly_chart(fig_bar, use_container_width=True)


# ── Sensitivity Analysis ──────────────────────────────────────────────────────
st.markdown('<div class="section-header">🔥 Sensitivity Analysis</div>', unsafe_allow_html=True)
st.caption(
    "Shows how intrinsic value per share changes across WACC and terminal assumption ranges. "
    "🟢 Green = above current price (undervalued) | 🔴 Red = below (overvalued)"
)

with st.spinner("Computing sensitivity grid…"):
    sens_df = build_sensitivity_table(
        financial_data=fin,
        base_wacc=wacc,
        base_growth_rate=growth_rate,
        terminal_method=terminal_method,
        base_terminal_growth=terminal_growth,
        base_exit_multiple=exit_multiple,
        years=years,
        margin_of_safety=0.0,  # raw values for heatmap
        wacc_steps=sens_wacc_steps,
        tv_steps=sens_tv_steps,
    )

fig_heat = plot_sensitivity_heatmap(
    df=sens_df,
    current_price=fin["current_price"],
    ticker=fin["ticker"],
    terminal_method=terminal_method,
    figsize=(11, 6),
)
st.pyplot(fig_heat)

# Also show the raw sensitivity table
with st.expander("📄 Sensitivity Data Table"):
    formatted_df = sens_df.applymap(lambda v: f"${v:,.2f}")
    st.dataframe(
        formatted_df,
        use_container_width=True,
        height=300,
    )


# ── Valuation Summary Assumptions ──────────────────────────────────────────────
with st.expander("ℹ️ Methodology & Assumptions"):
    st.markdown(f"""
**DCF Model Overview**

| Parameter | Value |
|---|---|
| Base Free Cash Flow | {fmt_millions(fin['free_cash_flow'], fin['currency'])} |
| Short-term Growth Rate | {growth_rate:.2%} per year |
| Projection Horizon | {years} years |
| WACC (discount rate) | {wacc:.2%} |
| Terminal Value Method | {tv_method} |
| {"Terminal Growth Rate" if terminal_method == "gordon" else "EV/EBITDA Multiple"} | {f"{terminal_growth:.2%}" if terminal_method == "gordon" else f"{exit_multiple:.1f}x"} |
| Margin of Safety | {margin_of_safety:.0%} |

**Enterprise Value Breakdown**

| Component | Value | % of EV |
|---|---|---|
| PV of Projected FCFs | {fmt_millions(dcf['sum_pv_fcfs'], fin['currency'])} | {100 - dcf['tv_pct_of_ev']:.1f}% |
| PV of Terminal Value | {fmt_millions(dcf['pv_terminal_value'], fin['currency'])} | {dcf['tv_pct_of_ev']:.1f}% |
| **Enterprise Value** | **{fmt_millions(dcf['enterprise_value'], fin['currency'])}** | 100% |

**WACC Components (Auto-calculated)**

| Component | Value |
|---|---|
| Risk-Free Rate | 4.50% (10-yr US Treasury proxy) |
| Equity Risk Premium | 5.50% |
| Beta | {fin['beta']:.2f} |
| Cost of Equity (CAPM) | {(0.045 + fin['beta'] * 0.055):.2%} |
| Pre-tax Cost of Debt | 5.00% |
| Tax Rate | {fin['tax_rate']:.0%} |
| Auto-calculated WACC | {st.session_state.auto_wacc:.2%} |

> **Disclaimer:** This tool is for educational purposes only. All valuations are estimates based
> on publicly available data and simplified models. This is not investment advice.
    """)


# ═══════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; padding: 40px 0 20px 0; color:#484f58; font-size:12px;">
    DCF Valuation Tool — MGMT 490 Project 1 &nbsp;|&nbsp;
    Data via Yahoo Finance &nbsp;|&nbsp;
    For educational use only
</div>
""", unsafe_allow_html=True)
