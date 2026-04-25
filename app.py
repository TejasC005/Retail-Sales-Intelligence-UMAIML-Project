"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          RETAIL SALES INTELLIGENCE DASHBOARD  ·  app.py                     ║
║          Premium Gradio UI  |  Dark Theme  |  Interactive Analytics          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import logging
import joblib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import gradio as gr

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  [%(levelname)s]  %(message)s")
log = logging.getLogger("RetailDashboard")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  (must match retail_intelligence.py outputs)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join("outputs", "retail_model.pkl")
DATA_PATH   = os.path.join("outputs", "processed_retail.csv")
RFM_PATH    = os.path.join("outputs", "rfm_segments.csv")
PARETO_PATH = os.path.join("outputs", "pareto_products.csv")
CHARTS_DIR  = "charts"

PALETTE = ["#00F5D4", "#FE6D73", "#FFCB77", "#4ECDC4", "#1A535C", "#A8DADC"]

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#0D1117",
    plot_bgcolor="#161B22",
    font=dict(color="#C9D1D9", family="IBM Plex Mono, monospace"),
    margin=dict(l=20, r=20, t=50, b=20),
)

# ─────────────────────────────────────────────────────────────────────────────
# ASSET LOADER
# ─────────────────────────────────────────────────────────────────────────────
class AssetLoader:
    """Lazy-loads model and datasets once; returns cached copies thereafter."""

    _model = None
    _df    = None
    _rfm   = None
    _pareto = None

    @classmethod
    def model(cls):
        if cls._model is None:
            if os.path.exists(MODEL_PATH):
                cls._model = joblib.load(MODEL_PATH)
                log.info("Model loaded from '%s'", MODEL_PATH)
            else:
                log.warning("Model file not found at '%s'", MODEL_PATH)
        return cls._model

    @classmethod
    def df(cls):
        if cls._df is None and os.path.exists(DATA_PATH):
            cls._df = pd.read_csv(DATA_PATH, low_memory=False)
            log.info("Dataset loaded: %s rows", len(cls._df))
        return cls._df

    @classmethod
    def rfm(cls):
        if cls._rfm is None and os.path.exists(RFM_PATH):
            cls._rfm = pd.read_csv(RFM_PATH)
        return cls._rfm

    @classmethod
    def pareto(cls):
        if cls._pareto is None and os.path.exists(PARETO_PATH):
            cls._pareto = pd.read_csv(PARETO_PATH)
        return cls._pareto


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: empty figure with message
# ─────────────────────────────────────────────────────────────────────────────
def _empty_fig(msg: str = "Run retail_intelligence.py first to generate data."):
    fig = go.Figure()
    fig.add_annotation(text=msg, xref="paper", yref="paper",
                       x=0.5, y=0.5, showarrow=False,
                       font=dict(size=14, color="#8B949E"))
    fig.update_layout(**PLOTLY_THEME, xaxis_visible=False, yaxis_visible=False)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: SALES PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_LIST = [
    "UNITED KINGDOM", "GERMANY", "FRANCE", "EIRE", "NETHERLANDS",
    "SPAIN", "AUSTRALIA", "BELGIUM", "SWITZERLAND", "PORTUGAL",
    "ITALY", "FINLAND", "DENMARK", "NORWAY", "SWEDEN",
    "SINGAPORE", "USA", "JAPAN", "OTHER",
]

COUNTRY_ENC = {c: i for i, c in enumerate(COUNTRY_LIST)}

def predict_revenue(quantity: float, unit_price: float,
                    month: int, hour: int,
                    basket_size: float, country: str) -> tuple:
    model = AssetLoader.model()
    if model is None:
        return (
            "️ Model not loaded. Run retail_intelligence.py first.",
            _empty_fig("Model unavailable"),
        )

    country_enc = COUNTRY_ENC.get(country.upper(), 0)
    X = np.array([[quantity, unit_price, month, hour, basket_size, country_enc]])

    try:
        pred = float(model.predict(X)[0])
    except Exception as e:
        return f"Prediction error: {e}", _empty_fig()

    confidence = "🟢 High" if pred > 50 else "🟡 Medium" if pred > 10 else " Low"
    tier = (
        " Premium Order"  if pred > 500  else
        " Standard Order" if pred > 100  else
        " Micro Order"
    )

    result_text = (
        f"  Predicted Revenue  :  £{pred:,.2f}\n"
        f"  Confidence Level   :  {confidence}\n"
        f"️   Order Tier         :  {tier}\n"
        f"  Quantity × Price   :  {quantity} × £{unit_price:.2f} = £{quantity*unit_price:.2f} (raw)\n"
        f"  Month {month}, Hour {hour}, Basket Size {basket_size}"
    )

    # Gauge chart
    gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pred,
        number={"prefix": "£", "valueformat": ",.2f",
                "font": {"size": 32, "color": "#00F5D4"}},
        delta={"reference": 200, "increasing": {"color": "#00F5D4"},
               "decreasing": {"color": "#FE6D73"}},
        gauge={
            "axis": {"range": [0, max(pred * 1.5, 500)],
                     "tickcolor": "#8B949E", "tickfont": {"color": "#8B949E"}},
            "bar": {"color": "#00F5D4", "thickness": 0.25},
            "bgcolor": "#161B22",
            "borderwidth": 0,
            "steps": [
                {"range": [0,           pred * 0.33], "color": "#1A535C"},
                {"range": [pred * 0.33, pred * 0.66], "color": "#0D1117"},
                {"range": [pred * 0.66, pred * 1.5 ], "color": "#0D1117"},
            ],
            "threshold": {
                "line": {"color": "#FFCB77", "width": 3},
                "thickness": 0.85,
                "value": pred,
            },
        },
        title={"text": "Predicted Revenue", "font": {"size": 16, "color": "#C9D1D9"}},
    ))
    gauge.update_layout(
        **PLOTLY_THEME,
        height=320,
        annotations=[dict(
            text=f"{tier}",
            x=0.5, y=0.08, showarrow=False,
            font=dict(size=13, color="#FFCB77"),
            xref="paper", yref="paper",
        )],
    )

    return result_text, gauge


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: INSIGHTS DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
def get_top_products_chart():
    df = AssetLoader.df()
    if df is None:
        return _empty_fig()
    top = df.groupby("Description")["Revenue"].sum().nlargest(10).reset_index()
    fig = px.bar(top, x="Revenue", y="Description", orientation="h",
                 title="Top 10 Revenue-Generating Products",
                 color="Revenue", color_continuous_scale="teal")
    fig.update_layout(**PLOTLY_THEME, yaxis=dict(autorange="reversed"), height=380)
    return fig


def get_monthly_trend_chart():
    df = AssetLoader.df()
    if df is None:
        return _empty_fig()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    monthly = df.groupby(["Year","Month"])["Revenue"].sum().reset_index()
    monthly["Period"] = pd.to_datetime(monthly[["Year","Month"]].assign(Day=1))
    monthly.sort_values("Period", inplace=True)
    fig = px.line(monthly, x="Period", y="Revenue",
                  title="Monthly Revenue Trend", markers=True,
                  color_discrete_sequence=["#FFCB77"])
    fig.update_traces(line_width=2.5, marker_size=6)
    fig.update_layout(**PLOTLY_THEME, height=340)
    return fig


def get_revenue_dist_chart():
    df = AssetLoader.df()
    if df is None:
        return _empty_fig()
    sample = df[df["Revenue"] < df["Revenue"].quantile(0.99)]
    fig = px.histogram(sample, x="Revenue", nbins=80,
                       title="Revenue Distribution",
                       color_discrete_sequence=["#4ECDC4"],
                       marginal="violin")
    fig.update_layout(**PLOTLY_THEME, bargap=0.05, height=340)
    return fig


def get_country_chart():
    df = AssetLoader.df()
    if df is None:
        return _empty_fig()
    cntry = df.groupby("Country")["Revenue"].sum().nlargest(12).reset_index()
    fig = px.bar(cntry, x="Country", y="Revenue",
                 title="Revenue by Country (Top 12)",
                 color="Revenue", color_continuous_scale="Viridis")
    fig.update_layout(**PLOTLY_THEME, xaxis_tickangle=-35, height=360)
    return fig


def load_insights():
    return (
        get_top_products_chart(),
        get_monthly_trend_chart(),
        get_revenue_dist_chart(),
        get_country_chart(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: CUSTOMER SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
def get_rfm_chart():
    rfm = AssetLoader.rfm()
    if rfm is None:
        return _empty_fig(), "RFM data not found. Run retail_intelligence.py first."

    dist = rfm["Segment"].value_counts().reset_index()
    dist.columns = ["Segment", "Count"]
    dist["Pct"] = (dist["Count"] / dist["Count"].sum() * 100).round(1)

    # Donut
    fig_donut = go.Figure(go.Pie(
        labels=dist["Segment"], values=dist["Count"],
        hole=0.55,
        marker=dict(colors=PALETTE[:len(dist)],
                    line=dict(color="#0D1117", width=2)),
        textinfo="label+percent",
        textfont=dict(size=12, color="#C9D1D9"),
    ))
    fig_donut.update_layout(**PLOTLY_THEME, height=360,
                             title="Customer Segment Distribution")

    # Bar
    fig_bar = px.bar(dist, x="Segment", y="Count",
                     color="Segment",
                     color_discrete_sequence=PALETTE,
                     title="Segment Customer Counts",
                     text="Count")
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(**PLOTLY_THEME, height=320, showlegend=False)

    # Summary text
    total = dist["Count"].sum()
    lines = [f"{'Segment':<22}{'Customers':>10}{'Share':>10}"]
    lines.append("─" * 44)
    for _, row in dist.iterrows():
        lines.append(f"{row['Segment']:<22}{int(row['Count']):>10,}{row['Pct']:>9.1f}%")
    lines.append("─" * 44)
    lines.append(f"{'TOTAL':<22}{total:>10,}{100:>9.1f}%")

    rfm_stats = rfm[["Recency","Frequency","Monetary"]].describe().round(2).to_string()
    summary = "\n".join(lines) + "\n\n── RFM Score Statistics ──\n" + rfm_stats

    return fig_donut, fig_bar, summary


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: BUSINESS RECOMMENDATIONS
# ─────────────────────────────────────────────────────────────────────────────
def get_recommendations():
    df    = AssetLoader.df()
    rfm   = AssetLoader.rfm()

    if df is None or rfm is None:
        return (
            "️ Data not found. Please run retail_intelligence.py first.",
            _empty_fig(), _empty_fig(),
        )

    top_country  = df.groupby("Country")["Revenue"].sum().idxmax()
    top_product  = df.groupby("Description")["Revenue"].sum().idxmax()
    peak_month   = int(df.groupby("Month")["Revenue"].sum().idxmax())
    total_rev    = df["Revenue"].sum()
    seg_counts   = rfm["Segment"].value_counts()
    champ_pct    = seg_counts.get("Champions",0) / len(rfm) * 100
    risk_pct     = seg_counts.get("At Risk",0)   / len(rfm) * 100
    loyal_pct    = seg_counts.get("Loyal Customers",0) / len(rfm) * 100

    md = f"""
##  Executive Business Summary

| Metric | Value |
|---|---|
|  Total Revenue | £{total_rev:,.0f} |
|  Top Market | {top_country} |
|  Champion Customers | {champ_pct:.1f}% |
| ️ At-Risk Customers | {risk_pct:.1f}% |
|  Peak Sales Month | Month {peak_month} |

---

##  Strategic Recommendations

### 1.  Inventory Optimisation
> Apply the **Pareto Principle (80/20 rule)** — focus stock investment on your top 20% of products.
> Flagship product: **{top_product[:50]}**
> - Maintain buffer stock at 150% of average monthly demand.
> - Automate reordering triggers at 30% inventory threshold.
> - Discontinue bottom 10% SKUs dragging carrying costs.

### 2.  Pricing Strategy
> - **Price Elasticity Modelling**: Use your trained Random Forest to simulate revenue at +5%/+10% price changes.
> - **Bundle Pricing**: Package high-frequency low-margin items with premium SKUs.
> - **Dynamic Pricing**: Raise prices 5–8% in Month {peak_month} (historically peak demand).
> - **Country-Based Pricing**: {top_country} customers show highest willingness-to-pay — test premium tier.

### 3.  Customer Targeting
> **Champions ({champ_pct:.1f}%)**: Exclusive VIP program, early access, loyalty rewards.
> **Loyal Customers ({loyal_pct:.1f}%)**: Upselling campaigns, higher-tier product recommendations.
> **At Risk ({risk_pct:.1f}%)**: Automated win-back email sequence, personalised discounts within 30 days.
> **Low Value**: Acquisition cost review — consider deprioritising heavy discounting here.

### 4.  Seasonal Campaign Planning
> - Pre-Month {peak_month} prep: begin marketing 6 weeks prior.
> - Weekend vs Weekday split: schedule promotions for Tuesday–Thursday (highest basket sizes).
> - Hour-level optimisation: run flash deals at peak hours identified in EDA.

### 5. 🤖 ML-Powered Operations
> - Deploy the **Random Forest Revenue Predictor** in your ERP for real-time order value forecasting.
> - Set alert thresholds when predicted revenue per order falls >20% below monthly average.
> - Re-train the model quarterly as seasonal patterns shift.

---
*Generated by Retail Intelligence System v1.0*
"""

    # Pareto Waterfall
    pareto = AssetLoader.pareto()
    if pareto is not None:
        top20 = pareto.head(20)
        fig_pareto = go.Figure()
        fig_pareto.add_trace(go.Bar(
            x=top20["ProductRank"].astype(str),
            y=top20["Revenue"],
            marker_color="#00F5D4",
            name="Revenue",
        ))
        fig_pareto.add_trace(go.Scatter(
            x=top20["ProductRank"].astype(str),
            y=top20["CumulPct"],
            mode="lines+markers",
            yaxis="y2",
            name="Cumulative %",
            line=dict(color="#FE6D73", width=2.5),
        ))
        fig_pareto.update_layout(
            **PLOTLY_THEME,
            title="Pareto Chart — Top 20 Products",
            yaxis2=dict(overlaying="y", side="right",
                        title="Cumulative %", range=[0, 105],
                        tickfont=dict(color="#FE6D73"),
                        titlefont=dict(color="#FE6D73")),
            height=340,
            legend=dict(orientation="h", y=1.08),
        )
    else:
        fig_pareto = _empty_fig("Pareto data not found.")

    # Revenue Heatmap (Month × Weekday)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    if "Weekday" not in df.columns:
        df["Weekday"] = df["InvoiceDate"].dt.dayofweek
    pivot = df.pivot_table(values="Revenue", index="Weekday", columns="Month",
                           aggfunc="sum")
    days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    pivot.index = [days[i] if i < len(days) else i for i in pivot.index]

    fig_heat = px.imshow(
        pivot,
        title="Revenue Heatmap — Weekday × Month",
        color_continuous_scale="Teal",
        aspect="auto",
    )
    fig_heat.update_layout(**PLOTLY_THEME, height=320)

    return md, fig_pareto, fig_heat


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Base ──────────────────────────────────────────────────────── */
:root {
    --bg-primary:   #0D1117;
    --bg-secondary: #161B22;
    --bg-card:      #1C2128;
    --border:       #30363D;
    --text-primary: #E6EDF3;
    --text-muted:   #8B949E;
    --accent-teal:  #00F5D4;
    --accent-coral: #FE6D73;
    --accent-amber: #FFCB77;
    --accent-blue:  #79C0FF;
}

body, .gradio-container {
    background-color: var(--bg-primary) !important;
    font-family: 'IBM Plex Mono', 'Courier New', monospace !important;
    color: var(--text-primary) !important;
}

/* ── Header ─────────────────────────────────────────────────────── */
.header-band {
    background: linear-gradient(135deg, #0D1117 0%, #161B22 50%, #0D1117 100%);
    border-bottom: 1px solid var(--border);
    padding: 28px 32px 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.header-band::before {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse 60% 40% at 50% 0%, rgba(0,245,212,0.06) 0%, transparent 70%);
    pointer-events: none;
}
.header-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--accent-teal);
    text-shadow: 0 0 30px rgba(0,245,212,0.35);
    margin: 0;
}
.header-subtitle {
    font-size: 0.78rem;
    color: var(--text-muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 6px;
}

/* ── Tabs ────────────────────────────────────────────────────────── */
.tabs > .tab-nav {
    background: var(--bg-secondary) !important;
    border-bottom: 1px solid var(--border) !important;
}
.tabs > .tab-nav button {
    color: var(--text-muted) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.08em !important;
    border-radius: 0 !important;
    padding: 10px 18px !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.2s;
}
.tabs > .tab-nav button.selected,
.tabs > .tab-nav button:hover {
    color: var(--accent-teal) !important;
    border-bottom: 2px solid var(--accent-teal) !important;
    background: transparent !important;
}

/* ── Inputs ──────────────────────────────────────────────────────── */
input[type=number], input[type=text], select, .gr-dropdown select {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: 6px !important;
    font-family: inherit !important;
}
input[type=number]:focus, select:focus {
    border-color: var(--accent-teal) !important;
    box-shadow: 0 0 0 2px rgba(0,245,212,0.15) !important;
    outline: none !important;
}
label {
    color: var(--text-muted) !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}

/* ── Buttons ─────────────────────────────────────────────────────── */
button.primary {
    background: linear-gradient(135deg, #00F5D4, #00B4A0) !important;
    color: #0D1117 !important;
    font-weight: 700 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    letter-spacing: 0.06em !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 10px 24px !important;
    transition: opacity 0.2s, transform 0.1s !important;
}
button.primary:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
button.secondary {
    background: var(--bg-card) !important;
    color: var(--accent-teal) !important;
    border: 1px solid var(--accent-teal) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    border-radius: 6px !important;
}

/* ── Textboxes / Output ──────────────────────────────────────────── */
textarea, .gr-textbox textarea, .output-textbox textarea {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.82rem !important;
    border-radius: 6px !important;
    line-height: 1.6 !important;
}

/* ── Cards / Panels ──────────────────────────────────────────────── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
}
.metric-row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}
.metric-card {
    flex: 1;
    min-width: 130px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 18px;
    text-align: center;
}
.metric-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent-teal);
}
.metric-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* ── Accordion / Markdown ────────────────────────────────────────── */
.prose, .gr-markdown, .markdown-body {
    color: var(--text-primary) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.83rem !important;
    line-height: 1.7 !important;
}
.prose h2, .gr-markdown h2 { color: var(--accent-teal) !important; }
.prose h3, .gr-markdown h3 { color: var(--accent-amber) !important; }
.prose table { border-collapse: collapse; width: 100%; }
.prose td, .prose th {
    border: 1px solid var(--border) !important;
    padding: 6px 12px !important;
    font-size: 0.8rem !important;
}
.prose blockquote {
    border-left: 3px solid var(--accent-teal) !important;
    padding-left: 12px !important;
    color: var(--text-muted) !important;
}

/* ── Slider ──────────────────────────────────────────────────────── */
input[type=range] {
    accent-color: var(--accent-teal) !important;
}

/* ── Scrollbar ───────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Status strip ────────────────────────────────────────────────── */
.status-strip {
    display: flex; gap: 24px; flex-wrap: wrap;
    padding: 10px 20px;
    background: var(--bg-secondary);
    border-top: 1px solid var(--border);
    font-size: 0.72rem; color: var(--text-muted);
}
.status-dot { color: var(--accent-teal); }
"""

# ─────────────────────────────────────────────────────────────────────────────
# METRIC CARD HTML HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _metric_cards_html():
    df = AssetLoader.df()
    rfm = AssetLoader.rfm()
    if df is None:
        return "<p style='color:#8B949E;font-family:monospace'>Load data first.</p>"

    total_rev  = df["Revenue"].sum()
    n_customers = df["CustomerID"].nunique() if "CustomerID" in df.columns else 0
    n_orders   = df["InvoiceNo"].nunique()  if "InvoiceNo"  in df.columns else 0
    avg_order  = total_rev / max(n_orders, 1)

    return f"""
<div class="metric-row">
  <div class="metric-card">
    <div class="metric-value">£{total_rev/1e6:.2f}M</div>
    <div class="metric-label">Total Revenue</div>
  </div>
  <div class="metric-card">
    <div class="metric-value" style="color:#FFCB77">{n_customers:,}</div>
    <div class="metric-label">Customers</div>
  </div>
  <div class="metric-card">
    <div class="metric-value" style="color:#FE6D73">{n_orders:,}</div>
    <div class="metric-label">Orders</div>
  </div>
  <div class="metric-card">
    <div class="metric-value" style="color:#A8DADC">£{avg_order:.0f}</div>
    <div class="metric-label">Avg Order Value</div>
  </div>
</div>
"""

# ─────────────────────────────────────────────────────────────────────────────
# BUILD GRADIO APP
# ─────────────────────────────────────────────────────────────────────────────
def build_app() -> gr.Blocks:
    with gr.Blocks(
        css=CUSTOM_CSS,
        title="Retail Intelligence Dashboard",
        theme=gr.themes.Base(
            primary_hue="teal",
            secondary_hue="cyan",
            neutral_hue="slate",
        ),
    ) as demo:

        # ── HEADER ────────────────────────────────────────────────────────
        gr.HTML("""
        <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;700&display=swap"
              rel="stylesheet">
        <div class="header-band">
          <div class="header-title">⬡ RETAIL INTELLIGENCE</div>
          <div class="header-subtitle">
            UCI Online Retail · ML-Powered Analytics Dashboard · v1.0
          </div>
        </div>
        """)

        # ── TABS ──────────────────────────────────────────────────────────
        with gr.Tabs():

            # ═══════════════════════════════════════════════════════════
            # TAB 1: SALES PREDICTION
            # ═══════════════════════════════════════════════════════════
            with gr.TabItem("  Sales Prediction"):
                gr.Markdown(
                    "### Real-Time Revenue Prediction\n"
                    "Input order parameters below to get a ML-powered revenue forecast.",
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        qty    = gr.Number(label="Quantity",     value=10,   minimum=1)
                        price  = gr.Number(label="Unit Price (£)", value=2.95, minimum=0.01)
                        month  = gr.Slider( label="Month",         minimum=1, maximum=12, step=1, value=11)
                        hour   = gr.Slider( label="Hour of Day",   minimum=0, maximum=23, step=1, value=12)
                        basket = gr.Number(label="Basket Size",   value=15,  minimum=1)
                        country = gr.Dropdown(
                            label="Country",
                            choices=COUNTRY_LIST,
                            value="UNITED KINGDOM",
                        )
                        predict_btn = gr.Button(" Predict Revenue", variant="primary")

                    with gr.Column(scale=2):
                        result_txt = gr.Textbox(
                            label=" Prediction Output",
                            lines=6,
                            interactive=False,
                        )
                        gauge_plot = gr.Plot(label="Revenue Gauge")

                predict_btn.click(
                    fn=predict_revenue,
                    inputs=[qty, price, month, hour, basket, country],
                    outputs=[result_txt, gauge_plot],
                )

                gr.HTML("""
                <div class="card" style="margin-top:12px">
                  <div style="font-size:0.72rem;color:#8B949E;line-height:1.8">
                    <span style="color:#00F5D4">▶ MODEL</span> &nbsp; Random Forest Regressor
                    &nbsp;|&nbsp; <span style="color:#FFCB77">▶ FEATURES</span> &nbsp;
                    Quantity · Unit Price · Month · Hour · Basket Size · Country
                    &nbsp;|&nbsp; <span style="color:#FE6D73">▶ TRAINED ON</span> &nbsp;
                    UCI Online Retail Dataset (post-cleaning)
                  </div>
                </div>
                """)

            # ═══════════════════════════════════════════════════════════
            # TAB 2: INSIGHTS DASHBOARD
            # ═══════════════════════════════════════════════════════════
            with gr.TabItem("  Insights Dashboard"):
                with gr.Row():
                    metrics_html = gr.HTML(_metric_cards_html())
                refresh_btn = gr.Button(" Refresh Insights", variant="secondary")

                with gr.Row():
                    top_products_plot = gr.Plot(label="Top Products")
                    monthly_plot      = gr.Plot(label="Monthly Trend")

                with gr.Row():
                    rev_dist_plot  = gr.Plot(label="Revenue Distribution")
                    country_plot   = gr.Plot(label="Country Sales")

                refresh_btn.click(
                    fn=load_insights,
                    outputs=[top_products_plot, monthly_plot,
                             rev_dist_plot, country_plot],
                )

                # Auto-load on tab render
                demo.load(
                    fn=load_insights,
                    outputs=[top_products_plot, monthly_plot,
                             rev_dist_plot, country_plot],
                )

            # ═══════════════════════════════════════════════════════════
            # TAB 3: CUSTOMER SEGMENTATION
            # ═══════════════════════════════════════════════════════════
            with gr.TabItem("  Customer Segmentation"):
                gr.Markdown(
                    "### RFM Customer Segments\n"
                    "Customers scored on Recency, Frequency & Monetary value "
                    "using a 1–5 quintile scale."
                )
                seg_btn = gr.Button(" Load Segmentation", variant="primary")

                with gr.Row():
                    donut_plot = gr.Plot(label="Segment Distribution")
                    bar_plot   = gr.Plot(label="Segment Counts")

                summary_txt = gr.Textbox(
                    label=" Detailed RFM Summary",
                    lines=14,
                    interactive=False,
                )

                seg_btn.click(
                    fn=get_rfm_chart,
                    outputs=[donut_plot, bar_plot, summary_txt],
                )

                gr.HTML("""
                <div class="card" style="margin-top:12px">
                  <div style="font-size:0.72rem;color:#8B949E;line-height:2">
                    <span style="color:#00F5D4">Champions</span> — Recent, frequent, high-spend customers.
                    &nbsp;|&nbsp;
                    <span style="color:#FFCB77">Loyal</span> — Regular buyers with good spend.
                    &nbsp;|&nbsp;
                    <span style="color:#FE6D73">At Risk</span> — Previously active, now dormant.
                    &nbsp;|&nbsp;
                    <span style="color:#8B949E">Low Value</span> — Infrequent, low-spend.
                  </div>
                </div>
                """)

            # ═══════════════════════════════════════════════════════════
            # TAB 4: BUSINESS RECOMMENDATIONS
            # ═══════════════════════════════════════════════════════════
            with gr.TabItem("  Business Recommendations"):
                rec_btn = gr.Button(" Generate Recommendations", variant="primary")

                recs_md = gr.Markdown(
                    "Click the button above to generate AI-powered business recommendations."
                )

                with gr.Row():
                    pareto_plot = gr.Plot(label="Pareto Analysis")
                    heat_plot   = gr.Plot(label="Revenue Heatmap: Weekday × Month")

                rec_btn.click(
                    fn=get_recommendations,
                    outputs=[recs_md, pareto_plot, heat_plot],
                )

        # ── STATUS STRIP ──────────────────────────────────────────────
        model_status = " LOADED" if os.path.exists(MODEL_PATH) else "️  NOT FOUND"
        data_status  = " LOADED" if os.path.exists(DATA_PATH)  else "️  NOT FOUND"
        rfm_status   = " LOADED" if os.path.exists(RFM_PATH)   else "️  NOT FOUND"

        gr.HTML(f"""
        <div class="status-strip">
          <span><span class="status-dot">◉</span> MODEL&nbsp;{model_status}</span>
          <span><span class="status-dot">◉</span> DATASET&nbsp;{data_status}</span>
          <span><span class="status-dot">◉</span> RFM&nbsp;{rfm_status}</span>
          <span style="margin-left:auto">
            Retail Intelligence System&nbsp;·&nbsp;Powered by Scikit-Learn + Gradio
          </span>
        </div>
        """)

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("Starting Retail Intelligence Dashboard …")
    app = build_app()
    app.launch(
        share=True,
        server_port=None,
        show_error=True,
        favicon_path=None,
    )
