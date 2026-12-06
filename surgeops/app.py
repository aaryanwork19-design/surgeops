import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="SurgeOps | Mobility Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# DESIGN SYSTEM
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #080d19;
    --panel: #101827;
    --panel-2: #131f31;
    --border: rgba(148,163,184,.16);
    --muted: #91a0b6;
    --text: #edf4ff;
    --blue: #5b9cff;
    --cyan: #36d6d0;
    --green: #38d996;
    --amber: #ffb454;
    --red: #ff6b7a;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 78% 0%, rgba(40,105,190,.13), transparent 28%),
      linear-gradient(135deg, #080d19 0%, #0b1220 55%, #0a1422 100%);
    color: var(--text);
}
.block-container {
    max-width: 1600px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -.025em;
}
p, label, span, div { }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1626 0%, #0a1220 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #aab8cc;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #f3f7ff !important;
}
[data-testid="stMultiSelect"] > div,
[data-testid="stSelectbox"] > div,
[data-testid="stSlider"] {
    color: var(--text);
}
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background: #111d2e;
    border-color: #2b3b52;
    border-radius: 10px;
}
[data-testid="stSlider"] [data-testid="stTickBar"] { background: #30435d; }
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid rgba(91,156,255,.42);
    background: linear-gradient(135deg, #2467c7, #174b9b);
    color: white;
    font-weight: 700;
    padding: .55rem 1rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #7bb2ff;
    background: linear-gradient(135deg, #347de5, #205db7);
    color: white;
}
div[data-testid="stTabs"] button {
    color: #9eacc0;
    font-weight: 600;
    border-radius: 9px 9px 0 0;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #76adff;
    border-bottom: 2px solid #5b9cff;
}
div[data-testid="stMetric"] {
    background: transparent;
}
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}
hr { border-color: var(--border); }
.small-muted { color: #91a0b6; font-size: 12px; }
.brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #f4f8ff;
    letter-spacing: -.04em;
}
.brand-mark {
    display: inline-flex;
    width: 34px; height: 34px;
    align-items: center; justify-content: center;
    margin-right: 9px;
    border-radius: 10px;
    background: linear-gradient(135deg,#2879e8,#31c9cf);
    color: white; font-size: 18px;
    box-shadow: 0 8px 24px rgba(45,130,235,.25);
}
.eyebrow {
    color: #75aaff;
    text-transform: uppercase;
    font-size: 10px;
    letter-spacing: .16em;
    font-weight: 700;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    color: #f3f7ff;
    font-size: clamp(28px, 3vw, 40px);
    line-height: 1.12;
    font-weight: 700;
    letter-spacing: -.045em;
    margin: 5px 0 8px 0;
}
.hero-copy { color: #9eacc0; font-size: 14px; }
.hero-pill {
    display: inline-block;
    border: 1px solid rgba(56,217,150,.3);
    color: #63e5ad;
    background: rgba(56,217,150,.08);
    border-radius: 999px;
    padding: 6px 11px;
    font-size: 11px;
    font-weight: 700;
}
.kpi {
    background: linear-gradient(145deg, rgba(20,33,52,.98), rgba(14,24,39,.98));
    border: 1px solid rgba(148,163,184,.17);
    border-radius: 16px;
    padding: 18px 19px 16px;
    min-height: 142px;
    box-shadow: 0 12px 30px rgba(0,0,0,.13);
    position: relative;
    overflow: hidden;
}
.kpi:after {
    content: "";
    position: absolute; width: 100px; height: 100px;
    right: -35px; top: -45px; border-radius: 50%;
    background: var(--glow, rgba(91,156,255,.12));
    filter: blur(2px);
}
.kpi-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.kpi-label {
    color: #9eacc0; font-size: 10px; font-weight: 700;
    text-transform: uppercase; letter-spacing: .11em;
}
.kpi-icon {
    width: 31px; height: 31px; border-radius: 9px;
    display:flex; align-items:center; justify-content:center;
    background: var(--icon-bg, rgba(91,156,255,.13));
    color: var(--accent, #72aaff); font-size: 15px;
}
.kpi-value {
    color: #f4f8ff; font-family: 'Space Grotesk', sans-serif;
    font-size: 27px; font-weight: 700; margin-top: 13px;
    letter-spacing: -.04em;
}
.kpi-foot { color: #8fa0b7; font-size: 11px; margin-top: 4px; }
.panel {
    background: linear-gradient(145deg, rgba(17,28,45,.96), rgba(13,23,38,.96));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 17px 10px;
    box-shadow: 0 12px 28px rgba(0,0,0,.10);
}
.section-kicker {
    color: #6fa8ff; text-transform: uppercase; letter-spacing: .14em;
    font-size: 10px; font-weight: 700; margin-bottom: 4px;
}
.section-title {
    color: #f0f5ff; font-family: 'Space Grotesk', sans-serif;
    font-size: 19px; font-weight: 600; margin-bottom: 3px;
}
.section-copy { color: #91a0b6; font-size: 12px; margin-bottom: 13px; }
.insight {
    border: 1px solid rgba(91,156,255,.25);
    border-left: 4px solid #5b9cff;
    background: linear-gradient(90deg, rgba(37,99,180,.16), rgba(17,28,45,.72));
    border-radius: 12px;
    padding: 14px 17px;
    color: #c6d5e9;
    font-size: 13px;
}
.insight strong { color: #f4f8ff; }
.status-dot {
    display:inline-block; width:7px; height:7px;
    border-radius:50%; background:#38d996; margin-right:6px;
    box-shadow: 0 0 10px rgba(56,217,150,.65);
}
div[data-testid="stExpander"] {
    background: rgba(17,28,45,.7);
    border: 1px solid var(--border);
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# DATA
# ---------------------------------------------------------
@st.cache_data
def load_mobility_data():
    np.random.seed(108)
    n_rows = 2500
    hours = np.random.randint(0, 24, n_rows)
    days = np.random.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], n_rows)
    zones = np.random.choice(
        ["IT Park / Tech Corridor", "Sector 17 / Central Hub", "University Belt",
         "Airport & Transit", "Suburban Residential"],
        n_rows, p=[0.28, 0.24, 0.18, 0.15, 0.15]
    )
    weather = np.random.choice(
        ["Clear", "Overcast", "Light Rain", "Heavy Rain"],
        n_rows, p=[0.56, 0.22, 0.15, 0.07]
    )
    is_peak = np.isin(hours, [8, 9, 10, 17, 18, 19, 20, 21]).astype(int)
    weather_factor = np.where(
        weather == "Heavy Rain", 1.75,
        np.where(weather == "Light Rain", 1.35, 1.0)
    )
    active_requests = (
        np.random.randint(35, 145, n_rows) * (1 + 0.55 * is_peak) * weather_factor
    ).astype(int)
    available_drivers = np.random.randint(28, 135, n_rows)
    ds_ratio = (active_requests / available_drivers).round(2)
    surge_mult = np.clip(
        1.0 + np.maximum(0, (ds_ratio - 1.0) * 0.48), 1.0, 3.0
    ).round(2)
    distance_km = np.random.uniform(2.0, 18.5, n_rows).round(1)
    base_fare = (45 + distance_km * 14.5).round(2)
    final_fare = (base_fare * surge_mult).round(2)
    logit = -2.6 + 2.35 * (surge_mult - 1.0) + np.where(weather == "Heavy Rain", 0.35, 0.0)
    cancel_prob = 1 / (1 + np.exp(-logit))
    status = np.where(np.random.rand(n_rows) < cancel_prob, "Cancelled", "Completed")
    realized_rev = np.where(status == "Completed", final_fare, 0.0)

    return pd.DataFrame({
        "Hour": hours, "Day": days, "Zone": zones, "Weather": weather,
        "Distance_km": distance_km, "Active_Requests": active_requests,
        "Available_Drivers": available_drivers, "Demand_Supply_Ratio": ds_ratio,
        "Surge_Multiplier": surge_mult, "Base_Fare": base_fare,
        "Final_Fare": final_fare, "Status": status, "Realized_Revenue": realized_rev
    })

df = load_mobility_data()

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
COLORS = {
    "Clear": "#36d6d0",
    "Overcast": "#8294ad",
    "Light Rain": "#5b9cff",
    "Heavy Rain": "#ffb454",
    "Completed": "#38d996",
    "Cancelled": "#ff6b7a"
}

def style_fig(fig, height=340):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", size=11, color="#aab8cc"),
        title=dict(font=dict(family="Space Grotesk", size=15, color="#edf4ff"), x=0.02, y=.97),
        margin=dict(l=12, r=12, t=52, b=12),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1, font=dict(size=10, color="#aab8cc")
        ),
        hoverlabel=dict(
            bgcolor="#101827", bordercolor="#334760",
            font=dict(color="#f4f8ff", family="DM Sans")
        )
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False,
        linecolor="rgba(148,163,184,.2)",
        tickfont=dict(color="#91a0b6")
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="rgba(148,163,184,.10)",
        zeroline=False, linecolor="rgba(148,163,184,.15)",
        tickfont=dict(color="#91a0b6")
    )
    return fig

def section_heading(kicker, title, copy):
    st.markdown(
        f'<div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div>'
        f'<div class="section-copy">{copy}</div>',
        unsafe_allow_html=True
    )

def kpi_card(label, value, foot, icon, accent, glow):
    st.markdown(f"""
    <div class="kpi" style="--accent:{accent};--glow:{glow};--icon-bg:{glow}">
      <div class="kpi-top">
        <div class="kpi-label">{label}</div>
        <div class="kpi-icon">{icon}</div>
      </div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-foot">{foot}</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">⚡</span>SurgeOps</div>'
        '<div class="small-muted" style="margin:5px 0 24px 43px;">MOBILITY INTELLIGENCE</div>',
        unsafe_allow_html=True
    )
    st.markdown("### Workspace")
    st.markdown('<div class="small-muted">CONTROL CENTER / ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Operational filters")

    selected_zones = st.multiselect(
        "Service zones",
        options=sorted(df["Zone"].unique()),
        default=sorted(df["Zone"].unique())
    )
    selected_weather = st.multiselect(
        "Weather conditions",
        options=["Clear", "Overcast", "Light Rain", "Heavy Rain"],
        default=["Clear", "Overcast", "Light Rain", "Heavy Rain"]
    )
    hour_range = st.slider("Time window", 0, 23, (0, 23), format="%d:00")

    st.markdown("---")
    st.markdown("### Data export")
    st.caption("Download the records matching your current filters.")
    st.markdown('<div class="small-muted">Generated sample dataset · 2,500 records</div>', unsafe_allow_html=True)

filtered_df = df[
    (df["Zone"].isin(selected_zones)) &
    (df["Weather"].isin(selected_weather)) &
    (df["Hour"].between(hour_range[0], hour_range[1]))
].copy()

with st.sidebar:
    st.download_button(
        "↓  Export filtered CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="surgeops_filtered_metrics.csv",
        mime="text/csv",
        use_container_width=True
    )
    st.markdown("---")
    st.markdown(
        '<div class="small-muted"><span class="status-dot"></span>Analytics engine ready</div>'
        '<div class="small-muted" style="margin-top:7px;">SurgeOps v2.0 · Demo environment</div>',
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
header_left, header_right = st.columns([5, 1])
with header_left:
    st.markdown('<div class="eyebrow">OPERATIONS INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Dynamic Pricing &<br>Demand Elasticity Analytics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Understand fleet imbalance, rider price sensitivity and revenue opportunities across your service network.</div>',
        unsafe_allow_html=True
    )
with header_right:
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="hero-pill"><span class="status-dot"></span> SYSTEM ONLINE</div>', unsafe_allow_html=True)

st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# KPI ROW
# ---------------------------------------------------------
completed_df = filtered_df[filtered_df["Status"] == "Completed"]
cancelled_df = filtered_df[filtered_df["Status"] == "Cancelled"]
total_count = len(filtered_df)
cancel_rate = (len(cancelled_df) / total_count * 100) if total_count else 0.0
avg_surge = filtered_df["Surge_Multiplier"].mean() if total_count else 0.0
avg_ratio = filtered_df["Demand_Supply_Ratio"].mean() if total_count else 0.0
total_rev = filtered_df["Realized_Revenue"].sum()
avg_ticket = completed_df["Final_Fare"].mean() if not completed_df.empty else 0.0
avg_dist = completed_df["Distance_km"].mean() if not completed_df.empty else 0.0

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    kpi_card("Realized gross revenue", f"₹{total_rev:,.0f}",
             f"{len(completed_df):,} completed trips", "₹", "#5b9cff", "rgba(91,156,255,.13)")
with k2:
    kpi_card("Mean surge multiplier", f"{avg_surge:.2f}x",
             f"Demand / supply ratio: {avg_ratio:.2f}", "↗", "#36d6d0", "rgba(54,214,208,.12)")
with k3:
    kpi_card("Request cancellation rate", f"{cancel_rate:.1f}%",
             f"{len(cancelled_df):,} cancelled requests", "!", "#ffb454", "rgba(255,180,84,.12)")
with k4:
    kpi_card("Average completed fare", f"₹{avg_ticket:,.2f}",
             f"Average trip distance: {avg_dist:.1f} km", "⌁", "#38d996", "rgba(56,217,150,.12)")

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

if total_count == 0:
    st.warning("No records match the selected filters. Adjust the service zones, weather or time window.")
else:
    if not cancelled_df.empty:
        med_cancel_surge = cancelled_df["Surge_Multiplier"].median()
        insight_text = (
            f"<strong>Operational signal</strong> — Cancelled requests have a median surge "
            f"multiplier of <strong>{med_cancel_surge:.2f}x</strong>. Compare conversion across "
            "surge tiers before setting a pricing cap; this is an observed pattern in the demo data, "
            "not proof of causation."
        )
    else:
        insight_text = "<strong>Operational signal</strong> — No cancelled requests appear in the current filter selection."
    st.markdown(f'<div class="insight">✦ &nbsp;{insight_text}</div>', unsafe_allow_html=True)

st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab_supply, tab_elasticity, tab_segments, tab_model = st.tabs([
    "◈  Supply & demand",
    "⌁  Price elasticity",
    "◎  Market segments",
    "⚡  ML pricing lab"
])

# ---------------------------------------------------------
# TAB 1: SUPPLY & DEMAND
# ---------------------------------------------------------
with tab_supply:
    section_heading("01 / NETWORK HEALTH", "Supply-demand dynamics",
                    "Track hourly request pressure and see where revenue is generated across zones and weather conditions.")
    if filtered_df.empty:
        st.info("No data available for the selected filters.")
    else:
        col_a, col_b = st.columns([1.08, 1], gap="large")
        with col_a:
            with st.container(border=True):
                hourly_df = filtered_df.groupby("Hour", as_index=False)[
                    ["Active_Requests", "Available_Drivers"]
                ].mean()
                fig_sd = go.Figure()
                fig_sd.add_trace(go.Scatter(
                    x=hourly_df["Hour"], y=hourly_df["Active_Requests"],
                    mode="lines+markers", name="Rider requests",
                    line=dict(color="#5b9cff", width=3),
                    marker=dict(size=6, color="#5b9cff"),
                    fill="tozeroy", fillcolor="rgba(91,156,255,.08)"
                ))
                fig_sd.add_trace(go.Scatter(
                    x=hourly_df["Hour"], y=hourly_df["Available_Drivers"],
                    mode="lines+markers", name="Available fleet",
                    line=dict(color="#36d6d0", width=2, dash="dot"),
                    marker=dict(size=5, color="#36d6d0")
                ))
                fig_sd.update_layout(
                    title="Hourly rider demand vs active fleet",
                    xaxis_title="Hour of day", yaxis_title="Average volume"
                )
                st.plotly_chart(style_fig(fig_sd, 365), use_container_width=True)
        with col_b:
            with st.container(border=True):
                zone_df = completed_df.groupby(["Zone", "Weather"], as_index=False)["Realized_Revenue"].sum()
                fig_zone = px.bar(
                    zone_df, x="Zone", y="Realized_Revenue", color="Weather",
                    barmode="stack", title="Revenue by service zone & weather",
                    color_discrete_map=COLORS
                )
                fig_zone.update_layout(xaxis_title="", yaxis_title="Realized revenue (₹)")
                fig_zone.update_xaxes(tickangle=-20)
                st.plotly_chart(style_fig(fig_zone, 365), use_container_width=True)

        with st.container(border=True):
            heat_matrix = filtered_df.pivot_table(
                index="Day", columns="Hour", values="Surge_Multiplier", aggfunc="mean"
            ).reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            fig_heat = px.imshow(
                heat_matrix,
                color_continuous_scale=["#13243a", "#245b9e", "#4f9bdb", "#36d6d0", "#ffb454"],
                title="Surge intensity matrix · day of week vs hour",
                labels=dict(x="Hour of day", y="Day", color="Avg. surge"),
                aspect="auto"
            )
            fig_heat.update_layout(coloraxis_colorbar=dict(title="Multiplier"))
            st.plotly_chart(style_fig(fig_heat, 310), use_container_width=True)

# ---------------------------------------------------------
# TAB 2: ELASTICITY
# ---------------------------------------------------------
with tab_elasticity:
    section_heading("02 / PRICING SCIENCE", "Price elasticity & revenue curve",
                    "Compare completion behaviour and realized revenue across dynamic pricing tiers.")
    if filtered_df.empty:
        st.info("No data available for the selected filters.")
    else:
        bins = [0.99, 1.2, 1.4, 1.6, 1.8, 2.1, 3.01]
        labels = ["1.0–1.2x", "1.2–1.4x", "1.4–1.6x", "1.6–1.8x", "1.8–2.1x", "2.1x+"]
        filtered_df["Surge_Tier"] = pd.cut(
            filtered_df["Surge_Multiplier"], bins=bins, labels=labels, include_lowest=True
        )
        col_e1, col_e2 = st.columns(2, gap="large")
        with col_e1:
            with st.container(border=True):
                tier_df = filtered_df.groupby(
                    ["Surge_Tier", "Status"], observed=False, as_index=False
                ).size()
                fig_tier = px.bar(
                    tier_df, x="Surge_Tier", y="size", color="Status",
                    barmode="group", title="Requests by surge tier",
                    color_discrete_map=COLORS
                )
                fig_tier.update_layout(xaxis_title="Surge multiplier", yaxis_title="Request count")
                st.plotly_chart(style_fig(fig_tier, 365), use_container_width=True)
        with col_e2:
            with st.container(border=True):
                curve_df = filtered_df.groupby("Surge_Tier", observed=False, as_index=False).agg(
                    Mean_Realized_Rev=("Realized_Revenue", "mean"),
                    Completion_Rate=("Status", lambda x: (x == "Completed").mean() * 100)
                )
                fig_curve = go.Figure()
                fig_curve.add_trace(go.Bar(
                    x=curve_df["Surge_Tier"], y=curve_df["Mean_Realized_Rev"],
                    name="Revenue / request", marker_color="#5b9cff",
                    marker_line_width=0
                ))
                fig_curve.add_trace(go.Scatter(
                    x=curve_df["Surge_Tier"], y=curve_df["Completion_Rate"],
                    name="Completion rate", yaxis="y2", mode="lines+markers",
                    line=dict(color="#ffb454", width=3),
                    marker=dict(size=7, color="#ffb454")
                ))
                fig_curve.update_layout(
                    title="Revenue yield vs conversion",
                    xaxis_title="Surge tier",
                    yaxis=dict(title="Revenue per request (₹)"),
                    yaxis2=dict(title="Completion rate (%)", overlaying="y", side="right", range=[0, 105])
                )
                st.plotly_chart(style_fig(fig_curve, 365), use_container_width=True)

        with st.container(border=True):
            section_heading("CONVERSION BREAKDOWN", "Completion rate by surge tier",
                            "A percentage view makes it easier to compare conversion independently of request volume.")
            conversion = filtered_df.groupby("Surge_Tier", observed=False).agg(
                Requests=("Status", "size"),
                Completion_Rate=("Status", lambda x: (x == "Completed").mean() * 100),
                Avg_Fare=("Final_Fare", "mean")
            ).reset_index()
            conversion["Completion_Rate"] = conversion["Completion_Rate"].round(1)
            conversion["Avg_Fare"] = conversion["Avg_Fare"].round(2)
            st.dataframe(conversion, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: SEGMENTATION
# ---------------------------------------------------------
with tab_segments:
    section_heading("03 / CUSTOMER & TRIP INTELLIGENCE", "Market micro-segmentation",
                    "Use K-Means to group trips with similar demand pressure, surge levels, distance and quoted fares.")
    k_clusters = st.slider("Number of behavioural clusters", min_value=2, max_value=5, value=3)
    if len(filtered_df) < k_clusters:
        st.warning(f"At least {k_clusters} filtered records are required to create clusters.")
    elif filtered_df.empty:
        st.info("No data available for the selected filters.")
    else:
        cluster_cols = ["Demand_Supply_Ratio", "Surge_Multiplier", "Distance_km", "Final_Fare"]
        segment_df = filtered_df.copy()
        X_scaled = StandardScaler().fit_transform(segment_df[cluster_cols])
        km = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
        segment_df["Cluster_ID"] = [f"Segment {c+1}" for c in km.fit_predict(X_scaled)]
        col_s1, col_s2 = st.columns([1.45, 1], gap="large")
        with col_s1:
            with st.container(border=True):
                fig_seg = px.scatter(
                    segment_df.sample(min(700, len(segment_df)), random_state=42),
                    x="Demand_Supply_Ratio", y="Final_Fare",
                    color="Cluster_ID", symbol="Status",
                    title="Demand pressure vs quoted fare",
                    color_discrete_sequence=["#5b9cff", "#36d6d0", "#ffb454", "#38d996", "#bd91ff"],
                    hover_data=["Zone", "Surge_Multiplier", "Distance_km"]
                )
                fig_seg.update_layout(
                    xaxis_title="Demand / supply ratio", yaxis_title="Quoted fare (₹)"
                )
                st.plotly_chart(style_fig(fig_seg, 430), use_container_width=True)
        with col_s2:
            with st.container(border=True):
                st.markdown("**Segment profile**")
                summary = segment_df.groupby("Cluster_ID").agg(
                    Trips=("Final_Fare", "count"),
                    Avg_Ratio=("Demand_Supply_Ratio", "mean"),
                    Avg_Surge=("Surge_Multiplier", "mean"),
                    Avg_Fare=("Final_Fare", "mean"),
                    Cancel_Pct=("Status", lambda x: (x == "Cancelled").mean() * 100)
                ).round(2).reset_index()
                st.dataframe(summary, use_container_width=True, hide_index=True)
                st.caption("Cluster labels are algorithmic groups, not pre-defined customer types.")

# ---------------------------------------------------------
# TAB 4: ML SIMULATOR
# ---------------------------------------------------------
with tab_model:
    section_heading("04 / PREDICTIVE DECISION SUPPORT", "Surge pricing simulator",
                    "Adjust dispatch conditions and estimate the surge multiplier, quoted fare and cancellation risk.")
    feature_cols = ["Active_Requests", "Available_Drivers", "Distance_km", "Hour"]
    X = df[feature_cols]
    y = df["Surge_Multiplier"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rf_model = RandomForestRegressor(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    ).fit(X_train, y_train)
    preds = rf_model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    sim_col, diag_col = st.columns([1.12, 1], gap="large")
    with sim_col:
        with st.container(border=True):
            st.markdown("**Dispatch conditions**")
            st.caption("Change the operating conditions to run a new prediction.")
            in_req = st.slider("Active rider requests in zone", 20, 280, 135)
            in_drv = st.slider("Available drivers within 3 km", 15, 180, 60)
            in_dist = st.slider("Trip distance", 2.0, 20.0, 8.5, step=0.5, format="%.1f km")
            in_hr = st.slider("Dispatch hour", 0, 23, 18, format="%d:00")

            input_df = pd.DataFrame(
                [[in_req, in_drv, in_dist, in_hr]], columns=feature_cols
            )
            pred_surge = float(rf_model.predict(input_df)[0])
            base_est = 45 + in_dist * 14.5
            quoted_fare = base_est * pred_surge
            dropoff_risk = (
                1 / (1 + np.exp(-(-2.6 + 2.35 * (pred_surge - 1.0))))
            ) * 100

            st.markdown("---")
            st.markdown("**Prediction output**")
            m1, m2 = st.columns(2)
            m1.metric("Predicted surge", f"{pred_surge:.2f}x")
            m2.metric("Estimated fare", f"₹{quoted_fare:,.2f}")
            st.metric("Estimated cancellation probability", f"{dropoff_risk:.1f}%")
            st.progress(min(max(dropoff_risk / 100, 0), 1))
            st.caption("Risk estimate uses the demo cancellation equation and is not a calibrated production probability.")

    with diag_col:
        with st.container(border=True):
            st.markdown("**Model diagnostics**")
            st.caption("Random Forest validation on a held-out test split.")
            d1, d2 = st.columns(2)
            d1.metric("R² score", f"{r2:.3f}")
            d2.metric("Mean absolute error", f"{mae:.3f}")
            imp_df = pd.DataFrame({
                "Feature": feature_cols,
                "Importance": rf_model.feature_importances_
            }).sort_values("Importance", ascending=True)
            fig_imp = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                title="Feature importance",
                color="Importance",
                color_continuous_scale=["#1d4779", "#5b9cff", "#36d6d0"]
            )
            fig_imp.update_layout(coloraxis_showscale=False, xaxis_title="Relative importance", yaxis_title="")
            st.plotly_chart(style_fig(fig_imp, 300), use_container_width=True)
            st.markdown(
                '<div class="small-muted">The model is trained on generated demo data. '
                'Use real historical dispatch data and out-of-time validation before operational use.</div>',
                unsafe_allow_html=True
            )

# ---------------------------------------------------------
# RAW DATA
# ---------------------------------------------------------
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
with st.expander("⌕  Inspect operational records"):
    st.caption(f"Showing up to 100 rows from {len(filtered_df):,} filtered records.")
    st.dataframe(filtered_df.head(100), use_container_width=True, hide_index=True)

st.markdown(
    '<div style="text-align:center;color:#65758d;font-size:11px;padding:28px 0 5px;">'
    'SURGEOPS · MOBILITY INTELLIGENCE · DEMONSTRATION ANALYTICS'
    '</div>',
    unsafe_allow_html=True
)
