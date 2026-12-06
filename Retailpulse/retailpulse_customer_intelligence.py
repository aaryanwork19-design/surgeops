import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

# ============================================================
# RETAILPULSE | E-COMMERCE CUSTOMER INTELLIGENCE PLATFORM
# Demo project: synthetic data generated for learning purposes
# ============================================================

st.set_page_config(
    page_title="RetailPulse | Customer Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------- STYLE -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {
 --bg:#080d19; --panel:#111c2d; --panel2:#152238; --border:rgba(148,163,184,.16);
 --text:#edf4ff; --muted:#91a0b6; --blue:#70a7ff; --cyan:#39d4c8;
 --green:#42d99b; --amber:#ffba62; --red:#ff7185; --purple:#b49aff;
}
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
 background:radial-gradient(circle at 80% 0%,rgba(92,92,220,.13),transparent 28%),
 linear-gradient(135deg,#080d19,#0c1423 65%,#10172a);
 color:var(--text);
}
.block-container {max-width:1580px;padding-top:1.8rem;padding-bottom:3rem;}
h1,h2,h3,h4 {font-family:'Space Grotesk',sans-serif!important;color:var(--text)!important;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0d1728,#0a1220);border-right:1px solid var(--border);}
[data-testid="stSidebar"] p {color:#aab8cc;}
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {color:#f2f6ff!important;}
[data-testid="stMultiSelect"] [data-baseweb="select"]>div,
[data-testid="stSelectbox"] [data-baseweb="select"]>div {background:#111e31;border-color:#2d4059;border-radius:10px;}
.stButton>button,.stDownloadButton>button {
 background:linear-gradient(135deg,#6758d8,#3e55b5);color:white;border:1px solid #8176e7;
 border-radius:10px;font-weight:700;padding:.55rem .9rem;
}
.stButton>button:hover,.stDownloadButton>button:hover {color:white;border-color:#b5aaff;}
div[data-testid="stTabs"] button {color:#9eacc0;font-weight:600;}
div[data-testid="stTabs"] button[aria-selected="true"] {color:#b5a8ff;border-bottom:2px solid #8b7bff;}
hr {border-color:var(--border);}
[data-testid="stDataFrame"] {border:1px solid var(--border);border-radius:12px;overflow:hidden;}
div[data-testid="stExpander"] {background:rgba(17,28,45,.72);border:1px solid var(--border);border-radius:12px;}
.eyebrow {color:#a99aff;text-transform:uppercase;letter-spacing:.16em;font-size:10px;font-weight:700;}
.hero {font-family:'Space Grotesk',sans-serif;font-size:clamp(30px,3vw,42px);font-weight:700;line-height:1.1;letter-spacing:-.045em;color:#f4f6ff;margin:6px 0 9px;}
.sub {color:#9eacc0;font-size:14px;}
.brand {font-family:'Space Grotesk';font-size:22px;font-weight:700;color:#f4f6ff;}
.brand-icon {display:inline-flex;width:36px;height:36px;align-items:center;justify-content:center;border-radius:11px;background:linear-gradient(135deg,#7668ed,#36c9c4);margin-right:9px;}
.kpi {background:linear-gradient(145deg,rgba(23,35,57,.98),rgba(14,24,40,.98));border:1px solid var(--border);border-radius:16px;padding:18px;min-height:139px;box-shadow:0 12px 30px rgba(0,0,0,.12);}
.kpi-label {font-size:10px;color:#9eacc0;font-weight:700;text-transform:uppercase;letter-spacing:.11em;}
.kpi-value {font-family:'Space Grotesk';font-size:27px;font-weight:700;color:#f5f7ff;margin-top:13px;letter-spacing:-.04em;}
.kpi-foot {font-size:11px;color:#8fa0b7;margin-top:4px;}
.kpi-icon {float:right;width:31px;height:31px;border-radius:9px;display:flex;align-items:center;justify-content:center;background:rgba(139,123,255,.13);color:#b4a7ff;}
.kicker {color:#a99aff;text-transform:uppercase;letter-spacing:.14em;font-size:10px;font-weight:700;margin-bottom:4px;}
.section-title {font-family:'Space Grotesk';font-size:20px;font-weight:600;color:#f2f5ff;margin-bottom:3px;}
.section-copy {color:#91a0b6;font-size:12px;margin-bottom:14px;}
.insight {background:linear-gradient(90deg,rgba(116,100,230,.16),rgba(17,28,45,.7));border:1px solid rgba(160,145,255,.25);border-left:4px solid #9385ff;border-radius:12px;padding:14px 17px;color:#c8d2e5;font-size:13px;}
.insight strong {color:#fff;}
.pill {display:inline-block;border:1px solid rgba(66,217,155,.3);background:rgba(66,217,155,.08);color:#65e6ae;padding:6px 11px;border-radius:999px;font-size:11px;font-weight:700;}
.muted {color:#91a0b6;font-size:11px;}
</style>
""", unsafe_allow_html=True)

# ----------------------------- SYNTHETIC DATA -----------------------------
@st.cache_data
def make_data(n=5000):
    rng = np.random.default_rng(73)
    customer_ids = np.arange(10001, 10001+n)
    age = rng.integers(18, 66, n)
    gender = rng.choice(["Female", "Male", "Other"], n, p=[.47, .49, .04])
    city_tier = rng.choice(["Tier 1", "Tier 2", "Tier 3"], n, p=[.38, .37, .25])
    category = rng.choice(
        ["Electronics", "Fashion", "Home & Kitchen", "Beauty", "Sports", "Books"],
        n, p=[.19, .24, .18, .15, .13, .11]
    )
    channel = rng.choice(["Mobile App", "Website"], n, p=[.68, .32])
    membership = rng.choice(["Standard", "Silver", "Gold"], n, p=[.62, .25, .13])
    days_since = rng.integers(1, 181, n)
    orders = np.maximum(1, rng.poisson(5.2, n) + (membership == "Gold")*3)
    avg_order = np.clip(rng.normal(1450, 650, n) + (category == "Electronics")*800, 250, 7000)
    total_spend = orders * avg_order
    discount = np.clip(rng.normal(12, 7, n), 0, 40)
    returns = np.minimum(rng.poisson(.45, n), orders)
    support = rng.poisson(.7, n)
    satisfaction = np.clip(
        rng.normal(4.0, .65, n) - (support > 2)*.45 - (returns > 2)*.25, 1, 5
    ).round(1)
    email_open = np.clip(rng.normal(42, 20, n), 0, 100).round(1)
    app_sessions = np.maximum(0, rng.poisson(12, n) - (days_since > 90)*4)
    # Churn is intentionally influenced by inactivity, satisfaction, returns and engagement.
    logit = (
        -2.0 + .021*days_since - .55*(satisfaction-3)
        + .28*returns + .18*support - .035*app_sessions
        - .25*(membership == "Gold")
    )
    probability = 1/(1+np.exp(-logit))
    churn = (rng.random(n) < probability).astype(int)
    signup_days_ago = rng.integers(60, 1000, n)
    purchase_frequency = (orders / np.maximum(signup_days_ago/30, 1)).round(3)
    return pd.DataFrame({
        "Customer_ID": customer_ids, "Age": age, "Gender": gender,
        "City_Tier": city_tier, "Category": category, "Channel": channel,
        "Membership": membership, "Days_Since_Last_Order": days_since,
        "Orders": orders, "Average_Order_Value": avg_order.round(2),
        "Total_Spend": total_spend.round(2), "Discount_Usage_Pct": discount.round(1),
        "Returns": returns, "Support_Tickets": support,
        "Satisfaction_Score": satisfaction, "Email_Open_Rate": email_open,
        "App_Sessions_30d": app_sessions, "Purchase_Frequency": purchase_frequency,
        "Churn": churn
    })

df = make_data()

# ----------------------------- HELPERS -----------------------------
PALETTE = {
    "Electronics":"#8b7bff", "Fashion":"#5b9cff", "Home & Kitchen":"#39d4c8",
    "Beauty":"#ff8bb0", "Sports":"#ffba62", "Books":"#42d99b",
    "Mobile App":"#8b7bff", "Website":"#39d4c8",
    "Standard":"#8294ad", "Silver":"#5b9cff", "Gold":"#ffba62",
    "At Risk":"#ff7185", "Active":"#42d99b"
}
def style(fig, height=340):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", size=11, color="#aab8cc"),
        title=dict(font=dict(family="Space Grotesk", size=15, color="#edf4ff"), x=.02),
        margin=dict(l=12,r=12,t=52,b=12),
        legend=dict(orientation="h",y=1.02,x=1,xanchor="right",yanchor="bottom",font=dict(size=10)),
        hoverlabel=dict(bgcolor="#111c2d",bordercolor="#48516c",font=dict(color="#fff"))
    )
    fig.update_xaxes(showgrid=False,zeroline=False,linecolor="rgba(148,163,184,.2)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(148,163,184,.10)",zeroline=False)
    return fig

def heading(kicker,title,copy):
    st.markdown(f'<div class="kicker">{kicker}</div><div class="section-title">{title}</div><div class="section-copy">{copy}</div>',unsafe_allow_html=True)

def card(label,value,foot,icon):
    st.markdown(f'<div class="kpi"><div class="kpi-icon">{icon}</div><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-foot">{foot}</div></div>',unsafe_allow_html=True)

# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-icon">🛍️</span>RetailPulse</div><div class="muted" style="margin:5px 0 25px 46px;letter-spacing:.12em;">CUSTOMER INTELLIGENCE</div>',unsafe_allow_html=True)
    st.markdown("### Workspace")
    st.caption("ANALYTICS / CUSTOMER SUCCESS")
    st.markdown("---")
    st.markdown("### Data filters")
    categories = st.multiselect("Product categories", sorted(df.Category.unique()), default=sorted(df.Category.unique()))
    channels = st.multiselect("Shopping channels", sorted(df.Channel.unique()), default=sorted(df.Channel.unique()))
    tiers = st.multiselect("Membership tier", ["Standard","Silver","Gold"], default=["Standard","Silver","Gold"])
    churn_filter = st.selectbox("Customer status", ["All customers","Active only","Churned only"])
    spend_range = st.slider("Total customer spend (₹)", 0, 50000, (0, 50000), step=1000)
    st.markdown("---")
    st.caption("DEMO DATASET · 5,000 SYNTHETIC CUSTOMERS")

filtered = df[
    df.Category.isin(categories) &
    df.Channel.isin(channels) &
    df.Membership.isin(tiers) &
    df.Total_Spend.between(spend_range[0], spend_range[1])
].copy()
if churn_filter == "Active only":
    filtered = filtered[filtered.Churn == 0]
elif churn_filter == "Churned only":
    filtered = filtered[filtered.Churn == 1]

with st.sidebar:
    st.download_button(
        "↓  Export filtered customers",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="retailpulse_customer_data.csv",
        mime="text/csv",
        use_container_width=True
    )
    st.markdown("---")
    st.markdown('<div class="muted">● Analytics engine ready</div><div class="muted">RetailPulse v1.0 · Demo environment</div>',unsafe_allow_html=True)

# ----------------------------- HEADER + KPI -----------------------------
left,right = st.columns([5,1])
with left:
    st.markdown('<div class="eyebrow">E-COMMERCE GROWTH & RETENTION PLATFORM</div><div class="hero">Know your customers.<br>Grow your business.</div><div class="sub">Customer behaviour, revenue intelligence and predictive churn analytics in one workspace.</div>',unsafe_allow_html=True)
with right:
    st.markdown("<div style='height:18px'></div><div class='pill'>● SYSTEM ONLINE</div>",unsafe_allow_html=True)

st.markdown("<div style='height:22px'></div>",unsafe_allow_html=True)
n = len(filtered)
active = filtered[filtered.Churn == 0]
churned = filtered[filtered.Churn == 1]
revenue = filtered.Total_Spend.sum()
churn_rate = churned.shape[0]/n*100 if n else 0
aov = filtered.Average_Order_Value.mean() if n else 0
orders_total = filtered.Orders.sum() if n else 0
k1,k2,k3,k4 = st.columns(4,gap="medium")
with k1: card("Customer revenue",f"₹{revenue:,.0f}",f"{orders_total:,} lifetime orders","₹")
with k2: card("Customers analysed",f"{n:,}",f"{len(active):,} currently active","◎")
with k3: card("Churn rate",f"{churn_rate:.1f}%",f"{len(churned):,} churned customers","↗")
with k4: card("Average order value",f"₹{aov:,.0f}","Mean value per order","▤")

st.markdown("<div style='height:16px'></div>",unsafe_allow_html=True)
if n:
    st.markdown(f'<div class="insight">✦ &nbsp;<strong>Retention signal</strong> — {churn_rate:.1f}% of customers in the current selection are labelled as churned in this synthetic dataset. Prioritize recency, satisfaction and engagement when investigating risk.</div>',unsafe_allow_html=True)
else:
    st.warning("No customers match the selected filters. Change the filters to continue.")

st.markdown("<div style='height:22px'></div>",unsafe_allow_html=True)

# ----------------------------- TABS -----------------------------
tab_overview,tab_customers,tab_churn,tab_segments,tab_lab = st.tabs([
    "◈  Business overview","◎  Customer behaviour","⌁  Churn analytics","◉  Segmentation","⚡  Prediction lab"
])

# ----------------------------- OVERVIEW -----------------------------
with tab_overview:
    heading("01 / BUSINESS PERFORMANCE","Revenue & sales intelligence","Understand how customer spend is distributed across product categories, channels and membership tiers.")
    if filtered.empty:
        st.info("No data available for these filters.")
    else:
        c1,c2 = st.columns(2,gap="large")
        with c1:
            with st.container(border=True):
                cat = filtered.groupby("Category",as_index=False).Total_Spend.sum().sort_values("Total_Spend",ascending=False)
                fig = px.bar(cat,x="Category",y="Total_Spend",color="Category",title="Revenue by product category",color_discrete_map=PALETTE)
                fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Customer spend (₹)")
                st.plotly_chart(style(fig,360),use_container_width=True)
        with c2:
            with st.container(border=True):
                channel_df = filtered.groupby("Channel",as_index=False).Total_Spend.sum()
                fig = px.pie(channel_df,names="Channel",values="Total_Spend",hole=.66,title="Revenue mix by shopping channel",color="Channel",color_discrete_map=PALETTE)
                fig.update_traces(textposition="outside",textinfo="label+percent")
                st.plotly_chart(style(fig,360),use_container_width=True)
        with st.container(border=True):
            month_data = filtered.copy()
            month_data["Recency Band"] = pd.cut(month_data.Days_Since_Last_Order,[0,30,60,90,120,180],labels=["0–30","31–60","61–90","91–120","121–180"])
            band = month_data.groupby("Recency Band",observed=False,as_index=False).agg(Customers=("Customer_ID","count"),Spend=("Total_Spend","sum"))
            fig = go.Figure()
            fig.add_trace(go.Bar(x=band["Recency Band"],y=band.Customers,name="Customers",marker_color="#8b7bff"))
            fig.add_trace(go.Scatter(x=band["Recency Band"],y=band.Spend,name="Total spend (₹)",yaxis="y2",mode="lines+markers",line=dict(color="#39d4c8",width=3)))
            fig.update_layout(title="Customer recency distribution",xaxis_title="Days since last order",yaxis=dict(title="Customers"),yaxis2=dict(title="Total spend (₹)",overlaying="y",side="right"))
            st.plotly_chart(style(fig,330),use_container_width=True)

# ----------------------------- CUSTOMER BEHAVIOUR -----------------------------
with tab_customers:
    heading("02 / CUSTOMER UNDERSTANDING","Customer behaviour analysis","Explore order frequency, spend patterns, satisfaction and engagement signals.")
    if filtered.empty:
        st.info("No data available for these filters.")
    else:
        c1,c2 = st.columns(2,gap="large")
        with c1:
            with st.container(border=True):
                fig = px.histogram(filtered,x="Orders",color="Membership",nbins=18,barmode="overlay",opacity=.8,title="Distribution of customer orders",color_discrete_map=PALETTE)
                fig.update_layout(xaxis_title="Number of orders",yaxis_title="Customers")
                st.plotly_chart(style(fig,350),use_container_width=True)
        with c2:
            with st.container(border=True):
                fig = px.box(filtered,x="Membership",y="Total_Spend",color="Membership",title="Customer lifetime spend by membership",color_discrete_map=PALETTE)
                fig.update_layout(xaxis_title="",yaxis_title="Total spend (₹)",showlegend=False)
                st.plotly_chart(style(fig,350),use_container_width=True)
        with st.container(border=True):
            fig = px.scatter(filtered.sample(min(900,len(filtered)),random_state=10),x="Days_Since_Last_Order",y="Total_Spend",color="Satisfaction_Score",size="Orders",hover_data=["Customer_ID","Membership","Category"],color_continuous_scale=["#ff7185","#ffba62","#39d4c8"],title="Recency vs customer lifetime spend")
            fig.update_layout(xaxis_title="Days since last order",yaxis_title="Total spend (₹)")
            st.plotly_chart(style(fig,370),use_container_width=True)
        st.markdown("**Customer summary by membership**")
        summary = filtered.groupby("Membership").agg(Customers=("Customer_ID","count"),Avg_Orders=("Orders","mean"),Avg_Spend=("Total_Spend","mean"),Avg_Satisfaction=("Satisfaction_Score","mean"),Churn_Rate=("Churn","mean")).reset_index()
        summary["Churn_Rate"] = (summary.Churn_Rate*100).round(1)
        summary = summary.round(2)
        st.dataframe(summary,use_container_width=True,hide_index=True)

# ----------------------------- CHURN ANALYTICS -----------------------------
with tab_churn:
    heading("03 / RETENTION INTELLIGENCE","Churn risk analytics","Identify behaviour patterns associated with customers who have stopped engaging.")
    if filtered.empty:
        st.info("No data available for these filters.")
    else:
        c1,c2 = st.columns(2,gap="large")
        with c1:
            with st.container(border=True):
                churn_by_tier = filtered.groupby("Membership",as_index=False).Churn.mean()
                churn_by_tier["Churn Rate (%)"] = churn_by_tier.Churn*100
                fig = px.bar(churn_by_tier,x="Membership",y="Churn Rate (%)",color="Membership",title="Churn rate by membership tier",color_discrete_map=PALETTE)
                fig.update_layout(showlegend=False,xaxis_title="",yaxis_title="Churn rate (%)")
                st.plotly_chart(style(fig,350),use_container_width=True)
        with c2:
            with st.container(border=True):
                status_data = filtered.assign(Customer_Status=np.where(filtered.Churn==1,"Churned","Active")).groupby(["Category","Customer_Status"],as_index=False).size()
                fig = px.bar(status_data,x="Category",y="size",color="Customer_Status",barmode="group",title="Active vs churned customers by category",color_discrete_map={"Active":"#42d99b","Churned":"#ff7185"})
                fig.update_layout(xaxis_title="",yaxis_title="Customers")
                st.plotly_chart(style(fig,350),use_container_width=True)
        with st.container(border=True):
            risk = filtered.groupby(pd.cut(filtered.Days_Since_Last_Order,[0,30,60,90,120,180]),observed=False).agg(Customers=("Customer_ID","count"),Churn_Rate=("Churn","mean")).reset_index()
            # Plotly cannot JSON-serialize pandas Interval objects; convert bins to labels.
            risk["Days_Since_Last_Order"] = risk["Days_Since_Last_Order"].astype(str)
            risk["Churn Rate (%)"] = risk.Churn_Rate*100
            fig = px.line(risk,x="Days_Since_Last_Order",y="Churn Rate (%)",markers=True,title="Churn rate by days since last order")
            fig.update_traces(line_color="#ff7185",line_width=3,marker_size=9)
            fig.update_layout(xaxis_title="Days since last order",yaxis_title="Churn rate (%)")
            st.plotly_chart(style(fig,320),use_container_width=True)
            st.caption("Churn labels are generated for this demo. Patterns are illustrative, not causal evidence.")

# ----------------------------- SEGMENTATION -----------------------------
with tab_segments:
    heading("04 / CUSTOMER SEGMENTS","Behavioural segmentation with K-Means","Group customers using spend, frequency, recency and engagement features.")
    k = st.slider("Number of customer segments",2,5,3)
    if len(filtered)<k:
        st.warning(f"At least {k} customers are needed for clustering.")
    elif filtered.empty:
        st.info("No data available for these filters.")
    else:
        segment_df = filtered.copy()
        features = ["Days_Since_Last_Order","Orders","Total_Spend","Satisfaction_Score","App_Sessions_30d"]
        scaler = StandardScaler()
        scaled = scaler.fit_transform(segment_df[features])
        model = KMeans(n_clusters=k,random_state=42,n_init=10)
        segment_df["Segment"] = ["Segment "+str(x+1) for x in model.fit_predict(scaled)]
        c1,c2 = st.columns([1.35,1],gap="large")
        with c1:
            with st.container(border=True):
                fig = px.scatter(segment_df.sample(min(1000,len(segment_df)),random_state=4),x="Days_Since_Last_Order",y="Total_Spend",color="Segment",size="Orders",hover_data=["Customer_ID","Satisfaction_Score","Membership"],title="Customer segments: recency vs spend",color_discrete_sequence=["#8b7bff","#39d4c8","#ffba62","#5b9cff","#ff7185"])
                fig.update_layout(xaxis_title="Days since last order",yaxis_title="Total spend (₹)")
                st.plotly_chart(style(fig,420),use_container_width=True)
        with c2:
            with st.container(border=True):
                st.markdown("**Segment profile**")
                profile = segment_df.groupby("Segment").agg(Customers=("Customer_ID","count"),Avg_Recency=("Days_Since_Last_Order","mean"),Avg_Orders=("Orders","mean"),Avg_Spend=("Total_Spend","mean"),Avg_Satisfaction=("Satisfaction_Score","mean"),Churn_Rate=("Churn","mean")).round(2).reset_index()
                profile["Churn_Rate"] = (profile.Churn_Rate*100).round(1)
                st.dataframe(profile,use_container_width=True,hide_index=True)
                st.caption("Cluster names are algorithmic labels. Interpret each segment using its profile.")

# ----------------------------- PREDICTION LAB -----------------------------
with tab_lab:
    heading("05 / MACHINE LEARNING","Customer churn prediction lab","Train a Random Forest classifier and estimate churn risk from a customer behaviour profile.")
    feature_cols = ["Age","Days_Since_Last_Order","Orders","Average_Order_Value","Discount_Usage_Pct","Returns","Support_Tickets","Satisfaction_Score","Email_Open_Rate","App_Sessions_30d","Purchase_Frequency"]
    X = df[feature_cols]
    y = df["Churn"]
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.22,random_state=42,stratify=y)
    clf = RandomForestClassifier(n_estimators=140,max_depth=9,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1)
    clf.fit(X_train,y_train)
    pred = clf.predict(X_test)
    prob = clf.predict_proba(X_test)[:,1]
    accuracy = accuracy_score(y_test,pred)
    precision = precision_score(y_test,pred,zero_division=0)
    recall = recall_score(y_test,pred,zero_division=0)
    f1 = f1_score(y_test,pred,zero_division=0)
    try: auc = roc_auc_score(y_test,prob)
    except ValueError: auc = 0

    sim,diagnostics = st.columns([1.15,1],gap="large")
    with sim:
        with st.container(border=True):
            st.markdown("**Customer profile inputs**")
            st.caption("Adjust the values to simulate a customer.")
            age_in = st.slider("Customer age",18,70,34)
            recency_in = st.slider("Days since last order",1,180,75)
            orders_in = st.slider("Lifetime orders",1,40,5)
            aov_in = st.slider("Average order value (₹)",250,7000,1600,step=50)
            discount_in = st.slider("Discount usage (%)",0,40,12)
            returns_in = st.slider("Number of returns",0,12,1)
            support_in = st.slider("Support tickets",0,10,1)
            satisfaction_in = st.slider("Satisfaction score",1.0,5.0,3.8,step=.1)
            email_in = st.slider("Email open rate (%)",0,100,40)
            sessions_in = st.slider("App sessions (last 30 days)",0,50,10)
            frequency_in = st.slider("Purchase frequency (orders/month)",.01,5.0,.35,step=.01)
            sample = pd.DataFrame([[age_in,recency_in,orders_in,aov_in,discount_in,returns_in,support_in,satisfaction_in,email_in,sessions_in,frequency_in]],columns=feature_cols)
            risk_prob = clf.predict_proba(sample)[0][1]
            st.markdown("---")
            st.markdown("**Prediction result**")
            if risk_prob >= .65:
                st.error(f"HIGH CHURN RISK · {risk_prob*100:.1f}%")
                st.write("Suggested action: investigate recent experience and consider a relevant retention offer.")
            elif risk_prob >= .35:
                st.warning(f"MEDIUM CHURN RISK · {risk_prob*100:.1f}%")
                st.write("Suggested action: monitor engagement and send a personalized reactivation message.")
            else:
                st.success(f"LOW CHURN RISK · {risk_prob*100:.1f}%")
                st.write("Suggested action: maintain engagement and reward repeat purchasing.")
            st.progress(float(np.clip(risk_prob,0,1)))
            st.caption("This probability is a model output from synthetic training data, not a validated real-world churn probability.")
    with diagnostics:
        with st.container(border=True):
            st.markdown("**Model validation**")
            st.caption("Held-out test set · Random Forest classifier")
            m1,m2 = st.columns(2)
            m1.metric("Accuracy",f"{accuracy*100:.1f}%")
            m2.metric("ROC-AUC",f"{auc:.3f}")
            m3,m4 = st.columns(2)
            m3.metric("Precision",f"{precision:.3f}")
            m4.metric("Recall",f"{recall:.3f}")
            st.markdown("---")
            importance = pd.DataFrame({"Feature":feature_cols,"Importance":clf.feature_importances_}).sort_values("Importance",ascending=True)
            fig = px.bar(importance,x="Importance",y="Feature",orientation="h",title="Model feature importance",color="Importance",color_continuous_scale=["#51469b","#8b7bff","#39d4c8"])
            fig.update_layout(coloraxis_showscale=False,xaxis_title="Relative importance",yaxis_title="")
            st.plotly_chart(style(fig,390),use_container_width=True)
            cm = confusion_matrix(y_test,pred)
            fig_cm = px.imshow(cm,text_auto=True,x=["Predicted active","Predicted churn"],y=["Actual active","Actual churn"],color_continuous_scale=["#18253a","#7668ed"],title="Confusion matrix")
            fig_cm.update_layout(xaxis_title="",yaxis_title="")
            st.plotly_chart(style(fig_cm,300),use_container_width=True)

# ----------------------------- RAW DATA + FOOTER -----------------------------
st.markdown("<div style='height:18px'></div>",unsafe_allow_html=True)
with st.expander("⌕  Inspect customer records"):
    st.caption(f"Showing up to 100 rows from {len(filtered):,} filtered customers.")
    st.dataframe(filtered.head(100),use_container_width=True,hide_index=True)

st.markdown('<div style="text-align:center;color:#65758d;font-size:11px;padding:28px 0 5px;">RETAILPULSE · CUSTOMER INTELLIGENCE PLATFORM · SYNTHETIC DEMONSTRATION DATA</div>',unsafe_allow_html=True)
