import streamlit as st
import pandas as pd
import plotly.express as px
import engine as E

st.set_page_config(page_title="MediSync", page_icon="💊", layout="wide")

# ---------- LUXURY STYLING ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600&family=Inter:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    font-weight: 600;
    color: #1F2933;
    letter-spacing: 0.3px;
}
h1 { border-bottom: 1px solid #D9CFBF; padding-bottom: 0.5rem; }

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E4DBCB;
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(60, 45, 20, 0.06);
}
[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif;
    color: #8A6A3B;
}
[data-testid="stMetricLabel"] {
    color: #6B6358;
    text-transform: uppercase;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
}

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #D9CFBF; }
.stTabs [data-baseweb="tab"] { color: #6B6358; padding: 10px 16px; }
.stTabs [aria-selected="true"] { color: #8A6A3B; }

.stButton > button {
    background: #1F2933;
    color: #FAF7F2;
    border: none;
    border-radius: 6px;
    padding: 0.4rem 1.2rem;
}
.stButton > button:hover { background: #8A6A3B; color: #FFFFFF; }

#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

PALETTE = ["#8A6A3B", "#1F2933", "#5B8A72", "#A63D40", "#C9A24D", "#6B6358"]
HEAT = [[0, "#A63D40"], [0.35, "#E3B778"], [0.6, "#F1ECE3"], [1, "#5B8A72"]]

def style(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#1F2933"),
        margin=dict(t=30, l=10, r=10, b=10),
    )
    return fig

@st.cache_data
def load():
    return (E.stockout_risk(), E.expiry_risk(), E.redistribution_plan(),
            E.procurement_plan(), E.impact_summary())

risk, exp, transfers, proc, impact = load()

LEVELS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

st.title("MediSync: AI Medicine Supply Intelligence")
st.caption("Predict shortages, reduce expiry waste, and redistribute stock across healthcare facilities.")

# ---- KPI cards ----
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Critical alerts", impact["critical_alerts"])
c2.metric("High alerts", impact["high_alerts"])
c3.metric("Transfers proposed", impact["transfers"])
c4.metric("Units redistributed", impact["units_moved"])
c5.metric("Saved from expiry", impact["units_saved_from_expiry"])

st.write("")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Stockout Risk", "Expiry Risk", "Redistribution", "Procurement", "AI Explanations"])

# ---- TAB 1 ----
with tab1:
    st.subheader("Days until stockout, by facility and medicine")
    pivot = risk.pivot(index="medicine", columns="facility", values="days_to_stockout")
    fig = px.imshow(pivot, text_auto=".1f", aspect="auto",
                    color_continuous_scale=HEAT, zmin=0, zmax=30)
    st.plotly_chart(style(fig), use_container_width=True)

    sel = st.multiselect("Filter by risk level", LEVELS, default=["CRITICAL", "HIGH"])
    show = risk[risk["risk"].isin(sel)][["facility", "medicine", "stock", "daily_forecast",
                                          "days_to_stockout", "stockout_date",
                                          "lead_time_days", "risk"]]
    st.dataframe(show, use_container_width=True, hide_index=True)

# ---- TAB 2 ----
with tab2:
    st.subheader("Batches likely to expire before use")
    at_risk = exp[exp["at_risk_units"] > 0]
    fig = px.bar(at_risk, x="batch", y="at_risk_units", color="facility",
                 hover_data=["medicine", "days_to_expiry", "action"],
                 color_discrete_sequence=PALETTE)
    st.plotly_chart(style(fig), use_container_width=True)
    st.dataframe(exp.head(15), use_container_width=True, hide_index=True)

# ---- TAB 3 ----
with tab3:
    st.subheader("Proposed stock transfers")
    st.caption("Constraints checked: donor keeps its own cover, distance within range, "
               "batch still usable after transit.")
    if "approved" not in st.session_state:
        st.session_state.approved = set()

    for i, t in transfers.iterrows():
        a, b = st.columns([5, 1])
        a.markdown(
            f"**{t['medicine']}**: {t['from']} ➜ {t['to']} | **{t['quantity']} units** "
            f"(batch {t['batch']}, expires {t['batch_expiry']}) | "
            f"{t['distance_km']} km, {t['transit_days']} day | "
            f"receiver risk: **{t['receiver_risk']}** | saves {t['units_saved_from_expiry']} from expiry")
        if i in st.session_state.approved:
            b.success("Approved")
        elif b.button("Approve", key=f"ap{i}"):
            st.session_state.approved.add(i)
            st.rerun()
    st.info(f"{len(st.session_state.approved)} of {len(transfers)} proposals approved "
            "by authorised personnel.")

# ---- TAB 4 ----
with tab4:
    st.subheader("Purchase recommendations")
    only = st.checkbox("Show only rows that need an order", value=True)
    df = proc[proc["order_qty"] > 0] if only else proc
    st.dataframe(df, use_container_width=True, hide_index=True)
    fig = px.bar(df, x="facility", y="order_qty", color="medicine", barmode="group",
                 color_discrete_sequence=PALETTE)
    st.plotly_chart(style(fig), use_container_width=True)

# ---- TAB 5 ----
with tab5:
    st.subheader("Why is this happening, and what should we do?")
    col1, col2 = st.columns(2)
    fac = col1.selectbox("Facility", sorted(risk["facility"].unique()))
    med = col2.selectbox("Medicine", sorted(risk["medicine"].unique()))
    for title, text in E.explain_alert(fac, med):
        st.markdown(f"**{title}**")
        st.write(text)