import pandas as pd
import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression

THRESHOLD = 0.8

st.set_page_config(page_title="Storage Predictor", layout="wide")
st.title("Database Storage Predictor")

history = pd.read_csv("data/history.csv", parse_dates=["date"])
forecast = pd.read_csv("data/forecast.csv", parse_dates=["date"])
tables = sorted(history["table_name"].unique())

# capacity slider: default 0.08 GB (80 MB) for the real-data run
capacity_gb = st.slider("Capacity limit (GB)", min_value=0.01, max_value=0.2, value=0.08, step=0.01)
limit_gb = capacity_gb * THRESHOLD
limit_bytes = limit_gb * 1e9

choice = st.selectbox("Table", tables)

h = history[history["table_name"] == choice].set_index("date")["size_bytes"] / 1e9
f = forecast[forecast["table_name"] == choice].set_index("date")

chart = pd.DataFrame({
    "Actual (GB)": h,
    "Predicted (GB)": f["predicted"] / 1e9,
    "Upper bound (GB)": f["upper"] / 1e9,
    "Lower bound (GB)": f["lower"] / 1e9,
})
st.line_chart(chart)

st.subheader("Alert status")
over = f["upper"] > limit_bytes
if over.any():
    first = f[over].iloc[0]
    days = int(first["days_ahead"])
    if days == 1:
        st.error(f"Already above the {limit_gb:.3f} GB alert line.")
    else:
        st.warning(f"Reaches the {limit_gb:.3f} GB alert line in {days} days "
                   f"(on {first.name.date()}).")
else:
    st.success(f"Stays under the {limit_gb:.3f} GB alert line for 90 days.")

st.subheader("All tables")
summary = []
for name in tables:
    ff = forecast[forecast["table_name"] == name]
    peak = ff["upper"].max()
    summary.append({
        "table": name,
        "day +90 upper (GB)": round(ff["upper"].iloc[-1] / 1e9, 3),
        "status": "ALERT" if peak > limit_bytes else "OK",
    })
st.dataframe(pd.DataFrame(summary), hide_index=True)
st.subheader("Recommendations")
rec = pd.read_csv("data/recommendations.csv")
st.dataframe(rec, hide_index=True)
st.caption("Current capacity vs recommended capacity (MB)")
import altair as alt

long = rec.melt(id_vars="table", value_vars=["current_MB", "recommended_capacity_MB"],
                var_name="measure", value_name="MB")
long["measure"] = long["measure"].map({"current_MB": "Current", "recommended_capacity_MB": "Recommended"})

bars = (
    alt.Chart(long)
    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    .encode(
        x=alt.X("measure:N", axis=None, sort=["Current", "Recommended"]),
        y=alt.Y("MB:Q", title="Capacity (MB)"),
        color=alt.Color(
            "measure:N", title=None,
            scale=alt.Scale(domain=["Current", "Recommended"], range=["#9ec5e8", "#1f4e79"]),
            legend=alt.Legend(orient="top"),
        ),
        column=alt.Column(
            "table:N", title=None,
            header=alt.Header(labelOrient="bottom", labelAngle=0, labelPadding=12,
                              labelFontSize=13, labelFontWeight="bold"),
        ),
        tooltip=["table:N", "measure:N", alt.Tooltip("MB:Q", format=".1f")],
    )
    .properties(width=130, height=300, title="Current vs recommended capacity (MB)")
    .configure_view(strokeWidth=0)
    .configure_axis(labelFontSize=12, titleFontSize=13, gridColor="#e6e6e6")
    .configure_facet(spacing=90)
)
st.altair_chart(bars, width="stretch")
st.subheader("Live monitor (PostgreSQL)")
import psycopg2
from monitor import DB

@st.cache_data(ttl=60)
def load_monitor():
    c = psycopg2.connect(**DB)
    cur = c.cursor()
    cur.execute("SELECT table_name, recorded_at, size_bytes, row_count, growth_bytes_per_day "
                "FROM monitor_history ORDER BY table_name, recorded_at")
    cols = [d[0] for d in cur.description]
    d = pd.DataFrame(cur.fetchall(), columns=cols)
    c.close()
    return d

mon = load_monitor()
mon["size_MB"] = (mon["size_bytes"] / 1e6).round(1)
mon["growth_MB_per_day"] = (mon["growth_bytes_per_day"] / 1e6).round(3)
st.dataframe(mon[["table_name", "recorded_at", "size_MB", "row_count", "growth_MB_per_day"]],
             hide_index=True)

if mon.groupby("table_name").size().max() > 1:
    st.line_chart(mon.pivot(index="recorded_at", columns="table_name", values="size_MB"))
else:
    st.caption("The daily size graph appears after two or more monitor snapshots.")
    import numpy as np
from sklearn.linear_model import LinearRegression

st.subheader("Prediction vs actual")
try:
    me = pd.read_csv("data/model_errors.csv", parse_dates=["date"])
    pick_t = st.selectbox("Table for prediction check", sorted(me["table_name"].unique()), key="pva")
    d = me[me["table_name"] == pick_t].set_index("date")[["actual_MB", "predicted_MB"]]
    st.line_chart(d)
    st.caption("Days 151 to 180: actual size against the model's prediction (MB).")
except FileNotFoundError:
    st.info("Run model_monitor.py first.")

st.subheader("Anomalies in daily growth")
try:
    st.dataframe(pd.read_csv("data/anomalies.csv"), hide_index=True)
    st.caption("Days whose growth is unusual compared with the rest of the history.")
except FileNotFoundError:
    st.info("Run advanced.py first.")

st.subheader("Space allocation (shared budget)")
try:
    st.dataframe(pd.read_csv("data/allocation.csv"), hide_index=True)
    st.caption("Dynamic programming split of the shared space, with logs weighted highest.")
except FileNotFoundError:
    st.info("Run advanced.py first.")

st.subheader("Cost of recommended capacity")
try:
    cst = pd.read_csv("data/cost.csv")
    st.dataframe(cst[["table", "recommended_capacity_MB", "recommended_cost_usd_month", "extra_cost_usd_month"]],
                 hide_index=True)
    st.caption("Illustrative price: 0.10 USD per GB per month. Not a real price.")
except FileNotFoundError:
    st.info("Run advanced.py first.")

st.subheader("What-if: growth multiplier")
mult = st.slider("Growth multiplier", min_value=1.0, max_value=3.0, value=1.0, step=0.5)
wi = []
for name, g in history.groupby("table_name"):
    g = g.sort_values("date").reset_index(drop=True)
    day = np.arange(len(g)).reshape(-1, 1)
    slope = LinearRegression().fit(day, g["size_bytes"].values).coef_[0] / 1e6
    last = g["size_bytes"].iloc[-1] / 1e6
    days = (64.0 - last) / (mult * slope) if last < 64.0 else 0
    wi.append({"table": name, "current_MB": round(last, 1),
               "growth_MB_per_day": round(mult * slope, 3),
               "days_to_alert": round(days)})
st.dataframe(pd.DataFrame(wi), hide_index=True)
st.caption("Drag the slider to see when each table reaches the 64 MB line if growth changes.")
st.subheader("Storage strategy comparison")
try:
    strat = pd.read_csv("data/strategies.csv")
    st.dataframe(strat, hide_index=True)
    st.caption("Weighted shortfall by strategy (lower bars are better)")
    st.bar_chart(strat.set_index("strategy")["weighted_shortfall"])
    st.caption("Lower weighted shortfall is better. Cost is illustrative, at 0.10 USD per GB per month.")
except FileNotFoundError:
    st.info("Run compare_strategies.py first.")