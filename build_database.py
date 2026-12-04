import sqlite3
from datetime import datetime
import pandas as pd

DB = "data/storage.db"
CAPACITY_GB = 0.08
THRESHOLD = 0.8
LIMIT_BYTES = CAPACITY_GB * 1e9 * THRESHOLD
now = datetime.now().isoformat(timespec="seconds")

conn = sqlite3.connect(DB)

# 1. table_metadata: table details and capacity limits
meta = pd.DataFrame({
    "table_name": ["orders", "customers", "logs"],
    "capacity_gb": [CAPACITY_GB] * 3,
    "alert_threshold": [THRESHOLD] * 3,
    "description": ["Customer purchases", "Customer accounts", "System log entries"],
})
meta.to_sql("table_metadata", conn, if_exists="replace", index=False)

# 2. storage_history: observed daily sizes
pd.read_csv("data/history.csv").to_sql("storage_history", conn, if_exists="replace", index=False)

# 3. forecast: predicted sizes
pd.read_csv("data/forecast.csv").to_sql("forecast", conn, if_exists="replace", index=False)

# 4. alert_history: one row per table per run, kept over time
fc = pd.read_csv("data/forecast.csv")
rows = []
for name, g in fc.groupby("table_name"):
    g = g.sort_values("days_ahead")
    crossed = g[g["upper"] > LIMIT_BYTES]
    if crossed.empty:
        status, days = "OK", None
    elif int(crossed.iloc[0]["days_ahead"]) == 1:
        status, days = "OVER", 0
    else:
        status, days = "ALERT", int(crossed.iloc[0]["days_ahead"])
    rows.append({"checked_at": now, "table_name": name, "status": status,
                 "days_to_limit": days, "upper_day90_bytes": int(g["upper"].iloc[-1])})
pd.DataFrame(rows).to_sql("alert_history", conn, if_exists="append", index=False)

# 5. model_performance: MAPE per table and model
perf = pd.read_csv("data/model_compare_all.csv").rename(columns={"table": "table_name"})
perf = perf.melt(id_vars="table_name", var_name="model", value_name="mape_pct")
perf["train_days"] = 150
perf["test_days"] = 30
perf["evaluated_at"] = now
perf.to_sql("model_performance", conn, if_exists="replace", index=False)

# 6. recommendations: storage management actions
rec = pd.read_csv("data/recommendations.csv").rename(columns={"table": "table_name"})
rec.insert(0, "generated_at", now)
rec.to_sql("recommendations", conn, if_exists="replace", index=False)

conn.commit()

for t in ["table_metadata", "storage_history", "forecast",
          "alert_history", "model_performance", "recommendations"]:
    n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print(f"{t:<18} {n} rows")
conn.close()