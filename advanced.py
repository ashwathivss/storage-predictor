import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

ALERT_MB = 64.0              # alert line (80% of 0.08 GB)
PRICE_PER_GB_MONTH = 0.10    # illustrative assumption, not a real price
TOTAL_MB = 100               # space the administrator can share across the tables
STEP_MB = 10
WEIGHTS = {"logs": 3, "orders": 2, "customers": 1}   # administrator's priority

hist = pd.read_csv("data/history.csv", parse_dates=["date"]).sort_values(["table_name", "date"])
hist["growth_MB"] = hist.groupby("table_name")["size_bytes"].diff() / 1e6
hist = hist.dropna(subset=["growth_MB"])

# 1) Anomaly detection: unusual daily growth
found = []
for name, g in hist.groupby("table_name"):
    X = g[["growth_MB"]].values
    iso = IsolationForest(contamination=0.02, random_state=0).fit(X)
    found.append(g[iso.predict(X) == -1][["table_name", "date", "growth_MB"]])
anom = pd.concat(found)
anom.to_csv("data/anomalies.csv", index=False)
print("Anomalies (unusual daily growth):")
print(anom.to_string(index=False))

# 2) Dynamic programming: split TOTAL_MB across tables, minimising weighted shortfall
fc = pd.read_csv("data/forecast.csv").sort_values(["table_name", "days_ahead"])
need = fc.groupby("table_name")["upper"].last() / 1e6          # MB needed at day +90
names = list(need.index)
units = TOTAL_MB // STEP_MB
INF = float("inf")
dp = [[INF] * (units + 1) for _ in range(len(names) + 1)]
pick = [[0] * (units + 1) for _ in range(len(names) + 1)]
dp[0][0] = 0.0
for i, name in enumerate(names, start=1):
    w = WEIGHTS[name]
    for u in range(units + 1):
        for k in range(u + 1):
            cost = dp[i - 1][u - k] + w * max(0.0, need[name] - k * STEP_MB)
            if cost < dp[i][u]:
                dp[i][u] = cost
                pick[i][u] = k
got, u = {}, units
for i in range(len(names), 0, -1):
    k = pick[i][u]
    got[names[i - 1]] = k * STEP_MB
    u -= k
alloc = pd.DataFrame([{
    "table_name": n,
    "need_day90_MB": round(need[n], 1),
    "allocated_MB": got[n],
    "shortfall_MB": round(max(0.0, need[n] - got[n]), 1),
    "weight": WEIGHTS[n],
} for n in names])
alloc.to_csv("data/allocation.csv", index=False)
print(f"\nAllocation of {TOTAL_MB} MB:")
print(alloc.to_string(index=False))

# 3) Cost of recommended capacity (illustrative price)
rec = pd.read_csv("data/recommendations.csv")
rec["recommended_cost_usd_month"] = (rec["recommended_capacity_MB"] / 1000 * PRICE_PER_GB_MONTH).round(4)
rec["extra_cost_usd_month"] = (rec["extra_vs_80MB"] / 1000 * PRICE_PER_GB_MONTH).round(4)
rec.to_csv("data/cost.csv", index=False)
print("\nCost of recommended capacity (illustrative, USD per month):")
print(rec[["table", "recommended_capacity_MB", "recommended_cost_usd_month", "extra_cost_usd_month"]].to_string(index=False))

# 4) What-if: days until the alert line at different growth rates
rows = []
for name, g in hist.groupby("table_name"):
    g = g.sort_values("date").reset_index(drop=True)
    day = np.arange(len(g)).reshape(-1, 1)
    slope = LinearRegression().fit(day, g["size_bytes"].values).coef_[0] / 1e6
    last = g["size_bytes"].iloc[-1] / 1e6
    for k in [1.0, 1.5, 2.0, 3.0]:
        days = (ALERT_MB - last) / (k * slope) if last < ALERT_MB else 0
        rows.append({"table_name": name, "growth_multiplier": k, "days_to_alert": round(days)})
whatif = pd.DataFrame(rows)
whatif.to_csv("data/whatif.csv", index=False)
print("\nWhat-if: days until the 64 MB line:")
print(whatif.pivot(index="table_name", columns="growth_multiplier", values="days_to_alert").to_string())