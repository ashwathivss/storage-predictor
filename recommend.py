import numpy as np
import pandas as pd

CAPACITY_MB = 80.0            # current capacity setting (0.08 GB)
THRESHOLD = 0.8               # alert line = 80% of capacity
ALERT_MB = CAPACITY_MB * THRESHOLD
PLAN_MB = CAPACITY_MB * 0.5   # "plan capacity" starts at 50% of capacity

hist = pd.read_csv("data/history.csv", parse_dates=["date"])
fc = pd.read_csv("data/forecast.csv", parse_dates=["date"])

rows = []
for name, g in hist.groupby("table_name"):
    current = g.sort_values("date")["size_bytes"].iloc[-1] / 1e6
    f = fc[fc["table_name"] == name].sort_values("date")
    pred90 = f["predicted"].iloc[-1] / 1e6
    upper90 = f["upper"].iloc[-1] / 1e6
    crossed = f[f["upper"] / 1e6 > ALERT_MB]

    if current > ALERT_MB:
        rec = "Increase capacity now"
    elif not crossed.empty:
        days = int(crossed.iloc[0]["days_ahead"])
        rec = f"Increase capacity (limit in {days} days)"
    elif upper90 > PLAN_MB:
        rec = "Plan capacity"
    else:
        rec = "Monitor"

    recommended = np.ceil(upper90 / THRESHOLD / 10) * 10   # 20% headroom, rounded up to 10 MB
    extra = max(0.0, recommended - CAPACITY_MB)
    rows.append({
        "table": name,
        "current_MB": round(current, 1),
        "predicted_day90_MB": round(pred90, 1),
        "upper_day90_MB": round(upper90, 1),
        "recommendation": rec,
        "recommended_capacity_MB": int(recommended),
        "extra_vs_80MB": int(extra),
    })

out = pd.DataFrame(rows)
out.to_csv("data/recommendations.csv", index=False)
print(out.to_string(index=False))
print("\nSaved data/recommendations.csv")