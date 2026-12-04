import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

HORIZON = 90  # days ahead
df = pd.read_csv("data/history.csv", parse_dates=["date"])
results = []

for name, group in df.groupby("table_name"):
    group = group.sort_values("date").reset_index(drop=True)
    n = len(group)
    day = np.arange(n).reshape(-1, 1)
    y = group["size_bytes"].values.astype(float)

    lr = LinearRegression().fit(day, y)
    sd = np.std(y - lr.predict(day))          # spread of the history around the trend

    fut_day = np.arange(n, n + HORIZON).reshape(-1, 1)
    pred = lr.predict(fut_day)
    lo, up = pred - 1.96 * sd, pred + 1.96 * sd
    dates = pd.date_range(group["date"].max() + pd.Timedelta(days=1), periods=HORIZON)

    results.append(pd.DataFrame({
        "table_name": name,
        "date": dates,
        "days_ahead": np.arange(1, HORIZON + 1),
        "predicted": np.round(np.maximum(pred, 0)).astype("int64"),
        "lower": np.round(np.maximum(lo, 0)).astype("int64"),
        "upper": np.round(np.maximum(up, 0)).astype("int64"),
    }))

out = pd.concat(results)
out.to_csv("data/forecast.csv", index=False)
print(f"Saved {len(out)} rows to data/forecast.csv")

for name in out["table_name"].unique():
    rows = out[(out["table_name"] == name) & (out["days_ahead"].isin([30, 60, 90]))]
    for _, r in rows.iterrows():
        print(f"{name} day +{r['days_ahead']}: {r['predicted']/1e6:.1f} MB (upper {r['upper']/1e6:.1f} MB)")