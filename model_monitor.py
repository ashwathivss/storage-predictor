import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

TRAIN_START = 150        # first predicted day (day 151, as in the report)
ROLL = 7                 # rolling window in days
RETRAIN_ERROR = 0.10     # retrain when the 7-day average error is above this (percent)

hist = pd.read_csv("data/history.csv", parse_dates=["date"])
rows = []

for name, g in hist.groupby("table_name"):
    g = g.sort_values("date").reset_index(drop=True)
    y = g["size_bytes"].values.astype(float)
    day = np.arange(len(g)).reshape(-1, 1)
    for t in range(TRAIN_START, len(g)):
        model = LinearRegression().fit(day[:t], y[:t])    # train only on days before t
        pred = model.predict(day[t:t + 1])[0]
        err = abs(y[t] - pred) / y[t] * 100
        rows.append({
            "table_name": name,
            "date": g["date"].iloc[t].date(),
            "actual_MB": round(y[t] / 1e6, 3),
            "predicted_MB": round(pred / 1e6, 3),
            "abs_error_pct": round(err, 4),
        })

errs = pd.DataFrame(rows)
errs["rolling_7d_error_pct"] = errs.groupby("table_name")["abs_error_pct"].transform(
    lambda s: s.rolling(ROLL).mean()).round(4)
errs["retrain_needed"] = errs["rolling_7d_error_pct"] > RETRAIN_ERROR
errs.to_csv("data/model_errors.csv", index=False)

print(f"Retrain rule: 7-day average error above {RETRAIN_ERROR}%\n")
for name, g in errs.groupby("table_name"):
    flagged = g[g["retrain_needed"]]
    first = str(flagged["date"].iloc[0]) if len(flagged) else "never"
    print(f"{name}: mean error {g['abs_error_pct'].mean():.3f}% | "
          f"latest 7-day {g['rolling_7d_error_pct'].iloc[-1]:.3f}% | "
          f"retrain first flagged: {first}")
print("\nSaved data/model_errors.csv")