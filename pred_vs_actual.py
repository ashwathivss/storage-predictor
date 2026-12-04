import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

TRAIN_DAYS = 150
hist = pd.read_csv("data/history.csv", parse_dates=["date"])

rows = []
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=False)

for ax, (name, g) in zip(axes, hist.groupby("table_name")):
    g = g.sort_values("date").reset_index(drop=True)
    g["day"] = np.arange(len(g))
    train = g[g["day"] < TRAIN_DAYS]
    test = g[g["day"] >= TRAIN_DAYS].copy()

    model = LinearRegression().fit(train[["day"]], train["size_bytes"])
    test["predicted"] = model.predict(test[["day"]])
    test["abs_error_pct"] = np.abs(test["size_bytes"] - test["predicted"]) / test["size_bytes"] * 100

    mape = test["abs_error_pct"].mean()
    print(f"{name}: MAPE {mape:.3f}%  (max daily error {test['abs_error_pct'].max():.3f}%)")

    for _, r in test.iterrows():
        rows.append({
            "table_name": name,
            "date": r["date"].date(),
            "actual_MB": round(r["size_bytes"] / 1e6, 3),
            "predicted_MB": round(r["predicted"] / 1e6, 3),
            "abs_error_pct": round(r["abs_error_pct"], 4),
        })

    ax.plot(test["date"], test["size_bytes"] / 1e6, marker=".", label="Actual (MB)", color="#1f4e79")
    ax.plot(test["date"], test["predicted"] / 1e6, linestyle="--", label="Predicted (MB)", color="#c0392b")
    ax.set_title(f"{name}: predicted vs actual, days 151-180 (MAPE {mape:.3f}%)")
    ax.set_ylabel("Size (MB)")
    ax.grid(alpha=0.3)
    ax.legend()

axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("pred_vs_actual.png", dpi=200)

out = pd.DataFrame(rows)
out.to_csv("data/pred_vs_actual.csv", index=False)
print(f"\nSaved {len(out)} rows to data/pred_vs_actual.csv and pred_vs_actual.png")