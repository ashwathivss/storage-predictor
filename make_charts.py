import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1) Bar chart of MAPE for the four models
tables = ["customers", "logs", "orders"]
mape = {
    "Naive":            [9.12, 9.03, 9.11],
    "LinearRegression": [0.02, 0.24, 0.01],
    "Prophet":          [0, 0, 0],          # failed on real data
    "LightGBM":         [0.08, 0.13, 0.02],
}
x = np.arange(len(tables)); width = 0.2
fig, ax = plt.subplots(figsize=(9, 5))
for i, (model, vals) in enumerate(mape.items()):
    bars = ax.bar(x + (i - 1.5) * width, vals, width, label=model)
    for b, v in zip(bars, vals):
        label = "failed" if (model == "Prophet" and v == 0) else f"{v:.2f}%"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, label, ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(tables)
ax.set_ylabel("MAPE (%)  lower is better")
ax.set_title("Model comparison on real measurements (days 151-180)")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("model_bar.png", dpi=200)

# 2) Line graph: history and 90-day forecast for logs
TABLE = "logs"
hist = pd.read_csv("data/history.csv", parse_dates=["date"])
fc = pd.read_csv("data/forecast.csv", parse_dates=["date"])
h = hist[hist["table_name"] == TABLE]
f = fc[fc["table_name"] == TABLE]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(h["date"], h["size_bytes"] / 1e6, label="Actual (MB)", color="#1f4e79")
ax.plot(f["date"], f["predicted"] / 1e6, label="Predicted (MB)", color="#c0392b")
ax.fill_between(f["date"], f["lower"] / 1e6, f["upper"] / 1e6, color="#c0392b", alpha=0.2, label="Bounds")
ax.axhline(64, color="orange", ls="--", label="Alert line (64 MB)")
ax.set_title(f"{TABLE}: history and 90-day forecast")
ax.set_ylabel("Size (MB)"); ax.set_xlabel("Date"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("forecast_line.png", dpi=200)

# 3) Growth rate per table: slope of the straight-line trend, MB per day
print("Growth rate (MB per day):")
for name, g in hist.groupby("table_name"):
    g = g.sort_values("date")
    day = np.arange(len(g)).reshape(-1, 1)
    slope = LinearRegression().fit(day, g["size_bytes"].values).coef_[0] / 1e6
    print(f"  {name}: {slope:.3f} MB/day")
print("Saved model_bar.png and forecast_line.png")