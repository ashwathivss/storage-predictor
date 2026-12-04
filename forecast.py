import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from prophet import Prophet

logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

TRAIN_DAYS = 150
df = pd.read_csv("data/history.csv", parse_dates=["date"])

def mape(actual, predicted):
    return np.mean(np.abs((actual - predicted) / actual)) * 100

for name, group in df.groupby("table_name"):
    group = group.sort_values("date").reset_index(drop=True)
    group["day"] = np.arange(len(group))
    scale = group["size_bytes"].max()
    train = group[group["day"] < TRAIN_DAYS]
    test = group[group["day"] >= TRAIN_DAYS]
    actual = test["size_bytes"].values

    lr = LinearRegression().fit(train[["day"]], train["size_bytes"])
    lr_err = mape(actual, lr.predict(test[["day"]]))

    try:
        m = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
        m.fit(pd.DataFrame({"ds": train["date"], "y": train["size_bytes"] / scale}))
        p = m.predict(pd.DataFrame({"ds": test["date"]}))["yhat"].values * scale
        pr_text = f"{mape(actual, p):.2f}%"
    except Exception:
        pr_text = "failed"

    print(f"{name}: LinearRegression {lr_err:.2f}% | Prophet {pr_text}")