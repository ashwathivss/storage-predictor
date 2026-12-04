import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from lightgbm import LGBMRegressor

TRAIN_DAYS = 150

df = pd.read_csv("data/history.csv", parse_dates=["date"])

def mape(actual, predicted):
    return np.mean(np.abs((actual - predicted) / actual)) * 100

rows = []
for name, group in df.groupby("table_name"):
    group = group.sort_values("date").reset_index(drop=True)
    group["day"] = np.arange(len(group))
    group["dow"] = group["date"].dt.day_of_week          # 0 = Monday
    group["growth"] = group["size_bytes"].diff()        # change from yesterday

    train = group[group["day"] < TRAIN_DAYS].copy()
    test = group[group["day"] >= TRAIN_DAYS].copy()
    actual = test["size_bytes"].values
    last_train = train["size_bytes"].iloc[-1]

    # Model 1: Naive (tomorrow = today)
    naive_pred = np.repeat(last_train, len(test))

    # Model 2: LinearRegression (from step 4)
    lr = LinearRegression().fit(train[["day"]], train["size_bytes"])
    lr_pred = lr.predict(test[["day"]])

    # Model 3: LightGBM predicts daily growth, then adds it up
    # Predicting growth (not size) lets trees handle a rising level
    train_g = train.dropna(subset=["growth"])
    gbm = LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1)
    gbm.fit(train_g[["dow", "day"]], train_g["growth"])
    daily_growth = gbm.predict(test[["dow", "day"]])
    gbm_pred = last_train + np.cumsum(daily_growth)

    rows.append({
        "table": name,
        "Naive": mape(actual, naive_pred),
        "LinearRegression": mape(actual, lr_pred),
        "LightGBM": mape(actual, gbm_pred),
    })

res = pd.DataFrame(rows)
print(res.round(2).to_string(index=False))

best = res.set_index("table").idxmin(axis=1)
print("\nBest per table:")
print(best.to_string())