import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAVE_STATS = True
except ImportError:
    HAVE_STATS = False
warnings.filterwarnings("ignore")
TRAIN_DAYS = 150
FEATS = ["dow", "day"]          # same inputs for the growth-based models

hist = pd.read_csv("data/history.csv", parse_dates=["date"])

def mape(actual, pred):
    return np.mean(np.abs((actual - pred) / actual)) * 100

rows = []
for name, group in hist.groupby("table_name"):
    g = group.sort_values("date").reset_index(drop=True)
    g["day"] = np.arange(len(g))
    g["dow"] = g["date"].dt.dayofweek
    g["growth"] = g["size_bytes"].diff()

    train = g[g["day"] < TRAIN_DAYS]
    test = g[g["day"] >= TRAIN_DAYS]
    actual = test["size_bytes"].values
    last = train["size_bytes"].iloc[-1]
    tr = train.dropna(subset=["growth"])

    preds = {}
    preds["Naive"] = np.repeat(last, len(test))
    preds["LinearRegression"] = LinearRegression().fit(
        train[["day"]], train["size_bytes"]).predict(test[["day"]])

    # growth-based models: predict daily growth, then add it up
    for label, model in [
        ("LightGBM", LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1)),
        ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=0)),
        ("XGBoost", XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3)),
    ]:
        model.fit(tr[FEATS], tr["growth"])
        preds[label] = last + np.cumsum(model.predict(test[FEATS]))

    # statistical time-series models, on MB for numerical stability
    y = train["size_bytes"].values / 1e6
    if HAVE_STATS:
        preds["ARIMA"] = ARIMA(y, order=(1, 1, 0)).fit().forecast(steps=len(test)) * 1e6
        preds["ExpSmoothing"] = ExponentialSmoothing(y, trend="add").fit().forecast(len(test)) * 1e6
    
    row = {"table": name}
    for model, p in preds.items():
        row[model] = round(mape(actual, np.asarray(p, dtype=float)), 3)
    rows.append(row)

res = pd.DataFrame(rows).set_index("table")
print("MAPE (%) on days 151-180, lower is better\n")
print(res.to_string())

# Keep a model only if it beats LinearRegression on every table
print("\nBeats LinearRegression on all tables?")
for model in res.columns:
    if model == "LinearRegression":
        continue
    beats = (res[model] < res["LinearRegression"]).all()
    print(f"  {model:<14} {'YES' if beats else 'no'}")

res.to_csv("data/model_compare_all.csv")
print("\nSaved data/model_compare_all.csv")