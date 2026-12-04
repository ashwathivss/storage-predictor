import pandas as pd
from sklearn.ensemble import IsolationForest

CONTAMINATION = 0.02   # expect about 2% of days to look unusual

hist = pd.read_csv("data/history.csv", parse_dates=["date"])
found = []

for name, g in hist.groupby("table_name"):
    g = g.sort_values("date").reset_index(drop=True)
    g["growth_MB"] = g["size_bytes"].diff() / 1e6      # daily change
    d = g.dropna(subset=["growth_MB"]).copy()
    X = d[["growth_MB"]].values

    model = IsolationForest(contamination=CONTAMINATION, random_state=0).fit(X)
    d["anomaly"] = model.predict(X) == -1
    typical = d["growth_MB"].median()

    for _, r in d[d["anomaly"]].iterrows():
        found.append({
            "table_name": name,
            "date": r["date"].date(),
            "growth_MB": round(r["growth_MB"], 3),
            "typical_MB": round(typical, 3),
        })

res = pd.DataFrame(found)
if res.empty:
    print("No anomalies flagged")
else:
    res = res.sort_values(["table_name", "date"])
    print(res.to_string(index=False))
    res.to_csv("data/anomalies.csv", index=False)
    print("\nSaved data/anomalies.csv")