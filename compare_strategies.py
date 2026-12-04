import numpy as np
import pandas as pd

TOTAL_MB = 100                  # shared budget
STEP_MB = 10                    # allocate in 10 MB steps
PRICE_PER_GB_MONTH = 0.10       # illustrative assumption, not a real price
WEIGHTS = {"logs": 3, "orders": 2, "customers": 1}   # administrator priority

fc = pd.read_csv("data/forecast.csv").sort_values(["table_name", "days_ahead"])
need = fc.groupby("table_name")["upper"].last().div(1e6).to_dict()   # MB needed at day +90
names = list(need.keys())

def round_up(x):
    return int(np.ceil(x / STEP_MB) * STEP_MB)

def dp_optimal():
    units = int(TOTAL_MB // STEP_MB)
    n = len(names)
    INF = float("inf")
    dp = [[INF] * (units + 1) for _ in range(n + 1)]
    pick = [[0] * (units + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i, name in enumerate(names, start=1):
        w = WEIGHTS[name]
        for u in range(units + 1):
            for k in range(u + 1):
                cost = dp[i - 1][u - k] + w * max(0.0, need[name] - k * STEP_MB)
                if cost < dp[i][u]:
                    dp[i][u] = cost
                    pick[i][u] = k
    alloc, u = {}, units
    for i in range(n, 0, -1):
        k = pick[i][u]
        alloc[names[i - 1]] = k * STEP_MB
        u -= k
    return alloc

def equal_split():
    each = int((TOTAL_MB / len(names)) // STEP_MB) * STEP_MB
    return {n: each for n in names}

def proportional():
    total_need = sum(need.values())
    return {n: int((need[n] / total_need * TOTAL_MB) // STEP_MB) * STEP_MB for n in names}

def greedy_by_weight():
    left, alloc = TOTAL_MB, {}
    for n in sorted(names, key=lambda x: -WEIGHTS[x]):
        give = min(round_up(need[n]), left)
        alloc[n] = give
        left -= give
    return alloc

def score(label, alloc):
    short = {n: max(0.0, need[n] - alloc[n]) for n in names}
    return {
        "strategy": label,
        "allocated_MB": {n: alloc[n] for n in names},
        "unused_MB": TOTAL_MB - sum(alloc.values()),
        "total_shortfall_MB": round(sum(short.values()), 1),
        "weighted_shortfall": round(sum(WEIGHTS[n] * short[n] for n in names), 1),
        "monthly_cost_usd": round(sum(alloc.values()) / 1000 * PRICE_PER_GB_MONTH, 4),
    }

results = pd.DataFrame([
    score("Equal split", equal_split()),
    score("Proportional", proportional()),
    score("Greedy by weight", greedy_by_weight()),
    score("DP optimal", dp_optimal()),
])
results = results.sort_values("weighted_shortfall").reset_index(drop=True)
results.to_csv("data/strategies.csv", index=False)

print(f"Need at day +90 (MB): " + ", ".join(f"{n} {need[n]:.1f}" for n in names))
print(f"Budget {TOTAL_MB} MB, weights {WEIGHTS}\n")
print(results.drop(columns=["allocated_MB"]).to_string(index=False))
print("\nAllocations:")
for _, r in results.iterrows():
    print(f"  {r['strategy']:<17} {r['allocated_MB']}")
print("\nSaved data/strategies.csv")