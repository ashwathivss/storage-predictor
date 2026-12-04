import pandas as pd

CAPACITY_GB = 0.08        # alert line for the real-data run (80 MB)
THRESHOLD = 0.8           # warn at 80% of capacity
LIMIT_BYTES = CAPACITY_GB * 1e9 * THRESHOLD

fc = pd.read_csv("data/forecast.csv", parse_dates=["date"])

print(f"Capacity: {CAPACITY_GB} GB, alert line {LIMIT_BYTES/1e6:.1f} MB\n")

for name, group in fc.groupby("table_name"):
    group = group.sort_values("date")
    crossed = group[group["upper"] > LIMIT_BYTES]

    if crossed.empty:
        print(f"OK     {name}: stays under the alert line for 90 days "
              f"(day +90 upper: {group['upper'].iloc[-1]/1e6:.1f} MB)")
    else:
        first = crossed.iloc[0]
        days = int(first["days_ahead"])
        if days == 1:
            print(f"OVER   {name}: already above the alert line "
                  f"(upper {first['upper']/1e6:.1f} MB)")
        else:
            print(f"ALERT  {name}: reaches the alert line in {days} days "
                  f"({first['date'].date()}, upper {first['upper']/1e6:.1f} MB)")