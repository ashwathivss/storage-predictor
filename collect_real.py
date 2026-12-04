import csv, os
from datetime import date, timedelta
import psycopg2

DB = dict(dbname="postgres", user="postgres", password="7259550341", host="localhost", port=5432)
STEPS = 180                      # each step = one "day"
START = date(2026, 1, 1)
ROWS_PER_STEP = {"orders": 2000, "customers": 800, "logs": 3000}

conn = psycopg2.connect(**DB)
conn.autocommit = True
cur = conn.cursor()
for t in ROWS_PER_STEP:
    cur.execute(f"DROP TABLE IF EXISTS {t}")
    cur.execute(f"CREATE TABLE {t} (id SERIAL PRIMARY KEY, val TEXT)")

rows = []
for step in range(STEPS):
    for t, n in ROWS_PER_STEP.items():
        extra = 5000 if (t == "logs" and step == 120) else 0   # one batch-job spike
        cur.execute(f"INSERT INTO {t} (val) SELECT md5(random()::text) FROM generate_series(1, %s)", (n + extra,))
        cur.execute(f"SELECT pg_total_relation_size('{t}')")   # real size from PostgreSQL
        size = cur.fetchone()[0]
        rows.append((t, (START + timedelta(days=step)).isoformat(), size))

os.makedirs("data", exist_ok=True)
with open("data/history.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["table_name", "date", "size_bytes"])
    w.writerows(rows)
print("saved", len(rows), "rows to data/history.csv")