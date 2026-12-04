import csv
import os
import sys
from datetime import date
import psycopg2

DB = dict(dbname="postgres", user="postgres", password=os.environ.get("PGPASSWORD", ""), host="localhost", port=5432)
HISTORY = "monitor_history"
EXPORT = "--export" in sys.argv   # only add this flag once 180 daily snapshots exist

def main():
    today = date.today()
    conn = psycopg2.connect(**DB)
    conn.autocommit = True
    cur = conn.cursor()

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {HISTORY} (
            table_name TEXT NOT NULL,
            recorded_at DATE NOT NULL,
            size_bytes BIGINT NOT NULL,
            row_count BIGINT NOT NULL,
            growth_bytes_per_day DOUBLE PRECISION,
            PRIMARY KEY (table_name, recorded_at)
        )""")

    cur.execute("SELECT relname FROM pg_stat_user_tables WHERE schemaname = 'public' "
                "AND relname <> %s ORDER BY relname", (HISTORY,))
    tables = [r[0] for r in cur.fetchall()]

    print(f"Monitoring {len(tables)} tables on {today}\n")
    print(f"{'table':<12}{'size MB':>10}{'rows':>12}{'growth MB/day':>18}")

    for t in tables:
        cur.execute(f"SELECT pg_total_relation_size('{t}')")
        size = cur.fetchone()[0]
        cur.execute(f"SELECT count(*) FROM {t}")
        rows = cur.fetchone()[0]

        # growth = change since the previous snapshot, per day
        cur.execute(f"SELECT recorded_at, size_bytes FROM {HISTORY} "
                    "WHERE table_name = %s AND recorded_at < %s "
                    "ORDER BY recorded_at DESC LIMIT 1", (t, today))
        prev = cur.fetchone()
        growth = None
        if prev and (today - prev[0]).days > 0:
            growth = (size - prev[1]) / (today - prev[0]).days

        cur.execute(f"""
            INSERT INTO {HISTORY} (table_name, recorded_at, size_bytes, row_count, growth_bytes_per_day)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (table_name, recorded_at) DO UPDATE SET
                size_bytes = EXCLUDED.size_bytes,
                row_count = EXCLUDED.row_count,
                growth_bytes_per_day = EXCLUDED.growth_bytes_per_day
            """, (t, today, size, rows, growth))

        g = "first snapshot" if growth is None else f"{growth/1e6:.3f}"
        print(f"{t:<12}{size/1e6:>10.2f}{rows:>12}{g:>18}")

    if EXPORT:
        cur.execute(f"SELECT table_name, recorded_at, size_bytes FROM {HISTORY} "
                    "ORDER BY table_name, recorded_at")
        os.makedirs("data", exist_ok=True)
        with open("data/history.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["table_name", "date", "size_bytes"])
            w.writerows(cur.fetchall())
        print("\nExported history to data/history.csv")

    conn.close()

if __name__ == "__main__":
    main()