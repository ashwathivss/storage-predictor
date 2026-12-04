import sqlite3
import pandas as pd

# 1. Create the database file and load the CSV into a SQL table
conn = sqlite3.connect("data/storage.db")
history = pd.read_csv("data/history.csv")
history.to_sql("storage_history", conn, if_exists="replace", index=False)
print("Loaded", len(history), "rows into storage_history")

# 2. READ query: history of one table, in date order
orders = pd.read_sql(
    "SELECT date, size_bytes FROM storage_history "
    "WHERE table_name = 'orders' ORDER BY date", conn)
print("orders history rows:", len(orders))

# 3. INSERT query: store one new daily size
conn.execute(
    "INSERT INTO storage_history (table_name, date, size_bytes) VALUES (?, ?, ?)",
    ("orders", "2027-01-01", 2100000000))
print("after insert, total rows:", conn.execute("SELECT COUNT(*) FROM storage_history").fetchone()[0])

# 4. DELETE query: remove history older than one year
cur = conn.execute("DELETE FROM storage_history WHERE date < date('now', '-365 days')")
print("rows deleted:", cur.rowcount)

conn.commit()
conn.close()