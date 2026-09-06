"""
inspect_db.py — prints the full schema and row counts of mara.duckdb,
so we can see exactly what tables/columns exist right now.

    python inspect_db.py
"""

import duckdb

con = duckdb.connect("mara.duckdb", read_only=True)

print("=== TABLES ===")
tables = con.execute("SHOW TABLES").fetchall()
for (name,) in tables:
    print(f"\n--- {name} ---")
    cols = con.execute(f"DESCRIBE {name}").fetchall()
    for col in cols:
        print(f"  {col[0]:<20} {col[1]}")
    count = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    print(f"  ({count:,} rows)")

con.close()