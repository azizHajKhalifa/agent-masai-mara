"""
add_enrichment_columns.py — adds the missing enrichment columns to
categories (kind, iucn_status, description).
"""

import duckdb

con = duckdb.connect("mara.duckdb")

existing = {row[0] for row in con.execute("DESCRIBE categories").fetchall()}

to_add = {
    "kind": "VARCHAR",
    "iucn_status": "VARCHAR",
    "description": "VARCHAR",
}

for col, coltype in to_add.items():
    if col in existing:
        print(f"already exists: {col}")
    else:
        con.execute(f"ALTER TABLE categories ADD COLUMN {col} {coltype}")
        print(f"added: {col}")

con.close()
