"""
export_categories.py — dump the full category list to a CSV, ready for
enrichment.

    python export_categories.py
"""

import duckdb

con = duckdb.connect("mara.duckdb", read_only=True)

rows = con.execute("""
    SELECT c.name, COUNT(a.annotation_id) AS n_detections
    FROM categories c
    LEFT JOIN annotations a ON a.category_id = c.category_id
    GROUP BY c.name
    ORDER BY n_detections DESC
""").fetchall()

con.close()

import csv
with open("categories_to_enrich.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["name", "n_detections", "common_name",
                "scientific_name", "iucn_status", "kind", "description"])
    for name, n in rows:
        w.writerow([name, n, "", "", "", "", ""])

print(f"wrote categories_to_enrich.csv with {len(rows)} rows")