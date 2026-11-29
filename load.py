"""
load.py - builds mara.duckdb from the LILA metadata file, including the
site-based train/val/test split.

    python load.py biome-health-project-maasai-mara-2018.json

Run it in a folder without an existing mara.duckdb.

The split is read from site_splits.csv, so every rebuild gets exactly the
same split as the published results. Without that file, a new split is
made from the SORTED site list with seed 7 and saved to site_splits.csv.
(Sorting matters: SELECT DISTINCT returns sites in no fixed order, so
shuffling it with a fixed seed alone is not reproducible.)
"""

import csv
import json
import os
import random
import sys

import duckdb

JSON_PATH = sys.argv[1] if len(sys.argv) > 1 else "biome-health-project-maasai-mara-2018.json"
if not os.path.exists(JSON_PATH):
    sys.exit(f"metadata file not found: {JSON_PATH}")
if os.path.exists("mara.duckdb"):
    sys.exit("mara.duckdb already exists - move or delete it first")

# 1. Read the JSON
with open(JSON_PATH, encoding="utf-8") as f:
    data = json.load(f)

# 2. Open the database
con = duckdb.connect("mara.duckdb")

con.execute("""
    CREATE TABLE categories (
        category_id INTEGER,
        name        VARCHAR
    )
""")
rows = [(c["id"], c["name"]) for c in data["categories"]]
con.executemany("INSERT INTO categories VALUES (?, ?)", rows)

con.execute("""
    CREATE TABLE images (
        image_id  VARCHAR,
        file_name VARCHAR,
        location  VARCHAR,
        width     INTEGER,
        height    INTEGER
    )
""")
rows = [(im["id"], im["file_name"], im["location"], im["width"], im["height"])
        for im in data["images"]]
con.executemany("INSERT INTO images VALUES (?, ?, ?, ?, ?)", rows)

con.execute("""
    CREATE TABLE annotations (
        annotation_id VARCHAR,
        image_id      VARCHAR,
        category_id   INTEGER,
        min_count     INTEGER
    )
""")
rows = [(a["id"], a["image_id"], a["category_id"], a["min_count"])
        for a in data["annotations"]]
con.executemany("INSERT INTO annotations VALUES (?, ?, ?, ?)", rows)

# --- sites ---
locations = con.execute("SELECT DISTINCT location FROM images ORDER BY location").fetchall()
locations = [row[0] for row in locations]

SPLIT_FILE = "site_splits.csv"
if os.path.exists(SPLIT_FILE):
    with open(SPLIT_FILE, encoding="utf-8", newline="") as f:
        saved = {r["location"]: r["split"] for r in csv.DictReader(f)}
    missing = [loc for loc in locations if loc not in saved]
    if missing:
        sys.exit(f"{SPLIT_FILE} has no split for sites: {missing[:5]}")
    rows = [(loc, saved[loc]) for loc in locations]
    print(f"split read from {SPLIT_FILE}")
else:
    random.seed(7)
    random.shuffle(locations)    # sorted first, so this is reproducible
    n = len(locations)
    n_train = int(n * 0.6)       # 60% of sites
    n_val = int(n * 0.2)         # 20% of sites -> remaining 20% is test
    rows = (
        [(loc, "train") for loc in locations[:n_train]] +
        [(loc, "val") for loc in locations[n_train:n_train + n_val]] +
        [(loc, "test") for loc in locations[n_train + n_val:]]
    )
    with open(SPLIT_FILE, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([("location", "split"), *sorted(rows)])
    print(f"new split saved to {SPLIT_FILE}")

con.execute("""
    CREATE TABLE sites (
        location VARCHAR,
        split    VARCHAR
    )
""")
con.executemany("INSERT INTO sites VALUES (?, ?)", rows)

# --- checks ---
print("categories:", con.execute("SELECT COUNT(*) FROM categories").fetchone())
print("images:", con.execute("SELECT COUNT(*) FROM images").fetchone())
print("annotations:", con.execute("SELECT COUNT(*) FROM annotations").fetchone())
print("sites by split:", con.execute("SELECT split, COUNT(*) FROM sites GROUP BY split").fetchall())

con.close()