import json
import duckdb
import random

# 1. Read the JSON
with open(r"C:\Users\lenovo\Downloads\camera_trap\biome-health-project-maasai-mara-2018.json", encoding="utf-8") as f:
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
locations = con.execute("SELECT DISTINCT location FROM images").fetchall()
locations = [row[0] for row in locations]

random.seed(7)             # fixed seed -> reproducible every run
random.shuffle(locations)

n = len(locations)
n_train = int(n * 0.6)       # 60% of sites
n_val = int(n * 0.2)         # 20% of sites -> remaining 20% is test

train = locations[:n_train]
val = locations[n_train:n_train + n_val]
test = locations[n_train + n_val:]

rows = (
    [(loc, "train") for loc in train] +
    [(loc, "val")   for loc in val] +
    [(loc, "test")  for loc in test]
)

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