"""
verify.py — sanity checks on mara.duckdb.
Run after any change to the load. 
"""

import duckdb

con = duckdb.connect("mara.duckdb", read_only=True)


def check(label, sql, expected=None):
    result = con.execute(sql).fetchone()[0]
    if expected is None:
        print(f"  {label:<34} {result:>8,}")
    else:
        mark = "OK  " if result == expected else "FAIL"
        print(f"{mark}  {label:<34} {result:>8,}  (expected {expected:,})")


print("\n-- row counts --")
check("images", "SELECT COUNT(*) FROM images", 37075)
check("annotations", "SELECT COUNT(*) FROM annotations", 39386)
check("categories", "SELECT COUNT(*) FROM categories", 100)

print("\n-- integrity --")
check("orphan annotations", """
    SELECT COUNT(*) FROM annotations a
    LEFT JOIN images i ON i.image_id = a.image_id
    WHERE i.image_id IS NULL""", 0)
check("annotations w/ unknown category", """
    SELECT COUNT(*) FROM annotations a
    LEFT JOIN categories c ON c.category_id = a.category_id
    WHERE c.category_id IS NULL""", 0)
check("duplicate image_ids", """
    SELECT COUNT(*) FROM (
        SELECT image_id FROM images GROUP BY image_id HAVING COUNT(*) > 1)""", 0)
check("duplicate file_names", """
    SELECT COUNT(*) FROM (
        SELECT file_name FROM images GROUP BY file_name HAVING COUNT(*) > 1)""", 0)
check("images with no annotation", """
    SELECT COUNT(*) FROM images i
    LEFT JOIN annotations a ON a.image_id = i.image_id
    WHERE a.image_id IS NULL""", 0)

print("\n-- shape --")
check("distinct sites", "SELECT COUNT(DISTINCT location) FROM images", 176)
check("categories actually used",
      "SELECT COUNT(DISTINCT category_id) FROM annotations")
check("multi-annotation images", """
    SELECT COUNT(*) FROM (
        SELECT image_id FROM annotations GROUP BY image_id HAVING COUNT(*) > 1)""")

print("\n-- image dimensions --")
for w, h, n in con.execute("""
    SELECT width, height, COUNT(*) FROM images
    GROUP BY width, height ORDER BY 3 DESC""").fetchall():
    print(f"  {w} x {h}   {n:>8,}")

con.close()
print()