"""
species_distribution.py - how many usable photos each species has, and how
spread out they are, to choose which species go into the photo index.

    python species_distribution.py            # wild mammals only
    python species_distribution.py --all      # every category

Read-only: opens mara.duckdb without write access and changes nothing.

Columns:
  annotations   every label of this species in the dataset
  single_imgs   photos where this is the ONLY species (what the photo
                index uses, so each photo has one clear answer)
  sites         how many camera sites those single-species photos come from
  top_site      share of photos from the busiest site; high = one
                background dominates, so results are less trustworthy
  train/val/test single-species photos per split
  verdict       good   = 30+ photos from 10+ sites, no site over 50%
                usable = 15+ photos from 4+ sites
                too few = otherwise
"""

import sys

import duckdb

ALL = "--all" in sys.argv

con = duckdb.connect("mara.duckdb", read_only=True)
rows = con.execute(
    f"""
    WITH single AS (
        SELECT image_id FROM annotations
        GROUP BY image_id HAVING COUNT(DISTINCT category_id) = 1
    ),
    single_imgs AS (
        SELECT DISTINCT c.name, i.image_id, i.location, s.split
        FROM annotations a
        JOIN single USING (image_id)
        JOIN categories c USING (category_id)
        JOIN images i USING (image_id)
        JOIN sites s USING (location)
    ),
    per_site AS (
        SELECT name, location, COUNT(*) AS n FROM single_imgs GROUP BY 1, 2
    )
    SELECT
        c.name,
        c.kind,
        (SELECT COUNT(*) FROM annotations a WHERE a.category_id = c.category_id),
        COUNT(DISTINCT si.image_id),
        COUNT(DISTINCT si.location),
        (SELECT MAX(n) FROM per_site p WHERE p.name = c.name),
        COUNT(DISTINCT CASE WHEN si.split = 'train' THEN si.image_id END),
        COUNT(DISTINCT CASE WHEN si.split = 'val' THEN si.image_id END),
        COUNT(DISTINCT CASE WHEN si.split = 'test' THEN si.image_id END)
    FROM categories c
    LEFT JOIN single_imgs si ON si.name = c.name
    {"" if ALL else "WHERE c.kind = 'wild_mammal'"}
    GROUP BY c.category_id, c.name, c.kind
    ORDER BY 4 DESC, 1
    """
).fetchall()
con.close()


def verdict(imgs, sites, top_share):
    if imgs >= 30 and sites >= 10 and top_share <= 0.5:
        return "good"
    if imgs >= 15 and sites >= 4:
        return "usable"
    return "too few"


header = (f"{'species':<24} {'annotations':>11} {'single_imgs':>11} {'sites':>5} "
          f"{'top_site':>8} {'train':>6} {'val':>5} {'test':>5}  verdict")
print(header)
print("-" * len(header))
counts = {"good": 0, "usable": 0, "too few": 0}
for name, kind, n_ann, imgs, sites, top, tr, va, te in rows:
    top_share = (top or 0) / imgs if imgs else 0
    v = verdict(imgs, sites, top_share)
    counts[v] += 1
    print(f"{name:<24} {n_ann:>11} {imgs:>11} {sites:>5} {top_share:>8.0%} "
          f"{tr:>6} {va:>5} {te:>5}  {v}")

print(f"\n{len(rows)} categories: {counts['good']} good, "
      f"{counts['usable']} usable, {counts['too few']} too few")
if not ALL:
    print("(wild mammals only - add --all to include birds, domestic animals, etc.)")