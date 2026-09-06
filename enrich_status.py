"""
enrich_status.py — adds iucn_status to categories in mara.duckdb,
checked against iucnredlist.org.

"""

import duckdb

# name -> iucn_status
DATA = {
    "wildebeest": "LC",
    "gazelle_thomsons": "NT",
    "zebra": "NT",
    "impala": "NT",
    "topi": "LC",
    "warthog": "LC",
    "giraffe": "VU",
    "hyena_spotted": "LC",
    "buffalo": "NT",
    "hartebeest_cokes": "LC",
    "eland": "LC",
    "hare": "LC",
    "gazelle_grants": "LC",
    "elephant": "EN",
    "vervet_monkey": "LC",
    "dikdik": "LC",
    "jackal": "LC",
    "hippopotamus": "VU",
    "baboon": "LC",
    "springhare": "LC",
    "oribi": "LC",
    "lion": "VU",
    "waterbuck": "LC",
    "mongoose_white_tailed": "LC",
    "bushbuck": "LC",
    "ostrich": "LC",
    "bateared_fox": "LC",
    "lapwing": "LC",
    "serval": "LC",
    "aardvark": "LC",
    "mongoose_banded": "LC",
    "porcupine": "LC",
    "cheetah": "VU",
    "aardwolf": "LC",
    "starling": "LC",
    "genet": "LC",
    "guineafowl": "LC",
    # No status: domestic / non-species
    "shoat": None,
    "cattle": None,
    "goose": None,
    "blank": None,
    "animal": None,
    "domestic_dog": None,
}

con = duckdb.connect("mara.duckdb")

updated = 0
for name, status in DATA.items():
    con.execute("UPDATE categories SET iucn_status = ? WHERE name = ?", [status, name])
    updated += 1

con.close()
print(f"updated {updated} categories with iucn_status")
print('check: python q.py "SELECT name, iucn_status FROM categories WHERE iucn_status IS NOT NULL ORDER BY name"')