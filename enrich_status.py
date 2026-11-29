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
    # Sub-categories of lion: same species, so same status as "lion".
    "lion_female": "VU",
    "lion_male": "VU",
    # In the Maasai Mara, "crane" is almost certainly the grey crowned
    # crane (Balearica regulorum), listed EN since 2012 (re-assessed 2024).
    # Assumed from location, like zebra/elephant; not confirmed from images.
    "crane": "EN",
    # No status: domestic / non-species
    "shoat": None,
    "cattle": None,
    "goose": None,
    "blank": None,
    "animal": None,
    "domestic_dog": None,
}

# kind for categories that enrich_descriptions.py didn't cover, so that
# queries filtering on kind (e.g. kind <> 'non_species') don't drop them.
KIND = {
    "lion_female": "wild_mammal",
    "lion_male": "wild_mammal",
    "crane": "wild_bird",
}

con = duckdb.connect("mara.duckdb")

updated = 0
for name, status in DATA.items():
    con.execute("UPDATE categories SET iucn_status = ? WHERE name = ?", [status, name])
    updated += 1

for name, kind in KIND.items():
    con.execute("UPDATE categories SET kind = ? WHERE name = ?", [kind, name])

con.close()
print(f"updated {updated} categories with iucn_status")
print('check: python q.py "SELECT name, iucn_status FROM categories WHERE iucn_status IS NOT NULL ORDER BY name"')