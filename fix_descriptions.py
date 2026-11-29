"""
fix_descriptions.py - hand-corrected species descriptions for semantic search.

    python fix_descriptions.py
    python build_species_index.py      # then re-embed

Run after apply_descriptions.py. Fixes three problems found in the
LLM-improved descriptions:

1. The species' own name was inside its description (e.g. "Barrel-chested
   zebra with..."). A search for "zebra" then matched the word, not the
   animal, which made Finding 1 look like a quality fix when it wasn't.
2. Some descriptions were about non-visual trivia (hare dental formula,
   elephant trunk muscle count, shoat hybrid myths), which is useless for
   finding similar-looking animals.
3. Leopard's description never said "cat" and started with "Leopard:".

Rules used: no species name, describe what the animal LOOKS like (body
shape, size, coat colour and pattern, distinctive marks), group words like
"cat", "antelope", "gazelle" or "mongoose" are allowed, no diet or
behaviour. Facts come from wikipedia_sources.txt, except where noted.
"""

import duckdb

FIXED = {
    "leopard": (
        "Spotted cat with soft, thick fur, pale yellowish to dark golden, with "
        "dark spots grouped in rosettes that fade toward a white underbelly; "
        "ringed tail shorter than its body and round pupils."
    ),
    # "black-and-white striped" is not in the source excerpt in
    # wikipedia_sources.txt, but it's the defining visual feature
    # (the original description also said "Striped equine").
    "zebra": (
        "Black-and-white striped, barrel-chested wild horse with a tufted tail, "
        "elongated face, long erect mane, thin legs on single hard hooves, "
        "high side-placed eyes and movable erect ears."
    ),
    "giraffe": (
        "Extremely tall animal, 4.3-5.7 m, with orange, chestnut, brown or "
        "nearly black blotches separated by white or cream hair; each coat "
        "pattern is unique and males darken with age."
    ),
    "elephant": (
        "Massive mammal with a long, boneless, prehensile trunk formed from "
        "nose and upper lip, tusks growing from the upper jaw, and thick "
        "limbs set vertically under the body."
    ),
    "baboon": (
        "Primate with a long, dog-like muzzle, powerful jaws with sharp canines, "
        "close-set eyes, thick fur except on the muzzle, a short tail and bare "
        "callused pads on its protruding buttocks."
    ),
    "buffalo": (
        "Heavy, dark bovine with a black or dark-brown coat, front half heavier "
        "than the back and wider front hooves; males' horn bases meet in a "
        "shield, then curve down and up."
    ),
    "bushbuck": (
        "Light-brown antelope with up to seven white stripes and white spots on "
        "the sides, white patches on ears, chin, tail, legs and neck, a white "
        "muzzle; males have single-twist horns."
    ),
    "serval": (
        "Long-legged golden-yellow cat with a small head, very large ears, black "
        "spots and stripes, a whitish chin and a black-tipped tail; stripes run "
        "from head to shoulders, then break into spots."
    ),
    "hartebeest_cokes": (
        "Antelope with a long narrow face, pointed ears, sloping back, ridged "
        "horns, reddish-brown coat, white rump and a tail ending in a blackish "
        "tuft."
    ),
    "warthog": (
        "Wild pig whose body and head look largely bare, with a crest of hair "
        "along the back, tufts on the face and tail, conspicuous facial wattles "
        "and long tusks in males."
    ),
    # Source excerpt only covers the skull and teeth; "long-eared" comes
    # from the original enrichment notes.
    "hare": (
        "Small, long-eared lagomorph with a jointed skull that absorbs shock "
        "while running."
    ),
    "shoat": (
        "Domestic sheep or goat; the two look so alike that some primitive "
        "sheep are mistaken for goats."
    ),
    # "Flightless" comes from the original enrichment notes.
    "ostrich": (
        "Huge flightless bird, the largest and heaviest living bird at up to "
        "145 kg, and the fastest bird on land."
    ),
    "guineafowl": (
        "Ground-dwelling, partridge-like bird with a featherless head and dark "
        "grey to blackish plumage densely covered in white spots."
    ),
}

con = duckdb.connect("mara.duckdb")

known = {row[0] for row in con.execute("SELECT name FROM categories").fetchall()}
missing = [name for name in FIXED if name not in known]
if missing:
    raise SystemExit(f"unknown category names: {missing}")

for name, new_desc in FIXED.items():
    old = con.execute(
        "SELECT description FROM categories WHERE name = ?", [name]
    ).fetchone()[0]
    con.execute(
        "UPDATE categories SET description = ? WHERE name = ?", [new_desc, name]
    )
    print(f"=== {name}\n  OLD: {old}\n  NEW: {new_desc}\n")

# Safety check: no description should contain its own species name.
rows = con.execute(
    "SELECT name, description FROM categories WHERE description IS NOT NULL"
).fetchall()
con.close()

# Group and colour words that are fine to use (a "fox" can be called a fox).
GROUP_WORDS = {"gazelle", "mongoose", "fox", "monkey", "white", "tailed"}
leaks = []
for name, desc in rows:
    for word in name.split("_"):
        if word not in GROUP_WORDS and len(word) > 2 and word in desc.lower():
            leaks.append(name)
            break

print(f"updated {len(FIXED)} descriptions")
if leaks:
    print(f"WARNING: still contain their own name: {leaks}")
else:
    print("check passed: no description contains its own species name")
print("\nNow re-embed: python build_species_index.py")