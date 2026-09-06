"""
enrich_descriptions.py — updates categories.description (and kind, where
known) directly in mara.duckdb.

"""

import duckdb

# name -> (kind, description)
# Descriptions are short sentences (taken from wikipedia and then summarized by AI),
# written from the notes you sent. kind: wild_mammal / wild_bird / domestic
DATA = {
    "wildebeest": ("wild_mammal", "Large greyish-brown antelope with a broad muzzle and shaggy mane, resembling cattle."),
    "gazelle_thomsons": ("wild_mammal", "Small gazelle with a black side stripe, white eye-rings, and a dark nose patch."),
    "zebra": ("wild_mammal", "Striped equine with an erect mane and barrel-chested build, grazes in herds."),
    "impala": ("wild_mammal", "Slender antelope; males have long lyre-shaped horns, females are hornless."),
    "topi": ("wild_mammal", "Antelope with lyre-shaped horns; coat colour varies across its range."),
    "shoat": ("domestic", "Sheep or goat; the two are often visually difficult to tell apart."),
    "warthog": ("wild_mammal", "Wild pig with prominent facial wattles and tusks, sparse body hair."),
    "cattle": ("domestic", "Large hoofed domestic bovine with unbranched horns; colouring varies by breed."),
    "giraffe": ("wild_mammal", "Tallest land mammal, with a blotched coat pattern unique to each individual."),
    "hyena_spotted": ("wild_mammal", "Wolf-like build with a sloped back and powerful jaws."),
    "buffalo": ("wild_mammal", "Large, stocky African bovine, head carried low, heavier build in front than behind."),
    "hartebeest_cokes": ("wild_mammal", "Long narrow face, ridged horns, reddish-brown coat with a white rump."),
    "eland": ("wild_mammal", "Largest spiral-horned antelope; males are darker and carry a dewlap."),
    "hare": ("wild_mammal", "Long-eared lagomorph with a jointed skull that absorbs shock while running."),
    "gazelle_grants": ("wild_mammal", "Larger than Thomson's gazelle, with white rump patch extending over the tail."),
    "elephant": ("wild_mammal", "Largest land mammal, with a prehensile trunk and continuously growing tusks."),
    "vervet_monkey": ("wild_mammal", "Grey-bodied monkey with a black face; males have a distinctive blue scrotum."),
    "dikdik": ("wild_mammal", "Tiny antelope; males have small horns, scent-marks territory with a facial gland."),
    "jackal": ("wild_mammal", "Long-legged canid, opportunistic hunter and proficient scavenger."),
    "hippopotamus": ("wild_mammal", "Barrel-shaped semi-aquatic mammal with small legs relative to its size."),
    "baboon": ("wild_mammal", "Long-muzzled primate with close-set eyes and a bare, callused rump."),
    "springhare": ("wild_mammal", "Kangaroo-like hopping rodent with a long tail and large eyes."),
    "oribi": ("wild_mammal", "Small, slender antelope with a yellowish coat and white underparts."),
    "lion": ("wild_mammal", "Muscular cat; males are maned, tail ends in a dark tuft."),
    "waterbuck": ("wild_mammal", "Shaggy reddish-brown antelope that darkens progressively with age."),
    "mongoose_white_tailed": ("wild_mammal", "Largest mongoose species, grizzled grey coat, white-tipped bushy tail."),
    "bushbuck": ("wild_mammal", "Light brown coat with white stripes and spots; males have spiral horns."),
    "animal": ("non_species", None),
    "ostrich": ("wild_bird", "Largest living bird, flightless, and the fastest bird on land."),
    "domestic_dog": ("domestic", None),
    "bateared_fox": ("wild_mammal", "Small fox with oversized ears and a black facial mask and legs."),
    "lapwing": ("wild_bird", "Plover-like bird with a black crown and breast-band, and a distinctive wrist patch."),
    "serval": ("wild_mammal", "Spotted wild cat with long legs and unusually large ears."),
    "aardvark": ("wild_mammal", "Pig-like snout, arched back, and sparse coarse body hair."),
    "mongoose_banded": ("wild_mammal", "Dark horizontal bars across the back; digs with strong claws."),
    "porcupine": ("wild_mammal", "Rodent covered in protective quills along the head and body."),
    "cheetah": ("wild_mammal", "Slim spotted cat with black tear-marks, built for speed."),
    "aardwolf": ("wild_mammal", "Small striped hyena relative with a mane running down the spine."),
    "starling": ("wild_bird", "Iridescent black plumage, spotted white, especially in winter."),
    "genet": ("wild_mammal", "Slender, cat-like carnivore with a long ringed tail and spotted coat."),
    "guineafowl": ("wild_bird", "Ground-dwelling bird with a featherless head and dense white-spotted plumage."),
    "goose": ("domestic", "Large heavy domestic bird with a long arched neck and knobbed bill."),
}

con = duckdb.connect("mara.duckdb")

updated = 0
for name, (kind, desc) in DATA.items():
    result = con.execute(
        "UPDATE categories SET kind = ?, description = ? WHERE name = ?",
        [kind, desc, name]
    )
    updated += 1

con.close()

print(f"updated {updated} categories")
print("run: python q.py \"SELECT name, kind, description FROM categories WHERE description IS NOT NULL LIMIT 5\"")
print("to spot-check the result")