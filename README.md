# Maasai Mara Camera Trap Agent

A natural-language question-answering system over camera trap data from the
Maasai Mara, Kenya. The goal is an agent that answers questions about the
data by routing between SQL and semantic search.

**Status:** data preparation complete. Agent not yet built.

## Data

[Biome Health Project Maasai Mara 2018](https://lila.science/datasets/biome-health-project-maasai-mara/)
(WWF-UK / UCL), via LILA BC. 37,075 images, 39,386 annotations,
100 categories, 176 camera sites, COCO Camera Traps format.

```bash
curl -O https://lilawildlife.blob.core.windows.net/lila-wildlife/biome-health-project-maasai-mara-2018/biome-health-project-maasai-mara-2018.json
```

## Data preparation

**No timestamps.** Each image only has `file_name`, `id`, `location`,
`width`, and `height`. There is no date, time, or sequence field. So no
time-based analysis is possible with this data.

**Blank images.** 630 images (1.7%) are labelled `blank`, even though the
dataset description says blank images were removed. None of these 630 also
carry another label. A small sample was checked by eye and looked genuinely
empty. This was not checked for all 630 images, just a sample.

**Class imbalance.** 51 of the 100 categories have fewer than 30 detections.
The four most common species (wildebeest, Thomson's gazelle, zebra, impala)
make up over half of all annotations.

**Multi-label images.** 2,160 images (5.8%) have more than one species
labelled in them.

**Site-based train/val/test split.** Camera traps always see the same
background at a given site. If images were split randomly, a model could
learn to recognise the background instead of the animal. So instead, each
of the 176 sites was put entirely into one split — train, val, or test —
never split across two.

A first attempt (seed 42) left three species (`oribi`, `waterbuck`,
`bushbuck`) with no images at all in the test split, meaning they couldn't
be evaluated. A different seed (seed 7) was tried instead: `oribi` and
`waterbuck` were fixed, but `bushbuck` still ended up missing from one
split — this time from validation instead of test.

This was checked rather than just accepted: `bushbuck`'s detections turned
out to be concentrated at only a few sites, with two sites making up most of
them. With that few sites involved, it's likely that no seed would put
`bushbuck` in all three splits at once — so trying more seeds was judged not
worth it.

Result: `bushbuck` has training and test data, but no validation data. It's
excluded from any tuning that uses the validation set, but included in the
final test results, with this gap stated plainly rather than hidden.

**Enrichment.** Each of the 100 categories was given a `kind`
(wild_mammal / wild_bird / domestic / non_species). About 40 species were
also given a short description and a conservation status.

The descriptions were written by reading each species' Wikipedia article and
asking Claude to summarise it in original wording, so no copyrighted text is
reproduced.

Conservation statuses were looked up directly on iucnredlist.org for each
species. Some dataset labels cover more than one possible species (for
example `zebra` or `elephant`), so the most likely species for this location
was assumed rather than confirmed from the images. Because of this, some
statuses could be wrong — either because the wrong species was assumed, or
because a status was misread or has changed since it was checked (checked
August 2026). Domestic animals and non-species labels have no status, since
IUCN doesn't assess those.

## Semantic search — two findings from testing

**Finding 1 — description quality matters, and this was fixed.**
Testing `search_species` on "find species similar to zebra" originally
returned oribi, wildebeest, topi, giraffe, and genet — none visually close
to a zebra. The initial one-sentence descriptions were too generic to
separate species in embedding space. An improvement pass (draft from the
original Wikipedia source text, then a second pass checking the draft for
any claim not supported by that source) was applied to all ~40 species.
After re-embedding, "zebra" now returns itself as the top result
(distance 0.406, down from not appearing at all), confirming the fix
improved retrievability for its own description.

**Finding 2 — better text does not guarantee good clustering; a real
embedding-model limitation.** A second test, "find species similar to
cheetah," did not return leopard — the most obvious real match (both are
large spotted cats) — in the top 5. This was initially suspected to be
another description-quality gap: checking directly found leopard had no
description at all (`NULL`), never having been included in the original
enrichment batch. A real, specific, fully-grounded description was written
from a genuine Wikipedia source (rosette-pattern spots, round pupils,
tail shorter than body, regional colour variation) and re-embedded.
Leopard **still** did not surface as similar to cheetah — checked directly
against all 40 species, leopard ranked **33rd out of 40** (distance 0.801)
for a "cheetah" query, despite being the closest real-world match available
in the dataset.

This is evidence the limitation is not description quality but the
embedding model itself (`all-MiniLM-L6-v2`, run on short, single-sentence,
fact-style descriptions): it appears to weight broad ecological similarity
(African mammal, savanna habitat, general carnivore/omnivore) more heavily
than a human would consider decisive shared traits (both being large
spotted cats). Longer, more narrative descriptions, or an embedding model
specifically tuned for fine-grained visual similarity, would likely perform
better — not attempted here, noted as a limitation.

## Scripts

| Script | Purpose |
|---|---|
| `load.py` | Build the database tables and the site-based split |
| `add_enrichment_columns.py` | Add `kind`, `iucn_status`, `description` columns |
| `enrich_descriptions.py` | Fill `kind` and `description` |
| `enrich_status.py` | Fill `iucn_status` |
| `verify.py` | Row counts and integrity checks |
| `inspect_db.py` | Print the current schema |
| `q.py` | Run a SQL query against the database |
| `export_categories.py` | Export categories to CSV for enrichment |
| `sample_images.py` | Download sample images per category |

## Setup

```bash
pip install -r requirements.txt
python load.py biome-health-project-maasai-mara-2018.json
python add_enrichment_columns.py
python enrich_descriptions.py
python enrich_status.py
python verify.py
```

## Roadmap

- [x] Database built and verified
- [x] Site-based split
- [x] Enrichment
- [ ] Agent (SQL tool)
- [ ] Semantic search
- [ ] Deployed demo

## Limitations

- Single season (2018), one landscape.
- The 630 blank-labelled images were spot-checked, not fully verified.
- `bushbuck` has no validation-set images.