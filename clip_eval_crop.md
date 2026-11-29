# CLIP zero-shot check (8 species, animal crops)

Model: `openai/clip-vit-base-patch32`, 230 photos, 96 infrared night shots.

**Overall accuracy: 58%** (day 66%, night 47%)

| species | photos | sites | accuracy | most common mistake |
|---|---|---|---|---|
| cheetah | 30 | 7 | 70% | lion (4) |
| leopard | 20 | 4 | 20% | gazelle_grants (8) |
| lion | 30 | 29 | 57% | gazelle_grants (8) |
| zebra | 30 | 30 | 80% | lion (2) |
| wildebeest | 30 | 30 | 77% | gazelle_grants (4) |
| gazelle_thomsons | 30 | 30 | 17% | gazelle_grants (24) |
| gazelle_grants | 30 | 30 | 53% | gazelle_thomsons (12) |
| giraffe | 30 | 30 | 80% | gazelle_grants (5) |

Night = greyscale photo (heuristic), not a dataset label. Small sample: treat differences under ~10 points as noise.

Animal box found for 219 of 230 photos (MegaDetector v1000-redwood, conf >= 0.3); the rest use the whole photo.
