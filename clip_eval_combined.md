# CLIP zero-shot check (8 species, crop + whole photo, averaged)

Model: `openai/clip-vit-base-patch32`, 230 photos, 96 infrared night shots.

**Overall accuracy: 55%** (day 69%, night 34%)

| species | photos | sites | accuracy | most common mistake |
|---|---|---|---|---|
| cheetah | 30 | 7 | 63% | gazelle_grants (4) |
| leopard | 20 | 4 | 20% | gazelle_grants (11) |
| lion | 30 | 29 | 43% | gazelle_grants (12) |
| zebra | 30 | 30 | 63% | gazelle_grants (8) |
| wildebeest | 30 | 30 | 63% | gazelle_grants (10) |
| gazelle_thomsons | 30 | 30 | 7% | gazelle_grants (27) |
| gazelle_grants | 30 | 30 | 97% | wildebeest (1) |
| giraffe | 30 | 30 | 70% | gazelle_grants (8) |

Night = greyscale photo (heuristic), not a dataset label. Small sample: treat differences under ~10 points as noise.

Animal box found for 219 of 230 photos (MegaDetector v1000-redwood, conf >= 0.3); the rest use the whole photo.
