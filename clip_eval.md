# CLIP zero-shot check (8 species, whole photos)

Model: `openai/clip-vit-base-patch32`, 230 photos, 96 infrared night shots.

**Overall accuracy: 42%** (day 50%, night 31%)

| species | photos | sites | accuracy | most common mistake |
|---|---|---|---|---|
| cheetah | 30 | 7 | 53% | gazelle_grants (8) |
| leopard | 20 | 4 | 35% | gazelle_grants (7) |
| lion | 30 | 29 | 33% | gazelle_grants (15) |
| zebra | 30 | 30 | 33% | gazelle_grants (17) |
| wildebeest | 30 | 30 | 50% | gazelle_grants (14) |
| gazelle_thomsons | 30 | 30 | 3% | gazelle_grants (28) |
| gazelle_grants | 30 | 30 | 97% | wildebeest (1) |
| giraffe | 30 | 30 | 30% | gazelle_grants (19) |

Night = greyscale photo (heuristic), not a dataset label. Small sample: treat differences under ~10 points as noise.
