"""
build_image_index.py - downloads a small, balanced photo sample for 8 species
and embeds each photo with CLIP, so the agent can search the photos themselves.

    python build_image_index.py

Takes roughly 10-20 minutes the first time (downloads ~230 full-size photos,
~1-2 MB each, then keeps only small copies). Re-running skips photos already
downloaded.

How photos are picked, so the results are fair:
- only photos with a single species in them (no mixed labels)
- spread across camera sites, round-robin, so one site's background
  doesn't dominate a species
- up to 30 photos per species (leopard only has 20 in the whole dataset)
- day and infrared night shots are both kept and marked, never filtered out

Outputs:
  image_cache/       small copies of the photos (git-ignored)
  image_index.npz    CLIP vectors + metadata (small, committed)
"""

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers loading TensorFlow

import random
import sys
import urllib.request
from collections import defaultdict

import duckdb
import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel

MODEL_NAME = os.environ.get("CLIP_MODEL", "openai/clip-vit-base-patch32")
# OpenAI's main branch only has pickle (.bin) weights. Hugging Face's
# conversion bot (SFconvertbot) added a safetensors copy in pull request 15;
# load the weights from there. Config and preprocessing come from main.
MODEL_REVISION = os.environ.get("CLIP_REVISION", "refs/pr/15")
BASE_URL = (
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/"
    "biome-health-project-maasai-mara-2018"
)
DB_PATH = "mara.duckdb"
CACHE_DIR = "image_cache"
OUT_PATH = "image_index.npz"
PER_SPECIES = 30
THUMB_SIZE = 384
SEED = 7

# species label in the index -> dataset category names that count as it
SPECIES = {
    "cheetah": ["cheetah"],
    "leopard": ["leopard"],
    "lion": ["lion", "lion_female", "lion_male"],
    "zebra": ["zebra"],
    "wildebeest": ["wildebeest"],
    "gazelle_thomsons": ["gazelle_thomsons"],
    "gazelle_grants": ["gazelle_grants"],
    "giraffe": ["giraffe"],
}


def candidate_images(con, categories):
    """All single-species photos for these categories."""
    return con.execute(
        """
        WITH single AS (
            SELECT image_id FROM annotations
            GROUP BY image_id HAVING COUNT(DISTINCT category_id) = 1
        )
        SELECT DISTINCT i.image_id, i.file_name, i.location, s.split
        FROM annotations a
        JOIN single USING (image_id)
        JOIN categories c USING (category_id)
        JOIN images i USING (image_id)
        JOIN sites s USING (location)
        WHERE list_contains(?, c.name)
        ORDER BY i.image_id
        """,
        [categories],
    ).fetchall()


def spread_across_sites(rows, n, rng):
    """Pick n photos, taking one from each site in turn."""
    by_site = defaultdict(list)
    for row in rows:
        by_site[row[2]].append(row)
    sites = sorted(by_site)
    rng.shuffle(sites)
    for site in sites:
        rng.shuffle(by_site[site])
    picked = []
    while len(picked) < n and any(by_site.values()):
        for site in sites:
            if by_site[site] and len(picked) < n:
                picked.append(by_site[site].pop())
    return picked


def download_thumbnail(file_name, dest):
    """Download one photo and keep only a small copy."""
    if os.path.exists(dest):
        return True
    try:
        with urllib.request.urlopen(f"{BASE_URL}/{file_name}", timeout=60) as r:
            data = r.read()
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        with Image.open(tmp) as img:
            img = img.convert("RGB")
            img.thumbnail((THUMB_SIZE, THUMB_SIZE))
            img.save(dest, "JPEG", quality=85)
        os.remove(tmp)
        return True
    except Exception as e:
        print(f"  failed {file_name}: {e}")
        return False


def is_night(img):
    """Infrared night shots are greyscale: red, green and blue are almost equal.
    A heuristic, not a label from the dataset."""
    arr = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.int16)
    colourfulness = (
        np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()
    ) / 2
    return bool(colourfulness < 5)


def as_tensor(output):
    """get_image_features returns a tensor in older transformers versions and
    an output object in newer ones; handle both."""
    if isinstance(output, torch.Tensor):
        return output
    for key in ("image_embeds", "pooler_output"):
        value = getattr(output, key, None)
        if value is not None:
            return value
    raise TypeError(f"unexpected CLIP output: {type(output)}")


def main():
    if not os.path.exists(DB_PATH):
        sys.exit(f"{DB_PATH} not found - run this from the project folder")
    os.makedirs(CACHE_DIR, exist_ok=True)
    rng = random.Random(SEED)
    con = duckdb.connect(DB_PATH, read_only=True)

    records = []
    print("1/3 picking and downloading photos")
    for species, categories in SPECIES.items():
        rows = candidate_images(con, categories)
        picked = spread_across_sites(rows, PER_SPECIES, rng)
        ok = 0
        for image_id, file_name, site, split in picked:
            dest = os.path.join(CACHE_DIR, f"{image_id}.jpg")
            if download_thumbnail(file_name, dest):
                ok += 1
                records.append((image_id, species, site, split, file_name, dest))
        n_sites = len({r[2] for r in picked})
        print(f"  {species:<18} {ok:>2}/{len(picked)} photos from {n_sites} sites (pool {len(rows)})")
    con.close()

    print(f"\n2/3 loading CLIP ({MODEL_NAME}) - first run downloads ~600 MB")
    # safetensors = plain weights only; refuses formats that can run code
    model = CLIPModel.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, use_safetensors=True
    ).eval()
    processor = CLIPImageProcessor.from_pretrained(MODEL_NAME)

    print(f"3/3 embedding {len(records)} photos")
    vectors, night = [], []
    batch_size = 16
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        images = [Image.open(r[5]).convert("RGB") for r in batch]
        night.extend(is_night(img) for img in images)
        with torch.no_grad():
            inputs = processor(images=images, return_tensors="pt")
            feats = as_tensor(model.get_image_features(**inputs))
        feats = torch.nn.functional.normalize(feats, dim=-1)
        vectors.append(feats.numpy().astype(np.float32))
        print(f"  {min(start + batch_size, len(records))}/{len(records)}", end="\r")

    np.savez_compressed(
        OUT_PATH,
        vectors=np.concatenate(vectors),
        image_ids=np.array([r[0] for r in records]),
        species=np.array([r[1] for r in records]),
        sites=np.array([r[2] for r in records]),
        splits=np.array([r[3] for r in records]),
        night=np.array(night),
        urls=np.array([f"{BASE_URL}/{r[4]}" for r in records]),
        model=np.array(MODEL_NAME),
        revision=np.array(MODEL_REVISION),
    )
    print(f"\nsaved {len(records)} photos to {OUT_PATH} "
          f"({sum(night)} look like infrared night shots)")
    print("next: python eval_clip.py")


if __name__ == "__main__":
    main()