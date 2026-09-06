#!/usr/bin/env python3
"""
Download a random sample of images per category, for visual inspection.

    python sample_images.py <metadata.json>                 # all categories, 5 each
    python sample_images.py <metadata.json> -n 10
    python sample_images.py <metadata.json> -c blank animal gazelle_grants

Filenames encode everything you need to interpret the image:

    <site>__<all labels on this image>__<original name>.JPG

So if an image labelled 'wildebeest' also carries a 'gazelle_thomsons'
annotation, the filename says so - that's a multi-species frame, not a mislabel.

Sampling is random but seeded, so reruns give the same set.
"""

import argparse
import json
import os
import random
import sys
import urllib.request
from collections import defaultdict

BASE = ("https://lilawildlife.blob.core.windows.net/lila-wildlife/"
        "biome-health-project-maasai-mara-2018")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metadata")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("-c", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not os.path.exists(args.metadata):
        sys.exit(f"file not found: {args.metadata}")

    data = json.load(open(args.metadata, encoding="utf-8"))
    id2name = {c["id"]: c["name"] for c in data["categories"]}
    img_by_id = {im["id"]: im for im in data["images"]}

    # every label on each image
    labels = defaultdict(set)
    for a in data["annotations"]:
        labels[a["image_id"]].add(id2name[a["category_id"]])

    by_cat = defaultdict(list)
    for img_id, labs in labels.items():
        if img_id in img_by_id:
            for lab in labs:
                by_cat[lab].append(img_id)

    wanted = args.c if args.c else sorted(by_cat, key=lambda k: -len(by_cat[k]))
    wanted = [c for c in wanted if c in by_cat]

    rng = random.Random(args.seed)
    multi_seen = 0

    for cat in wanted:
        pool = sorted(by_cat[cat])           # sorted first = deterministic
        picks = rng.sample(pool, min(args.n, len(pool)))

        safe_cat = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cat)
        outdir = os.path.join("samples", safe_cat)
        os.makedirs(outdir, exist_ok=True)

        ok = n_multi = 0
        sites = set()
        for img_id in picks:
            im = img_by_id[img_id]
            labs = sorted(labels[img_id])
            if len(labs) > 1:
                n_multi += 1
            sites.add(im["location"])

            tag = "+".join(labs)[:60]
            dest = os.path.join(outdir, f"{im['location']}__{tag}__{im['file_name']}")
            if os.path.exists(dest):
                ok += 1
                continue
            try:
                urllib.request.urlretrieve(f"{BASE}/{im['file_name']}", dest)
                ok += 1
            except Exception as e:
                print(f"  failed {im['file_name']}: {e}")

        multi_seen += n_multi
        flag = f"  <- {n_multi} multi-label" if n_multi else ""
        print(f"{cat:<26} {ok:>3}/{len(picks):<3} from {len(sites):>2} sites"
              f"  (pool {len(by_cat[cat])}){flag}")

    print(f"\nmulti-label images in this sample: {multi_seen}")
    print("Filenames show every label on the image - check those before "
          "calling anything a mislabel.")


if __name__ == "__main__":
    main()