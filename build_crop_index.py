"""
build_crop_index.py - embeds only the ANIMAL in each sample photo, using the
boxes MegaDetector already found, instead of the whole scene.

    python build_crop_index.py

Needs:
  image_index.npz   from build_image_index.py (same 230 photos, for a fair
                    whole-photo vs. cropped comparison)
  md_results/*.json MegaDetector v1000-redwood results with repeat-detection
                    elimination, published by LILA for this dataset

For each photo it takes the most confident animal box (confidence >= 0.3,
the threshold suggested in the results file), adds a margin, downloads the
full-size photo once, and keeps only a small square crop. Photos with no
animal box keep the whole photo and are marked has_box=False.

Outputs:
  crop_cache/       small crops (git-ignored)
  crop_index.npz    CLIP vectors + metadata (small, committed)
"""

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers loading TensorFlow

import glob
import io
import json
import sys
import urllib.request

import numpy as np
import torch
from PIL import Image
from transformers import CLIPImageProcessor, CLIPModel

WHOLE_INDEX = "image_index.npz"
OUT_PATH = "crop_index.npz"
CACHE_DIR = "crop_cache"
MD_GLOB = os.path.join("md_results", "*.json")
MIN_CONF = 0.3
MARGIN = 0.15        # extra space around the box, as a fraction of its size
CROP_SIZE = 336


def pad_to_square(img, fill=(128, 128, 128)):
    """Pad (never crop) so CLIP's centre-crop can't cut the animal off."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def best_animal_box(detections):
    animals = [d for d in detections if d.get("category") == "1" and d.get("conf", 0) >= MIN_CONF]
    return max(animals, key=lambda d: d["conf"]) if animals else None


def crop_box(img, bbox):
    """bbox = [left, top, width, height] as fractions of the photo."""
    w, h = img.size
    x, y, bw, bh = bbox
    left = max(0.0, x - bw * MARGIN) * w
    top = max(0.0, y - bh * MARGIN) * h
    right = min(1.0, x + bw * (1 + MARGIN)) * w
    bottom = min(1.0, y + bh * (1 + MARGIN)) * h
    return img.crop((int(left), int(top), int(right), int(bottom)))


def main():
    if not os.path.exists(WHOLE_INDEX):
        sys.exit(f"{WHOLE_INDEX} not found - run build_image_index.py first")
    md_files = glob.glob(MD_GLOB)
    if len(md_files) != 1:
        sys.exit(f"expected exactly one MegaDetector .json in md_results/, found {len(md_files)}")
    os.makedirs(CACHE_DIR, exist_ok=True)

    whole = dict(np.load(WHOLE_INDEX, allow_pickle=False))
    model_name = str(whole["model"])
    revision = str(whole["revision"])

    print(f"1/3 reading MegaDetector boxes from {md_files[0]}")
    with open(md_files[0], encoding="utf-8") as f:
        md = json.load(f)
    boxes_by_file = {im["file"]: im.get("detections") or [] for im in md["images"]}

    print(f"2/3 cropping {len(whole['image_ids'])} photos (downloads each full photo once)")
    crops, has_box, box_conf = [], [], []
    for image_id, url in zip(whole["image_ids"], whole["urls"]):
        file_name = str(url).rsplit("/", 1)[-1]
        best = best_animal_box(boxes_by_file.get(file_name, []))
        dest = os.path.join(CACHE_DIR, f"{image_id}.jpg")
        if not os.path.exists(dest):
            try:
                with urllib.request.urlopen(str(url), timeout=60) as r:
                    img = Image.open(io.BytesIO(r.read())).convert("RGB")
            except Exception as e:
                sys.exit(f"download failed for {file_name}: {e} - re-run to continue")
            region = crop_box(img, best["bbox"]) if best else img
            region = pad_to_square(region)
            region.thumbnail((CROP_SIZE, CROP_SIZE))
            region.save(dest, "JPEG", quality=90)
        crops.append(dest)
        has_box.append(best is not None)
        box_conf.append(best["conf"] if best else 0.0)
        print(f"  {len(crops)}/{len(whole['image_ids'])}", end="\r")

    print(f"\n3/3 embedding crops with CLIP ({model_name}, safetensors)")
    model = CLIPModel.from_pretrained(model_name, revision=revision, use_safetensors=True).eval()
    processor = CLIPImageProcessor.from_pretrained(model_name)
    vectors = []
    for start in range(0, len(crops), 16):
        images = [Image.open(p).convert("RGB") for p in crops[start : start + 16]]
        with torch.no_grad():
            out = model.get_image_features(**processor(images=images, return_tensors="pt"))
            if not isinstance(out, torch.Tensor):  # newer transformers versions
                out = out.image_embeds if getattr(out, "image_embeds", None) is not None else out.pooler_output
            out = torch.nn.functional.normalize(out, dim=-1)
        vectors.append(out.numpy().astype(np.float32))

    result = {k: v for k, v in whole.items() if k != "vectors"}
    result.update(
        vectors=np.concatenate(vectors),
        has_box=np.array(has_box),
        box_conf=np.array(box_conf, dtype=np.float32),
    )
    np.savez_compressed(OUT_PATH, **result)
    print(f"saved {len(crops)} crops to {OUT_PATH} "
          f"({sum(has_box)} with an animal box, {len(crops) - sum(has_box)} whole-photo fallbacks)")
    print("next: python eval_clip.py crop_index.npz")


if __name__ == "__main__":
    main()