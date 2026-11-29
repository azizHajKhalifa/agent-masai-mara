"""
eval_clip.py - a quick check of how well CLIP recognises the 8 species.

    python eval_clip.py                  # whole photos (image_index.npz)
    python eval_clip.py crop_index.npz   # animal crops
    python eval_clip.py combined         # average of crop and whole-photo scores

Zero-shot: CLIP was never trained on this dataset, so every sample photo
can be used for the check without leaking anything. For each photo, CLIP
picks whichever of the 8 species names matches it best. This is a small
check (20-30 photos per species), not a benchmark: one photo moves a
species' accuracy by 3-5 points.

Writes the results to clip_eval.md as well as printing them.
"""

import sys
from collections import Counter

import numpy as np

from image_search import COMMON_NAMES, CROP_PATH, WHOLE_PATH, encode_texts, load_index

TEMPLATES = [
    "a camera trap photo of a {}.",
    "a photo of a {} in the savanna.",
    "a black and white infrared camera trap photo of a {} at night.",
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else WHOLE_PATH
    combined = path == "combined"
    try:
        index = load_index(CROP_PATH if combined else path)
        whole = load_index(WHOLE_PATH) if combined else None
    except FileNotFoundError:
        raise SystemExit(f"index not found ({path}) - build it first")
    if combined and [str(i) for i in whole["image_ids"]] != [str(i) for i in index["image_ids"]]:
        raise SystemExit("crop and whole-photo indexes contain different photos")
    report_path = ("clip_eval_combined.md" if combined
                   else "clip_eval_crop.md" if "crop" in path else "clip_eval.md")

    labels = list(COMMON_NAMES)
    class_vectors = []
    for sp in labels:
        vecs = encode_texts([t.format(COMMON_NAMES[sp]) for t in TEMPLATES])
        mean = vecs.mean(axis=0)
        class_vectors.append(mean / np.linalg.norm(mean))
    class_vectors = np.stack(class_vectors)

    truth = index["species"]
    scores = index["vectors"] @ class_vectors.T
    if combined:
        scores = (scores + whole["vectors"] @ class_vectors.T) / 2
    pred = np.array(labels)[np.argmax(scores, axis=1)]
    night = index["night"]
    correct = pred == truth

    kind = ("crop + whole photo, averaged" if combined
            else "animal crops" if "crop" in path else "whole photos")
    lines = [f"# CLIP zero-shot check (8 species, {kind})", ""]
    lines.append(f"Model: `{index['model']}`, {len(truth)} photos, "
                 f"{int(night.sum())} infrared night shots.\n")
    lines.append(f"**Overall accuracy: {correct.mean():.0%}** "
                 f"(day {correct[~night].mean():.0%}, "
                 f"night {correct[night].mean() if night.any() else float('nan'):.0%})\n")
    lines.append("| species | photos | sites | accuracy | most common mistake |")
    lines.append("|---|---|---|---|---|")
    for sp in labels:
        mask = truth == sp
        if not mask.any():
            continue
        wrong = Counter(pred[mask & ~correct])
        mistake = f"{wrong.most_common(1)[0][0]} ({wrong.most_common(1)[0][1]})" if wrong else "-"
        n_sites = len(set(index["sites"][mask]))
        lines.append(f"| {sp} | {mask.sum()} | {n_sites} | {correct[mask].mean():.0%} | {mistake} |")

    lines.append("")
    lines.append("Night = greyscale photo (heuristic), not a dataset label. "
                 "Small sample: treat differences under ~10 points as noise.")
    report = "\n".join(lines)
    print(report)
    if "has_box" in index:
        report += (f"\n\nAnimal box found for {int(index['has_box'].sum())} of "
                   f"{len(index['has_box'])} photos (MegaDetector v1000-redwood, conf >= 0.3); "
                   "the rest use the whole photo.")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nsaved to {report_path}")


if __name__ == "__main__":
    main()