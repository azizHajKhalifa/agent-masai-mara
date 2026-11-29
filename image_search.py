"""
image_search.py - search the sample photos with CLIP.

Used by agent.py (and later the Streamlit app). Needs image_index.npz,
built by build_image_index.py. The CLIP model is only loaded the first
time a text search runs, and then kept in memory.
"""

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers loading TensorFlow

import numpy as np

# Use the animal-crop index if it exists, else the whole-photo index.
INDEX_PATH = "crop_index.npz" if os.path.exists("crop_index.npz") else "image_index.npz"

# readable names for the text prompts and answers
COMMON_NAMES = {
    "cheetah": "cheetah",
    "leopard": "leopard",
    "lion": "lion",
    "zebra": "zebra",
    "wildebeest": "wildebeest",
    "gazelle_thomsons": "Thomson's gazelle",
    "gazelle_grants": "Grant's gazelle",
    "giraffe": "giraffe",
}

_index = None
_model = None
_tokenizer = None


def load_index(path=None):
    """Loads the photo index once. A path given explicitly (e.g. by
    eval_clip.py) is loaded fresh and not cached."""
    global _index
    if path is not None:
        data = np.load(path, allow_pickle=False)
        return {key: data[key] for key in data.files}
    if _index is None:
        if not os.path.exists(INDEX_PATH):
            return None
        data = np.load(INDEX_PATH, allow_pickle=False)
        _index = {key: data[key] for key in data.files}
    return _index


def _load_text_model():
    global _model, _tokenizer
    if _model is None:
        import torch  # noqa: F401  (imported here so startup stays fast)
        from transformers import CLIPModel, CLIPTokenizer

        index = load_index()
        name = str(index["model"])
        # weights from the safetensors copy (see build_image_index.py);
        # safetensors = plain weights only, refuses formats that can run code
        revision = str(index["revision"]) if "revision" in index else "refs/pr/15"
        _model = CLIPModel.from_pretrained(
            name, revision=revision, use_safetensors=True
        ).eval()
        _tokenizer = CLIPTokenizer.from_pretrained(name)
    return _model, _tokenizer


def encode_texts(texts):
    """CLIP text vectors, normalised, as a numpy array."""
    import torch

    model, tokenizer = _load_text_model()
    with torch.no_grad():
        inputs = tokenizer(texts, padding=True, return_tensors="pt")
        out = model.get_text_features(**inputs)
        if not isinstance(out, torch.Tensor):  # newer transformers versions
            text_embeds = getattr(out, "text_embeds", None)
            out = text_embeds if text_embeds is not None else out.pooler_output
        out = torch.nn.functional.normalize(out, dim=-1)
    return out.numpy()


def _missing_index_message():
    return (
        "The photo index has not been built yet "
        "(run build_image_index.py). Image search is unavailable."
    )


def search_images_data(query: str, n: int = 5, species: str | None = None):
    """Best-matching sample photos as a list of dicts (for the app), or an
    error message string."""
    index = load_index()
    if index is None:
        return _missing_index_message()
    n = max(1, min(int(n), 10))
    scores = index["vectors"] @ encode_texts([query])[0]
    order = np.argsort(-scores)
    if species:
        species = species.strip().lower().replace(" ", "_")
        if species not in COMMON_NAMES:
            return (
                f"No photos for '{species}'. The photo index covers only: "
                + ", ".join(COMMON_NAMES)
            )
        order = [i for i in order if index["species"][i] == species]
    return [
        {
            "image_id": str(index["image_ids"][i]),
            "species": str(index["species"][i]),
            "site": str(index["sites"][i]),
            "night": bool(index["night"][i]),
            "score": float(scores[i]),
            "url": str(index["urls"][i]),
        }
        for i in order[:n]
    ]


def search_images(query: str, n: int = 5, species: str | None = None) -> str:
    """Find sample photos that best match a text description (text for the model)."""
    found = search_images_data(query, n, species)
    if isinstance(found, str):
        return found
    index = load_index()
    lines = [
        f"{p['image_id']} | labelled {p['species']} | site {p['site']} | "
        f"{'night (infrared)' if p['night'] else 'day'} | score {p['score']:.3f} | {p['url']}"
        for p in found
    ]
    total = len(index["image_ids"])
    return (
        f"Top {len(lines)} best matches out of {total} sample photos for '{query}'. "
        f"These are only the closest matches, NOT all matching photos "
        f"(photo index covers only: {', '.join(COMMON_NAMES)}):\n" + "\n".join(lines)
    )


def species_vectors():
    """One average photo vector per species. The average of ALL photos is
    subtracted first: otherwise what every camera trap photo shares (grass,
    sky, infrared, timestamp banner) dominates and all species look alike."""
    index = load_index()
    centred = index["vectors"] - index["vectors"].mean(axis=0)
    out = {}
    for sp in COMMON_NAMES:
        mask = index["species"] == sp
        if mask.any():
            mean = centred[mask].mean(axis=0)
            out[sp] = (mean / np.linalg.norm(mean), int(mask.sum()))
    return out


def similar_species_by_photos(name: str) -> str:
    """Which species LOOK most alike, judged from their photos."""
    index = load_index()
    if index is None:
        return _missing_index_message()
    name = name.strip().lower().replace(" ", "_")
    vecs = species_vectors()
    if name not in vecs:
        return (
            f"No photos for '{name}'. The photo index covers only: "
            + ", ".join(vecs)
        )
    target, _ = vecs[name]
    ranked = sorted(
        ((other, float(vec @ target), count) for other, (vec, count) in vecs.items() if other != name),
        key=lambda x: -x[1],
    )
    lines = [f"{other} (similarity {sim:.3f}, from {count} photos)" for other, sim, count in ranked]
    return (
        f"Species whose photos look most like {name} "
        f"(only the {len(vecs)} species in the photo index):\n" + "\n".join(lines)
    )