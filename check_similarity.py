"""
check_similarity.py - checks the species search on pairs a human would
call visually similar. Replaces check_leopard_rank.py.

    python check_similarity.py

For each pair it shows where the expected partner ranks, two ways:
  - "word"  : searching for the bare species name (the old method)
  - "vector": starting from the species' own description (similar_species)
"""

import chromadb
from chromadb.utils import embedding_functions

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection(name="species", embedding_function=embed_fn)
total = collection.count()

# (species, the species a human would expect near the top)
PAIRS = [
    ("cheetah", "leopard"),
    ("leopard", "cheetah"),
    ("serval", "cheetah"),
    ("gazelle_thomsons", "gazelle_grants"),
    ("hartebeest_cokes", "topi"),
    ("mongoose_banded", "mongoose_white_tailed"),
    ("hyena_spotted", "aardwolf"),
    ("dikdik", "oribi"),
]


def rank_by_word(species, expected):
    result = collection.query(query_texts=[species.replace("_", " ")], n_results=total)
    ids = [i for i in result["ids"][0] if i != species]
    return ids.index(expected) + 1 if expected in ids else None


def rank_by_vector(species, expected):
    vector = collection.get(ids=[species], include=["embeddings"])["embeddings"][0]
    result = collection.query(query_embeddings=[[float(x) for x in vector]], n_results=total)
    ids = [i for i in result["ids"][0] if i != species]
    return ids.index(expected) + 1 if expected in ids else None, ids[:3]


print(f"{total} species in the index; rank 1 = most similar\n")
print(f"{'species':<18} {'expected':<22} {'word':>5} {'vector':>7}   vector top 3")
in_top5 = 0
for species, expected in PAIRS:
    word = rank_by_word(species, expected)
    vec, top3 = rank_by_vector(species, expected)
    in_top5 += vec is not None and vec <= 5
    print(f"{species:<18} {expected:<22} {str(word):>5} {str(vec):>7}   {', '.join(top3)}")

print(f"\nexpected partner in vector top 5: {in_top5}/{len(PAIRS)}")