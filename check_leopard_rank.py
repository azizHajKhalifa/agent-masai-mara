""" where does leopard actually rank among all species
for a 'cheetah' query, regardless of the agent's 5-result default?"""

import chromadb
from chromadb.utils import embedding_functions

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(name="species", embedding_function=embed_fn)

result = collection.query(query_texts=["cheetah"], n_results=40)
for rank, (name, dist) in enumerate(zip(result["ids"][0], result["distances"][0]), 1):
    marker = "  <-- LEOPARD" if name == "leopard" else ""
    print(f"{rank:>2}. {name:<25} {dist:.3f}{marker}")