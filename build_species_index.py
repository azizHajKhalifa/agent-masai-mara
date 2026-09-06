"""
build_species_index.py — embeds species descriptions and stores them in
a local ChromaDB collection for semantic search.

    python build_species_index.py

Run this once (or again, any time descriptions change). Creates a
chroma_db/ folder in this directory.
"""

import duckdb
import chromadb
from chromadb.utils import embedding_functions

# --- 1. Pull species with descriptions from the database ---
con = duckdb.connect("mara.duckdb", read_only=True)
rows = con.execute("""
    SELECT name, kind, iucn_status, description
    FROM categories
    WHERE description IS NOT NULL
""").fetchall()
con.close()

print(f"found {len(rows)} species with descriptions")

# --- 2. Set up a local embedding model (downloads once, then cached) ---
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# --- 3. Create/open the ChromaDB collection ---
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name="species",
    embedding_function=embed_fn,
)

# --- 4. Add each species: id, the text to embed, and metadata to return ---
ids = [name for name, kind, status, desc in rows]
documents = [desc for name, kind, status, desc in rows]
metadatas = [
    {"name": name, "kind": kind or "", "iucn_status": status or ""}
    for name, kind, status, desc in rows
]

collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

print(f"indexed {len(rows)} species into chroma_db/")
print("\ntry a search:")
result = collection.query(query_texts=["a large striped animal"], n_results=3)
for name, dist in zip(result["ids"][0], result["distances"][0]):
    print(f"  {name}  (distance {dist:.3f})")