"""
agent.py — ask a question in English, get an answer computed from
mara.duckdb.

    python agent.py

"""

import os
import json
import duckdb
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# --- species search setup (loaded once, at startup) ---
_embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
_chroma = chromadb.PersistentClient(path="chroma_db")
_species_collection = _chroma.get_or_create_collection(
    name="species", embedding_function=_embed_fn
)

SCHEMA = """
You can query a DuckDB database with these tables:

categories(category_id INT, name VARCHAR, kind VARCHAR, iucn_status VARCHAR, description VARCHAR)
  - one row per species/label. kind is one of: wild_mammal, wild_bird, domestic, non_species

images(image_id VARCHAR, file_name VARCHAR, location VARCHAR, width INT, height INT)
  - one row per photo. location is the camera site code (e.g. 'NB47')

annotations(annotation_id VARCHAR, image_id VARCHAR, category_id INT, min_count INT)
  - one row per detection in an image. min_count is number of individuals seen

sites(location VARCHAR, split VARCHAR)
  - one row per camera site. split is train/val/test

Note: some species are split into multiple categories by extra detail.
For example, lion detections are split into 'lion', 'lion_female', and
'lion_male' depending on whether sex was recorded. When asked about lions
in general (or any species that may be split this way), include all
matching categories, not just the exact name, unless the question asks
specifically about one of the sub-categories.

To answer a question, write ONE SQL query. Join tables as needed using
image_id, category_id, and location.

You also have a search_species tool for meaning-based questions (e.g.
"find species similar to impala", "which threatened grazers are here") that
query_data cannot answer, since SQL can only match exact text, not meaning.

IMPORTANT: When you write your final answer, clearly separate two kinds of
information:
1. Facts that came directly from a tool result (query_data or
   search_species) — state these as verified data from the database.
2. Anything else you add from your own general knowledge — label this
   explicitly, e.g. "(general knowledge, not from the database: ...)".

Only include a general-knowledge addition if it adds real information the
tools could not provide (e.g. an ecological fact, a behavior, a reason
something might be true). Do NOT add a general-knowledge line that just
restates or explains the database result in different words (e.g. do not
explain what an IUCN code like "VU" stands for if that is the only
addition — that is not new information, so leave it out). If you have
nothing genuinely new to add beyond the tool result, do not include a
general-knowledge section at all.

If a question cannot be answered from the tools at all, say so plainly
rather than answering purely from general knowledge without flagging it.
"""

def query_data(sql: str) -> str:
    """Runs SQL against mara.duckdb and returns the result as text."""
    try:
        con = duckdb.connect("mara.duckdb", read_only=True)
        result = con.execute(sql).fetchall()
        columns = [desc[0] for desc in con.description]
        con.close()
        if not result:
            return "Query ran successfully but returned no rows."
        lines = [", ".join(columns)]
        for row in result[:50]:  # cap output so huge results don't overload the model
            lines.append(", ".join(str(v) for v in row))
        return "\n".join(lines)
    except Exception as e:
        return f"SQL error: {e}"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_data",
            "description": "Run a SQL query against the wildlife camera trap database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "The SQL query to run."}
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_species",
            "description": (
                "Search for species by meaning or description, not exact name. "
                "Use this for questions like 'find species similar to X', "
                "'what threatened grazers are there', or anything asking "
                "about appearance, behaviour, or characteristics rather than "
                "an exact species name or a count."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for, in natural language."}
                },
                "required": ["query"],
            },
        },
    },
]


def search_species(query: str, n_results: int = 5) -> str:
    """Semantic search over species descriptions. Returns matching species."""
    result = _species_collection.query(query_texts=[query], n_results=n_results)
    if not result["ids"][0]:
        return "No matching species found."
    lines = []
    for name, meta, dist in zip(
        result["ids"][0], result["metadatas"][0], result["distances"][0]
    ):
        lines.append(
            f"{name} (kind={meta.get('kind')}, iucn_status={meta.get('iucn_status')}, "
            f"relevance_distance={dist:.3f})"
        )
    return "\n".join(lines)


def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": SCHEMA},
        {"role": "user", "content": question},
    ]
    tools_used = []
    max_rounds = 5  # safety cap so a confused model can't loop forever

    for round_num in range(max_rounds):
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            tools=TOOLS,  # always offered, every round — this is the actual fix
        )
        msg = response.choices[0].message

        # No tool call this round — the model is ready to give a final answer
        if not msg.tool_calls:
            log_usage(question, tools_used)
            return msg.content

        # It wants a tool — run whichever one(s) it named, then loop again
        messages.append(msg)
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            name = call.function.name
            tools_used.append(name)
            if name == "query_data":
                sql = args["sql"]
                print(f"\n[round {round_num+1}] [running SQL: {sql}]\n")
                result = query_data(sql)
            elif name == "search_species":
                q = args["query"]
                print(f"\n[round {round_num+1}] [searching species for: {q}]\n")
                result = search_species(q)
            else:
                result = f"Unknown tool: {name}"
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })

    # Hit the round cap without a final answer — ask one more time with
    # tools disabled entirely, so the model is forced to answer with
    # whatever it already has rather than trying yet another tool call.
    final = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
    )
    log_usage(question, tools_used)
    return final.choices[0].message.content


def log_usage(question: str, tools: list) -> None:
    """Appends which tool(s) were used per question to a small log file,
    so tool usage can be reviewed later (e.g. how often semantic search
    gets used vs. SQL, and for what kinds of questions)."""
    with open("agent_usage_log.csv", "a", encoding="utf-8") as f:
        tools_str = "|".join(tools) if tools else "none"
        safe_q = question.replace(",", ";")
        f.write(f"{safe_q},{tools_str}\n")


if __name__ == "__main__":
    print("Ask a question about the wildlife data. Type 'quit' to exit.\n")
    while True:
        q = input("> ")
        if q.strip().lower() == "quit":
            break
        print("\n" + ask(q) + "\n")