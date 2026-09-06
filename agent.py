"""
agent.py — ask a question in English, get an answer computed from
mara.duckdb.

"""

import os
import json
import duckdb
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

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
    }
]


def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": SCHEMA},
        {"role": "user", "content": question},
    ]

    # First call: the model decides whether it needs the tool
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        tools=TOOLS,
    )
    msg = response.choices[0].message

    # If it didn't ask for a tool, just return its answer
    if not msg.tool_calls:
        return msg.content

    # It asked for the tool — run the SQL it wrote
    messages.append(msg)
    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        sql = args["sql"]
        print(f"\n[running SQL: {sql}]\n")
        result = query_data(sql)
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": result,
        })

    # Second call: the model writes a final answer using the SQL result
    final = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
    )
    return final.choices[0].message.content


if __name__ == "__main__":
    print("Ask a question about the wildlife data. Type 'quit' to exit.\n")
    while True:
        q = input("> ")
        if q.strip().lower() == "quit":
            break
        print("\n" + ask(q) + "\n")