"""
improve_descriptions.py — drafts more distinctive species descriptions,
grounded in wikipedia_sources.txt, and checks each draft against its
source before showing it to you for review.


"""

import os
import re
import time
import duckdb
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-120b"


def load_sources(path="wikipedia_sources.txt"):
    """Parse wikipedia_sources.txt into {species_name: source_text}."""
    text = open(path, encoding="utf-8").read()
    blocks = text.split("===")
    sources = {}
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        first_line, _, rest = block.partition("\n")
        name = first_line.strip().rstrip(":")
        sources[name] = rest.strip()
    return sources


def load_current_descriptions():
    con = duckdb.connect("mara.duckdb", read_only=True)
    rows = con.execute(
        "SELECT name, description FROM categories WHERE description IS NOT NULL"
    ).fetchall()
    con.close()
    return dict(rows)


def call_with_retry(messages, max_retries=5):
    """Calls the model, retrying with backoff if the free-tier rate limit
    is hit, instead of crashing the whole run partway through."""
    delay = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(model=MODEL, messages=messages)
            return response.choices[0].message.content.strip()
        except Exception as e:
            if "rate_limit" in str(e).lower() and attempt < max_retries - 1:
                print(f"  rate limited, waiting {delay}s...")
                time.sleep(delay)
                delay *= 2  # back off further each retry
            else:
                raise


def draft_description(name, source_text, current_desc):
    prompt = f"""Species: {name}
Source text (Wikipedia, use ONLY facts from here, do not add anything else):
{source_text}

Current one-sentence description in our database:
{current_desc}

Write a new one-sentence description (max ~25 words) that is MORE
DISTINCTIVE than the current one — emphasise features that would help
tell this species apart from visually similar ones, based only on the
source text above. Do not invent details not present in the source.
Respond with ONLY the new sentence, nothing else."""

    return call_with_retry([{"role": "user", "content": prompt}])


def check_grounding(name, source_text, draft):
    prompt = f"""Source text about {name}:
{source_text}

Draft description:
{draft}

Does the draft contain ANY claim not supported by the source text?
Answer with either exactly "OK" if fully supported, or a short explanation
of what is unsupported."""

    return call_with_retry([{"role": "user", "content": prompt}])


def load_already_done(path="description_review.txt"):
    """Returns the set of species names that already have a completed
    entry in the review file, so a rerun doesn't redo finished work or
    waste API calls."""
    if not os.path.exists(path):
        return set()
    text = open(path, encoding="utf-8").read()
    done = set()
    for block in text.split("=== ")[1:]:
        name = block.split(" ===")[0].strip()
        # only count it done if it has a real result, not a mid-run cutoff
        if "OLD :" in block or "SKIPPED" in block:
            done.add(name)
    return done


def main():
    sources = load_sources()
    current = load_current_descriptions()
    already_done = load_already_done()

    skip_markers = ("[no description", "[note:")

    remaining = [n for n in sorted(current) if n not in already_done]
    print(f"{len(already_done)} species already done, {len(remaining)} remaining")

    # append, don't overwrite, so previous progress is kept
    out = open("description_review.txt", "a", encoding="utf-8")

    def out_print(text=""):
        out.write(str(text) + "\n")
        out.flush()  # write immediately, so progress survives a crash/interrupt
        print(text)

    for name in remaining:
        source_text = sources.get(name, "")
        if not source_text or source_text.lower().startswith(skip_markers):
            out_print(f"=== {name} ===\nSKIPPED — no usable source text.\n")
            continue

        old = current[name]
        draft = draft_description(name, source_text, old)
        time.sleep(2)  # pace requests to stay under free-tier rate limits
        check = check_grounding(name, source_text, draft)
        time.sleep(2)

        out_print(f"=== {name} ===")
        out_print(f"OLD : {old}")
        out_print(f"NEW : {draft}")
        out_print(f"CHECK: {check}")
        out_print()

        time.sleep(2)  # spread requests out to avoid free-tier rate limits

    out.close()
    print("\nDone. Full report in description_review.txt")


if __name__ == "__main__":
    main()