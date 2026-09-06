"""
apply_descriptions.py — applies improved descriptions from
description_review.txt to the database, with three modes.

    python apply_descriptions.py all      # apply every new description
    python apply_descriptions.py clean    # apply only CHECK: OK ones
    python apply_descriptions.py fix      # apply clean ones as-is; for
                                           # flagged ones, ask the model to
                                           # remove the unsupported claim,
                                           # then apply the corrected version

After applying, remember to rerun build_species_index.py to re-embed.
"""

import os
import re
import sys
import time
import duckdb
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


def parse_review(path="description_review.txt"):
    """Returns a list of dicts: {name, old, new, check, skipped}"""
    text = open(path, encoding="utf-8").read()
    entries = []
    for block in text.split("=== ")[1:]:
        name = block.split(" ===")[0].strip()
        if "SKIPPED" in block:
            entries.append({"name": name, "skipped": True})
            continue
        old_m = re.search(r"OLD\s*:\s*(.+)", block)
        new_m = re.search(r"NEW\s*:\s*(.+)", block)
        check_m = re.search(r"CHECK:\s*(.+?)(?:\n\n|\Z)", block, re.DOTALL)
        if old_m and new_m and check_m:
            entries.append({
                "name": name,
                "old": old_m.group(1).strip(),
                "new": new_m.group(1).strip(),
                "check": check_m.group(1).strip(),
                "skipped": False,
            })
    return entries


def is_clean(check_text: str) -> bool:
    return check_text.strip().upper().startswith("OK")


def fix_unsupported(name, new_desc, check_text):
    """Asks the model to rewrite the flagged description, removing
    whatever the check step said was unsupported."""
    prompt = f"""This description of {name} was flagged as containing an
unsupported claim:

Description: {new_desc}
Problem found: {check_text}

Rewrite the description to remove ONLY the unsupported part, keeping
everything else. Respond with ONLY the corrected sentence."""
    response = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()


def apply_updates(updates: dict):
    """updates: {name: new_description}"""
    con = duckdb.connect("mara.duckdb")
    for name, desc in updates.items():
        con.execute(
            "UPDATE categories SET description = ? WHERE name = ?", [desc, name]
        )
    con.close()
    print(f"updated {len(updates)} descriptions in mara.duckdb")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("all", "clean", "fix"):
        print(__doc__)
        return

    mode = sys.argv[1]
    entries = parse_review()
    entries = [e for e in entries if not e.get("skipped")]

    updates = {}
    skipped_count = 0

    for e in entries:
        clean = is_clean(e["check"])

        if mode == "all":
            updates[e["name"]] = e["new"]

        elif mode == "clean":
            if clean:
                updates[e["name"]] = e["new"]
            else:
                skipped_count += 1
                print(f"skipping {e['name']} (not clean): {e['check'][:60]}")

        elif mode == "fix":
            if clean:
                updates[e["name"]] = e["new"]
            else:
                print(f"fixing {e['name']}...")
                fixed = fix_unsupported(e["name"], e["new"], e["check"])
                print(f"  -> {fixed}")
                updates[e["name"]] = fixed
                time.sleep(2)

    print(f"\n{len(updates)} descriptions to apply, {skipped_count} skipped")
    confirm = input("Apply these to mara.duckdb? [y/N] ")
    if confirm.strip().lower() == "y":
        apply_updates(updates)
        print("\nDone. Now rerun: python build_species_index.py")
    else:
        print("Cancelled — nothing changed.")


if __name__ == "__main__":
    main()