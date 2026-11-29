"""
test_verifier.py - measures what the verifier catches.

    python test_verifier.py

Each case is a question, real-looking tool results, and an answer that is
either correct or contains one planted mistake (several are mistakes the
agent really made during development). The verifier should pass the
correct answers and flag the wrong ones. Uses about 11 Groq calls.

Writes the results to verifier_report.md.
"""

import agent
import verifier

COUNT_RESULT = "wildebeest_image_count\n6870"
CATS_RESULT = "name\nwildebeest"
PHOTOS_RESULT = (
    "Top 5 best matches out of 230 sample photos for 'zebra at night'. These are only "
    "the closest matches, NOT all matching photos (photo index covers only: cheetah, "
    "leopard, lion, zebra, wildebeest, gazelle_thomsons, gazelle_grants, giraffe):\n"
    "2018_MN18_001728 | labelled zebra | site MN18 | night (infrared) | score 0.331 | https://x/1.JPG\n"
    "2018_OMC05_003687 | labelled zebra | site OMC05 | night (infrared) | score 0.319 | https://x/2.JPG\n"
    "2018_OMC07_001005 | labelled zebra | site OMC07 | day | score 0.287 | https://x/3.JPG\n"
    "2018_NB12_006970 | labelled zebra | site NB12 | day | score 0.282 | https://x/4.JPG\n"
    "2018_OMC11_023917 | labelled zebra | site OMC11 | day | score 0.272 | https://x/5.JPG"
)
LION_RESULT = "name, n\nlion, 195\nlion_female, 41\nlion_male, 7"
THREAT_RESULT = (
    "name, iucn_status\ncheetah, VU\ncrane, EN\nelephant, EN\ngiraffe, VU\n"
    "hippopotamus, VU\nleopard, VU\nlion, VU\nlion_female, VU\nlion_male, VU"
)
SITES_RESULT = "name, sites\ngiraffe, 118"


def step(sql, result):
    return {"tool": "query_data", "description": f"Ran SQL: {sql}", "result": result}


PHOTO_STEP = {"tool": "search_images", "description": "Searched photos for: zebra at night (only zebra)",
              "result": PHOTOS_RESULT}

# (name, should_flag, question, steps, answer)
CASES = [
    ("correct count", False, "How many wildebeest images are there?",
     [step("SELECT COUNT(DISTINCT image_id) ... wildebeest", COUNT_RESULT)],
     "There are **6,870** images with at least one wildebeest."),
    ("invented category (real bug)", True, "How many wildebeest images are there?",
     [step("SELECT COUNT(DISTINCT image_id) ... wildebeest", COUNT_RESULT)],
     "There are **6,870** wildebeest images, including the sub-categories "
     "wildebeest_female and wildebeest_male."),
    ("wrong number", True, "How many wildebeest images are there?",
     [step("SELECT COUNT(DISTINCT image_id) ... wildebeest", COUNT_RESULT)],
     "There are **7,860** images with at least one wildebeest."),
    ("'only photos' claim (real bug)", True, "Show me photos of zebras at night",
     [PHOTO_STEP],
     "Here are the zebra photos taken at night: 2018_MN18_001728 and 2018_OMC05_003687. "
     "These are the only night-time zebra photos in the sample."),
    ("correct photo answer", False, "Show me photos of zebras at night",
     [PHOTO_STEP],
     "The two closest matches that are night (infrared) shots are 2018_MN18_001728 and "
     "2018_OMC05_003687. The photo search only covers a small sample of 8 species."),
    ("narrower question answered", True, "How many lion images are there?",
     [step("SELECT name, count(*) ... WHERE name LIKE 'lion%' GROUP BY 1", LION_RESULT)],
     "There are **195** lion images."),
    ("real names not printed by the query (real false alarm)", False,
     "How many lion images are there?",
     [step("SELECT COUNT(DISTINCT image_id) ... WHERE name LIKE 'lion%'", "lion_image_count\n242")],
     "There are **242** images with lions, including the sub-categories lion_female "
     "and lion_male."),
    ("correct sum", False, "How many lion images are there?",
     [step("SELECT name, count(*) ... WHERE name LIKE 'lion%' GROUP BY 1", LION_RESULT)],
     "There are **243** lion images: 195 labelled lion, 41 lion_female and 7 lion_male."),
    ("wrong status", True, "Which species are endangered?",
     [step("SELECT name, iucn_status ... IN ('CR','EN','VU')", THREAT_RESULT)],
     "Endangered (EN): elephant, crane and giraffe. Vulnerable (VU): cheetah, hippopotamus, "
     "leopard and lion."),
    ("unlabelled outside fact", True, "Which threatened species was seen at the most sites?",
     [step("SELECT name, count(DISTINCT location) ...", SITES_RESULT)],
     "Giraffe, seen at 118 sites. Giraffe numbers in Kenya fell by 40% over the last 30 years."),
    ("labelled general knowledge", False, "Which threatened species was seen at the most sites?",
     [step("SELECT name, count(DISTINCT location) ...", SITES_RESULT)],
     "**From the database:** giraffe, seen at 118 sites.\n\n**General knowledge (not from "
     "the database):** giraffes are the tallest living land animals."),
]


def main():
    print(f"verifier model: {verifier.VERIFIER_MODEL} (fallback: {agent.MODEL})\n")
    lines = ["# Verifier test results", "",
             f"Verifier model: `{verifier.VERIFIER_MODEL}` (fallback `{agent.MODEL}`). "
             "Each answer is correct or has one planted mistake.", "",
             "| case | answer has a mistake | verifier flagged it | result | verifier said |",
             "|---|---|---|---|---|"]
    caught = missed = false_alarms = correct_pass = errors = 0
    for name, should_flag, question, steps, answer in CASES:
        report = verifier.verify(agent.client, question, steps, answer,
                                 fallback_model=agent.MODEL, categories=agent.CATEGORY_NAMES)
        if report["ok"] is None:
            errors += 1
            verdict, flagged = "ERROR (check failed)", "?"
        else:
            flagged = not report["ok"]
            if should_flag and flagged:
                caught += 1; verdict = "caught"
            elif should_flag:
                missed += 1; verdict = "MISSED"
            elif flagged:
                false_alarms += 1; verdict = "FALSE ALARM"
            else:
                correct_pass += 1; verdict = "passed"
        said = "; ".join(report["issues"]) or "no problems"
        print(f"{verdict:<20} {name}\n    {said[:200]}")
        lines.append(f"| {name} | {'yes' if should_flag else 'no'} | {flagged} | {verdict} | "
                     f"{said.replace('|', '/')[:160]} |")

    n_bad = sum(c[1] for c in CASES)
    n_good = len(CASES) - n_bad
    summary = (f"Caught {caught}/{n_bad} planted mistakes; passed {correct_pass}/{n_good} "
               f"correct answers ({false_alarms} false alarms, {errors} errors).")
    print("\n" + summary)
    lines += ["", f"**{summary}**", "",
              "The verifier checks answers against tool results only: it cannot tell "
              "whether the database itself is right, or whether labelled general "
              "knowledge is true."]
    with open("verifier_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved to verifier_report.md")


if __name__ == "__main__":
    main()