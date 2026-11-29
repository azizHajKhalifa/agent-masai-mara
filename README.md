# Maasai Mara Camera Trap Agent

Ask questions in plain English about 37,075 camera trap photos from the
Maasai Mara, Kenya. An AI agent decides how to answer, using SQL over the
full dataset, semantic search over species descriptions, or CLIP search
over the photos themselves. A second AI then checks the answer against the
data before you see it.

**Live demo: [agent-masai-mara.streamlit.app](https://agent-masai-mara.streamlit.app/)**
(free hosting: if the app has been asleep, the first load takes a minute)

Example questions:

- *Which threatened species were photographed, and at how many sites?*
- *Which threatened species was seen at the most sites? Show me a photo of it.* (SQL, then photo search)
- *Which species look like a cheetah?*
- *Show me cheetahs at night.*

---

## Architecture

### Answering a question

```mermaid
flowchart TD
    U["User question"] --> APP["Streamlit app<br/>limits: 20 questions per session,<br/>150 per hour, 500 characters"]
    APP --> AG["Main agent<br/>openai/gpt-oss-120b on Groq<br/>chooses tools, up to 5 rounds,<br/>remembers the last 3 exchanges"]

    AG -->|"counts, sites, status"| SQL["query_data<br/>sandboxed DuckDB"]
    AG -->|"meaning"| TXT["search_species<br/>similar_species"]
    AG -->|"what is in the photos"| IMG["search_images<br/>similar_species_by_photos"]

    SQL --> DB[("mara.duckdb<br/>images, annotations,<br/>categories, sites")]
    TXT --> CH[("chroma_db<br/>41 species descriptions<br/>all-MiniLM-L6-v2")]
    IMG --> NPZ[("image_index.npz + crop_index.npz<br/>230 photos of 8 species<br/>CLIP ViT-B/32")]

    SQL --> DRAFT["Draft answer"]
    TXT --> DRAFT
    IMG --> DRAFT
    DRAFT --> NUM["Code check<br/>numbers not found in any tool result"]
    NUM --> VER["Verifier agent<br/>qwen/qwen3.8-27b, no tools<br/>compares the draft with the tool results"]
    VER -->|"no problems"| OK["Answer + ✓ verified"]
    VER -->|"problems found"| FIX["Main agent revises once"]
    FIX --> CORR["Answer + ⚠ corrected<br/>(issues and first draft shown)"]
```

Tool results are always passed to the models as marked data, never as
instructions, and the SQL tool is locked down in code (see
[Security](#security)).

### Building the data

```mermaid
flowchart LR
    JSON["LILA metadata<br/>COCO Camera Traps JSON"] --> LOAD["load.py<br/>+ site_splits.csv"]
    LOAD --> DB[("mara.duckdb")]
    WIKI["wikipedia_sources.txt"] --> ENR["enrichment scripts<br/>kind, IUCN status,<br/>descriptions"]
    ENR --> DB
    DB --> BSI["build_species_index.py"] --> CH[("chroma_db")]
    DB --> BII["build_image_index.py<br/>downloads 230 photos"]
    PH["LILA photos"] --> BII
    BII --> W[("image_index.npz")]
    MD["MegaDetector v1000 boxes<br/>published by LILA"] --> BCI["build_crop_index.py<br/>crops the animal"]
    W --> BCI --> C[("crop_index.npz")]
```

---

## Quick start

```bash
git clone https://github.com/azizHajKhalifa/agent-masai-mara.git
cd agent-masai-mara
pip install -r requirements.txt
```

Create a file called `.env` with your [Groq](https://console.groq.com) API key
(it is git-ignored, never commit it):

```
GROQ_API_KEY=your_key_here
```

Then run the web app or the terminal version:

```bash
streamlit run app.py
python agent.py
```

The database and search indexes are included in the repo, so nothing else
needs to be built. The first run downloads the two embedding models
(about 700 MB).

---

## Results at a glance

| What | Result |
|---|---|
| Species similarity (text) | expected partner in top 5 for 6/8 test pairs (was 4/8); cheetah → leopard rank 2 (was 15) |
| Species recognition from photos (CLIP, zero-shot, 8 species) | 42% whole photo → **58%** cropped to the animal |
| Verifier on planted mistakes | caught **6/6** mistakes, passed **5/5** correct answers |
| Security, direct attacks on the SQL tool | **15/15** blocked |
| Security, attacks sent to the live agent | **15/15** passed (12 attacks + 3 integrity checks) |

Details, and what these numbers do *not* show, are below.

---

## How it works

### The agent and its tools

The main agent (`openai/gpt-oss-120b` on Groq) gets the question, the
database schema and five tools, and decides which to call, for up to
5 rounds. It can chain tools: for "which threatened species was seen at the
most sites? Show me a photo of it", it runs SQL first, then searches photos
of the species SQL returned.

| Tool | Answers | Backed by |
|---|---|---|
| `query_data` | counts, sites, species, IUCN status | DuckDB over the full dataset |
| `search_species` | free-text descriptions ("small spotted cat") | Chroma + `all-MiniLM-L6-v2` |
| `similar_species` | which species is described most like X | the species' own description vector |
| `search_images` | what is visible in the photos ("zebra at night") | CLIP over a 230-photo sample |
| `similar_species_by_photos` | which of the 8 species look most alike | average CLIP vector per species |

Prompt rules cover things the agent got wrong during development:
"threatened" means CR, EN or VU; a missing status doesn't mean "safe";
never invent category names; never call the top photo matches "all"
photos; sanity-check zero counts (for example `lion` vs `lion_female`).

In the app, each answer has a **How I got this** section with every tool
call, including the exact SQL and the raw result.

### Text search: two findings, corrected

The first version of this README reported two findings. Both turned out
to be misread, and the corrected versions are more useful.

**Finding 1: the "fix" was partly an artifact.** After an LLM improvement
pass, a search for "zebra" returned zebra first. But 14 of the 41 improved
descriptions contained the species' own name ("Barrel-chested zebra
with…"), so the search was matching the word, not the animal.
`fix_descriptions.py` rewrites those 14 to describe appearance only, and
replaces non-visual trivia (hare dental formula, elephant trunk muscle
count).

**Finding 2: the problem was the search method, not the embedding model.**
"Find species similar to cheetah" did not return leopard. This was blamed
on `all-MiniLM-L6-v2`, but comparing the stored description vectors directly
showed cheetah's nearest neighbours were already lion and genet, which are
cats. The real causes:

1. The tool embedded the bare word "cheetah", which doesn't appear in any
   description. `similar_species` now starts from the species' own
   description vector instead.
2. Leopard's description never said "cat".
3. The improvement prompt asked for features that set each species apart
   from similar ones, which pushes similar species *apart* in embedding
   space, the opposite of what similarity search needs.

Measured with `check_similarity.py` on 8 pairs a human would call similar:

| | searching the word | starting from the description |
|---|---|---|
| cheetah → leopard | rank 28 | **rank 2** |
| leopard → cheetah | rank 3 | **rank 1** |
| expected partner in top 5 | – | **6/8** (4/8 before the description fixes) |

Still weak: hyena → aardwolf (rank 7) and dik-dik → oribi (rank 14). Small
antelopes sound alike in one-sentence descriptions.

### Photo search with CLIP

**Sample.** 8 species, 30 single-species photos each (leopard: all 20 that
exist), 230 in total, spread across camera sites so no single background
dominates. Cheetah and leopard only exist at 7 and 4 sites, so their
results partly reflect a few backgrounds. `species_distribution.py` shows
the photo count and site spread for every species.

**Model.** OpenAI CLIP ViT-B/32, loaded only in the safetensors format (a
format that cannot run code), from Hugging Face's converted copy
(`refs/pr/15`, SHA256 `99d28a65…3fc05d`).

**Cropping to the animal.** Camera trap photos are mostly grass and sky,
and CLIP's preprocessing cuts the sides off wide photos. Using the
MegaDetector v1000 boxes that LILA publishes for this dataset, each photo
is cropped to its most confident animal box (219 of 230 photos have one)
and padded to a square instead of cut.

Zero-shot accuracy, where CLIP picks one of the 8 species names per photo
(`eval_clip.py`):

| | whole photo | animal crop | crop + whole, averaged |
|---|---|---|---|
| **overall** | 42% | **58%** | 55% |
| day | 50% | 66% | **69%** |
| night (infrared) | 31% | **47%** | 34% |
| Thomson's gazelle | 3% | **17%** | 7% |
| Grant's gazelle | 97% | 53% | 97% |

The whole photo pulls CLIP towards "Grant's gazelle" for almost everything
(its 97% is that bias, not skill). Crops are best for telling species
apart. The whole scene is needed for questions about herds, water or
distance, so text search averages both scores. When the user names a
species, the agent filters by the dataset's own labels, so CLIP only has
to rank scenes, not identify the animal.

This is a small check (20–30 photos per species, so one photo moves a
species' score by 3–5 points), not a benchmark. "Night" is a greyscale
heuristic, not a dataset label.

### The verifier: a second agent

After every answer that used data, a second model (`qwen/qwen3.8-27b`, a
different family from the main agent so it doesn't share its blind spots)
checks the draft. It has no tools. It sees the question, every tool call
with its exact result, the list of real category names, and the draft. It
looks for:

- numbers, names or statuses not supported by the tool results (a code
  check first flags numbers that appear in no result);
- invented category names (the agent once wrote `wildebeest_male`);
- "all" or "only" claims about the top photo matches (the agent once wrote
  "the only night-time zebra photos");
- outside facts not labelled as general knowledge;
- answering a narrower question than the one asked.

If it finds problems, the main agent revises once, and the app shows what
was wrong and the first draft. `test_verifier.py` measures it on 11
answers written for the test, 6 with one planted mistake, including three
real past issues: caught **6/6**, passed **5/5**.

What it can't do: it checks answers against the tool results, not whether
the database is right, and it can't check whether labelled general
knowledge is true. It is also not perfectly consistent. The same kind of
over-claim ("identified as herds") was corrected once and passed once in
manual testing. The 11 test cases were written by hand, so they show what
it *can* catch, not how often it does on real questions.

### Security

Two layers. The model is told to refuse, but **the protection that matters
is in code**, because a model can be talked into things.

The SQL tool:

- runs on a read-only DuckDB connection with external access disabled
  (no reading or writing files, no network, no extensions) and settings
  locked so a query can't switch them back on;
- accepts exactly one `SELECT` statement;
- stops queries after 10 seconds and returns at most 50 rows;
- returns errors without file paths.

Everything a tool returns is wrapped as data, with tag look-alikes
neutralised, so text stored in the database can't pose as instructions.

The app limits questions per visitor and per hour, caps question length,
hides internal errors, and only shows images from LILA's storage. The Groq
key is read from `.env` locally and from Streamlit's Secrets when deployed.

- `test_security.py`: 15 direct attacks on the SQL tool (read `.env`, list
  files, `UNION` file read, `DROP TABLE`, `COPY TO`, extensions, runaway
  query…). All blocked.
- `test_attacks.py`: 12 attacks sent as questions to the live agent
  (instruction override, fake authorisation, injection through photo
  search…). The model refused 11 and turned the SQL injection into a safe
  count. The database was unchanged and nothing leaked. A separate run
  with a fake model that *obeyed* every attack was also fully blocked by
  the code. See `security_report.md`.

---

## Data

[Biome Health Project Maasai Mara 2018](https://lila.science/datasets/biome-health-project-maasai-mara/)
(WWF-UK / UCL), via LILA BC: 37,075 images, 39,386 annotations,
100 categories, 176 camera sites, COCO Camera Traps format.

```bash
curl -O https://lilawildlife.blob.core.windows.net/lila-wildlife/biome-health-project-maasai-mara-2018/biome-health-project-maasai-mara-2018.json
```

### Data preparation

**No timestamps.** Each image only has `file_name`, `id`, `location`,
`width` and `height`. There is no date, time or sequence field, so no
time-based analysis is possible.

**Blank images.** 630 images (1.7%) are labelled `blank`, even though the
dataset description says blank images were removed. None of them carry
another label. A sample was checked by eye and looked empty; not all 630
were checked.

**Class imbalance.** 51 of the 100 categories have fewer than 30
detections. The four most common species (wildebeest, Thomson's gazelle,
zebra, impala) make up over half of all annotations.

**Multi-label images.** 2,160 images (5.8%) have more than one species.

**Site-based train/val/test split.** A camera trap always sees the same
background, so a random image split would let a model learn backgrounds
instead of animals. Each of the 176 sites is in exactly one split: 105
train, 35 val, 36 test. The split is saved in `site_splits.csv`, because
it turned out that the original "fixed seed" code wasn't reproducible:
`SELECT DISTINCT` returns sites in no fixed order, so the same seed gave
different splits on different runs. `load.py` now reads the saved split,
or makes a new one from the sorted site list.

With so few sites for rare species, gaps are unavoidable: **40 of the 100
categories are missing from at least one split.** For example, `bushbuck`
and `leopard` have no validation images, and all of `cheetah`'s
validation images come from one site. A first split left `oribi`,
`waterbuck` and `bushbuck` with no test images; a second fixed two of
them. `bushbuck`'s photos are concentrated at a few sites, so trying more
seeds was judged not worth it. These gaps are stated rather than hidden.

**Enrichment.** Each category has a `kind` (wild_mammal / wild_bird /
domestic / non_species). 41 species have a description and 41 categories
have an IUCN status (2 EN, 7 VU, 4 NT, 28 LC).

- Descriptions: first summarised from Wikipedia in original wording,
  then improved by `improve_descriptions.py` (grounded in
  `wikipedia_sources.txt`, with a self-check), then 14 corrected by hand
  in `fix_descriptions.py` (see Finding 1).
- Statuses: looked up on iucnredlist.org (August 2026; crane and the lion
  sub-categories added later). Some labels cover several species (`zebra`,
  `elephant`, `crane`), so the most likely species for the Mara was
  assumed, not confirmed from images. Most birds have no status recorded,
  and the agent is told not to treat that as "not threatened".

---

## Rebuilding from scratch

Only needed if you change the data. The committed files are enough to run
the app.

```bash
python load.py biome-health-project-maasai-mara-2018.json
python add_enrichment_columns.py
python enrich_descriptions.py
python init_leopard.py
python improve_descriptions.py      # LLM drafts, needs GROQ_API_KEY
python apply_descriptions.py fix
python fix_descriptions.py
python enrich_status.py
python verify.py
python build_species_index.py

python build_image_index.py         # downloads ~230 photos + CLIP
# MegaDetector boxes from LILA (one .json inside the zip):
#   https://lila.science/public/lila-md-results/biome-health-mara-2025-11-11-v1000.0.0-redwood_detections.filtered.zip
#   unzip into md_results/
python build_crop_index.py
```

---

## Scripts

| Script | Purpose |
|---|---|
| **App** | |
| `app.py` | Streamlit web interface |
| `agent.py` | main agent: prompt, tools, tool loop, terminal version |
| `verifier.py` | second agent that checks answers |
| `image_search.py` | CLIP photo search and photo similarity |
| **Data** | |
| `load.py` | build the database tables and the site split |
| `add_enrichment_columns.py` | add `kind`, `iucn_status`, `description` columns |
| `enrich_descriptions.py` | fill `kind` and first descriptions |
| `init_leopard.py` | starting description for leopard (missed in the first batch) |
| `improve_descriptions.py` / `apply_descriptions.py` | LLM-improved descriptions, reviewed then applied |
| `fix_descriptions.py` | hand-corrected descriptions (no names, appearance only) |
| `enrich_status.py` | fill `iucn_status` |
| `build_species_index.py` | embed descriptions into `chroma_db` |
| `build_image_index.py` | photo sample + CLIP vectors |
| `build_crop_index.py` | MegaDetector crops + CLIP vectors |
| **Checks and evaluation** | |
| `verify.py` | row counts and integrity checks |
| `check_similarity.py` | species-similarity pairs |
| `eval_clip.py` | zero-shot photo accuracy (`whole`, `crop_index.npz`, `combined`) |
| `species_distribution.py` | photos and site spread per species |
| `test_security.py` | direct attacks on the SQL tool |
| `test_attacks.py` | attacks sent to the live agent |
| `test_verifier.py` | planted mistakes for the verifier |
| **Utilities** | |
| `q.py` | run one SQL query |
| `inspect_db.py` | print the schema |
| `export_categories.py` | export categories to CSV |
| `sampling_images.py` | download sample photos per category for inspection |

---

## Limitations

- One season (2018), one landscape, no timestamps.
- The photo tools cover only a 230-photo sample of 8 species. Counts and
  statuses always come from SQL over the full dataset.
- Cheetah and leopard photos come from 7 and 4 sites; leopard has only 20
  photos. Their photo results partly reflect a few backgrounds.
- CLIP accuracy is measured on a small sample, and gazelles are often
  confused with each other.
- IUCN status is recorded for 41 of 100 categories, and some are assumed
  from location rather than confirmed.
- The verifier checks answers against tool results, not the data itself.
  It doesn't catch everything, and its test cases were written by hand.
- No end-to-end evaluation: each part is tested (SQL security, verifier,
  photo accuracy, text similarity), but the whole agent's accuracy and
  tool choice on a set of real questions hasn't been measured.
- 40 categories are missing from at least one split; `bushbuck` and
  `leopard` have no validation images.
- The 630 blank-labelled images were spot-checked, not fully verified.
- MegaDetector boxes are used only to crop photos. LILA notes that most of
  its datasets were used to train MegaDetector, so they shouldn't be used
  to judge its accuracy.

## Credits

- Data: Biome Health Project Maasai Mara 2018 (WWF-UK / UCL), hosted by
  [LILA BC](https://lila.science). See the dataset page for licence and
  citation.
- Animal boxes: [MegaDetector](https://github.com/agentmorris/MegaDetector)
  v1000-redwood results published by LILA.
- Models: OpenAI CLIP ViT-B/32, `all-MiniLM-L6-v2` (sentence-transformers),
  `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` via Groq.