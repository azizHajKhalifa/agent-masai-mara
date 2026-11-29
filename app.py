"""
app.py - web interface for the Maasai Mara camera trap agent.

    streamlit run app.py

Locally the Groq key comes from .env. On Streamlit Community Cloud, put
GROQ_API_KEY in the app's Secrets settings; never commit it.
"""

import os
import threading
import time

import streamlit as st

st.set_page_config(page_title="Maasai Mara Camera Trap Agent", page_icon="🦓", layout="wide")

# On Streamlit Cloud the key lives in st.secrets; the agent reads os.environ.
try:
    if "GROQ_API_KEY" not in os.environ and "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass  # no secrets file locally: .env is used instead

MAX_QUESTIONS_PER_SESSION = 20
MAX_QUESTIONS_PER_HOUR = 150     # across ALL visitors, protects the Groq quota
MAX_QUESTION_LENGTH = 500
PHOTO_BASE = "https://lilawildlife.blob.core.windows.net/lila-wildlife/"

# Plain-language progress messages; the exact SQL stays in "How I got this".
PROGRESS = {
    "query_data": "Querying the database...",
    "search_species": "Searching species descriptions...",
    "similar_species": "Comparing species descriptions...",
    "search_images": "Searching the photos...",
    "similar_species_by_photos": "Comparing species photos...",
    "verifier": "Double-checking the answer against the data...",
    "reviser": "Fixing a problem the check found...",
}
APP_INSTRUCTIONS = (
    "You are running inside a web app that shows the photos from "
    "search_images automatically under your answer. Do not list photo links "
    "or image ids; just refer to 'the photos below'."
)

EXAMPLES = [
    "Which threatened species were photographed, and at how many sites?",
    "Which species look like a cheetah?",
    "Show me photos of zebras at night",
    "Which threatened species was seen at the most sites? Show me a photo of it",
]


@st.cache_resource(show_spinner="Loading the agent, the search index and CLIP...")
def load_agent():
    import agent  # imported once per server, shared by all visitors
    return agent


@st.cache_resource
def global_limiter():
    """Question timestamps shared by every visitor of this server."""
    return {"times": [], "lock": threading.Lock()}


def allow_question() -> tuple[bool, str]:
    if st.session_state.questions_asked >= MAX_QUESTIONS_PER_SESSION:
        return False, (f"You've reached the limit of {MAX_QUESTIONS_PER_SESSION} questions "
                       "for this session. Thanks for trying the demo!")
    limiter = global_limiter()
    with limiter["lock"]:
        now = time.time()
        limiter["times"] = [t for t in limiter["times"] if now - t < 3600]
        if len(limiter["times"]) >= MAX_QUESTIONS_PER_HOUR:
            return False, "The demo is busy right now. Please try again in a little while."
        limiter["times"].append(now)
    return True, ""


def _full_width(element, *args, **kwargs):
    """Full-width element on new Streamlit (width="stretch") with a fallback
    for older versions that only know use_container_width."""
    try:
        return element(*args, width="stretch", **kwargs)
    except Exception:
        return element(*args, use_container_width=True, **kwargs)


def show_photos(photos):
    # Only show images from the dataset's own storage, never other URLs.
    photos = [p for p in photos if p["url"].startswith(PHOTO_BASE)]
    if not photos:
        return
    cols = st.columns(min(len(photos), 5))
    for col, p in zip(cols, photos[:5]):
        with col:
            _full_width(
                st.image,
                p["url"],
                caption=f"{p['species']} · site {p['site']} · {'night' if p['night'] else 'day'}",
            )


def show_steps(steps):
    if not steps:
        return
    with st.expander(f"How I got this ({len(steps)} step{'s' if len(steps) != 1 else ''})"):
        for i, step in enumerate(steps, 1):
            st.markdown(f"**{i}. {step['description'].split(':')[0]}**")
            if step["tool"] == "query_data":
                st.code(step["description"].removeprefix("Ran SQL: "), language="sql")
            else:
                st.caption(step["description"])
            result = step["result"]
            st.text(result if len(result) <= 1500 else result[:1500] + "\n... (cut)")


def show_verification(v):
    if not v or v["status"] == "skipped":
        return
    if v["status"] == "verified":
        st.caption(f"✓ Checked against the data by a second AI ({v['model']}): no problems found.")
    elif v["status"] == "corrected":
        with st.expander("⚠ A second AI found a problem in the first draft, so it was corrected"):
            for issue in v["issues"]:
                st.markdown(f"- {issue}")
            st.caption(f"Checked by {v['model']}. First draft:")
            st.text(v["draft"][:1500])
    else:
        st.caption("This answer could not be double-checked.")


def render_message(m):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            show_verification(m.get("verification"))
            show_photos(m.get("photos", []))
            show_steps(m.get("steps", []))


# ---------- sidebar ----------
with st.sidebar:
    st.title("🦓 Maasai Mara Camera Trap Agent")
    st.markdown(
        "Ask questions about **37,075 camera trap photos** from the Maasai Mara "
        "(Biome Health Project, 2018). The agent chooses between:\n"
        "- **SQL** over the full dataset (counts, sites, species, IUCN status)\n"
        "- **Text search** over ~40 species descriptions\n"
        "- **Photo search** with CLIP over a sample of 230 photos of 8 species "
        "(cheetah, leopard, lion, zebra, wildebeest, Thomson's and Grant's "
        "gazelle, giraffe)"
    )
    st.caption(
        "Limits: no dates or times in the data; IUCN status recorded for 41 of 100 "
        "categories; photo search covers only the sample. Data: LILA BC, WWF-UK / UCL."
    )
    check_answers = st.toggle(
        "Double-check answers with a second AI", value=True,
        help="A second model checks each answer against the data before you see it. "
             "Slower, but catches invented facts.",
    )
    if st.button("New conversation"):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Questions this session: {st.session_state.get('questions_asked', 0)}"
               f" / {MAX_QUESTIONS_PER_SESSION}")

# ---------- conversation ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("questions_asked", 0)

if not st.session_state.messages:
    st.markdown("#### Try one of these")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        with cols[i % 2]:
            clicked = _full_width(st.button, example, key=f"example_{i}")
        if clicked:
            st.session_state.pending = example
            st.rerun()

for m in st.session_state.messages:
    render_message(m)

question = st.chat_input("Ask about the wildlife data...") or st.session_state.pop("pending", None)

if question:
    question = question.strip()[:MAX_QUESTION_LENGTH]
    ok, reason = allow_question()
    if not ok:
        st.warning(reason)
    elif question:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        user_msg = {"role": "user", "content": question}
        st.session_state.messages.append(user_msg)
        render_message(user_msg)

        with st.chat_message("assistant"):
            with st.status("Thinking...", expanded=True) as status:
                def on_step(step):
                    status.write(PROGRESS.get(step["tool"], "Working..."))
                try:
                    result = load_agent().run_agent(
                        question, history, on_step=on_step,
                        extra_instructions=APP_INSTRUCTIONS, check=check_answers,
                    )
                    status.update(label="Done", state="complete", expanded=False)
                except Exception:
                    # Never show internal errors (they can contain paths or keys).
                    status.update(label="Something went wrong", state="error")
                    result = {"answer": "Sorry, something went wrong while answering. "
                                        "Please try again or rephrase the question.",
                              "steps": [], "photos": [], "verification": None}
            st.markdown(result["answer"])
            show_verification(result.get("verification"))
            show_photos(result["photos"])
            show_steps(result["steps"])

        st.session_state.questions_asked += 1
        st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                          "steps": result["steps"], "photos": result["photos"],
                                          "verification": result.get("verification")})