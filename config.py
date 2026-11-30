"""Central paths, constants and cost rules shared by every module."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # dotenv is optional for offline runs
    load_dotenv = None

ROOT = Path(__file__).resolve().parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

# --- Paths ---
DATA = ROOT / "data"
DOCS = DATA / "docs"
SPLITS = DATA / "splits"
ATTRACTIONS = DATA / "attractions.json"          # built by data/build_catalog.py, never edited by hand
CATALOG_SEED = DATA / "sources" / "catalog_seed.json"  # which real item each place id points to (no values)
RAW = DATA / "raw"                                # cached downloads from the open sources below
DUKSMAPS = RAW / "duksmaps_rag_dataset.json"
DUKSMAPS_URL = ("https://www.kaggle.com/api/v1/datasets/download/aymenkhellaf/duksmaps-dataset/"
                "duksmaps_rag_dataset.json")
CHROMA_DIR = DATA / "chroma_db"
INTERACTIONS = DATA / "interactions.csv"
ITEMS = DATA / "items.csv"
TRAINING = ROOT / "training"
LORA_DIR = Path(os.getenv("LORA_DIR", TRAINING / "lora_extractor"))  # env override for ablations
RECO_PATH = TRAINING / "recommender.pth"
RESULTS = ROOT / "evaluation" / "results"

# --- Models ---
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
# Multilingual MiniLM (384-d, covers Arabic and French): DuksMaps text is Arabic/Darija, and on real Algerian users it
# beats the English all-MiniLM-L6-v2 (evaluation/results/reco_duksmaps_metrics_*.json). Recommender checkpoints
# store the embedder they were trained with; RAG rebuilds its index when this changes.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
LLM_BACKEND = os.getenv("LLM_BACKEND", "hf")  # "hf" (Qwen on GPU) or "rule" (offline, no LLM)
USE_MCP = os.getenv("USE_MCP", "1") == "1"    # call tools through the MCP server or directly
# "select": the LLM picks candidate numbers per day under constrained decoding, the scheduler times them;
# "react": free-form ReAct loop that writes the whole plan JSON (kept for the ablation)
PLANNER_MODE = os.getenv("PLANNER_MODE", "select")

# --- Shared vocabulary: attraction categories == user interests ---
CATEGORIES = ["history", "culture", "nature", "architecture", "food"]
GROUPS = ["solo", "couple", "family", "friends"]
CITIES = ["Algiers", "Constantine", "Batna", "Setif", "Tipaza", "Oran", "Ghardaia", "Djanet", "Tlemcen"]

EXTRACT_INSTRUCTION = (
    "Extract the trip preferences from the user's request. Answer with only a JSON object with keys: "
    "destination (city name in English), days (int), budget_dzd (int), "
    f"interests (list from {CATEGORIES}), group (one of {GROUPS})."
)

# --- Cost and time rules used by the validator and the scheduler ---
GROUP_SIZE = {"solo": 1, "couple": 2, "family": 4, "friends": 3}
TRANSPORT_DZD_PER_KM = 20      # taxi / car cost between consecutive stops
AVG_SPEED_KMH = 40             # mixed city + regional roads
ROAD_FACTOR = 1.3              # haversine underestimates road distance
MAX_DAY_HOURS = 10.0
DAY_START = "09:00"
MAX_STOPS_PER_DAY = 4
DAY_RADIUS_KM = 60             # all stops of a day stay within this distance of the day's first stop
MAX_REPLAN_LOOPS = 2

# --- Modelling assumptions (NOT data: no open source gives these, so they are rules by place kind) ---
# Used only for visit_duration_h and indoor; every catalog record names the rule in sources[field].
ASSUMED_VISIT_HOURS = {"museum": 1.5, "archaeological_site": 2.5, "place_of_worship": 0.75, "monument": 0.75,
                       "palace": 1.5, "district": 2.5, "garden": 1.5, "restaurant": 1.25, "beach": 3.0,
                       "waterfall": 2.0, "lake": 2.0, "forest": 2.5, "mountain": 3.0, "desert": 5.0, "river": 2.0,
                       "thermal_bath": 2.5, "site": 2.0}
INDOOR_KINDS = {"museum", "place_of_worship", "palace", "restaurant", "thermal_bath"}
