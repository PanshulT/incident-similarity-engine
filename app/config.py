"""
Configuration for the Incident Similarity Engine.
Defines paths, features, weights, valid values, aliases, extraction settings,
and tunable retrieval/scoring parameters.
"""

import os
import json

# --- Paths ---
# Every path can be overridden with an environment variable so the engine can be
# pointed at a private dataset without code changes:
#   ISE_DATA_CSV   path to the historical incidents CSV
#   ISE_CACHE_DIR  directory for enriched-feature and embedding caches
#   ISE_LOG_DIR    directory for the query log
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_DIR = os.path.join(BASE_DIR, "config")
PRIVATE_CSV = os.path.join(DATA_DIR, "incidents_final.csv")
SAMPLE_CSV = os.path.join(DATA_DIR, "sample_incidents.csv")


def _default_dataset() -> str:
    """Use the private dataset when present, otherwise the bundled synthetic sample."""
    return PRIVATE_CSV if os.path.exists(PRIVATE_CSV) else SAMPLE_CSV


HISTORICAL_CSV = os.getenv("ISE_DATA_CSV", _default_dataset())
_DATASET_STEM = os.path.splitext(os.path.basename(HISTORICAL_CSV))[0]
MODELS_DIR = os.getenv("ISE_CACHE_DIR", os.path.join(BASE_DIR, "models"))
LOGS_DIR = os.getenv("ISE_LOG_DIR", os.path.join(BASE_DIR, "logs"))
# Cache files are named after the dataset so switching datasets never mixes caches.
ENRICHED_FEATURES_PATH = os.path.join(MODELS_DIR, f"{_DATASET_STEM}_enriched_features.csv")
ENRICHED_FEATURES_MANIFEST_PATH = os.path.join(MODELS_DIR, f"{_DATASET_STEM}_enriched_manifest.csv")
EMBEDDINGS_PATH = os.path.join(MODELS_DIR, f"embeddings_{_DATASET_STEM}.npy")
EMBEDDINGS_MANIFEST_PATH = os.path.join(MODELS_DIR, f"embeddings_{_DATASET_STEM}_manifest.csv")
CACHE_VERSION = "incidents-final-v1"
TUNING_CONFIG_PATH = os.path.join(CONFIG_DIR, "tuning.json")
QUERY_LOG_PATH = os.path.join(LOGS_DIR, "query_log.jsonl")
EVALUATION_SET_PATH = os.path.join(BASE_DIR, "evaluation", "labeled_queries.csv")
EVALUATION_RESULTS_PATH = os.path.join(BASE_DIR, "evaluation", "latest_results.json")

# --- Embedding Model ---
EMBEDDING_MODEL_NAME = os.getenv("ISE_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
EMBEDDING_DIM = 384

# --- Extraction Settings ---
FUZZY_MATCH_THRESHOLD = 75
EXTRACTION_CONFIDENCE_MIN = 0.6

# --- Default Retrieval and Scoring Settings ---
DEFAULT_TUNING = {
    "text_weights": {
        "embedding": 0.75,
        "bm25": 0.25,
        "bm25_for_devanagari_query": 0.10,
    },
    "alpha": {
        "text_only": 0.2,
        "manual_structured_plus_text": 0.5,
        "structured_only": 1.0,
    },
    "retrieval": {
        "candidate_multiplier": 40,
        "candidate_min": 200,
        "max_results": 100,
        "duplicate_similarity_decimals": 3,
    },
    "reranker": {
        "enabled": False,
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "top_n": 50,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge nested dictionaries without mutating the defaults."""
    merged = {}
    for key, value in base.items():
        if isinstance(value, dict):
            merged[key] = _deep_merge(value, override.get(key, {}))
        else:
            merged[key] = override.get(key, value)
    for key, value in override.items():
        if key not in merged:
            merged[key] = value
    return merged


def load_tuning_config() -> dict:
    """Load tunable retrieval settings from config/tuning.json."""
    if not os.path.exists(TUNING_CONFIG_PATH):
        return _deep_merge(DEFAULT_TUNING, {})
    try:
        with open(TUNING_CONFIG_PATH, "r", encoding="utf-8") as f:
            override = json.load(f)
        return _deep_merge(DEFAULT_TUNING, override)
    except (OSError, ValueError) as exc:
        import logging
        logging.getLogger(__name__).warning("Ignoring unreadable tuning config %s: %s", TUNING_CONFIG_PATH, exc)
        return _deep_merge(DEFAULT_TUNING, {})


TUNING_CONFIG = load_tuning_config()

# --- Retrieval Settings ---
TEXT_CANDIDATE_MULTIPLIER = int(TUNING_CONFIG["retrieval"]["candidate_multiplier"])
TEXT_CANDIDATE_MIN = int(TUNING_CONFIG["retrieval"]["candidate_min"])
MAX_RESULTS = int(TUNING_CONFIG["retrieval"]["max_results"])

# --- Structured Input Scoring Policy ---
TEXT_ONLY_ALPHA = float(TUNING_CONFIG["alpha"]["text_only"])
MANUAL_STRUCTURED_ALPHA = float(TUNING_CONFIG["alpha"]["manual_structured_plus_text"])
STRUCTURED_ONLY_ALPHA = float(TUNING_CONFIG["alpha"]["structured_only"])

# --- Cleaning Settings ---
MIN_INCIDENT_DETAIL_CHARS = 20
BAD_INCIDENT_DETAIL_VALUES = {"test", "for testing"}

# Simple cross-lingual query expansion used only for BM25 keyword search.
# Embeddings still receive the original query text.
HINDI_QUERY_EXPANSIONS = {
    "आईईडी": "IED",
    "बम": "bomb",
    "विस्फोट": "blast explosion",
    "विस्फोटक": "explosive",
    "बारूद": "explosive",
    "ग्रेनेड": "grenade",
    "हैंड ग्रेनेड": "hand grenade",
    "बारूदी सुरंग": "landmine",
    "लैंडमाइन": "landmine",
    "रिमोट": "remote control",
    "टिफिन": "tiffin box",
    "बैग": "bag backpack",
    "जवान": "security forces",
    "सुरक्षा बल": "security forces",
    "सुरक्षाबल": "security forces",
    "पुलिस": "police security forces",
    "नागरिक": "civilians",
    "लोग": "civilians",
    "ग्रामीण": "villagers civilians",
    "सड़क": "road roadside",
    "बाजार": "market public gathering",
}



# --- Feature Columns Used in Gower Computation ---
FEATURE_COLUMNS = [
    "triggering_mechanism", "detonator_type", "explosive_type",
    "explosive_device_type", "ied_container", "shrapnel_type",
    "ied_circuit", "technical_expertise",
    "modus_operandi", "motivation", "target", "intent",
    "state", "district", "region",
    "sf_killed_no", "sf_injured_no", "civilian_killed_no", "civilian_injured_no",
]

CAT_FEATURES = [
    "triggering_mechanism", "detonator_type", "explosive_type",
    "explosive_device_type", "ied_container", "shrapnel_type",
    "ied_circuit", "technical_expertise",
    "modus_operandi", "motivation", "target", "intent",
    "state", "district", "region",
]

NUM_FEATURES = [
    "sf_killed_no", "sf_injured_no", "civilian_killed_no", "civilian_injured_no",
]

CAT_MASK = [col in CAT_FEATURES for col in FEATURE_COLUMNS]

DISPLAY_COLUMNS = FEATURE_COLUMNS + [
    "incident_type", "date", "terror_network", "loc_explosive_device",
    "latitude", "longitude", "incident_details", "place_of_incident", "inc_id", "title",
    "ingestion_type",
]

# --- Default Feature Weights ---
DEFAULT_WEIGHTS = {
    "triggering_mechanism": 3.0, "detonator_type": 3.0, "explosive_type": 3.0,
    "ied_circuit": 3.0, "explosive_device_type": 2.5, "ied_container": 2.5,
    "shrapnel_type": 2.0, "technical_expertise": 2.0,
    "modus_operandi": 2.0, "motivation": 1.5, "target": 1.5, "intent": 1.5,
    "state": 1.5, "region": 1.0, "district": 1.0,
    "sf_killed_no": 0.5, "sf_injured_no": 0.5,
    "civilian_killed_no": 0.5, "civilian_injured_no": 0.5,
}

# --- Valid Values for Dropdowns and Extraction ---
VALID_VALUES = {
    "incident_type": ["Blast", "Recovery", "Seizure"],
    "triggering_mechanism": [
        "Pressure Plate", "Command Wire", "Remote Control", "Victim Operated",
        "Time Delay", "Explosive Ordnance", "Suicide", "Vehicle Borne",
    ],
    "detonator_type": [
        "Electric", "Non-Electric", "Electronic", "Improvised", "Commercial", "Military",
    ],
    "explosive_type": [
        "ANFO", "RDX", "TNT", "Gelatin", "Black Powder", "PETN",
        "C4", "Dynamite", "Ammonium Nitrate", "Potassium Chlorate",
        "High Explosive", "Low Explosive",
    ],
    "explosive_device_type": [
        "IED", "Bomb", "Grenade", "Landmine", "Claymore", "UBGL",
        "Rocket", "Mortar", "Pipe Bomb", "Car Bomb", "Sticky Bomb",
        "Pressure Cooker Bomb", "Suicide Vest", "Explosive Materials",
        "Explosive Ordnance",
    ],
    "ied_container": [
        "Pressure Cooker", "Steel Pipe", "PVC Pipe", "Tiffin Box",
        "Plastic Container", "Metal Canister", "Bag/Backpack",
        "Vehicle", "Bicycle", "None/Open", "Wooden Box", "Jerry Can",
    ],
    "shrapnel_type": [
        "Ball Bearings", "Nails", "Metal Fragments", "Bolts/Nuts",
        "Glass Pieces", "Iron Pieces", "None", "Mixed Metal",
    ],
    "ied_circuit": [
        "Series", "Parallel", "Series-Parallel", "Simple",
        "Complex", "Daisy Chain", "Unknown",
    ],
    "technical_expertise": ["Low", "Medium", "High"],
    "modus_operandi": [
        "Ambush", "Roadside IED", "Targeted Assassination", "Vehicle Attack",
        "Grenade Attack", "Landmine", "Suicide Attack", "Coordinated Attack",
        "Remote Detonation", "Booby Trap",
    ],
    "motivation": [
        "Separatist", "Ideological", "Revenge", "Territorial",
        "Political", "Religious", "Anti-State", "Extortion",
    ],
    "target": [
        "Security Forces", "Civilians", "Infrastructure", "Government Buildings",
        "Convoy", "Public Transport", "Political Leader", "Police Station",
        "Military Installation", "Public Gathering",
    ],
    "intent": [
        "Kill", "Intimidate", "Disrupt", "Destroy Infrastructure",
        "Provoke Response", "Symbolic",
    ],
    "region": [
        "Left Wing Extremism", "Jammu and Kashmir", "North East", "Rest of India",
    ],
    "loc_explosive_device": [
        "Roadside", "Public Area", "Forest Area",
        "SF Establishment", "Vehicle", "Building", "Market",
    ],
}

# --- Aliases for fuzzy extraction ---
ALIASES = {
    "triggering_mechanism": {
        "pressure plate": "Pressure Plate", "command wire": "Command Wire",
        "remote control": "Remote Control", "remote controlled": "Remote Control",
        "remote detonation": "Remote Control", "remotely detonated": "Remote Control",
        "remotely triggered": "Remote Control", "victim operated": "Victim Operated",
        "victim-operated": "Victim Operated", "victim activated": "Victim Operated",
        "time delay": "Time Delay", "timer": "Time Delay", "timed": "Time Delay",
        "suicide": "Suicide", "suicide bomber": "Suicide", "fidayeen": "Suicide",
        "vehicle borne": "Vehicle Borne", "vbied": "Vehicle Borne", "car bomb": "Vehicle Borne",
        "command mechanism": "Remote Control", "remote command": "Remote Control",
        "mobile phone command": "Remote Control", "delay mechanism": "Time Delay",
        "pressure mechanism": "Pressure Plate",
    },
    "explosive_type": {
        "anfo": "ANFO", "ammonium nitrate fuel oil": "ANFO", "rdx": "RDX",
        "tnt": "TNT", "trinitrotoluene": "TNT", "gelatin": "Gelatin",
        "gelignite": "Gelatin", "black powder": "Black Powder", "gunpowder": "Black Powder",
        "petn": "PETN", "pentaerythritol": "PETN", "c4": "C4", "c-4": "C4",
        "plastic explosive": "C4", "dynamite": "Dynamite",
        "ammonium nitrate": "Ammonium Nitrate", "potassium chlorate": "Potassium Chlorate",
        "high explosive": "High Explosive", "low explosive": "Low Explosive",
        "he": "High Explosive", "le": "Low Explosive",
        "बारूद": "High Explosive", "विस्फोटक": "High Explosive",
    },
    "explosive_device_type": {
        "ied": "IED", "improvised explosive device": "IED", "bomb": "Bomb",
        "grenade": "Grenade", "hand grenade": "Grenade", "landmine": "Landmine",
        "land mine": "Landmine", "claymore": "Claymore", "claymore mine": "Claymore",
        "pipe bomb": "Pipe Bomb", "car bomb": "Car Bomb", "vehicle bomb": "Car Bomb",
        "vbied": "Car Bomb", "sticky bomb": "Sticky Bomb",
        "pressure cooker bomb": "Pressure Cooker Bomb",
        "suicide vest": "Suicide Vest", "suicide belt": "Suicide Vest",
        "radio controlled improvised explosive device": "IED",
        "pressure improvised explosive device": "IED",
        "tiffin improvised explosive device": "IED",
        "explosive materials": "Explosive Materials",
        "unexploded ordnance": "Explosive Ordnance",
        "crude bomb": "Bomb", "cane bomb": "Bomb",
        "mortar shell": "Mortar", "आईईडी": "IED", "बम": "Bomb",
        "ग्रेनेड": "Grenade", "हैंड ग्रेनेड": "Grenade",
        "बारूदी सुरंग": "Landmine", "लैंडमाइन": "Landmine",
    },
    "ied_container": {
        "pressure cooker": "Pressure Cooker", "steel pipe": "Steel Pipe",
        "metal pipe": "Steel Pipe", "pvc pipe": "PVC Pipe", "plastic pipe": "PVC Pipe",
        "tiffin box": "Tiffin Box", "tiffin": "Tiffin Box", "lunch box": "Tiffin Box",
        "plastic container": "Plastic Container", "metal canister": "Metal Canister",
        "canister": "Metal Canister", "bag": "Bag/Backpack", "backpack": "Bag/Backpack",
        "rucksack": "Bag/Backpack", "vehicle": "Vehicle", "car": "Vehicle",
        "truck": "Vehicle", "bicycle": "Bicycle", "cycle": "Bicycle",
        "wooden box": "Wooden Box", "jerry can": "Jerry Can", "jerrycan": "Jerry Can",
        "झोला": "Bag/Backpack", "बैग": "Bag/Backpack",
        "टिफिन": "Tiffin Box", "डिब्बा": "Metal Canister",
    },
    "shrapnel_type": {
        "ball bearings": "Ball Bearings", "steel balls": "Ball Bearings",
        "nails": "Nails", "iron nails": "Nails", "metal fragments": "Metal Fragments",
        "metal pieces": "Metal Fragments", "shrapnel": "Metal Fragments",
        "bolts": "Bolts/Nuts", "nuts": "Bolts/Nuts", "bolts and nuts": "Bolts/Nuts",
        "glass": "Glass Pieces", "glass pieces": "Glass Pieces",
        "iron pieces": "Iron Pieces", "iron": "Iron Pieces", "mixed metal": "Mixed Metal",
        "nuts & bolts": "Bolts/Nuts",
    },
    "modus_operandi": {
        "ambush": "Ambush", "ambushed": "Ambush", "roadside ied": "Roadside IED",
        "roadside bomb": "Roadside IED", "roadside": "Roadside IED",
        "targeted assassination": "Targeted Assassination", "assassination": "Targeted Assassination",
        "targeted killing": "Targeted Assassination", "vehicle attack": "Vehicle Attack",
        "grenade attack": "Grenade Attack", "grenade lobbed": "Grenade Attack",
        "landmine": "Landmine", "land mine": "Landmine",
        "suicide attack": "Suicide Attack", "suicide bombing": "Suicide Attack",
        "fidayeen attack": "Suicide Attack", "coordinated attack": "Coordinated Attack",
        "coordinated": "Coordinated Attack", "remote detonation": "Remote Detonation",
        "booby trap": "Booby Trap", "booby-trap": "Booby Trap", "booby trapped": "Booby Trap",
    },
    "target": {
        "security forces": "Security Forces", "sf": "Security Forces",
        "army": "Security Forces", "crpf": "Security Forces", "bsf": "Security Forces",
        "paramilitary": "Security Forces", "police": "Security Forces",
        "jawan": "Security Forces", "jawans": "Security Forces",
        "troops": "Security Forces", "soldiers": "Security Forces",
        "civilians": "Civilians", "civilian": "Civilians", "people": "Civilians",
        "villagers": "Civilians", "infrastructure": "Infrastructure",
        "bridge": "Infrastructure", "road": "Infrastructure", "railway": "Infrastructure",
        "government buildings": "Government Buildings", "govt": "Government Buildings",
        "convoy": "Convoy", "military convoy": "Convoy",
        "public transport": "Public Transport", "bus": "Public Transport", "train": "Public Transport",
        "political leader": "Political Leader", "politician": "Political Leader",
        "police station": "Police Station", "thana": "Police Station",
        "military installation": "Military Installation", "army camp": "Military Installation",
        "military camp": "Military Installation", "base": "Military Installation",
        "public gathering": "Public Gathering", "market": "Public Gathering", "rally": "Public Gathering",
        "public": "Civilians",
        "जवान": "Security Forces", "सुरक्षाबल": "Security Forces",
        "सुरक्षा बल": "Security Forces", "पुलिस": "Security Forces",
        "नागरिक": "Civilians", "लोग": "Civilians", "ग्रामीण": "Civilians",
        "बाजार": "Public Gathering", "रेल": "Infrastructure", "सड़क": "Infrastructure",
    },
}



def load_weights() -> dict:
    """Return default manual weights."""
    return DEFAULT_WEIGHTS.copy()
