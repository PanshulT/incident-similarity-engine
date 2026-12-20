"""
NLP Field Extractor — extracts structured fields from incident text.
Strategies: regex_fuzzy (default), ollama (local LLM), api (remote LLM).
"""

import re
import json
import logging
from typing import Optional

from app.config import (
    VALID_VALUES, ALIASES, CAT_FEATURES, NUM_FEATURES,
    FUZZY_MATCH_THRESHOLD, EXTRACTION_CONFIDENCE_MIN,
)
from app.engine.canonicalizer import canonicalize_value

logger = logging.getLogger(__name__)


class FieldExtractor:
    """Multi-strategy field extractor from incident description text."""

    # --- State → Region mapping ---
    STATE_REGION_MAP = {
        "Jammu and Kashmir": "Jammu and Kashmir",
        "Chhattisgarh": "Left Wing Extremism", "Jharkhand": "Left Wing Extremism",
        "Odisha": "Left Wing Extremism", "Bihar": "Left Wing Extremism",
        "Andhra Pradesh": "Left Wing Extremism", "Telangana": "Left Wing Extremism",
        "Maharashtra": "Left Wing Extremism", "West Bengal": "Left Wing Extremism",
        "Madhya Pradesh": "Left Wing Extremism", "Karnataka": "Left Wing Extremism",
        "Kerala": "Left Wing Extremism",
        "Manipur": "North East", "Nagaland": "North East", "Assam": "North East",
        "Meghalaya": "North East", "Tripura": "North East",
        "Mizoram": "North East", "Arunachal Pradesh": "North East",
    }

    # --- State name aliases ---
    STATE_ALIASES = {
        "j&k": "Jammu and Kashmir", "jk": "Jammu and Kashmir",
        "kashmir": "Jammu and Kashmir", "srinagar": "Jammu and Kashmir",
        "pulwama": "Jammu and Kashmir", "anantnag": "Jammu and Kashmir",
        "baramulla": "Jammu and Kashmir", "shopian": "Jammu and Kashmir",
        "kupwara": "Jammu and Kashmir", "rajouri": "Jammu and Kashmir",
        "poonch": "Jammu and Kashmir", "doda": "Jammu and Kashmir",
        "kishtwar": "Jammu and Kashmir", "ramban": "Jammu and Kashmir",
        "budgam": "Jammu and Kashmir", "ganderbal": "Jammu and Kashmir",
        "kulgam": "Jammu and Kashmir", "bandipora": "Jammu and Kashmir",
        "chhattisgarh": "Chhattisgarh", "sukma": "Chhattisgarh",
        "dantewada": "Chhattisgarh", "bijapur": "Chhattisgarh",
        "narayanpur": "Chhattisgarh", "kanker": "Chhattisgarh",
        "bastar": "Chhattisgarh", "rajnandgaon": "Chhattisgarh",
        "jharkhand": "Jharkhand", "west singhbhum": "Jharkhand",
        "latehar": "Jharkhand", "palamu": "Jharkhand", "garhwa": "Jharkhand",
        "odisha": "Odisha", "malkangiri": "Odisha",
        "maharashtra": "Maharashtra", "gadchiroli": "Maharashtra",
        "bihar": "Bihar", "aurangabad": "Bihar", "gaya": "Bihar",
        "manipur": "Manipur", "imphal": "Manipur",
        "nagaland": "Nagaland", "assam": "Assam",
        "meghalaya": "Meghalaya", "tripura": "Tripura",
        "uttar pradesh": "Uttar Pradesh", "rajasthan": "Rajasthan",
        "madhya pradesh": "Madhya Pradesh", "punjab": "Punjab",
        "haryana": "Haryana", "delhi": "Delhi", "kerala": "Kerala",
        "tamil nadu": "Tamil Nadu", "goa": "Goa",
        "छत्तीसगढ़": "Chhattisgarh", "झारखंड": "Jharkhand",
        "बिहार": "Bihar", "उत्तर प्रदेश": "Uttar Pradesh",
        "राजस्थान": "Rajasthan", "मध्य प्रदेश": "Madhya Pradesh",
        "जम्मू": "Jammu and Kashmir", "कश्मीर": "Jammu and Kashmir",
    }

    # --- District aliases ---
    KNOWN_DISTRICTS = [
        "Pulwama", "Anantnag", "Baramulla", "Shopian", "Kupwara", "Srinagar",
        "Rajouri", "Poonch", "Doda", "Kishtwar", "Ramban", "Budgam",
        "Ganderbal", "Kulgam", "Bandipora",
        "Sukma", "Dantewada", "Bijapur", "Narayanpur", "Kanker", "Bastar",
        "Rajnandgaon", "Kondagaon",
        "West Singhbhum", "Latehar", "Palamu", "Garhwa", "Chatra", "Giridih",
        "Malkangiri", "Koraput", "Rayagada",
        "Gadchiroli",
        "Imphal East", "Imphal West", "Churachandpur", "Chandel", "Thoubal",
    ]

    def __init__(self, strategy: str = "regex_fuzzy"):
        self.strategy = strategy
        logger.info(f"FieldExtractor initialized with strategy='{strategy}'")

    def extract(self, text: str) -> dict:
        """Extract structured fields from text. Returns {field: {value, confidence, source}}."""
        if not text or not text.strip():
            return {}
        return self._extract_regex_fuzzy(text)

    def extract_and_fill(self, text: str, existing: dict) -> dict:
        """Extract fields and fill missing ones in existing dict."""
        extracted = self.extract(text)
        result = dict(existing)
        for field, info in extracted.items():
            current = result.get(field)
            if self._is_missing(current) and info["confidence"] >= EXTRACTION_CONFIDENCE_MIN:
                result[field] = info["value"]
        return result

    @staticmethod
    def _is_missing(value) -> bool:
        if value is None:
            return True
        s = str(value).strip().lower()
        return s in ("", "unknown", "none", "null", "nan", "-", "na", "n/a", "0")

    # ─── Regex + Fuzzy Strategy ────────────────────────────────────

    def _extract_regex_fuzzy(self, text: str) -> dict:
        from rapidfuzz import fuzz
        results = {}
        text_lower = text.lower()

        # 1. Alias-based exact matching
        for field, alias_map in ALIASES.items():
            if field in results:
                continue
            for alias, canonical in sorted(alias_map.items(), key=lambda x: len(x[0]), reverse=True):
                if alias in text_lower:
                    results[field] = {"value": canonical, "confidence": 0.95, "source": "alias"}
                    break

        # 2. Fuzzy matching against valid values
        for field, valid_vals in VALID_VALUES.items():
            if field not in CAT_FEATURES or field in results:
                continue
            best_score, best_val = 0, None
            for val in valid_vals:
                if len(val) <= 4 and not re.search(rf'\b{re.escape(val.lower())}\b', text_lower):
                    continue
                score = fuzz.partial_ratio(val.lower(), text_lower)
                if score > best_score:
                    best_score, best_val = score, val
            if best_score >= FUZZY_MATCH_THRESHOLD and best_val:
                results[field] = {
                    "value": best_val,
                    "confidence": round(best_score / 100, 2),
                    "source": "fuzzy",
                }

        # 3. State extraction
        if "state" not in results:
            for alias, state in self.STATE_ALIASES.items():
                if alias in text_lower:
                    results["state"] = {"value": state, "confidence": 0.95, "source": "state_alias"}
                    break

        # 4. District extraction
        if "district" not in results:
            for district in self.KNOWN_DISTRICTS:
                if district.lower() in text_lower:
                    results["district"] = {"value": district, "confidence": 0.85, "source": "district_match"}
                    break

        # 5. Region inference from state
        if "region" not in results and "state" in results:
            state_val = results["state"]["value"]
            region = self.STATE_REGION_MAP.get(state_val)
            if region:
                results["region"] = {"value": region, "confidence": 0.90, "source": "inferred_from_state"}

        # 6. Casualty extraction
        casualty_patterns = [
            (r'(\d+)\s*(?:security force|sf|jawan|soldier|troop|crpf|bsf|army)\w*\s*(?:were?\s*)?killed', "sf_killed_no"),
            (r'(\d+)\s*(?:security force|sf|jawan|soldier|troop|crpf|bsf|army)\w*\s*(?:were?\s*)?injured', "sf_injured_no"),
            (r'(\d+)\s*(?:civilian|people|person|villager)\w*\s*(?:were?\s*)?killed', "civilian_killed_no"),
            (r'(\d+)\s*(?:civilian|people|person|villager)\w*\s*(?:were?\s*)?injured', "civilian_injured_no"),
        ]
        for pattern, field in casualty_patterns:
            if field not in results:
                match = re.search(pattern, text_lower)
                if match:
                    results[field] = {"value": int(match.group(1)), "confidence": 0.90, "source": "regex"}

        # 7. Zero casualty detection
        no_casualty = re.search(r'no\s+casualt|zero\s+casualt|no\s+(?:one|person|people)\s+(?:was\s+)?(?:killed|injured|hurt)', text_lower)
        no_casualty = no_casualty or re.search(
            r'कोई\s+(?:हताहत|घायल|नुकसान)\s+नहीं|हताहत\s+नहीं|कोई\s+जनहानि\s+नहीं|नुकसान\s+की\s+सूचना\s+नहीं',
            text_lower,
        )
        if no_casualty:
            for f in ["sf_killed_no", "sf_injured_no", "civilian_killed_no", "civilian_injured_no"]:
                if f not in results:
                    results[f] = {"value": 0, "confidence": 0.95, "source": "regex"}

        # 8. Target inference
        if "target" not in results:
            if any(k in text_lower for k in ["security force", "sf ", "jawan", "crpf", "bsf", "army", "soldier", "troop", "police", "सुरक्षाबल", "सुरक्षा बल", "जवान", "पुलिस", "सीआरपीएफ", "बीएसएफ"]):
                results["target"] = {"value": "Security Forces", "confidence": 0.90, "source": "keyword"}
            elif any(k in text_lower for k in ["civilian", "villager", "people", "market", "नागरिक", "ग्रामीण", "लोग", "बाजार"]):
                results["target"] = {"value": "Civilians", "confidence": 0.90, "source": "keyword"}
            elif "convoy" in text_lower:
                results["target"] = {"value": "Convoy", "confidence": 0.95, "source": "keyword"}
            elif any(k in text_lower for k in ["bridge", "road", "railway", "infrastructure", "रेल", "सड़क", "पुल"]):
                results["target"] = {"value": "Infrastructure", "confidence": 0.95, "source": "keyword"}

        # 9. Intent inference from casualties
        if "intent" not in results:
            has_killed = any(f in results and results[f]["value"] > 0 for f in ["sf_killed_no", "civilian_killed_no"])
            if has_killed:
                results["intent"] = {"value": "Kill", "confidence": 0.90, "source": "inferred"}

        # 10. Technical expertise inference
        if "technical_expertise" not in results:
            high_indicators = ["suicide vest", "car bomb", "vbied", "c4", "rdx", "remote control", "electronic", "रिमोट", "आरडीएक्स"]
            if any(i in text_lower for i in high_indicators):
                results["technical_expertise"] = {"value": "High", "confidence": 0.90, "source": "inferred"}

        for field, info in results.items():
            if field not in NUM_FEATURES:
                info["value"] = canonicalize_value(field, info["value"])

        return results
