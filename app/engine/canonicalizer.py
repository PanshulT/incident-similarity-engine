"""Canonical value mapping for incident fields.

The production dataset contains many field labels that mean the same thing but do
not match exactly. These helpers normalize values before extraction/scoring.
"""

from __future__ import annotations


def _norm(value) -> str:
    return "" if value is None else " ".join(str(value).strip().lower().split())


FIELD_VALUE_MAPS = {
    "triggering_mechanism": {
        "command mechanism": "Remote Control",
        "command detonated (remote controlled)": "Remote Control",
        "remote command": "Remote Control",
        "mobile phone command": "Remote Control",
        "length of wire/target marker available": "Command Wire",
        "victim operated": "Victim Operated",
        "delay mechanism": "Time Delay",
        "mechanical timer": "Time Delay",
        "pressure mechanism": "Pressure Plate",
        "pressure release": "Pressure Plate",
        "ambient mechanism": "Victim Operated",
        "chemical": "Victim Operated",
    },
    "detonator_type": {
        "not known": "Unknown",
        "not available": "Unknown",
        "non electric": "Non-Electric",
        "non-electric": "Non-Electric",
    },
    "explosive_type": {
        "he": "High Explosive",
        "le": "Low Explosive",
        "gelatin sticks": "Gelatin",
        "commercial explosive": "High Explosive",
        "c-4": "C4",
        "tnt-trinitrotoluene": "TNT",
        "petn-pentaerythritol tetranitrate": "PETN",
        "bomb": "High Explosive",
        "pyrotechnics": "Low Explosive",
    },
    "explosive_device_type": {
        "improvised explosive device": "IED",
        "radio controlled improvised explosive device": "IED",
        "pressure improvised explosive device": "IED",
        "tiffin improvised explosive device": "IED",
        "crude bomb": "Bomb",
        "cane bomb": "Bomb",
        "claymore mine": "Claymore",
        "mortar shell": "Mortar",
        "detonator": "Explosive Materials",
        "explosive materials": "Explosive Materials",
        "unexploded ordnance": "Explosive Ordnance",
        "timer device": "Bomb",
        "parcel bomb": "Bomb",
    },
    "ied_container": {
        "aluminum container": "Metal Canister",
        "steel container": "Metal Canister",
        "can": "Metal Canister",
        "plastic can": "Plastic Container",
        "plastic bucket": "Plastic Container",
        "blue drum": "Plastic Container",
        "metal pipe": "Steel Pipe",
        "steel tiffin": "Tiffin Box",
        "jute bag": "Bag/Backpack",
        "wrapped in polythene": "Plastic Container",
        "wrapped in sand bag": "Bag/Backpack",
        "wrapped in cloth": "Bag/Backpack",
    },
    "shrapnel_type": {
        "nuts": "Bolts/Nuts",
        "bolts": "Bolts/Nuts",
        "nuts & bolts": "Bolts/Nuts",
    },
    "technical_expertise": {
        "highly skilled": "High",
        "low skilled": "Low",
        "advanced surveillance / reconnaissance equipment": "High",
        "chemical equipment": "High",
    },
    "modus_operandi": {
        "car - hijack/kidnapping": "Vehicle Attack",
    },
    "motivation": {
        "anti government activities": "Anti-State",
        "anti-state insurgency": "Anti-State",
        "security force intimidation": "Anti-State",
        "fear generation": "Anti-State",
        "financial gain": "Extortion",
        "extortion enforcement": "Extortion",
        "insurgency": "Ideological",
        "area dominance": "Territorial",
        "public morale breakdown": "Political",
    },
    "target": {
        "public": "Civilians",
        "accidental": "Civilians",
        "public properties": "Infrastructure",
        "govt property": "Government Buildings",
        "very important person": "Political Leader",
        "vip": "Political Leader",
        "military bases and airfields": "Military Installation",
        "critical communication infrastructure": "Infrastructure",
        "area - 51": "Military Installation",
    },
    "intent": {
        "patrol ambush": "Kill",
        "crowd targeting": "Kill",
        "market blasts": "Intimidate",
        "personal grievance": "Intimidate",
        "terrorism": "Intimidate",
        "convoy attack": "Kill",
        "roads/bridges": "Destroy Infrastructure",
        "power supply": "Destroy Infrastructure",
        "public transport": "Disrupt",
        "new ied types": "Disrupt",
        "religious goal": "Symbolic",
    },
}


def canonicalize_value(field: str, value):
    """Canonicalize one field value while preserving unknown/missing values."""
    if value is None:
        return value

    text = str(value).strip()
    if text == "":
        return text

    normalized = _norm(text)
    if normalized in {"unknown", "not known", "not available"}:
        return "Unknown"

    return FIELD_VALUE_MAPS.get(field, {}).get(normalized, text)


def canonicalize_mapping(values: dict) -> dict:
    """Canonicalize a field dictionary."""
    return {field: canonicalize_value(field, value) for field, value in values.items()}
