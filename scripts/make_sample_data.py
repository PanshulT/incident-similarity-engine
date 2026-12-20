"""Generate a small, fully synthetic incident dataset for demos and tests.

The real corpus used during development is private and is never committed.
This script produces `data/sample_incidents.csv`: fictional, news-style
summaries built from templates with a fixed random seed. They contain no real
incidents, people, units or contact details, and exist only so the engine can
be run and tested end to end.

Usage:
    python scripts/make_sample_data.py [--rows 60]
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = BASE_DIR / "data" / "sample_incidents.csv"

PLACES = [
    ("Chhattisgarh", "Sukma", "Left Wing Extremism"),
    ("Chhattisgarh", "Bijapur", "Left Wing Extremism"),
    ("Jharkhand", "Latehar", "Left Wing Extremism"),
    ("Odisha", "Malkangiri", "Left Wing Extremism"),
    ("Maharashtra", "Gadchiroli", "Left Wing Extremism"),
    ("Jammu and Kashmir", "Pulwama", "Jammu and Kashmir"),
    ("Jammu and Kashmir", "Anantnag", "Jammu and Kashmir"),
    ("Manipur", "Imphal East", "North East"),
    ("Assam", "Tinsukia", "North East"),
    ("Bihar", "Gaya", "Left Wing Extremism"),
]

DEVICES = [
    ("IED", "Pressure Plate", "pressure-activated IED"),
    ("IED", "Remote Control", "remote controlled IED"),
    ("IED", "Command Wire", "command wire IED"),
    ("Grenade", "Victim Operated", "hand grenade"),
    ("Landmine", "Pressure Plate", "landmine"),
    ("Bomb", "Time Delay", "crude bomb with a timer"),
]

TARGETS = [
    ("Security Forces", "a road-opening patrol of security forces"),
    ("Convoy", "a convoy moving along the highway"),
    ("Civilians", "villagers returning from a weekly market"),
    ("Infrastructure", "a culvert on a newly built road"),
    ("Police Station", "the perimeter of a police station"),
]

OUTCOMES = [
    ("blast", "Blast"),
    ("recovery", "Recovery"),
]

# Hindi summaries, each with the structured fields it implies so text and fields agree:
# (template, incident_type, device_type, trigger, target, is_blast)
HINDI_TEMPLATES = [
    ("{district} जिले में सड़क किनारे आईईडी विस्फोट, सुरक्षा बल के जवान निशाने पर। {inj} जवान घायल हुए।",
     "Blast", "IED", "Pressure Plate", "Security Forces", True),
    ("{district} में गश्त के दौरान बारूदी सुरंग बरामद, सुरक्षा बल ने निष्क्रिय की। कोई हताहत नहीं।",
     "Recovery", "Landmine", "Pressure Plate", "Security Forces", False),
]


def build_rows(n_rows: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    start = date(2019, 1, 1)
    rows = []
    for i in range(1, n_rows + 1):
        state, district, region = rng.choice(PLACES)
        device_type, trigger, device_phrase = rng.choice(DEVICES)
        target, target_phrase = rng.choice(TARGETS)
        outcome, incident_type = rng.choice(OUTCOMES)
        day = start + timedelta(days=rng.randint(0, 6 * 365))

        hindi = HINDI_TEMPLATES[(i // 9) % len(HINDI_TEMPLATES)] if i % 9 == 0 else None
        if hindi:
            _, incident_type, device_type, trigger, target, is_blast = hindi
            outcome = "blast" if is_blast else "recovery"

        sf_killed = sf_injured = civ_killed = civ_injured = 0
        if hindi:
            sf_injured = rng.choice([1, 2, 3]) if outcome == "blast" else 0
        elif outcome == "blast":
            if target in ("Security Forces", "Convoy", "Police Station"):
                sf_killed, sf_injured = rng.choice([(0, 1), (0, 2), (1, 2), (0, 3), (2, 4)])
            elif target == "Civilians":
                civ_killed, civ_injured = rng.choice([(0, 2), (1, 3), (0, 1)])

        if hindi:
            text = hindi[0].format(district=district, inj=sf_injured)
        elif outcome == "blast":
            casualties = []
            if sf_killed:
                casualties.append(f"{sf_killed} security force personnel were killed")
            if sf_injured:
                casualties.append(f"{sf_injured} jawans were injured")
            if civ_killed:
                casualties.append(f"{civ_killed} civilians were killed")
            if civ_injured:
                casualties.append(f"{civ_injured} civilians were injured")
            casualty_text = " and ".join(casualties) if casualties else "no casualties were reported"
            text = (
                f"A {device_phrase} exploded near {target_phrase} in {district} district, {state}. "
                f"According to initial reports, {casualty_text}. "
                f"The area was cordoned off and a search operation was launched."
            )
        else:
            text = (
                f"During an area domination exercise in {district} district, {state}, "
                f"security forces recovered a {device_phrase} planted near {target_phrase}. "
                f"The device was safely neutralised and no casualties were reported."
            )

        rows.append({
            "inc_id": f"SYN-{i:04d}",
            "uuid": f"00000000-0000-4000-8000-{i:012d}",
            "title": f"[SYNTHETIC] {incident_type} - {device_type} - {district}",
            "incident_type": incident_type,
            "date": day.isoformat(),
            "state": state,
            "district": district,
            "region": region,
            "explosive_device_type": device_type,
            "triggering_mechanism": trigger,
            "target": target,
            "terror_network": "Unknown",
            "place_of_incident": f"{district} (synthetic)",
            "sf_killed_no": sf_killed,
            "sf_injured_no": sf_injured,
            "civilian_killed_no": civ_killed,
            "civilian_injured_no": civ_injured,
            "incident_details": text,
            "ingestion_type": "synthetic",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = build_rows(args.rows, args.seed)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic incidents to {OUT_PATH}")


if __name__ == "__main__":
    main()
