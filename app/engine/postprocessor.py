"""Post-processor: confidence scoring, anomaly detection, network consensus."""

import logging
from collections import Counter

logger = logging.getLogger(__name__)


def post_process(matches: list[dict], gower_distances: list[float]) -> dict:
    """
    Run post-processing on match results.
    Returns confidence, anomaly flag, and network analysis.
    """
    # --- Confidence ---
    if gower_distances:
        top_score = 1 - gower_distances[0]
        gap = (gower_distances[1] - gower_distances[0]) if len(gower_distances) >= 2 else 0.0
        if top_score > 0.85 and gap > 0.08:
            confidence = "high"
        elif top_score > 0.75 and gap > 0.05:
            confidence = "high"
        elif top_score > 0.65:
            confidence = "medium"
        elif top_score > 0.50:
            confidence = "low"
        else:
            confidence = "very_low"
    else:
        confidence = "low"

    # --- Anomaly detection ---
    is_anomaly = gower_distances[0] > 0.55 if gower_distances else True

    # --- Network consensus ---
    networks = [
        m.get("incident", {}).get("terror_network", "Unknown")
        for m in matches
    ]
    counts = Counter(networks)
    if counts:
        dominant, count = counts.most_common(1)[0]
        ratio = count / len(networks)
        if ratio >= 0.8:
            strength = "strong"
        elif ratio >= 0.6:
            strength = "moderate"
        elif ratio >= 0.4:
            strength = "weak"
        else:
            strength = "inconclusive"
    else:
        dominant, ratio, strength = "Unknown", 0.0, "none"

    return {
        "confidence": confidence,
        "is_anomaly": is_anomaly,
        "network_analysis": {
            "dominant_network": dominant,
            "consensus_ratio": round(ratio, 2),
            "network_distribution": dict(counts),
            "attribution_strength": strength,
        },
    }
