"""Evaluate retrieval quality against a small labeled query set."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from app.config import EVALUATION_RESULTS_PATH, EVALUATION_SET_PATH, FEATURE_COLUMNS
from app.engine.gower import is_missing_value
from app.engine.pipeline import EnhancedPipeline

FILTER_COLUMNS = {
    "filter_state": "state",
    "filter_district": "district",
    "filter_region": "region",
    "filter_incident_type": "incident_type",
    "filter_explosive_device_type": "explosive_device_type",
    "filter_target": "target",
    "filter_date_from": "date_from",
    "filter_date_to": "date_to",
}


def clean_value(value):
    if is_missing_value(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def row_structured_fields(row: pd.Series) -> dict:
    fields = {}
    for field in FEATURE_COLUMNS:
        if field in row.index:
            value = clean_value(row[field])
            if value is not None:
                fields[field] = value
    return fields


def row_filters(row: pd.Series) -> dict:
    filters = {}
    for source, target in FILTER_COLUMNS.items():
        if source in row.index:
            value = clean_value(row[source])
            if value is not None:
                filters[target] = value
    return filters


def evaluate() -> dict:
    if not os.path.exists(EVALUATION_SET_PATH):
        raise FileNotFoundError(
            f"Evaluation file not found: {EVALUATION_SET_PATH}. "
            "Copy evaluation/labeled_queries_template.csv to evaluation/labeled_queries.csv first."
        )

    cases = pd.read_csv(EVALUATION_SET_PATH, keep_default_na=False)
    pipeline = EnhancedPipeline()
    rows = []

    for _, row in cases.iterrows():
        query_id = str(row.get("query_id", "")).strip()
        relevant = {
            item.strip()
            for item in str(row.get("relevant_inc_ids", "")).split("|")
            if item.strip()
        }
        top_k = int(row.get("top_k") or 10)

        result = pipeline.match(
            incident_text=str(row.get("incident_text", "")).strip() or None,
            structured_fields=row_structured_fields(row),
            filters=row_filters(row),
            top_k=top_k,
        )
        returned = [
            str(match.get("incident", {}).get("inc_id", "")).strip()
            for match in result["matches"]
        ]
        returned = [item for item in returned if item]
        hits = [item for item in returned if item in relevant]

        rows.append({
            "query_id": query_id,
            "relevant_count": len(relevant),
            "returned_count": len(returned),
            "hits": len(hits),
            "top1_hit": bool(returned and returned[0] in relevant),
            "precision_at_k": len(hits) / len(returned) if returned else 0.0,
            "recall_at_k": len(hits) / len(relevant) if relevant else 0.0,
            "returned_inc_ids": returned,
            "hit_inc_ids": hits,
        })

    summary = {
        "case_count": len(rows),
        "top1_accuracy": sum(row["top1_hit"] for row in rows) / len(rows) if rows else 0.0,
        "mean_precision_at_k": sum(row["precision_at_k"] for row in rows) / len(rows) if rows else 0.0,
        "mean_recall_at_k": sum(row["recall_at_k"] for row in rows) / len(rows) if rows else 0.0,
        "cases": rows,
    }

    os.makedirs(os.path.dirname(EVALUATION_RESULTS_PATH), exist_ok=True)
    with open(EVALUATION_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    try:
        metrics = evaluate()
    except FileNotFoundError as exc:
        print(exc)
        raise SystemExit(2)
    print(json.dumps({
        "case_count": metrics["case_count"],
        "top1_accuracy": round(metrics["top1_accuracy"], 4),
        "mean_precision_at_k": round(metrics["mean_precision_at_k"], 4),
        "mean_recall_at_k": round(metrics["mean_recall_at_k"], 4),
        "results_path": EVALUATION_RESULTS_PATH,
    }, indent=2))
