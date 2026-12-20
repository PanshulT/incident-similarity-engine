def test_pipeline_loads_synthetic_corpus(pipeline):
    assert pipeline.total_records == 60
    assert len(pipeline.search_texts) == 60
    assert pipeline.corpus_embeddings.shape == (60, 64)


def test_text_query_returns_ranked_explained_matches(pipeline):
    result = pipeline.match(
        incident_text="Pressure-activated IED exploded near a road-opening patrol in Sukma district",
        top_k=5,
    )
    matches = result["matches"]
    assert len(matches) == 5
    scores = [m["combined_score"] for m in matches]
    assert scores == sorted(scores, reverse=True)
    assert result["post_processing"]["alpha_mode"] == "text_only"
    top = matches[0]
    assert top["incident"]["inc_id"].startswith("SYN-")
    assert {"matched_fields", "keyword_overlap", "score_breakdown"} <= set(top["explanation"])
    # The top hit should share the district extracted from the query.
    assert any(m["incident"]["district"] == "Sukma" for m in matches[:3])


def test_structured_only_query_uses_structured_alpha(pipeline):
    result = pipeline.match(structured_fields={"explosive_device_type": "Landmine"}, top_k=3)
    assert result["post_processing"]["alpha_mode"] == "structured_only"
    assert result["post_processing"]["alpha_used"] == 1.0
    assert all(m["incident"]["explosive_device_type"] == "Landmine" for m in result["matches"])


def test_hard_filters_restrict_results(pipeline):
    result = pipeline.match(
        incident_text="IED blast near security forces",
        filters={"state": "Assam", "date_from": "2019-01-01"},
        top_k=10,
    )
    assert result["matches"], "expected at least one Assam incident"
    assert all(m["incident"]["state"] == "Assam" for m in result["matches"])


def test_filter_with_no_hits_returns_empty_result(pipeline):
    result = pipeline.match(incident_text="IED blast", filters={"state": "Goa"}, top_k=5)
    assert result["matches"] == []
    assert result["metadata"]["filtered_records"] == 0
