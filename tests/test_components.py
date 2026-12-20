import numpy as np
import pandas as pd

from app.config import FEATURE_COLUMNS, DEFAULT_WEIGHTS
from app.engine.bm25 import BM25Index, tokenize
from app.engine.canonicalizer import canonicalize_value
from app.engine.extractor import FieldExtractor
from app.engine.gower import compute_sparse_gower_distances, is_missing_value


def test_tokenize_lowercases_and_splits():
    assert tokenize("IED blast, Sukma!") == ["ied", "blast", "sukma"]
    assert tokenize("") == []


def test_bm25_scores_are_normalised_and_rank_relevant_doc_first():
    index = BM25Index(["ied blast near patrol", "grenade attack in market", "landmine recovered"])
    scores = index.score("ied patrol")
    assert scores.max() == 1.0 and scores.min() >= 0.0
    assert int(np.argmax(scores)) == 0
    explain = index.explain("ied patrol", 0)
    assert explain["overlap_terms"] == ["ied", "patrol"]


def test_missing_values_are_detected():
    for value in [None, "", "Unknown", "n/a", " NaN ", pd.NA]:
        assert is_missing_value(value)
    assert not is_missing_value("IED")


def test_canonicaliser_maps_synonyms_and_keeps_unknown_values():
    assert canonicalize_value("explosive_device_type", "Crude Bomb") == "Bomb"
    assert canonicalize_value("triggering_mechanism", "mobile phone command") == "Remote Control"
    assert canonicalize_value("detonator_type", "not known") == "Unknown"
    assert canonicalize_value("target", "Something New") == "Something New"


def test_extractor_reads_fields_from_english_text():
    text = "A remote controlled IED exploded near a CRPF patrol in Sukma; 2 jawans were injured."
    fields = FieldExtractor().extract(text)
    assert fields["explosive_device_type"]["value"] == "IED"
    assert fields["triggering_mechanism"]["value"] == "Remote Control"
    assert fields["state"]["value"] == "Chhattisgarh"
    assert fields["district"]["value"] == "Sukma"
    assert fields["region"]["value"] == "Left Wing Extremism"
    assert fields["sf_injured_no"]["value"] == 2
    assert fields["target"]["value"] == "Security Forces"


def test_extractor_handles_hindi_and_zero_casualties():
    fields = FieldExtractor().extract("सुकमा में बारूदी सुरंग बरामद, जवान सुरक्षित। कोई हताहत नहीं।")
    assert fields["explosive_device_type"]["value"] == "Landmine"
    assert fields["target"]["value"] == "Security Forces"
    assert fields["civilian_killed_no"]["value"] == 0


def _row(**values):
    row = {col: "Unknown" for col in FEATURE_COLUMNS}
    for col in ["sf_killed_no", "sf_injured_no", "civilian_killed_no", "civilian_injured_no"]:
        row[col] = None
    row.update(values)
    return row


def test_sparse_gower_ignores_missing_fields_and_reports_coverage():
    weights = np.array([DEFAULT_WEIGHTS[c] for c in FEATURE_COLUMNS])
    query = pd.DataFrame([_row(explosive_device_type="IED", state="Chhattisgarh")])
    corpus = pd.DataFrame([
        _row(explosive_device_type="IED", state="Chhattisgarh"),   # full match
        _row(explosive_device_type="IED"),                         # state unknown
        _row(explosive_device_type="Grenade", state="Assam"),      # full mismatch
    ])
    distances, coverage = compute_sparse_gower_distances(query, corpus, weights)
    assert distances[0] == 0.0 and coverage[0] == 1.0
    # Missing state neither penalises nor rewards; only device type is compared.
    assert distances[1] == 0.0 and 0.0 < coverage[1] < 1.0
    assert distances[2] == 1.0 and coverage[2] == 1.0
