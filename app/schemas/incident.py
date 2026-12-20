"""Pydantic schemas for the Incident Similarity Engine API."""

from pydantic import BaseModel, Field
from typing import Optional


class MatchRequest(BaseModel):
    """Request body for the /match endpoint."""
    # Primary input: free-text incident description
    incident_text: Optional[str] = Field(None, description="Free-text incident description")

    # Optional structured fields (from dropdowns)
    triggering_mechanism: Optional[str] = None
    detonator_type: Optional[str] = None
    explosive_type: Optional[str] = None
    explosive_device_type: Optional[str] = None
    ied_container: Optional[str] = None
    shrapnel_type: Optional[str] = None
    ied_circuit: Optional[str] = None
    technical_expertise: Optional[str] = None
    modus_operandi: Optional[str] = None
    motivation: Optional[str] = None
    target: Optional[str] = None
    intent: Optional[str] = None
    state: Optional[str] = None
    district: Optional[str] = None
    region: Optional[str] = None
    sf_killed_no: Optional[int] = None
    sf_injured_no: Optional[int] = None
    civilian_killed_no: Optional[int] = None
    civilian_injured_no: Optional[int] = None

    # Query config
    # Optional hard filters. These restrict the search space before ranking.
    filter_state: Optional[str] = None
    filter_district: Optional[str] = None
    filter_region: Optional[str] = None
    filter_incident_type: Optional[str] = None
    filter_explosive_device_type: Optional[str] = None
    filter_target: Optional[str] = None
    filter_date_from: Optional[str] = None
    filter_date_to: Optional[str] = None

    top_k: int = Field(5, ge=1, le=100)
    alpha: float = Field(
        0.2,
        ge=0.0,
        le=1.0,
        description=(
            "Retained for compatibility. Alpha is selected by the pipeline: "
            "0.2 for text-only, 0.5 for text plus manual structured input, "
            "and 1.0 for structured-only input."
        ),
    )

    def get_structured_fields(self) -> dict:
        """Extract non-null structured fields as a dict."""
        fields = {}
        for name in [
            "triggering_mechanism", "detonator_type", "explosive_type",
            "explosive_device_type", "ied_container", "shrapnel_type",
            "ied_circuit", "technical_expertise", "modus_operandi",
            "motivation", "target", "intent", "state", "district", "region",
            "sf_killed_no", "sf_injured_no", "civilian_killed_no", "civilian_injured_no",
        ]:
            val = getattr(self, name, None)
            if val is not None and val != "" and val != "Unknown":
                fields[name] = val
        return fields

    def get_filters(self) -> dict:
        """Extract non-empty hard filters using backend field names."""
        mapping = {
            "filter_state": "state",
            "filter_district": "district",
            "filter_region": "region",
            "filter_incident_type": "incident_type",
            "filter_explosive_device_type": "explosive_device_type",
            "filter_target": "target",
            "filter_date_from": "date_from",
            "filter_date_to": "date_to",
        }
        filters = {}
        for source, target in mapping.items():
            value = getattr(self, source, None)
            if value is not None and value != "" and value != "Unknown":
                filters[target] = value
        return filters


class ExtractRequest(BaseModel):
    """Request body for the /extract endpoint."""
    incident_text: str = Field(..., description="Text to extract fields from")
