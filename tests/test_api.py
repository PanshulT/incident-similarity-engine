import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(pipeline):
    from app.api.routes import set_pipeline
    from app.main import app
    set_pipeline(pipeline)
    # Do not enter the lifespan context: the pipeline fixture is already built.
    return TestClient(app)


def test_health(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "healthy" and body["records"] == 60


def test_match_endpoint(client):
    response = client.post("/api/v1/match", json={"incident_text": "landmine recovered in Gadchiroli", "top_k": 3})
    assert response.status_code == 200
    assert len(response.json()["matches"]) == 3


def test_match_requires_some_input(client):
    assert client.post("/api/v1/match", json={}).status_code == 400


def test_extract_endpoint(client):
    body = client.post("/api/v1/extract", json={"incident_text": "Grenade attack in Pulwama"}).json()
    assert body["extracted_fields"]["explosive_device_type"]["value"] == "Grenade"
    assert body["extracted_fields"]["state"]["value"] == "Jammu and Kashmir"


def test_dropdown_options(client):
    assert "explosive_device_type" in client.get("/api/v1/dropdown-options").json()
