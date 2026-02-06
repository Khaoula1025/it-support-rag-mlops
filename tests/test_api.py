import pytest
from fastapi.testclient import TestClient
from app.api import app  # Votre application FastAPI

client = TestClient(app)

def test_health_check():
    """Test simple de l'état de santé du service."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_query_without_auth():
    """Test que l'endpoint query renvoie 401 sans token."""
    response = client.post("/query", json={"question": "Comment reset un mot de passe ?"})
    assert response.status_code == 401  # Unauthorized