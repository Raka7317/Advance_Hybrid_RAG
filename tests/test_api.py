
from fastapi.testclient import TestClient

from src.api.main import app


def test_root_endpoint():

    with TestClient(app) as client:

        response = client.get("/")

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "running"


def test_health_endpoint():

    with TestClient(app) as client:

        response = client.get("/health")

        assert response.status_code == 200

        assert response.json()["status"] == "healthy"


def test_chat_empty_question():

    with TestClient(app) as client:

        response = client.post(
            "/chat/",
            json={
                "user_id": "user_001",
                "thread_id": "test_thread",
                "question": "   "
            }
        )

        assert response.status_code == 400


def test_chat_missing_user_id():

    with TestClient(app) as client:

        response = client.post(
            "/chat/",
            json={
                "thread_id": "test_thread",
                "question": "What is RAG?"
            }
        )

        assert response.status_code == 422


def test_history_endpoint():

    with TestClient(app) as client:

        response = client.get(
            "/history/non_existing_thread"
        )

        assert response.status_code == 200

        assert response.json()["messages"] == []


def test_memory_endpoint():

    with TestClient(app) as client:

        response = client.get(
            "/memories/test_user"
        )

        assert response.status_code == 200

        assert response.json()["user_id"] == "test_user"
