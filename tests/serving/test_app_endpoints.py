from unittest.mock import patch

from fastapi.testclient import TestClient

from src.serving.app import app


client = TestClient(app)


def test_ping_endpoint_returns_pong():
    response = client.get("/ping")

    assert response.status_code == 200
    assert response.json() == {"message": "Pong!"}


@patch("src.serving.app.get_metrics_text", return_value="my_metric 1\n")
def test_metrics_endpoint_returns_prometheus_payload(_mock_metrics):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "my_metric 1" in response.text
