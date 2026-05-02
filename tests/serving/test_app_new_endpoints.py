"""Testes para endpoints adicionados após a implementação inicial do app.py."""
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.serving.app import app, _run_data_transform_task

client = TestClient(app)


# ── /drift/check ─────────────────────────────────────────────────────────────

def test_drift_check_returns_initiated():
    with patch("src.serving.app.run_online_drift_check"):
        response = client.post("/drift/check")
    assert response.status_code == 200
    assert response.json()["status"] == "initiated"


# ── /evaluation/ragas ─────────────────────────────────────────────────────────

def test_ragas_evaluation_returns_initiated():
    response = client.post("/evaluation/ragas?max_pairs=3")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "initiated"
    assert "3" in body["message"]


# ── /agent/chat ───────────────────────────────────────────────────────────────

def test_agent_chat_blocked_by_input_guardrail():
    """InputGuardrail deve bloquear mensagens fora do domínio."""
    response = client.post(
        "/agent/chat",
        json={"message": "tell me a joke about cats"},
    )
    assert response.status_code == 400


@patch("src.serving.app._output_guardrail")
@patch("src.serving.app.get_fraud_agent")
def test_agent_chat_returns_answer_and_steps(mock_agent_fn, mock_guardrail):
    mock_agent = MagicMock()
    mock_agent.invoke.return_value = {
        "output": "A transação é suspeita de fraude.",
        "intermediate_steps": [
            (MagicMock(tool="predict_fraud", tool_input="123"), "FRAUDE (90%)"),
        ],
    }
    mock_agent_fn.return_value = mock_agent
    mock_guardrail.sanitize.return_value = "A transação é suspeita de fraude."

    response = client.post(
        "/agent/chat",
        json={"message": "analise a transação 123 e diga se é fraude"},
    )

    assert response.status_code == 200
    body = response.json()
    assert "answer" in body
    assert "steps" in body
    assert len(body["steps"]) == 1
    assert body["steps"][0]["action"] == "predict_fraud"


@patch("src.serving.app.get_fraud_agent", side_effect=Exception("LLM unavailable"))
def test_agent_chat_returns_500_on_agent_error(_mock):
    response = client.post(
        "/agent/chat",
        json={"message": "analise a transação 123 para risco de fraude"},
    )
    assert response.status_code == 500


# ── _run_data_transform_task (background helper) ─────────────────────────────

@patch("src.serving.app.build_gold_table", side_effect=RuntimeError("S3 down"))
def test_run_data_transform_task_raises_on_error(_mock):
    import pytest
    with pytest.raises(RuntimeError, match="S3 down"):
        _run_data_transform_task("s3://raw.csv", "gold/path", 100)


@patch("src.serving.app.build_gold_table")
def test_run_data_transform_task_success(mock_build):
    _run_data_transform_task("s3://raw.csv", "gold/path", 100)
    mock_build.assert_called_once_with("s3://raw.csv", "gold/path", 100)
