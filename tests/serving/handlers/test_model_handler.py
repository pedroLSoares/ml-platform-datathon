from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from src.serving.dto.train_request import TrainRequest
from src.serving.handlers import model_handler


@patch("src.serving.handlers.model_handler.train_and_log", return_value="run_123")
def test_run_training_task_calls_train_and_log(mock_train_and_log):
    req = TrainRequest(
        model_type="lightgbm",
        params={"n_estimators": 10, "learning_rate": 0.1},
        test_size=0.25,
    )

    model_handler.run_training_task(req)

    mock_train_and_log.assert_called_once()
    kwargs = mock_train_and_log.call_args.kwargs
    assert kwargs["target_col"] == "isFraud"
    assert kwargs["test_size"] == 0.25


@patch("src.serving.handlers.model_handler.mlflow.sklearn.load_model")
@patch("src.serving.handlers.model_handler.MlflowClient")
def test_get_production_model_latest(mock_client_cls, mock_load_model):
    mock_client = MagicMock()
    version_obj = MagicMock()
    version_obj.version = "7"
    mock_client.get_latest_versions.return_value = [version_obj]
    mock_client_cls.return_value = mock_client
    mock_load_model.return_value = MagicMock()

    result = model_handler.get_production_model("latest")

    assert result["version"] == "7"
    mock_load_model.assert_called_once_with("models:/Fraud-Detection-Pipeline-Production/7")


@patch("src.serving.handlers.model_handler.MlflowClient")
def test_get_production_model_latest_raises_when_registry_empty(mock_client_cls):
    mock_client = MagicMock()
    mock_client.get_latest_versions.return_value = []
    mock_client_cls.return_value = mock_client

    with pytest.raises(HTTPException) as exc:
        model_handler.get_production_model("latest")

    assert exc.value.status_code == 404
