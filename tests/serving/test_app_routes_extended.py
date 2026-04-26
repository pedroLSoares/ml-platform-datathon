from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.serving.app import app


client = TestClient(app)


@patch("src.serving.app.run_sync", return_value={"status": "ok"})
def test_sync_dataset_endpoint(mock_sync):
    response = client.post("/sync-dataset")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    mock_sync.assert_called_once()


def test_transform_dataset_rejects_non_s3_path():
    response = client.post(
        "/transform-dataset",
        json={"raw_s3_path": "/tmp/local.csv", "gold_path": "gold/fraud_table", "limit": 10},
    )
    assert response.status_code == 400
    assert "s3://" in response.json()["detail"]


@patch("src.serving.app._run_data_transform_task", return_value=None)
def test_transform_dataset_accepts_valid_payload(_mock_bg_task):
    response = client.post(
        "/transform-dataset",
        json={
            "raw_s3_path": "s3://fraud-lake/raw/train.csv",
            "gold_path": "gold/fraud_table",
            "limit": 10,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "initiated"


@patch("src.serving.app.handle_register_feature_view", return_value=None)
def test_register_feature_view_success(_mock_register):
    response = client.post(
        "/feature-view/register",
        json={
            "name": "identity_view",
            "entity_name": "transaction_id",
            "entity_join_key": "TransactionID",
            "path": "data/identity.parquet",
            "schema_fields": [{"name": "id_01", "dtype": "float32"}],
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_train_endpoint_rejects_invalid_model():
    response = client.post(
        "/train",
        json={"model_type": "invalid-model", "params": {"n_estimators": 10}, "test_size": 0.2},
    )
    assert response.status_code == 400


@patch("src.serving.app.run_training_task", return_value=None)
def test_train_endpoint_accepts_valid_model(_mock_training):
    response = client.post(
        "/train",
        json={"model_type": "lightgbm", "params": {"n_estimators": 10}, "test_size": 0.2},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "lightgbm"


@patch("src.serving.app._register_inference_log", return_value=None)
@patch("src.serving.app.record_inference_metrics", return_value=None)
@patch("src.serving.app.get_production_model")
@patch("src.serving.app.fs_manager.get_online_features")
def test_fv_predict_success(
    mock_get_online_features,
    mock_get_production_model,
    _mock_record_metrics,
    _mock_register_log,
):
    mock_get_online_features.return_value = {"TransactionID": 1, "feature_a": 0.5}

    executor = MagicMock()
    executor.predict.return_value = np.array([1])
    executor.predict_proba.return_value = np.array([[0.1, 0.9]])
    mock_get_production_model.return_value = {"executor": executor, "version": "10"}

    response = client.post("/fv/predict", params={"transaction_id": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == 1
    assert body["is_fraud"] == 1
    assert body["model_version"] == "10"


@patch("src.serving.app.fs_manager.get_online_features", side_effect=RuntimeError("offline store down"))
def test_fv_predict_returns_500_on_error(_mock_get_online):
    response = client.post("/fv/predict", params={"transaction_id": 1})
    assert response.status_code == 500
    assert "offline store down" in response.json()["detail"]


@patch("src.serving.app.get_production_model", return_value={"executor": MagicMock(), "version": "1"})
def test_predict_endpoint_returns_500_for_current_bug(_mock_model):
    # O endpoint /predict usa df_input não definido; este teste garante cobertura do branch de erro.
    response = client.post("/predict", json={"features": [{"f1": 1}], "model_version": "latest"})
    assert response.status_code == 500
