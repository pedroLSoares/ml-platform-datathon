from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from src.models.predict import _register_inference_log, get_production_model, predict_with_fv


class TestGetProductionModel:
    @patch("src.models.predict.mlflow.sklearn.load_model")
    @patch("src.models.predict.MlflowClient")
    def test_latest_resolves_to_last_version(self, mock_client_cls, mock_load):
        version = MagicMock()
        version.version = "7"
        mock_client = MagicMock()
        mock_client.get_latest_versions.return_value = [version]
        mock_client_cls.return_value = mock_client
        mock_load.return_value = MagicMock()

        result = get_production_model("latest")

        assert result["version"] == "7"
        mock_load.assert_called_once_with("models:/Fraud-Detection-Pipeline-Production/7")

    @patch("src.models.predict.mlflow.sklearn.load_model")
    @patch("src.models.predict.MlflowClient")
    def test_specific_version_loads_directly(self, mock_client_cls, mock_load):
        mock_client_cls.return_value = MagicMock()
        mock_load.return_value = MagicMock()

        result = get_production_model("3")

        assert result["version"] == "3"
        mock_load.assert_called_once_with("models:/Fraud-Detection-Pipeline-Production/3")

    @patch("src.models.predict.MlflowClient")
    def test_raises_404_when_no_versions(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.get_latest_versions.return_value = []
        mock_client_cls.return_value = mock_client

        with pytest.raises(HTTPException) as exc:
            get_production_model("latest")

        assert exc.value.status_code == 404


class TestRegisterInferenceLog:
    @patch("src.models.predict.lake_store.save")
    def test_saves_enriched_dataframe(self, mock_save):
        df = pd.DataFrame({"TransactionID": [1], "TransactionAmt": [100.0]})

        _register_inference_log(df, np.array([1]), np.array([0.85]), "v5")

        mock_save.assert_called_once()
        saved_df = mock_save.call_args[0][0]
        assert saved_df["prediction"].iloc[0] == 1
        assert saved_df["probability"].iloc[0] == pytest.approx(0.85)
        assert saved_df["model_version"].iloc[0] == "v5"


class TestPredictWithFv:
    @patch("src.models.predict._register_inference_log")
    @patch("src.models.predict.get_production_model")
    @patch("src.models.predict.fs_manager.get_online_features")
    def test_returns_prediction_tuple(self, mock_features, mock_get_model, mock_log):
        mock_features.return_value = {"TransactionID": 1, "TransactionAmt": 100.0}
        executor = MagicMock()
        executor.predict.return_value = np.array([1])
        executor.predict_proba.return_value = np.array([[0.1, 0.9]])
        mock_get_model.return_value = {"executor": executor, "version": "5"}

        prediction, probability, model_bundle = predict_with_fv(1)

        assert prediction[0] == 1
        assert probability == pytest.approx(0.9)
        assert model_bundle["version"] == "5"

    @patch("src.models.predict._register_inference_log")
    @patch("src.models.predict.get_production_model")
    @patch("src.models.predict.fs_manager.get_online_features")
    def test_drops_metadata_columns_before_predict(self, mock_features, mock_get_model, mock_log):
        mock_features.return_value = {
            "TransactionID": 1,
            "event_timestamp": "2026-01-01",
            "TransactionAmt": 200.0,
        }
        executor = MagicMock()
        executor.predict.return_value = np.array([0])
        executor.predict_proba.return_value = np.array([[0.8, 0.2]])
        mock_get_model.return_value = {"executor": executor, "version": "5"}

        predict_with_fv(1)

        call_df = executor.predict.call_args[0][0]
        assert "TransactionID" not in call_df.columns
        assert "event_timestamp" not in call_df.columns
