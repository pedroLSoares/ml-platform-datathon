from unittest.mock import MagicMock, patch

import numpy as np

from src.agent.tools import (
    get_model_performance,
    get_transaction_features,
    predict_fraud,
    search_fraud_patterns,
)


class TestPredictFraud:
    @patch("src.agent.tools.predict_with_fv")
    def test_returns_fraude_label(self, mock_predict):
        mock_predict.return_value = (np.array([1]), 0.92, {"version": "5"})

        result = predict_fraud.invoke({"transaction_id": "123"})

        assert "FRAUDE" in result
        assert "92.0%" in result
        assert "v5" in result

    @patch("src.agent.tools.predict_with_fv")
    def test_returns_legitima_label(self, mock_predict):
        mock_predict.return_value = (np.array([0]), 0.10, {"version": "5"})

        result = predict_fraud.invoke({"transaction_id": "456"})

        assert "LEGÍTIMA" in result

    @patch("src.agent.tools.predict_with_fv", side_effect=RuntimeError("model offline"))
    def test_returns_error_string_on_exception(self, _mock):
        result = predict_fraud.invoke({"transaction_id": "999"})

        assert "Erro" in result
        assert "999" in result


class TestGetTransactionFeatures:
    @patch("src.features.feature_store.fs_manager.get_online_features")
    def test_returns_json_with_relevant_features(self, mock_features):
        mock_features.return_value = {
            "TransactionID": 1,
            "event_timestamp": "2026-01-01",
            "TransactionAmt": 150.0,
            "id_01": -0.5,
        }

        result = get_transaction_features.invoke({"transaction_id": "1"})

        assert "TransactionAmt" in result
        assert "TransactionID" not in result
        assert "event_timestamp" not in result

    @patch("src.features.feature_store.fs_manager.get_online_features")
    def test_returns_not_found_on_empty(self, mock_features):
        mock_features.return_value = {}

        result = get_transaction_features.invoke({"transaction_id": "1"})

        assert "não encontrada" in result

    @patch(
        "src.features.feature_store.fs_manager.get_online_features",
        side_effect=ConnectionError("feast down"),
    )
    def test_returns_error_string_on_exception(self, _mock):
        result = get_transaction_features.invoke({"transaction_id": "1"})

        assert "Erro" in result


class TestSearchFraudPatterns:
    @patch("src.agent.rag_pipeline.get_rag_retriever")
    def test_returns_formatted_docs(self, mock_retriever_fn):
        doc1 = MagicMock()
        doc1.page_content = "Card-Not-Present fraud pattern"
        doc2 = MagicMock()
        doc2.page_content = "Account Takeover pattern"
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = [doc1, doc2]
        mock_retriever_fn.return_value = mock_retriever

        result = search_fraud_patterns.invoke({"query": "online fraud"})

        assert "[1]" in result
        assert "[2]" in result
        assert "Card-Not-Present" in result

    @patch("src.agent.rag_pipeline.get_rag_retriever")
    def test_returns_not_found_when_no_docs(self, mock_retriever_fn):
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_retriever_fn.return_value = mock_retriever

        result = search_fraud_patterns.invoke({"query": "irrelevant"})

        assert "Nenhum padrão" in result

    @patch("src.agent.rag_pipeline.get_rag_retriever", side_effect=Exception("index error"))
    def test_returns_error_on_exception(self, _mock):
        result = search_fraud_patterns.invoke({"query": "fraud"})

        assert "Erro" in result


class TestGetModelPerformance:
    @patch("src.agent.tools.MlflowClient")
    def test_returns_metrics_string(self, mock_client_cls):
        version = MagicMock()
        version.version = "3"
        version.current_stage = "Production"
        version.run_id = "run_abc"
        mock_client = MagicMock()
        mock_client.search_model_versions.return_value = [version]
        run = MagicMock()
        run.data.metrics = {"auc": 0.95, "auprc": 0.88, "f1": 0.82, "precision": 0.80, "recall": 0.85}
        mock_client.get_run.return_value = run
        mock_client_cls.return_value = mock_client

        result = get_model_performance.invoke({"_input": ""})

        assert "AUC-ROC: 0.9500" in result
        assert "F1: 0.8200" in result

    @patch("src.agent.tools.MlflowClient")
    def test_returns_na_for_missing_metrics(self, mock_client_cls):
        version = MagicMock()
        version.version = "1"
        version.current_stage = "None"
        version.run_id = "run_xyz"
        mock_client = MagicMock()
        mock_client.search_model_versions.return_value = [version]
        run = MagicMock()
        run.data.metrics = {}
        mock_client.get_run.return_value = run
        mock_client_cls.return_value = mock_client

        result = get_model_performance.invoke({"_input": ""})

        assert "N/A" in result

    @patch("src.agent.tools.MlflowClient")
    def test_returns_not_found_when_no_versions(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.search_model_versions.return_value = []
        mock_client_cls.return_value = mock_client

        result = get_model_performance.invoke({"_input": ""})

        assert "Nenhum modelo" in result

    @patch("src.agent.tools.MlflowClient", side_effect=Exception("connection refused"))
    def test_returns_error_on_exception(self, _mock):
        result = get_model_performance.invoke({"_input": ""})

        assert "Erro" in result
