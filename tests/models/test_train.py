# tests/models/test_train.py
from unittest.mock import MagicMock, patch, call

import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.models.train import train_and_log


@pytest.fixture
def sample_dataframe_regression():
    """Cria um DataFrame de exemplo para testes de regressão."""
    return pd.DataFrame(
        {"feature1": range(100), "feature2": range(100, 200), "target": range(50, 150)}
    )


class TestTrainAndLog:
    """Testes abrangentes para a função train_and_log."""

    @patch('src.models.train.mlflow')
    @patch('src.data.lake_store.lake_store.get_df') # Correção do alvo do patch
    def test_train_and_log_basic_functionality(self, mock_get_df, mock_mlflow):
        """Testa a funcionalidade básica da função train_and_log."""
        # Mock dos dados
        sample_df = pd.DataFrame({
            'TransactionID': range(100),
            'event_timestamp': pd.date_range('2023-01-01', periods=100),
            'feature1': range(100),
            'feature2': range(100, 200),
            'isFraud': [0] * 80 + [1] * 20
        })
        mock_get_df.return_value = (sample_df, 1)

        # Mock do run do MLflow
        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        # Executa a função
        run_id = train_and_log(
            target_col="isFraud",
            model_name="test_model",
            model_class=LGBMClassifier,
            model_params={"n_estimators": 10, "random_state": 42},
            data_path="test_path",
            test_size=0.3,
            random_state=123,
            version_type="preview"
        )

        assert run_id == "test_run_id"
        mock_mlflow.start_run.assert_called_once_with(run_name="test_model")

    @patch('src.models.train.mlflow')
    @patch('src.data.lake_store.lake_store.get_df') # Correção do alvo do patch
    def test_train_and_log_parameter_logging(self, mock_get_df, mock_mlflow):
        """Testa se os parâmetros são logados corretamente."""
        # Mock dos dados
        sample_df = pd.DataFrame({
            'TransactionID': range(100),
            'event_timestamp': pd.date_range('2023-01-01', periods=100),
            'feature1': range(100),
            'isFraud': [0] * 80 + [1] * 20
        })
        mock_get_df.return_value = (sample_df, 1)

        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        model_params = {"n_estimators": 100, "learning_rate": 0.1}

        train_and_log(
            target_col="isFraud",
            model_name="test_model",
            model_class=LGBMClassifier,
            model_params=model_params,
            data_path="test_path",
            test_size=0.3,
            random_state=123,
            version_type="preview"
        )

        # Verifica log de parâmetros do modelo
        mock_mlflow.log_params.assert_called_once_with(model_params)

        # Verifica outros parâmetros logados
        expected_calls = [
            call("n_features", 1),  # Apenas feature1
            call("test_size", 0.3),
            call("random_state", 123),
        ]
        mock_mlflow.log_param.assert_has_calls(expected_calls, any_order=True)

    @patch('src.models.train.mlflow')
    @patch('src.data.lake_store.lake_store.get_df') # Correção do alvo do patch
    def test_train_and_log_tags(self, mock_get_df, mock_mlflow):
        """Testa se as tags são setadas corretamente."""
        # Mock dos dados
        sample_df = pd.DataFrame({
            'TransactionID': range(100),
            'event_timestamp': pd.date_range('2023-01-01', periods=100),
            'feature1': range(100),
            'isFraud': [0] * 80 + [1] * 20
        })
        mock_get_df.return_value = (sample_df, 1)

        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        train_and_log(
            target_col="isFraud",
            model_name="test_model",
            model_class=LGBMClassifier,
            model_params={},
            data_path="test_path",
            test_size=0.3,
            random_state=123,
            version_type="preview"
        )

        # Verifica tags obrigatórias
        expected_tag_calls = [
            call("model_type", "classification"),
            call("framework", "lightgbm"),
            call("risk_level", "high"),
            call("training_data_version", "1"),
            call("version_type", "preview"),
        ]
        mock_mlflow.set_tags.assert_called_once_with({
            "model_type": "classification",
            "framework": "lightgbm",
            "risk_level": "high",
            "training_data_version": "1",
            "version_type": "preview",
        })

    @patch('src.models.train.mlflow')
    @patch('src.data.lake_store.lake_store.get_df') # Correção do alvo do patch
    def test_train_and_log_metrics_calculation(self, mock_get_df, mock_mlflow):
        """Testa se as métricas são calculadas e logadas corretamente."""
        # Mock dos dados
        sample_df = pd.DataFrame({
            'TransactionID': range(100),
            'event_timestamp': pd.date_range('2023-01-01', periods=100),
            'feature1': range(100),
            'isFraud': [0] * 80 + [1] * 20
        })
        mock_get_df.return_value = (sample_df, 1)

        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        train_and_log(
            target_col="isFraud",
            model_name="test_model",
            model_class=LGBMClassifier,
            model_params={"n_estimators": 10, "random_state": 42},
            data_path="test_path",
            test_size=0.3,
            random_state=123,
            version_type="preview"
        )

        # Verifica se métricas foram logadas
        mock_mlflow.log_metrics.assert_called_once()
        metrics_call = mock_mlflow.log_metrics.call_args[0][0]

        # Verifica se métricas essenciais estão presentes
        expected_metrics = ['auc', 'auprc', 'precision', 'recall', 'f1']
        for metric in expected_metrics:
            assert metric in metrics_call
            assert isinstance(metrics_call[metric], (int, float))
    
    @patch('src.models.train.mlflow')
    @patch('src.data.lake_store.lake_store.get_df') # Correção do alvo do patch
    def test_train_and_log_model_logging(self, mock_get_df, mock_mlflow):
        """Testa se o modelo é logado corretamente."""
        # Mock dos dados
        sample_df = pd.DataFrame({
            'TransactionID': range(100),
            'event_timestamp': pd.date_range('2023-01-01', periods=100),
            'feature1': range(100),
            'isFraud': [0] * 80 + [1] * 20
        })
        mock_get_df.return_value = (sample_df, 1)

        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        train_and_log(
            target_col="isFraud",
            model_name="test_model",
            model_class=LGBMClassifier,
            model_params={},
            data_path="test_path",
            test_size=0.3,
            random_state=123,
            version_type="preview"
        )

        # Verifica se o modelo foi logado
        mock_mlflow.sklearn.log_model.assert_called_once()
        logged_model = mock_mlflow.sklearn.log_model.call_args[1]['sk_model']
        assert isinstance(logged_model, Pipeline)

    @patch('src.models.train.mlflow')
    @patch('src.data.lake_store.lake_store.get_df') # Correção do alvo do patch
    def test_train_and_log_different_models(self, mock_get_df, mock_mlflow):
        """Testa com diferentes tipos de modelo."""
        # Mock dos dados
        sample_df = pd.DataFrame({
            'TransactionID': range(100),
            'event_timestamp': pd.date_range('2023-01-01', periods=100),
            'feature1': range(100),
            'isFraud': [0] * 80 + [1] * 20
        })
        mock_get_df.return_value = (sample_df, 1)

        models_to_test = [
            (LGBMClassifier, {"n_estimators": 10, "random_state": 42}),
        ]

        for model_class, model_params in models_to_test:
            mock_run = MagicMock()
            mock_run.info.run_id = "test_run_id"
            mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

            train_and_log(
                target_col="isFraud",
                model_name=f"test_{model_class.__name__}",
                model_class=model_class,
                model_params=model_params,
                data_path="test_path",
                test_size=0.3,
                random_state=123,
                version_type="preview"
            )

            # Verifica se o modelo foi logado
            mock_mlflow.sklearn.log_model.assert_called()