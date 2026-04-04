# tests/models/test_train.py
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.models.train import train_and_log


@pytest.fixture
def sample_dataframe():
    """Cria um DataFrame de exemplo para os testes."""
    return pd.DataFrame(
        {"feature1": range(100), "feature2": range(100, 200), "target": [0] * 50 + [1] * 50}
    )


def test_train_and_log(sample_dataframe):
    """
    Testa a função train_and_log garantindo que as interações com o MLflow
    ocorrem como esperado, sem a necessidade de um servidor MLflow real.
    """
    # Parâmetros para a chamada da função
    target_col = "target"
    model_name = "test_model"
    model_class = LogisticRegression
    model_params = {"C": 1.0, "solver": "liblinear"}
    test_size = 0.3
    random_state = 123

    # Mock do módulo MLflow dentro de 'src.models.train'
    with patch("src.models.train.mlflow") as mock_mlflow:
        # Configura o mock para o gerenciador de contexto 'with mlflow.start_run(...) as run:'
        # para que ele retorne um objeto mock com um run_id de teste.
        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        # Chama a função que está sendo testada
        run_id = train_and_log(
            df=sample_dataframe,
            target_col=target_col,
            model_name=model_name,
            model_class=model_class,
            model_params=model_params,
            test_size=test_size,
            random_state=random_state,
        )

        # 1. Verifica se o ID da run mockada é retornado corretamente
        assert run_id == "test_run_id"

        # 2. Verifica se o experimento foi iniciado com o nome correto do modelo
        mock_mlflow.start_run.assert_called_once_with(run_name=model_name)

        # 3. Verifica o log de parâmetros
        mock_mlflow.log_params.assert_called_once_with(model_params)
        mock_mlflow.log_param.assert_any_call("test_size", test_size)
        mock_mlflow.log_param.assert_any_call("random_state", random_state)
        mock_mlflow.log_param.assert_any_call("n_features", 2)  # Duas colunas de feature
        mock_mlflow.log_param.assert_any_call("n_samples_train", 70)  # 100 * (1 - 0.3)

        # 4. Verifica se as tags obrigatórias foram setadas
        mock_mlflow.set_tag.assert_any_call("model_type", "classification")
        mock_mlflow.set_tag.assert_any_call("framework", "sklearn")

        # 5. Verifica se as métricas e o modelo foram logados
        mock_mlflow.log_metrics.assert_called_once()
        mock_mlflow.sklearn.log_model.assert_called_once()

        # 6. Verifica se o objeto logado é uma instância da classe do modelo
        logged_model = mock_mlflow.sklearn.log_model.call_args[0][0]
        assert isinstance(logged_model, model_class)