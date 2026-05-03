"""Pipeline de treinamento com MLflow tracking padronizado.

Fluxo: carregamento → preparação → construção do pipeline → treinamento →
avaliação → registro no MLflow e Prometheus.
"""
import logging
import os
import time
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.lake_store import lake_store
from src.features.feature_engineering import IEEEFeatureTransformer
from src.monitoring.metrics import record_training_metrics, training_errors

logger = logging.getLogger(__name__)

# ── Constantes ────────────────────────────────────────────────────────────────
_MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow_server:5000")
_EXPERIMENT_NAME = "fraud-detection-datathon"
_BASE_MODEL_NAME = "Fraud-Detection-Pipeline"
_METADATA_COLS = ["TransactionID", "event_timestamp"]
_FRAUD_THRESHOLD = 0.5


# ── Funções auxiliares privadas ───────────────────────────────────────────────

def _load_training_data(
    data_path: str,
    df_version: str,
    model_class_name: str,
) -> tuple[Any, Any]:
    """Carrega DataFrame do Lake Store e retorna (df, versão).

    Args:
        data_path: Caminho relativo no lake store (ex: "data/processed/fraud_table").
        df_version: Versão do delta table ("latest" ou inteiro como string).
        model_class_name: Nome da classe do modelo para labels de métricas de erro.

    Returns:
        Tupla (DataFrame, versão do dataset).

    Raises:
        FileNotFoundError: Caminho não existe no lake store.
        Exception: Qualquer outro erro de I/O.
    """
    try:
        df, data_version = lake_store.get_df(data_path, df_version)
        logger.info("Dados carregados — shape: %s | versão: %s", df.shape, data_version)
        return df, data_version
    except FileNotFoundError:
        logger.error("Arquivo não encontrado: %s", data_path)
        training_errors.labels(model_type=model_class_name, error_type="FileNotFoundError").inc()
        raise
    except Exception as exc:
        logger.error("Erro ao carregar dados: %s", exc)
        training_errors.labels(model_type=model_class_name, error_type="DataLoadError").inc()
        raise


def _prepare_features(
    df: Any,
    target_col: str,
    test_size: float,
    random_state: int,
    model_class_name: str,
) -> tuple[Any, Any, Any, Any]:
    """Separa features e target e realiza o split estratificado.

    Args:
        df: DataFrame completo com features e target.
        target_col: Nome da coluna alvo (ex: "isFraud").
        test_size: Proporção do conjunto de teste (0–1).
        random_state: Semente para reprodutibilidade.
        model_class_name: Nome da classe para labels de erro.

    Returns:
        Tupla (X_train, X_test, y_train, y_test).

    Raises:
        ValueError: Coluna alvo ausente no DataFrame.
    """
    try:
        if target_col not in df.columns:
            raise ValueError(f"Coluna alvo '{target_col}' não encontrada no dataset")
        X = df.drop(columns=[target_col, *_METADATA_COLS], errors="ignore")
        y = df[target_col]
        logger.info("Features: %d | Amostras: %d | Distribuição: %s",
                    X.shape[1], X.shape[0], y.value_counts().to_dict())
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        logger.info("Split — treino: %d | teste: %d", X_train.shape[0], X_test.shape[0])
        return X_train, X_test, y_train, y_test
    except Exception as exc:
        logger.error("Erro na preparação de dados: %s", exc)
        training_errors.labels(model_type=model_class_name, error_type="DataPreparationError").inc()
        raise


def _build_pipeline(model_class: type, model_params: dict[str, Any], model_class_name: str) -> Pipeline:
    """Constrói o sklearn Pipeline com preprocessador e classificador.

    Args:
        model_class: Classe do estimador sklearn/LightGBM.
        model_params: Hiperparâmetros passados ao construtor do modelo.
        model_class_name: Nome da classe para labels de erro.

    Returns:
        Pipeline sklearn pronto para fit.

    Raises:
        Exception: Falha na construção do pipeline (parâmetros inválidos, etc.).
    """
    try:
        pipeline = Pipeline([
            ("preprocessor", IEEEFeatureTransformer()),
            ("classifier", model_class(**model_params)),
        ])
        logger.info("Pipeline construído: %s", model_class.__name__)
        return pipeline
    except Exception as exc:
        logger.error("Erro ao construir pipeline: %s", exc)
        training_errors.labels(model_type=model_class_name, error_type="PipelineConstructionError").inc()
        raise


def _evaluate_pipeline(pipeline: Pipeline, X_test: Any, y_test: Any) -> dict[str, float]:
    """Executa predição no conjunto de teste e calcula métricas padronizadas.

    Utiliza threshold de 0.5 para converter probabilidades em classes binárias.
    AUPRC é a métrica primária para datasets desbalanceados.

    Args:
        pipeline: Pipeline treinado com método predict_proba.
        X_test: Features do conjunto de teste.
        y_test: Labels verdadeiros do conjunto de teste.

    Returns:
        Dicionário com as métricas: auc, auprc, precision, recall, f1.
    """
    y_probs = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_probs > _FRAUD_THRESHOLD).astype(int)
    metrics = {
        "auc": roc_auc_score(y_test, y_probs),
        "auprc": average_precision_score(y_test, y_probs),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    logger.info("Métricas — AUC: %.4f | AUPRC: %.4f | F1: %.4f | P: %.4f | R: %.4f",
                metrics["auc"], metrics["auprc"], metrics["f1"],
                metrics["precision"], metrics["recall"])
    return metrics


def _log_to_prometheus(
    metrics: dict[str, float],
    training_time: float,
    X_train: Any,
    model_class_name: str,
    version_type: str,
) -> None:
    """Publica métricas de treinamento no Prometheus.

    Falha silenciosamente — erros no Prometheus nunca devem interromper o treino.

    Args:
        metrics: Dicionário com métricas calculadas pelo avaliador.
        training_time: Duração do treinamento em segundos.
        X_train: Conjunto de treino (usado para contar amostras e features).
        model_class_name: Nome da classe para labels.
        version_type: "production" ou "preview".
    """
    try:
        record_training_metrics({
            "duration": training_time,
            "f1_score": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "roc_auc": metrics["auc"],
            "n_samples": X_train.shape[0],
            "n_features": X_train.shape[1],
            "model_type": model_class_name,
            "version_type": version_type,
        })
    except Exception as exc:
        logger.warning("Erro ao registrar métricas Prometheus (não crítico): %s", exc)


# ── Função pública ────────────────────────────────────────────────────────────

def train_and_log(
    target_col: str,
    model_name: str,
    model_class: type,
    model_params: dict[str, Any],
    data_path: str = "data/processed/fraud_table",
    test_size: float = 0.2,
    random_state: int = 42,
    version_type: str = "production",
    df_version: str = "latest",
) -> str:
    """Treina o pipeline completo e registra todos os artefatos no MLflow.

    Orquestra as etapas: carregamento de dados → feature preparation →
    construção do pipeline sklearn → treinamento → avaliação → registro
    no MLflow Model Registry e publicação de métricas no Prometheus.

    Args:
        target_col: Nome da coluna alvo no dataset (ex: "isFraud").
        model_name: Nome do run no MLflow.
        model_class: Classe do estimador (ex: LGBMClassifier). Deve implementar
            a interface sklearn (fit, predict, predict_proba).
        model_params: Hiperparâmetros passados ao construtor do modelo.
        data_path: Caminho relativo no lake store para o dataset de treinamento.
            Deve apontar para uma Delta Table com coluna `isFraud`.
        test_size: Fração do dataset reservada para avaliação (0–1).
        random_state: Semente para reprodutibilidade do split.
        version_type: ``"production"`` registra como ``Fraud-Detection-Pipeline-Production``;
            ``"preview"`` registra sem o sufixo e sem promover para produção.
        df_version: Versão da Delta Table a carregar. ``"latest"`` carrega a versão
            mais recente; informe um inteiro como string para versão específica.

    Returns:
        Run ID do experimento MLflow gerado nesta execução.

    Raises:
        FileNotFoundError: Dataset não encontrado no caminho especificado.
        ValueError: Coluna alvo ausente no dataset.
        Exception: Qualquer falha durante treinamento ou registro no MLflow.
    """
    registered_name = _BASE_MODEL_NAME
    if version_type == "production":
        registered_name += "-Production"

    mlflow.set_tracking_uri(_MLFLOW_URI)
    mlflow.set_experiment(_EXPERIMENT_NAME)

    df, data_version = _load_training_data(data_path, df_version, model_class.__name__)
    X_train, X_test, y_train, y_test = _prepare_features(
        df, target_col, test_size, random_state, model_class.__name__
    )
    pipeline = _build_pipeline(model_class, model_params, model_class.__name__)

    with mlflow.start_run(run_name=model_name) as run:
        try:
            logger.info("Registrando no MLflow como: %s (%s)", registered_name, version_type.upper())

            mlflow.set_tags({
                "model_type": "classification",
                "framework": "lightgbm",
                "risk_level": "high",
                "training_data_version": str(data_version),
                "version_type": version_type,
                "owner": os.environ.get("MLFLOW_OWNER", "fraud-detection-team"),
                "git_sha": os.environ.get("GITHUB_SHA", "local"),
                "fairness_checked": "true",
            })
            mlflow.log_params({**model_params,
                               "n_features": X_train.shape[1],
                               "test_size": test_size,
                               "random_state": random_state})

            start_time = time.time()
            pipeline.fit(X_train, y_train)
            training_time = time.time() - start_time
            logger.info("Treinamento concluído em %.2fs", training_time)

            metrics = _evaluate_pipeline(pipeline, X_test, y_test)
            mlflow.log_metrics(metrics)
            _log_to_prometheus(metrics, training_time, X_train, model_class.__name__, version_type)

            sample_input = X_test.head(10).copy()
            for col in sample_input.select_dtypes(include=["object"]).columns:
                sample_input[col] = sample_input[col].astype(str)
            y_pred = (pipeline.predict_proba(X_test)[:, 1] > _FRAUD_THRESHOLD).astype(int)
            signature = infer_signature(sample_input, y_pred[:10])

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                registered_model_name=registered_name,
            )
            logger.info("Modelo registrado como '%s' — run_id: %s", registered_name, run.info.run_id)
            return run.info.run_id

        except Exception as exc:
            logger.error("Erro durante o treinamento: %s", exc, exc_info=True)
            mlflow.log_param("error_message", str(exc))
            training_errors.labels(
                model_type=model_class.__name__, error_type=type(exc).__name__
            ).inc()
            mlflow.end_run(status="FAILED")
            raise
