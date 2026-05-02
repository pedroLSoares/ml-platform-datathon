from typing import Any
from src.features.feature_store import fs_manager
import logging
import pandas as pd
import mlflow
from fastapi import HTTPException
from mlflow.tracking import MlflowClient
from datetime import datetime
from src.data.lake_store import lake_store

logger = logging.getLogger(__name__)
MODEL_NAME = "Fraud-Detection-Pipeline-Production"

def get_production_model(model_version: str):
    """Carrega modelo registrado no MLflow Model Registry.

    Args:
        model_version: Versão explícita ou `latest`.

    Returns:
        dict: Executor carregado e versão resolvida.
    """
    client = MlflowClient()
    mlflow.set_tracking_uri("http://mlflow_server:5000")

    if model_version == "latest":
        latest_versions = client.get_latest_versions(MODEL_NAME)
        if not latest_versions:
            raise HTTPException(status_code=404, detail="Nenhum modelo registrado encontrado.")
        actual_version = latest_versions[-1].version
        model_uri = f"models:/{MODEL_NAME}/{actual_version}"
    else:
        actual_version = model_version
        model_uri = f"models:/{MODEL_NAME}/{model_version}"


    return  {
        "executor": mlflow.sklearn.load_model(model_uri),
        "version": actual_version,
    }

def _register_inference_log(df_inference: pd.DataFrame, prediction: Any, probability: Any, model_version: str):
    """Persiste payload e resultado de inferência na camada de monitoramento."""
    df_log = df_inference.copy()
    df_log["prediction"] = int(prediction[0])
    df_log["probability"] = float(probability[0])
    df_log["model_version"] = model_version
    df_log["inference_timestamp"] = datetime.now()

    lake_store.save(df_log, "monitoring/inference_logs", mode="append", schema_mode="merge")



def predict_with_fv(transaction_id: int) -> "tuple[Any, float, Any]":
    """Consulta o modelo de ML para obter a probabilidade de fraude de uma transação.

    Input: ID numérico da transação (TransactionID como string).
    Output: Probabilidade de fraude e classificação (FRAUDE / LEGÍTIMA).
    """
    

    features = fs_manager.get_online_features(
            view_name="fraud_master_view", 
            transaction_id=transaction_id
        )

    df_inference = pd.DataFrame([features])
    null_columns = df_inference.columns[df_inference.isnull().all()]
    if not null_columns.empty:
        logger.warning(f"Colunas com todos os valores nulos em df_inference: {df_inference.head()}")

        
    for col in df_inference.columns:
        if df_inference[col].dtype == 'float64':
            df_inference[col] = df_inference[col].astype('float32')
        elif df_inference[col].dtype == 'int64':
                df_inference[col] = df_inference[col].astype('int32')

    model_bundle = get_production_model("latest")
    executor = model_bundle["executor"]
    
    X = df_inference.drop(columns=['TransactionID', 'event_timestamp'], errors='ignore')
    
    prediction = executor.predict(X)
    probability = executor.predict_proba(X)[:, 1]

    # TODO: Make async
    _register_inference_log(df_inference, prediction, probability, str(model_bundle["version"]))

    return prediction, float(probability[0]), model_bundle
