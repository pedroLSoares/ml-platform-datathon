from lightgbm import LGBMClassifier
from src.serving.dto.train_request import TrainRequest
import mlflow
from fastapi import  HTTPException
from mlflow.tracking import MlflowClient
import uuid
from datetime import datetime

from src.models.train import train_and_log


MODEL_NAME = "Fraud-Detection-Pipeline-Production"
MODEL_MAP = {
    "lightgbm": LGBMClassifier
}



def get_production_model(model_version: str) -> dict:
    """Carrega o modelo de produção do MLflow Model Registry.

    Args:
        model_version: Versão específica ou "latest" para a mais recente.

    Returns:
        Dict com keys "executor" (modelo carregado) e "version" (str).

    Raises:
        HTTPException 404 se nenhum modelo estiver registrado.
    """
    client = MlflowClient()
    if model_version == "latest":
        versions = client.get_latest_versions(MODEL_NAME)
        if not versions:
            raise HTTPException(status_code=404, detail=f"Nenhum modelo '{MODEL_NAME}' registrado.")
        version = str(versions[0].version)
    else:
        version = model_version

    model_uri = f"models:/{MODEL_NAME}/{version}"
    executor = mlflow.sklearn.load_model(model_uri)
    return {"executor": executor, "version": version}


def run_training_task(req: TrainRequest):
    """Executa treinamento assíncrono a partir do payload da API.

    Args:
        req: DTO com tipo de modelo, parâmetros e split de teste.
    """
    try:
        model_class = MODEL_MAP.get(req.model_type)
        if not model_class:
            raise ValueError(f"Modelo {req.model_type} não suportado.")

        short_id = uuid.uuid4().hex[:6]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        run_name = f"API_Train__{req.model_type}_{timestamp}_{short_id}"
        run_id = train_and_log(
            target_col="isFraud",
            model_name=run_name,
            model_class=model_class,
            model_params=req.params,
            test_size=req.test_size
        )

        print(f"✅ Treino finalizado com sucesso! Run ID: {run_id}")
        
    except Exception as e:
        print(f"❌ Erro no treinamento: {str(e)}")
