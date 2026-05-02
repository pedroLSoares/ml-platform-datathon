import pandas as pd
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
