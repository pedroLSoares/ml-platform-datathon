import logging
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pathlib import Path
from deltalake.writer import write_deltalake
import pandas as pd
from src.features.feature_store import fs_manager
from src.serving.dto.train_request import TrainRequest
from src.serving.dto.predict_request import PredictRequest
from src.serving.dto.feature_view_request import FeatureViewRequest
from src.serving.schema import EXPECTED_COLUMNS
from src.serving.handlers.model_handler import MODEL_MAP, MODEL_NAME, run_training_task, get_production_model
from src.serving.handlers.feature_view_handler import handle_register_feature_view
from datetime import datetime

app = FastAPI(title="Fraud Detection ML Platform")

logger = logging.getLogger(__name__)
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

def _register_inference_log(df_inference: pd.DataFrame, prediction: int, probability: float, model_version: str):
    df_log = df_inference.copy()
    df_log["prediction"] = int(prediction[0])
    df_log["probability"] = float(probability[0])
    df_log["model_version"] = model_version
    df_log["inference_timestamp"] = datetime.now()

    write_deltalake(
        "data/monitoring/inference_logs", 
        df_log, 
        mode="append", 
        schema_mode="merge"
    )


@app.get("/ping")
async def ping():
    return {
        "message": "Pong!"
    }

@app.post("/feature-view/register")
async def register_feature_view(
    req: FeatureViewRequest
):
    """
    Endpoint versátil para registro de Feature Views.
    Suporta: Upload de arquivos, Caminhos locais/S3 e Queries SQL.
    """
    try:
        handle_register_feature_view(req)

        return {
            "status": "success",
            "view_name": req.name,
            "online_enabled": True
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    if req.model_type not in MODEL_MAP:
        raise HTTPException(status_code=400, detail="Modelo inválido")
    
    background_tasks.add_task(run_training_task, req)
    
    return {
        "message": "Treinamento iniciado em background",
        "dataset_version": req.data_version,
        "model": req.model_type
    }

@app.post("/fv/predict")
async def predict(transaction_id: int):
    features = fs_manager.get_online_features(
        view_name="fraud_master_view", 
        transaction_id=transaction_id
    )

    df_inference = pd.DataFrame([features])
    for col in df_inference.columns:
        if df_inference[col].dtype == 'float64':
            df_inference[col] = df_inference[col].astype('float32')
        elif df_inference[col].dtype == 'int64':
             df_inference[col] = df_inference[col].astype('int32')

    try:
        model_bundle = get_production_model("latest")
        executor = model_bundle["executor"]
        
        X = df_inference.drop(columns=['TransactionID', 'event_timestamp'], errors='ignore')
        
        prediction = executor.predict(X)
        probability = executor.predict_proba(X)[:, 1]

        # TODO: Make async
        _register_inference_log(df_inference, prediction, probability, str(model_bundle["version"]))

        return {
            "transaction_id": transaction_id,
            "is_fraud": int(prediction[0]),
            "fraud_probability": round(float(probability[0]), 4),
            "model_version": model_bundle["version"]
        }

    except Exception as e:
        logger.error(f"❌ Erro na predição: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict(req: PredictRequest):
    try:
        model = get_production_model(req.model_version)
        missing_cols = set(EXPECTED_COLUMNS) - set(df_input.columns)
        if missing_cols:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing columns in input: {list(missing_cols)}"
            )
        
        df_input = df_input[EXPECTED_COLUMNS]
        predictions = model["executor"].predict(df_input)

        return {
            "predictions": predictions.tolist(),
            "model_info": {
                "name": MODEL_NAME,
                "version": model["version"]
            },
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}")
        raise HTTPException(status_code=500, detail="Erro ao processar predição.")



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)